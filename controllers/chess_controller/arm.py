"""UFactory Lite 6 + 2-finger gripper: IK + motion helpers for Webots.

Works on anything that looks like a Webots Robot (getDevice / step), so it can
also be tested offline with a mock.
"""
import os
import math
import warnings
import numpy as np

warnings.filterwarnings("ignore")
from ikpy.chain import Chain

HERE = os.path.dirname(os.path.abspath(__file__))
JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
FINGER_MAX = 0.0115         # finger target (m); URDF limit is 0.012, stay just under it
GRIP_FORCE = 8.0            # N squeeze force
TCP_TO_FINGERTIP = 0.015    # fingertips are 15 mm past the TCP

YAW = 0.0                   # fingers open along world y (square edge). Gripper body is 40x52 mm so it clears neighbours (45 mm pitch)


def tool_down(yaw=YAW):
    """Rotation matrix with the tool z-axis pointing straight down."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])


class Arm:
    def __init__(self, robot, urdf=None, speed=2.0, tol=0.004, on_step=None):
        self.robot = robot
        self.dt = int(robot.getBasicTimeStep())
        self.on_step = on_step          # called after every simulation step
        self.chain = Chain.from_urdf_file(
            urdf or os.path.join(HERE, "lite6_ik.urdf"),
            base_elements=["link_base"],
            active_links_mask=[False] + [True] * 6 + [False])
        self.motors, self.sensors = [], []
        for n in JOINTS:
            m = robot.getDevice(n)
            m.setVelocity(speed)
            s = robot.getDevice(n + "_sensor")
            s.enable(self.dt)
            self.motors.append(m)
            self.sensors.append(s)
        self.fingers = []
        for n in ("finger_left_joint", "finger_right_joint"):
            m = robot.getDevice(n)
            m.setVelocity(0.05)
            m.setAvailableForce(GRIP_FORCE)
            s = robot.getDevice(n + "_sensor")
            s.enable(self.dt)
            self.fingers.append((m, s))
        self.tol = tol
        self.step(2)                     # let the sensors produce values
        for m, s in zip(self.motors, self.sensors):   # hold whatever pose the world starts in (the parked pose)
            m.setPosition(s.getValue())

    # ---------- basics ----------
    def step(self, n=1):
        for _ in range(n):
            if self.robot.step(self.dt) == -1:
                raise SystemExit
            if self.on_step:
                self.on_step()

    def q_now(self):
        q = np.zeros(len(self.chain.links))
        q[1:7] = [s.getValue() for s in self.sensors]
        return q

    def tcp_now(self):
        return self.chain.forward_kinematics(self.q_now())[:3, 3]

    # ---------- joint space ----------
    def goto_q(self, q, timeout=6.0):
        for m, v in zip(self.motors, q[1:7]):
            m.setPosition(float(v))
        for _ in range(int(timeout * 1000 / self.dt)):
            self.step()
            if np.max(np.abs(self.q_now()[1:7] - q[1:7])) < self.tol:
                return True
        return False

    def ik(self, p, seed, yaw=YAW):
        p = np.asarray(p, float)
        ori = tool_down(yaw)
        q = self.chain.inverse_kinematics(p, ori, orientation_mode="all",
                                          initial_position=seed, max_iter=200)
        T = self.chain.forward_kinematics(q)
        if np.linalg.norm(T[:3, 3] - p) > 0.0015 or np.linalg.norm(T[:3, :3] - ori) > 0.02:
            raise ValueError(f"target {np.round(p, 3)} is not reachable top-down")
        return q

    # ---------- cartesian ----------
    def move_to(self, p, yaw=YAW, step_len=0.02):
        """Straight line in Cartesian space, tool always pointing down."""
        p = np.asarray(p, float)
        q_cur = self.q_now()
        start = self.chain.forward_kinematics(q_cur)[:3, 3]
        n = max(1, int(np.ceil(np.linalg.norm(p - start) / step_len)))
        seed = q_cur
        for i in range(1, n + 1):
            wp = start + (p - start) * i / n
            seed = self.ik(wp, seed, yaw)
            self.goto_q(seed)
        return seed

    def go_ready(self, p=(0.20, 0.0, 0.16)):
        """Leave the folded zero pose WITHOUT sweeping through the board.
        The zero pose has the fingertips only ~45 mm above the table, right next to the
        back rank, so: (1) go straight up with the same tool yaw (0), (2) only then
        swing to the working yaw and the ready pose."""
        x0, y0, _ = self.tcp_now()
        self.move_to((x0, y0, 0.22), yaw=0.0)
        self.move_to(p, yaw=YAW)

    # ---------- gripper ----------
    def gripper(self, closed, wait=0.6):
        for m, _ in self.fingers:
            m.setPosition(FINGER_MAX if closed else 0.0)
        self.step(int(wait * 1000 / self.dt))
