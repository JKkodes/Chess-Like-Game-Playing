"""Makes the vision dataset. No typing, no screenshots by hand: open worlds/chess_dataset.wbt, press Play, wait.

For every sample it sets up a random (legal) chess position, randomises light / camera / piece rotation a little,
takes one overhead photo and writes   dataset/images/NNNNN.jpg   +   a line in   dataset/labels.csv
(the FEN of the position = the labels for all 64 squares, for free).

How many images: controllerArgs in the world (default 600), or the N_IMAGES environment variable.
Running it again ADDS more images to the same dataset folder.
"""
import os
import sys
import csv
import math
import random
import numpy as np
import chess
from controller import Supervisor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "chess_controller"))
import layout as L

N = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("N_IMAGES", 600))
OUT = os.path.abspath(os.path.join(HERE, "..", "..", "dataset"))
IMG_DIR = os.path.join(OUT, "images")
os.makedirs(IMG_DIR, exist_ok=True)

robot = Supervisor()
dt = int(robot.getBasicTimeStep())
cam = robot.getDevice("camera")
cam.enable(dt)
me = robot.getSelf()
key = robot.getFromDef("KEY_LIGHT")
fill = robot.getFromDef("FILL_LIGHT")
try:
    robot.simulationSetMode(Supervisor.SIMULATION_MODE_FAST)
except Exception:
    pass

# ---- the 32 piece nodes, grouped by (colour, type) so any position can be built from them ----
pool = {}
start = chess.Board()
for sq, p in start.piece_map().items():
    name = f"{'w' if p.color else 'b'}_{p.symbol().upper()}_{chess.square_name(sq)}"
    node = robot.getFromDef(name)
    assert node is not None, f"{name} not found - open worlds/chess_dataset.wbt"
    pool.setdefault((p.color, p.piece_type), []).append(node)
HIDE = [(0.95, -0.60 + 0.045 * i) for i in range(32)]     # parking spots far outside the camera view


def Rx(a): c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def Ry(a): c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def Rz(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def axis_angle(R):
    ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    if ang < 1e-9:
        return [0, 0, 1, 0]
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    ax = ax / np.linalg.norm(ax)
    return [float(ax[0]), float(ax[1]), float(ax[2]), float(ang)]


CAM_BASE = list(me.getField("translation").getSFVec3f())
R0 = Ry(math.pi / 2)          # looks straight down (same as the world file)


def random_position(rng):
    """A legal position reached by random play (no promotions). Mix of near-start and deep positions."""
    b = chess.Board()
    plies = rng.choice([0, rng.randint(1, 16), rng.randint(10, 50), rng.randint(30, 100), rng.randint(30, 100)])
    for _ in range(plies):
        moves = [m for m in b.legal_moves if not m.promotion]
        if not moves:
            break
        caps = [m for m in moves if b.is_capture(m)]
        b.push(rng.choice(caps) if caps and rng.random() < 0.15 else rng.choice(moves))
    return b


def place(board, rng):
    used = {k: 0 for k in pool}
    for sq, p in board.piece_map().items():
        node = pool[(p.color, p.piece_type)][used[(p.color, p.piece_type)]]
        used[(p.color, p.piece_type)] += 1
        x, y = L.square_xy(sq)
        x += rng.uniform(-0.004, 0.004)             # real pieces are never perfectly centred
        y += rng.uniform(-0.004, 0.004)
        node.getField("translation").setSFVec3f([x, y, L.BOARD_TOP + 0.0003])
        node.getField("rotation").setSFRotation([0, 0, 1, rng.uniform(0, 2 * math.pi)])
        node.resetPhysics()
    h = 0
    for k, nodes in pool.items():
        for node in nodes[used[k]:]:
            node.getField("translation").setSFVec3f([HIDE[h][0], HIDE[h][1], 0.0005])
            node.resetPhysics()
            h += 1


def randomise_scene(rng):
    if key:
        key.getField("intensity").setSFFloat(rng.uniform(0.9, 2.3))
        key.getField("direction").setSFVec3f([-0.4 + rng.uniform(-0.5, 0.5), 0.5 + rng.uniform(-0.5, 0.5), -1.0])
    if fill:
        fill.getField("intensity").setSFFloat(rng.uniform(0.2, 1.0))
    # small camera error: a real camera is never mounted perfectly
    t = [CAM_BASE[0] + rng.uniform(-0.005, 0.005), CAM_BASE[1] + rng.uniform(-0.005, 0.005),
         CAM_BASE[2] + rng.uniform(-0.01, 0.01)]
    R = Rz(math.radians(rng.uniform(-2, 2))) @ Rx(math.radians(rng.uniform(-1, 1))) @ Ry(math.radians(rng.uniform(-1, 1))) @ R0
    me.getField("translation").setSFVec3f(t)
    me.getField("rotation").setSFRotation(axis_angle(R))
    me.resetPhysics()


rng = random.Random()
labels = os.path.join(OUT, "labels.csv")
new_file = not os.path.exists(labels)
idx = len([f for f in os.listdir(IMG_DIR) if f.endswith(".jpg")])
with open(labels, "a", newline="") as fh:
    w = csv.writer(fh)
    if new_file:
        w.writerow(["image", "fen"])
    print(f"[dataset] making {N} images into {OUT}")
    for i in range(N):
        board = random_position(rng)
        place(board, rng)
        randomise_scene(rng)
        robot.step(dt * 4)                       # let pieces settle + the camera render the new scene
        name = f"{idx:05d}.jpg"
        cam.saveImage(os.path.join(IMG_DIR, name), 95)
        w.writerow([name, board.board_fen()])
        fh.flush()
        idx += 1
        if (i + 1) % 50 == 0:
            print(f"[dataset] {i + 1}/{N}")
print(f"[dataset] DONE. {idx} images in total in {OUT}  -> zip the 'dataset' folder and upload it to Colab")
try:
    robot.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)
except Exception:
    pass
while robot.step(dt) != -1:
    pass
