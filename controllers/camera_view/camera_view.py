"""Top-down camera over the board. Saves overhead.png next to this file every half second.
Image-up = world +x (away from the robot), image-right = world -y."""
import os
from controller import Robot

robot = Robot()
dt = int(robot.getBasicTimeStep())
cam = robot.getDevice("camera")
cam.enable(32)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "overhead.png")
t = 0
while robot.step(dt) != -1:
    t += dt
    if t >= 500:
        t = 0
        cam.saveImage(out, 100)
