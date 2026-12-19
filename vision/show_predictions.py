"""Shows what the CNN sees: draws its answer for each of the 64 squares on the board photo.

Put this file in the 'vision' folder (next to vision_common.py). Run from the project folder:
    python vision\\show_predictions.py                      (uses controllers\\camera_view\\overhead.png)
    python vision\\show_predictions.py --photo some.jpg     (any photo)
    python vision\\show_predictions.py --watch              (redraws every second while Webots runs)
    python vision\\show_predictions.py --watch --save       (also keeps EVERY picture in the folder 'frames',
                                                            named with the robot's status: busy or ready)
Output: predictions.png  (open it, it updates each time)
Colours:  orange = white piece,  navy = black piece,  small blue dot = empty
"""
import argparse
import json
import os
import time
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from vision_common import board_from_photo, crop_squares, make_model, CLASSES, PX, PAD

ap = argparse.ArgumentParser()
ap.add_argument("--photo", default=os.path.join("controllers", "camera_view", "overhead.png"))
ap.add_argument("--model", default="square_cnn.pt")
ap.add_argument("--out", default="predictions.png")
ap.add_argument("--watch", action="store_true")
ap.add_argument("--save", action="store_true", help="keep every picture in the folder 'frames'")
ap.add_argument("--state", default=os.path.join("controllers", "chess_controller", "state.json"))
a = ap.parse_args()

model = make_model()
model.load_state_dict(torch.load(a.model, map_location="cpu"))
model.eval()


try:
    FONT = ImageFont.truetype("arial.ttf", 26)
except OSError:
    FONT = ImageFont.load_default()
count = 0


def robot_status():
    try:
        return json.load(open(a.state)).get("status", "?")
    except Exception:
        return "?"


def run_once():
    global count
    canon = board_from_photo(Image.open(a.photo))
    x = torch.from_numpy(crop_squares(canon)).permute(0, 3, 1, 2).float() / 255.0
    with torch.no_grad():
        prob = torch.softmax(model(x), 1).numpy()
    pred = prob.argmax(1)
    d = ImageDraw.Draw(canon)
    for sq in range(64):
        f, r = sq % 8, sq // 8
        cx, cy = PAD + (f + 0.5) * PX, PAD + (7 - r + 0.5) * PX
        c = pred[sq]
        if c == 0:
            d.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=(40, 120, 255))
        else:
            col = (255, 140, 0) if c == 1 else (20, 30, 90)
            d.ellipse((cx - 16, cy - 16, cx + 16, cy + 16), outline=col, width=5)
        d.text((cx - 10, cy + 18), f"{prob[sq, c] * 100:.0f}%", fill=(255, 0, 0))
    status = robot_status()
    col = (200, 30, 30) if status == "busy" else (20, 140, 60)
    d.rectangle((0, 0, 230, 40), fill=(255, 255, 255))
    d.text((8, 6), f"robot: {status}", fill=col, font=FONT)
    canon.save(a.out)
    if a.save:
        os.makedirs("frames", exist_ok=True)
        count += 1
        canon.save(os.path.join("frames", f"{count:05d}_{status}.png"))
    n = [int((pred == k).sum()) for k in range(3)]
    print(f"saved {a.out}:  {n[0]} empty, {n[1]} white, {n[2]} black   (a normal start position = 32 empty, 16 white, 16 black)")


run_once()
while a.watch:
    time.sleep(1)
    try:
        run_once()
    except Exception as e:           # the photo may be half-written at that moment
        print("skipped:", e)
