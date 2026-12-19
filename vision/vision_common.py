"""Shared vision code: board geometry, cutting a photo into 64 square crops, and the small CNN.

The constants below MUST match the world (make_world.py / layout.py). For the real board you only replace
board_from_photo(): find the 4 board corners and warp the board to the same canonical image.
"""
import math
import numpy as np
from PIL import Image, ImageDraw

# ---- must match the world --------------------------------------------------------------------------
SQUARE = 0.042          # layout.SQUARE (m)
CAM_Z = 0.55            # camera height above the table (make_world.py)
FOV = 0.75              # camera horizontal field of view (rad)
IMG = 640               # camera width/height in pixels
BOARD_TOP = 0.010
# ----------------------------------------------------------------------------------------------------

PX = 64                 # canonical pixels per square
PAD = 48                # padding around the canonical board
CANON = 8 * PX + 2 * PAD
WIN = 112               # crop window (a square is 64 px, the rest is margin so tall pieces are not cut off)
CROP = 64               # what the CNN sees
CLASSES = ["empty", "white", "black"]
P_MID = 0.030           # height of the middle of a piece: tall pieces lean outward in a top-down view


def board_from_photo(img):
    """Simulation: camera is fixed and centred on the board -> board plane = scaled, 180-degree rotated photo.
    Result: CANON x CANON image, file a on the left, rank 8 at the top (the usual way you look at a board).
    REAL BOARD: replace with a homography from the 4 clicked/detected corners to this same layout."""
    focal = (IMG / 2) / math.tan(FOV / 2)
    ppm = focal / (CAM_Z - BOARD_TOP)              # photo pixels per metre on the board plane
    sc = ppm * SQUARE / PX                         # photo pixels per canonical pixel
    c = CANON / 2
    coeffs = (-sc, 0, IMG / 2 + sc * c, 0, -sc, IMG / 2 + sc * c)
    return img.convert("RGB").transform((CANON, CANON), Image.AFFINE, coeffs, resample=Image.BILINEAR)


def square_box(f, r):
    """Crop box (left, top, right, bottom) in the canonical image for file f (0=a) and rank r (0=rank 1)."""
    cx = PAD + (f + 0.5) * PX
    cy = PAD + (7 - r + 0.5) * PX
    zb = CAM_Z - BOARD_TOP
    k = zb / (zb - P_MID)                          # perspective: the middle of a piece appears pushed outward
    c = CANON / 2
    cx, cy = c + (cx - c) * k, c + (cy - c) * k
    h = WIN // 2
    return (int(round(cx - h)), int(round(cy - h)), int(round(cx + h)), int(round(cy + h)))


def crop_squares(canon):
    """-> uint8 array [64, CROP, CROP, 3]; index = chess square number (a1=0 ... h8=63)."""
    out = np.zeros((64, CROP, CROP, 3), np.uint8)
    for sq in range(64):
        f, r = sq % 8, sq // 8
        out[sq] = np.asarray(canon.crop(square_box(f, r)).resize((CROP, CROP), Image.BILINEAR))
    return out


def label_of(piece):
    return 0 if piece is None else (1 if piece.color else 2)


def debug_grid(photo_path, out_path="debug_grid.jpg"):
    """Draws the 64 crop boxes on the canonical board. Open it and check each box sits on its square."""
    canon = board_from_photo(Image.open(photo_path))
    d = ImageDraw.Draw(canon)
    for sq in range(64):
        d.rectangle(square_box(sq % 8, sq // 8), outline=(255, 0, 0))
        d.text((square_box(sq % 8, sq // 8)[0] + 40, square_box(sq % 8, sq // 8)[1] + 40), str(sq), fill=(0, 255, 0))
    canon.save(out_path)
    print("wrote", out_path)


def make_model():
    import torch.nn as nn
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(block(3, 16), block(16, 32), block(32, 64), block(64, 96),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(96, len(CLASSES)))
