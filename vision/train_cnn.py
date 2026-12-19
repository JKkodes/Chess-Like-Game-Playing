"""Train the square classifier (empty / white piece / black piece).

Colab:   !pip install chess pillow     (torch is already there)
         upload robochess/vision/*.py and the 'dataset' folder (images/ + labels.csv), then
         !python train_cnn.py --data dataset --epochs 15
Output:  square_cnn.pt  (download it, it goes next to play_chess.py)
"""
import argparse
import csv
import os
import random
import numpy as np
import chess
import torch
import torch.nn as nn
from PIL import Image
from vision_common import board_from_photo, crop_squares, label_of, make_model, CLASSES, debug_grid

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="dataset")
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--out", default="square_cnn.pt")
a = ap.parse_args()

rows = list(csv.DictReader(open(os.path.join(a.data, "labels.csv"))))
random.seed(0)
random.shuffle(rows)
debug_grid(os.path.join(a.data, "images", rows[0]["image"]))       # look at debug_grid.jpg once!

X, Y, DARK = [], [], []
for r in rows:
    img = Image.open(os.path.join(a.data, "images", r["image"]))
    crops = crop_squares(board_from_photo(img))
    b = chess.Board(None)
    b.set_board_fen(r["fen"])
    X.append(crops)
    Y.append([label_of(b.piece_at(s)) for s in range(64)])
    DARK.append([(s % 8 + s // 8) % 2 == 0 for s in range(64)])   # a1 is a dark square
n_val = max(1, int(0.15 * len(rows)))                              # split by PHOTO, not by crop
Xv, Yv, Dv = [np.concatenate(v[:n_val]) for v in (X, Y, DARK)]
Xt, Yt = np.concatenate(X[n_val:]), np.concatenate(Y[n_val:])
print(f"{len(Xt)} train crops, {len(Xv)} validation crops")


def tens(x):
    return torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0


dev = "cuda" if torch.cuda.is_available() else "cpu"
model = make_model().to(dev)
opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=a.epochs * (len(Xt) // 256 + 1))
w = torch.tensor(np.bincount(Yt, minlength=3), dtype=torch.float)
loss_fn = nn.CrossEntropyLoss(weight=(w.sum() / w / 3).to(dev))
Xv_t, Yv_t = tens(Xv).to(dev), torch.from_numpy(Yv).to(dev)


def augment(x):
    b = x.shape[0]
    x = x * (0.7 + 0.6 * torch.rand(b, 1, 1, 1, device=x.device)) + 0.1 * (torch.rand(b, 1, 1, 1, device=x.device) - 0.5)
    shift = np.random.randint(-4, 5, 2)
    x = torch.roll(x, tuple(int(s) for s in shift), (2, 3))
    if random.random() < 0.5:
        x = x.flip(3)
    if random.random() < 0.5:
        x = x.flip(2)
    return x.clamp(0, 1)


for ep in range(a.epochs):
    model.train()
    perm = np.random.permutation(len(Xt))
    for i in range(0, len(perm), 256):
        idx = perm[i:i + 256]
        xb = augment(tens(Xt[idx]).to(dev))
        yb = torch.from_numpy(Yt[idx]).to(dev)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(Xv_t[i:i + 1024]).argmax(1) for i in range(0, len(Xv_t), 1024)])
    acc = (pred == Yv_t).float().mean().item()
    print(f"epoch {ep + 1}/{a.epochs}  val accuracy {acc * 100:.2f}%")

pred = pred.cpu().numpy()
for c, name in enumerate(CLASSES):
    m = Yv == c
    print(f"  {name:6s}: {100 * (pred[m] == c).mean():.2f}% of {m.sum()}")
m = (Yv == 2) & Dv
print(f"  black piece on a DARK square: {100 * (pred[m] == 2).mean():.2f}% of {m.sum()}")
torch.save(model.state_dict(), a.out)
print("saved", a.out)
