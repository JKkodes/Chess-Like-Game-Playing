"""The camera program: looks at the overhead camera, reads YOUR move with the CNN, tells the arm.

Use (world chess_camera.wbt, controller mode "camera"):
    1. Webots: open worlds/chess_camera.wbt, press Play.
    2. This window:   python play_chess.py
    3. When Webots says "Your move (white)", Alt + drag a white piece to its new square.
       The program watches until the board is still, works out the move and the arm answers.
Needs:  pip install torch pillow numpy chess      and  square_cnn.pt  (from Colab) next to this file.

How it decides: the program knows the game (the controller writes it to state.json), so it only has to
pick, among the LEGAL moves, the one whose resulting board best matches what the CNN sees
(empty / white / black on each of the 64 squares).
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import chess
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vision"))
import vision_common as V

CTRL = os.path.join(HERE, "controllers", "chess_controller")
PHOTO = os.path.join(HERE, "controllers", "camera_view", "overhead.png")
STATE = os.path.join(CTRL, "state.json")
MOVES = os.path.join(CTRL, "human_moves.txt")
FRAMES_NEEDED = 3        # the same move must win on this many NEW camera frames in a row
MARGIN = 4.0             # the best move must beat "nothing happened" and the runner-up by this much (log-likelihood)


# ------------------------------------------------------------------ the CNN
def load_model(path=None):
    import torch
    path = path or next((p for p in (os.path.join(HERE, "square_cnn.pt"), os.path.join(HERE, "vision", "square_cnn.pt"))
                         if os.path.exists(p)), None)
    if path is None:
        sys.exit("square_cnn.pt not found: put the file from Colab next to play_chess.py")
    model = V.make_model()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()

    def predict(crops):                       # uint8 [64,64,64,3] -> probabilities [64,3]
        with torch.no_grad():
            x = torch.from_numpy(crops).permute(0, 3, 1, 2).float() / 255.0
            return torch.softmax(model(x), 1).numpy()
    return predict


def look(predict, photo=PHOTO):
    """-> probabilities [64,3] for one photo (index = chess square number)."""
    img = Image.open(photo)
    img.load()
    return predict(V.crop_squares(V.board_from_photo(img)))


# ------------------------------------------------------------------ which move does the picture show?
def labels_of(board):
    return np.array([V.label_of(board.piece_at(s)) for s in range(64)])


def nll(P, lab):
    return float(-np.log(P[np.arange(64), lab] + 1e-6).sum())


def read_move(board, P):
    """Compare the picture with 'nothing happened' and with every legal move.
    Returns (move or None, mismatching_squares_of_best_hypothesis, margin)."""
    cur = labels_of(board)
    hyps = [(nll(P, cur), None, tuple(cur))]
    for m in board.legal_moves:
        b2 = board.copy(stack=False)
        b2.push(m)
        lab = labels_of(b2)
        hyps.append((nll(P, lab), m, tuple(lab)))
    hyps.sort(key=lambda h: (h[0], h[1] is not None and h[1].promotion not in (None, chess.QUEEN)))
    best = hyps[0]
    rival = next((h for h in hyps[1:] if h[2] != best[2]), None)   # promotions look identical: not a rival
    margin = (rival[0] - best[0]) if rival else 99.0
    pred = P.argmax(1)
    return best[1], int((np.array(best[2]) != pred).sum()), margin


# ------------------------------------------------------------------ files shared with the controller
def read_state():
    try:
        with open(STATE) as f:
            return json.load(f)
    except Exception:
        return None


def send_move(move):
    with open(MOVES, "a") as f:
        f.write(move.uci() + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--check", help="test mode: a photo (e.g. dataset/images/00001.jpg) ...")
    ap.add_argument("--fen", help="... and the board_fen of that photo (second column of dataset/labels.csv)")
    a = ap.parse_args()
    predict = load_model(a.model)

    if a.check:
        b = chess.Board(None)
        b.set_board_fen(a.fen)
        P = look(predict, a.check)
        exp, pred = labels_of(b), P.argmax(1)
        print("squares read correctly:", int((exp == pred).sum()), "/ 64")
        for s in np.where(exp != pred)[0]:
            print("  wrong:", chess.square_name(s), "is", V.CLASSES[exp[s]], "but the CNN says", V.CLASSES[pred[s]])
        return

    print("[camera] waiting for the arm ... (start the world in Webots first)")
    last_mtime, streak, cand, sent_n, warned_n = None, 0, None, None, None
    while True:
        st = read_state()
        if not st or st.get("status") != "ready":
            sent_n = None                       # arm is busy / game restarted: forget the move we already sent
            streak, cand = 0, None
            time.sleep(0.2)
            continue
        if st["n"] == sent_n:                   # we already sent the move for this position, wait for the arm
            time.sleep(0.2)
            continue
        board = chess.Board(st["fen"])
        if board.turn != chess.WHITE:
            time.sleep(0.2)
            continue
        try:
            mtime = os.stat(PHOTO).st_mtime_ns
            if mtime == last_mtime:
                time.sleep(0.05)
                continue
            P = look(predict)
            last_mtime = mtime
        except Exception:                       # the simulator was writing the picture right then: try again
            time.sleep(0.1)
            continue
        mv, wrong, margin = read_move(board, P)
        if mv is None:
            streak, cand = 0, None
            bad = int((P.argmax(1) != labels_of(board)).sum())
            if bad > 4 and warned_n != st["n"]:
                warned_n = st["n"]
                print(f"[camera] picture does not match the game ({bad} squares differ). Is the arm out of view? "
                      f"Does vision_common.py match the world? (see debug_grid.jpg from training)")
            continue
        if mv == cand and margin >= MARGIN and wrong <= 1:
            streak += 1
        else:
            cand, streak = mv, (1 if margin >= MARGIN and wrong <= 1 else 0)
        if streak >= FRAMES_NEEDED:
            print(f"[camera] you played {board.san(mv)}  ({mv.uci()}, sure by {margin:.1f})")
            send_move(mv)
            sent_n, streak, cand = st["n"], 0, None


if __name__ == "__main__":
    main()
