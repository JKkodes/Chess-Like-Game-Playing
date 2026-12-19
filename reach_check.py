"""Can the Lite 6 reach everything at the current board size?   python reach_check.py
Checks, for every piece type: every square and every graveyard slot at hover / carry / grasp height,
plus the parking spot. Uses the same IK as the controller (needs: pip install chess ikpy numpy)."""
import os, sys, math, warnings
from multiprocessing import Pool
import numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
CC = os.path.join(HERE, "controllers", "chess_controller")
sys.path.insert(0, CC)
import chess
import layout as L
from arm import tool_down
from ikpy.chain import Chain

NAMES = {chess.PAWN: "pawn", chess.ROOK: "rook", chess.KNIGHT: "knight",
         chess.BISHOP: "bishop", chess.QUEEN: "queen", chess.KING: "king"}
PARK = (0.18, 0.0)

def _chain():
    return Chain.from_urdf_file(os.path.join(CC, "lite6_ik.urdf"), base_elements=["link_base"],
                                active_links_mask=[False] + [True] * 6 + [False])

def _ik(ch, p, seed):
    ori = tool_down()
    q = ch.inverse_kinematics(np.asarray(p, float), ori, orientation_mode="all", initial_position=seed, max_iter=200)
    T = ch.forward_kinematics(q)
    return q, (np.linalg.norm(T[:3, 3] - p) < 0.0015 and np.linalg.norm(T[:3, :3] - ori) < 0.02)

def check(ptype):
    ch = _chain()
    q0, _ = _ik(ch, (0.20, 0, 0.16), np.zeros(8))
    pts = {chess.square_name(s): L.square_xy(s) for s in chess.SQUARES}
    pts.update({f"grave{i}": xy for i, xy in enumerate(L.GRAVE_SLOTS)})
    bad = []
    for name, (x, y) in pts.items():
        seed, ok = q0, True
        for z in (L.HOVER_Z, L.carry_z(ptype), L.grasp_z(ptype)):
            seed, ok = _ik(ch, (x, y, z), seed)
            if not ok:
                break
        if not ok:
            bad.append(name)
    return NAMES[ptype], bad

if __name__ == "__main__":
    print(f"square {L.SQUARE*1000:.0f} mm, board centre x={L.BOARD_CX} m, hover z={L.HOVER_Z:.3f}, "
          f"{len(L.GRAVE_SLOTS)} graveyard slots")
    ch = _chain()
    q0, _ = _ik(ch, (0.20, 0, 0.16), np.zeros(8))
    _, ok = _ik(ch, (PARK[0], PARK[1], 0.20), q0)
    print("park pose:", "OK" if ok else "NOT REACHABLE")
    allok = ok
    with Pool(min(6, os.cpu_count() or 1)) as p:
        for name, bad in p.imap(check, list(NAMES)):
            print(f"{name:7s}", "all reachable" if not bad else f"UNREACHABLE: {bad}")
            allok &= not bad
    print("\nRESULT:", "arm can reach everything" if allok else "shrink SQUARE a bit or move BOARD_CX, then re-run")
    sys.exit(0 if allok else 1)
