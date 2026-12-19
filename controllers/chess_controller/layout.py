"""Shared board geometry (metres, robot base at world origin).

ONE KNOB: SQUARE. Everything (board, pieces, grasp heights, graveyard) scales from it.
FIDE reference = 50 mm squares, king 95 mm. After changing SQUARE (or BOARD_CX) do:
    python reach_check.py      (tells you if the Lite 6 can still reach every square)
    python make_world.py       (rebuilds the 3 worlds)
"""
import math
import chess

# ------------------------------------------------------------------ the board
import os
SQUARE = float(os.environ.get("SQUARE_MM", 42)) / 1000   # square size. FIDE reference is 0.050 (too big for the Lite 6 reach)
REF_SQUARE = 0.050
SCALE = SQUARE / REF_SQUARE
BORDER = 0.005          # frame around the 8x8 squares
BOARD_EDGE_X = 0.095    # distance from the robot axis to the NEAR edge of the board (robot base reaches 0.0615 -> ~3 cm gap)
BOARD_CX = BOARD_EDGE_X + BORDER + 4 * SQUARE            # board centre x (towards the human side = +x)
BOARD_CY = 0.0
BOARD_TOP = 0.010       # height of playing surface above table

# ------------------------------------------------------------------ the pieces
# FIDE reference heights (50 mm squares), scaled with the board
REF_HEIGHTS = {chess.KING: .095, chess.QUEEN: .085, chess.BISHOP: .070,
               chess.KNIGHT: .060, chess.ROOK: .055, chess.PAWN: .050}
HEIGHTS = {t: h * SCALE for t, h in REF_HEIGHTS.items()}

MESH_DIR = "../meshes"   # relative to the .wbt; the controller overrides it with an absolute path
MESH_NAME = {chess.PAWN: "pawn", chess.ROOK: "rook", chess.KNIGHT: "knight",
             chess.BISHOP: "bishop", chess.QUEEN: "queen", chess.KING: "king"}
# size of each .obj at scale 1 (width, height) in metres. Each mesh is scaled so its height = HEIGHTS[type]
MESH_NATIVE = {chess.PAWN: (.0296, .0570), chess.ROOK: (.0350, .0620), chess.KNIGHT: (.0332, .0700),
               chess.BISHOP: (.0330, .0780), chess.QUEEN: (.0370, .0832), chess.KING: (.0388, .0920)}
MESH_SCALE = {t: HEIGHTS[t] / MESH_NATIVE[t][1] for t in HEIGHTS}
MESH_SIZE = {t: (MESH_NATIVE[t][0] * MESH_SCALE[t], HEIGHTS[t]) for t in HEIGHTS}
# The physics body is a slim cylinder (max 21 mm across) so the 33 mm open gripper always fits around it,
# even for the wide king/queen bases. It never touches neighbours either.
BODY_R_MAX = 0.0105

# ------------------------------------------------------------------ gripper vertical geometry
FINGER_CLEAR = 0.008     # lowest fingertip height above the board while gripping
PALM_ABOVE_TIP = 0.050   # the gripper palm sits this far above the fingertips
PALM_MARGIN = 0.008      # keep this much air between piece top and palm
TCP_TO_FINGERTIP = 0.015
CARRY_MARGIN = 0.010     # a carried piece's base clears the tallest piece by this much


def tip_height(ptype):
    """Fingertip height above the board when gripping this piece: as low as possible, but high enough
    that the piece top stays under the palm (matters for king/queen/bishop)."""
    return max(FINGER_CLEAR, HEIGHTS[ptype] - (PALM_ABOVE_TIP - PALM_MARGIN))


def grasp_z(ptype):
    """TCP height (world z) when gripping / releasing this piece."""
    return BOARD_TOP + tip_height(ptype) + TCP_TO_FINGERTIP


def carry_z(ptype):
    """TCP height while carrying: the piece base is lifted above the tallest piece on the board."""
    return BOARD_TOP + max(HEIGHTS.values()) + CARRY_MARGIN + tip_height(ptype) + TCP_TO_FINGERTIP


# TCP height when moving empty: fingertips above the tallest piece
HOVER_Z = BOARD_TOP + max(HEIGHTS.values()) + CARRY_MARGIN + TCP_TO_FINGERTIP


def square_xy(sq):
    """Human (white) sits at +x. File a is on the human's left (-y)."""
    f, r = chess.square_file(sq), chess.square_rank(sq)
    return (BOARD_CX + (3.5 - r) * SQUARE, BOARD_CY + (f - 3.5) * SQUARE)


# Captured pieces are parked beside the board, spaced so the gripper body never touches a neighbour.
# (30 slots = 32 pieces minus the two kings, which are never captured.) Only slots the arm can reach.
GRAVE_PITCH = 0.050
_GRAVE_ROWS = [0.235, 0.285, 0.335]
_GRAVE_MAX_R = 0.405


def _grave_slots():
    out = []
    for y in _GRAVE_ROWS:
        xs = [0.07 + GRAVE_PITCH * k for k in range(8)]
        xs = [x for x in xs if math.hypot(x, y) <= _GRAVE_MAX_R]
        out += [(x, y) for x in xs] + [(x, -y) for x in xs]
    # fill the nearest-to-board rows first, alternating sides
    return sorted(out, key=lambda p: (abs(p[1]), p[0], p[1]))


GRAVE_SLOTS = _grave_slots()


def grave_xy(i):
    return GRAVE_SLOTS[i]


def shape(color, geom, rough=0.6):
    return (f"Shape {{ appearance PBRAppearance {{ baseColor {color} roughness {rough} metalness 0 }} "
            f"geometry {geom} }}")


def piece_node(sq, piece, name=None, xy=None):
    x, y = xy if xy else square_xy(sq)
    t = piece.piece_type
    w, h = MESH_SIZE[t]
    s = MESH_SCALE[t]
    white = piece.color == chess.WHITE
    col = "0.85 0.82 0.74" if white else "0.10 0.09 0.09"
    name = name or f"{'w' if white else 'b'}_{piece.symbol().upper()}_{chess.square_name(sq)}"
    mesh = (f"Shape {{ appearance PBRAppearance {{ baseColor {col} roughness 0.55 metalness 0 }} "
            f"geometry Mesh {{ url [ \"{MESH_DIR}/{MESH_NAME[t]}.obj\" ] }} }}")
    r = min(w / 2 * 0.85, BODY_R_MAX)
    bound = f"Pose {{ translation 0 0 {h/2} children [ Cylinder {{ height {h} radius {r} }} ] }}"
    return (f"DEF {name} Solid {{ translation {x:.5f} {y:.5f} {BOARD_TOP+0.0003:.5f} name \"{name}\" "
            f"contactMaterial \"piece\" children [ Transform {{ scale {s:.4f} {s:.4f} {s:.4f} "
            f"children [ {mesh} ] }} ] boundingObject {bound} "
            f"physics Physics {{ density -1 mass 0.02 }} }}")
