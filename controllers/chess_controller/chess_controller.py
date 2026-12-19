"""Chess-playing Lite 6 in Webots.

controllerArgs (set in the world file: Lite6 "lite6" > controllerArgs):
  selfplay                 Stockfish plays both sides
  human                    YOU play white by typing moves in the 3D window, the robot answers as black
  camera                   YOU click a white piece and then its target square (or Alt + drag); the overhead camera
                           + CNN (play_chess.py, run separately) works out your move; the arm answers as black
  stream                   moves come from human_moves.txt, one per line (written by play_chess.py);
                           a leading "h:" (h:e2e4) means "a human hand moved it", otherwise the arm does
  file                     white moves (as a human hand) come from human_moves.txt, black is Stockfish
  scripted e2e4 e7e5 ...   play a fixed list of UCI moves with the arm

Stockfish: put the full path of stockfish.exe in stockfish_path.txt (next to this file),
or set STOCKFISH_PATH, or have `stockfish` on PATH. Without it the robot plays random legal moves.
Settings: SKILL (0-20) and MOVE_TIME (seconds) below, or as environment variables.

Needs in Webots' Python:  pip install chess ikpy
"""
import os
import sys
import json
import math
import shutil
import random
import numpy as np
import chess
import chess.engine
from controller import Supervisor

from arm import Arm, TCP_TO_FINGERTIP
import layout
from layout import (square_xy, grave_xy, BOARD_TOP, piece_node, HOVER_Z, grasp_z, carry_z, tip_height)

HERE = os.path.dirname(os.path.abspath(__file__))
layout.MESH_DIR = os.path.abspath(os.path.join(HERE, '..', '..', 'meshes')).replace('\\', '/')

# ---- tunables -------------------------------------------------------------
SKILL_LEVEL = int(os.environ.get("SKILL", 8))         # Stockfish strength 0 (weak) .. 20 (strongest)
MOVE_TIME = float(os.environ.get("MOVE_TIME", 0.2))   # seconds Stockfish thinks per move
# Heights depend on the piece (tall king/queen are gripped higher up so the palm clears their top):
# see grasp_z(), carry_z(), HOVER_Z in layout.py. Everything scales with layout.SQUARE.
PARK = (0.18, 0.0)                                # where the arm waits: in front of the robot, high above the near pieces
PARK_Z = 0.20
AWAY = (0.06, -0.30)                               # camera mode: arm steps out of the camera's view while you move
RESYNC_EACH_MOVE = True    # after every move put all pieces back on their exact squares
SNAP_AFTER_PLACE = True    # teleport the piece to the exact square centre after release
GLUE = False               # True = piece is attached to the gripper (use if the physical grip slips)
# ----------------------------------------------------------------------------

TEXT = 0x111111
WARN = 0x9B1C1C


class ChessRobot:
    def __init__(self):
        self.robot = Supervisor()
        self.held = None
        self.held_tip = 0.008
        self.fallback_glue = False
        self.arm = Arm(self.robot, on_step=self._glue_step)
        self.board = chess.Board()
        self.nodes = {}            # square -> Webots piece node
        for sq in chess.SQUARES:
            p = self.board.piece_at(sq)
            if p:
                name = f"{'w' if p.color else 'b'}_{p.symbol().upper()}_{chess.square_name(sq)}"
                self.nodes[sq] = self.robot.getFromDef(name)
        self.grave_n = 0
        self.held = None
        self.spawn_n = 0
        self.san = []

    # ---------------- on-screen text ----------------
    def moves_text(self):
        out = [f"{i // 2 + 1}. {s}" if i % 2 == 0 else s for i, s in enumerate(self.san)]
        return " ".join(out)

    def say(self, status="", note="", warn=False):
        r = self.robot
        r.setLabel(0, status, 0.02, 0.02, 0.07, TEXT, 0.0, "Arial")
        r.setLabel(1, note, 0.02, 0.09, 0.05, WARN if warn else TEXT, 0.0, "Arial")
        r.setLabel(2, self.moves_text()[-80:], 0.02, 0.94, 0.045, TEXT, 0.0, "Arial")

    # ---------------- helpers ----------------
    def resync_pieces(self):
        """Put every tracked piece back exactly on its square, upright and at rest.
        Called at start-up (so Reset/Reload always starts clean) and after every move
        (so a piece that got bumped or rolled never desynchronises the game)."""
        for sq, node in self.nodes.items():
            self._snap(node, square_xy(sq))

    def _glue_step(self):
        if (GLUE or self.fallback_glue) and self.held is not None:
            x, y, z = self.arm.tcp_now()
            self.held.getField("translation").setSFVec3f([x, y, z - TCP_TO_FINGERTIP - (self.held_tip - 0.0003)])
            self.held.resetPhysics()

    def _snap(self, node, xy):
        node.getField("translation").setSFVec3f([xy[0], xy[1], BOARD_TOP + 0.0003])
        node.getField("rotation").setSFRotation([0, 0, 1, 0])
        node.resetPhysics()

    def pick(self, xy, node, ptype):
        a = self.arm
        a.gripper(False, wait=0.3)
        a.move_to((xy[0], xy[1], HOVER_Z))
        a.move_to((xy[0], xy[1], grasp_z(ptype)))
        a.gripper(True)
        self.held = node
        self.held_tip = tip_height(ptype)
        a.move_to((xy[0], xy[1], carry_z(ptype)))
        self._check_grip(node)

    def _check_grip(self, node):
        """Print how wide the gripper closed and whether the piece really came up with it.
        If the physical grip slipped, hold the piece with a fallback so the game never breaks."""
        try:
            pos = [s.getValue() for _, s in self.arm.fingers]
            width = (2 * 0.0165 - sum(pos)) * 1000          # gap between the fingertips, mm
            z = node.getField("translation").getSFVec3f()[2]
            ok = z > BOARD_TOP + 0.03
            print(f"[grip] fingers closed to {width:.1f} mm, piece lifted: {'YES' if ok else 'NO'}")
            if not ok:
                self.fallback_glue = True
            else:
                self.fallback_glue = False
        except Exception:
            pass

    def place(self, xy, node, ptype):
        a = self.arm
        a.move_to((xy[0], xy[1], carry_z(ptype)))
        a.move_to((xy[0], xy[1], grasp_z(ptype) + 0.001))
        self.held = None
        self.fallback_glue = False
        a.gripper(False)
        if SNAP_AFTER_PLACE and node is not None:
            self._snap(node, xy)
        a.move_to((xy[0], xy[1], HOVER_Z))

    def hand_move(self, node, dst_xy):
        """A human hand picks the piece up and puts it down (no arm involved)."""
        t = node.getField("translation")
        x0, y0, z0 = t.getSFVec3f()
        steps = 40
        top = max(layout.HEIGHTS.values()) + 0.02          # high enough to clear the tallest piece (like a real hand)
        for i in range(1, steps + 1):
            s = i / steps
            lift = top * math.sin(math.pi * s)
            t.setSFVec3f([x0 + (dst_xy[0] - x0) * s, y0 + (dst_xy[1] - y0) * s, z0 + lift])
            node.resetPhysics()
            self.arm.step(1)
        self._snap(node, dst_xy)

    def relocate(self, src_xy, dst_xy, node, ptype, hand=False):
        if hand:
            self.hand_move(node, dst_xy)
        else:
            self.pick(src_xy, node, ptype)
            self.place(dst_xy, node, ptype)

    def remove_piece(self, sq, hand=False):
        node = self.nodes.pop(sq)
        ptype = self.board.piece_at(sq).piece_type if self.board.piece_at(sq) else chess.PAWN
        self.relocate(square_xy(sq), grave_xy(self.grave_n), node, ptype, hand)
        self.grave_n += 1

    # ---------------- one chess move ----------------
    def play(self, move, hand=False, push=True):
        """push=False: only move the pieces; the game state is updated later (camera mode confirms it first)."""
        b = self.board
        src, dst = move.from_square, move.to_square
        mover = b.piece_at(src)
        self.san.append(b.san(move))

        # 1. clear whatever gets captured
        if b.is_en_passant(move):
            self.remove_piece(chess.square(chess.square_file(dst), chess.square_rank(src)), hand)
        elif b.piece_at(dst) is not None:
            self.remove_piece(dst, hand)

        # 2. move the piece (and the rook for castling)
        node = self.nodes.pop(src)
        self.relocate(square_xy(src), square_xy(dst), node, mover.piece_type, hand)
        self.nodes[dst] = node
        if b.is_castling(move):
            k = b.is_kingside_castling(move)
            rank = chess.square_rank(src)
            rsrc = chess.square(7 if k else 0, rank)
            rdst = chess.square(5 if k else 3, rank)
            rnode = self.nodes.pop(rsrc)
            self.relocate(square_xy(rsrc), square_xy(rdst), rnode, chess.ROOK, hand)
            self.nodes[rdst] = rnode

        # 3. promotion: swap the pawn for the new piece (supervisor magic)
        if move.promotion:
            node.remove()
            self.spawn_n += 1
            newp = chess.Piece(move.promotion, mover.color)
            vrml = piece_node(dst, newp, name=f"promo_{self.spawn_n}")
            ch = self.robot.getRoot().getField("children")
            ch.importMFNodeFromString(-1, vrml)
            self.nodes[dst] = ch.getMFNode(ch.getCount() - 1)

        if push:
            b.push(move)
        if not hand:
            self.arm.move_to((PARK[0], PARK[1], PARK_Z))   # back to the waiting pose
        if RESYNC_EACH_MOVE:
            self.resync_pieces()


# ---------------- Stockfish ----------------
def find_stockfish():
    """1) STOCKFISH_PATH env var  2) stockfish_path.txt next to this file  3) `stockfish` on PATH"""
    cands = [os.environ.get("STOCKFISH_PATH")]
    txt = os.path.join(HERE, "stockfish_path.txt")
    if os.path.exists(txt):
        for line in open(txt, encoding="utf-8-sig"):
            line = line.strip()
            if line and not line.startswith("#"):
                cands.append(line.strip('"'))
                break
    cands.append(shutil.which("stockfish"))
    cands.append(os.path.abspath(os.path.join(HERE, "..", "..", "stockfish")))   # a "stockfish" folder in the project
    import glob
    for c in cands:
        if not c:
            continue
        if os.path.isfile(c):
            return c
        if os.path.isdir(c):                       # a folder was given: find the exe inside it
            hits = [f for f in glob.glob(os.path.join(c, "**", "stockfish*"), recursive=True)
                    if os.path.isfile(f) and f.lower().endswith((".exe", "")) and not f.lower().endswith((".txt", ".md", ".nnue", ".zip"))]
            if hits:
                return sorted(hits)[0]
    return None


def open_engine():
    path = find_stockfish()
    if not path:
        print("[chess] Stockfish NOT found -> random legal moves. Put the full path of stockfish.exe "
              "in controllers/chess_controller/stockfish_path.txt")
        return None
    try:
        eng = chess.engine.SimpleEngine.popen_uci(path)
    except Exception as e:
        print(f"[chess] could not start Stockfish at {path}: {e}\n        -> random legal moves")
        return None
    try:
        eng.configure({"Skill Level": SKILL_LEVEL})
    except Exception:
        pass
    print(f"[chess] Stockfish ready ({os.path.basename(path)}, skill {SKILL_LEVEL})")
    return eng


def engine_move(eng, board):
    if eng is None:
        return random.choice(list(board.legal_moves))
    return eng.play(board, chess.engine.Limit(time=MOVE_TIME)).move


# ---------------- getting the human's move ----------------
def read_move_file(board, state):
    """Next legal move from human_moves.txt -> (move, by_hand) or None if nothing new yet."""
    path = os.path.join(HERE, "human_moves.txt")
    if not os.path.exists(path):
        return None
    lines = [l.strip() for l in open(path) if l.strip()]
    while state["i"] < len(lines):
        txt = lines[state["i"]]
        state["i"] += 1
        hand = txt.lower().startswith("h:")
        if hand:
            txt = txt[2:]
        try:
            mv = chess.Move.from_uci(txt)
        except ValueError:
            print(f"[chess] bad move text: {txt}")
            continue
        if mv in board.legal_moves:
            return mv, hand
        print(f"[chess] illegal move ignored: {txt}")
    return None


def write_state(ply, fen, status="ready"):
    """Tells play_chess.py (the camera program) that the arm is out of view and what the game looks like."""
    path = os.path.join(HERE, "state.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"n": ply, "fen": fen, "status": status}, f)
    os.replace(tmp, path)


class ClickMoves:
    """Camera mode: click a white piece, then click the square it should go to. A simulated hand lifts the
    piece over the others and puts it down. (A click, not a drag: dragging only turns the camera.)"""

    def __init__(self, bot):
        self.bot = bot
        self.mouse = bot.robot.getMouse()
        self.mouse.enable(int(bot.robot.getBasicTimeStep()))
        self.mouse.enable3dPosition()
        self.reset()

    def reset(self):
        self.down, self.src = None, None

    def _square(self, x, y):
        f = (y - layout.BOARD_CY) / layout.SQUARE + 3.5
        r = 3.5 - (x - layout.BOARD_CX) / layout.SQUARE
        if not (math.isfinite(f) and math.isfinite(r)) or not (-0.5 <= f < 7.5 and -0.5 <= r < 7.5):
            return None
        return chess.square(int(round(f)), int(round(r)))

    def poll(self, board):
        """Call every few steps. Returns a legal Move after the second click, else None."""
        s = self.mouse.getState()
        if s.left and self.down is None:
            self.down = (s.u, s.v, s.x, s.y)
        elif not s.left and self.down is not None:
            u, v, x, y = self.down
            self.down = None
            if abs(s.u - u) < 0.01 and abs(s.v - v) < 0.01:          # a click, not a camera drag
                return self._clicked(board, self._square(x, y))
        return None

    def _clicked(self, board, sq):
        say = self.bot.say
        if sq is None:
            return None
        mine = board.piece_at(sq) is not None and board.piece_at(sq).color == chess.WHITE
        if self.src is None:
            if mine:
                self.src = sq
                say("Your move (white)", f"{chess.square_name(sq)} selected: now click the square it goes to")
            else:
                say("Your move (white)", "click one of YOUR (white) pieces first", True)
            return None
        if sq == self.src:
            self.src = None
            say("Your move (white)", "cancelled: click a white piece")
            return None
        mv = chess.Move(self.src, sq)
        p = board.piece_at(self.src)
        if p and p.piece_type == chess.PAWN and chess.square_rank(sq) in (0, 7):
            mv.promotion = chess.QUEEN
        if mv in board.legal_moves:
            if board.is_castling(mv):                                 # king clicked, then the ROOK (or the king's target square):
                f = chess.square_file(sq)                             # always play it as "king moves two squares", so the
                mv = chess.Move(self.src, chess.square(6 if f > 4 else 2, chess.square_rank(self.src)))   # rook is not treated as a capture
            self.src = None
            return mv
        if mine:                                                      # clicked another white piece: select that one
            self.src = sq
            say("Your move (white)", f"{chess.square_name(sq)} selected: now click the square it goes to")
        else:
            say("Your move (white)", f"{chess.square_name(self.src)} to {chess.square_name(sq)} is not a legal move", True)
        return None


class TypedMoves:
    """Type your move in the 3D window (click on it once first): e 2 e 4.
    Backspace / Delete / Left arrow clears what you typed. Pawn promotions become a queen.
    Don't know chess? Press SPACE: Stockfish suggests a move for you, SPACE again plays it."""

    def __init__(self, bot, eng=None):
        self.bot = bot
        self.eng = eng
        self.suggest = None
        self.kb = bot.robot.getKeyboard()
        self.kb.enable(int(bot.robot.getBasicTimeStep()))

    @staticmethod
    def _fits(text, ch):
        n = len(text)
        return (n in (0, 2) and ch in "abcdefgh") or (n in (1, 3) and ch in "12345678")

    def get_move(self, board):
        text, warn = "", False
        note = "type e.g. e2e4, or press SPACE for a suggested move (click the 3D view first)"
        self.suggest = None
        while True:
            self.bot.say(f"Your move: {text}_", note, warn)
            self.bot.arm.step(2)
            while True:
                k = self.kb.getKey()
                if k == -1:
                    break
                k &= 0xFFFF
                if k == 32:                                 # space: suggest, then play the suggestion
                    if self.suggest is not None:
                        return self.suggest
                    self.suggest = engine_move(self.eng, board)
                    note, warn = f"Suggested: {board.san(self.suggest)}  (SPACE plays it, or type your own move)", False
                    continue
                if k in (8, 127, 314):                      # backspace, delete, left arrow
                    text, note, warn, self.suggest = "", "", False, None
                    continue
                ch = chr(k).lower() if 32 <= k < 127 else ""
                if not ch or not self._fits(text, ch):
                    continue
                text += ch
                note, warn, self.suggest = "", False, None
                if len(text) == 4:
                    typed = text
                    try:
                        mv = chess.Move.from_uci(typed)
                        p = board.piece_at(mv.from_square)
                        if p and p.piece_type == chess.PAWN and chess.square_rank(mv.to_square) in (0, 7):
                            mv.promotion = chess.QUEEN
                        if mv in board.legal_moves:
                            return mv
                    except ValueError:
                        pass
                    text, note, warn = "", f"{typed} is not a legal move, try again", True


# ---------------- game loop ----------------
def main():
    args = sys.argv[1:] or ["selfplay"]
    mode = args[0]
    bot = ChessRobot()
    eng = open_engine()
    bot.resync_pieces()
    bot.say("Starting...", "")
    bot.arm.go_ready((PARK[0], PARK[1], PARK_Z))     # leave the folded start pose straight up, then wait in front of the board
    scripted = list(args[1:]) if mode == "scripted" else []
    state = {"i": 0}
    typed = TypedMoves(bot, eng) if mode == "human" else None
    clicks, seen_ok, seen_n = None, 0, 0
    if mode == "camera":
        try:
            clicks = ClickMoves(bot)
        except Exception as e:
            print(f"[chess] click input not available ({e}); use Alt + drag instead")
    if mode in ("stream", "file", "camera"):
        print("[chess] waiting for moves in controllers/chess_controller/human_moves.txt")
    if mode == "camera":
        open(os.path.join(HERE, "human_moves.txt"), "w").close()      # forget moves of an earlier run
        write_state(-1, chess.Board().fen(), "starting")

    while not bot.board.is_game_over():
        b = bot.board
        who = "White" if b.turn else "Black"
        mv, hand, done = None, False, False
        if mode == "scripted" and scripted:
            mv = chess.Move.from_uci(scripted.pop(0))
        elif mode == "stream":
            bot.say(f"{who} to move", "waiting for the next move from the camera program")
            while mv is None:
                got = read_move_file(b, state)
                if got is None:
                    bot.arm.step(30)
                else:
                    mv, hand = got
        elif mode == "camera" and b.turn == chess.WHITE:
            bot.say("Your move (white)", "Click a white piece, then click the square it goes to")
            bot.arm.move_to((AWAY[0], AWAY[1], HOVER_Z))           # out of the camera's view
            bot.arm.step(int(1500 / bot.arm.dt))                   # let the camera take a fresh picture
            write_state(len(b.move_stack), b.fen(), "ready")
            if clicks:
                clicks.reset()
            clicked = None
            while mv is None:
                if clicks and clicked is None:
                    clicked = clicks.poll(b)
                    if clicked is not None:                        # the simulated hand moves the piece now ...
                        bot.say("Moving your piece ...", "")
                        bot.play(clicked, True, push=False)
                        bot.say("The camera is reading your move ...", "")
                got = read_move_file(b, state)                     # ... and the camera program tells us what it saw
                if got is None:
                    bot.arm.step(4)
                else:
                    mv, hand = got[0], True
            write_state(len(b.move_stack), b.fen(), "busy")
            if clicked is not None:                                # the pieces are already there: just confirm
                seen_n += 1
                if mv == clicked:
                    seen_ok += 1
                    print(f"[camera] read correctly ({seen_ok}/{seen_n})")
                else:
                    print(f"[camera] MISMATCH: you played {clicked.uci()}, the camera saw {mv.uci()} ({seen_ok}/{seen_n})")
                print(f"[chess] white (hand): {b.san(clicked)}")
                b.push(clicked)                                    # what really happened on the board counts
                done = True
        elif mode == "file" and b.turn == chess.WHITE:
            bot.say("Your move (white)", "write it in human_moves.txt")
            while mv is None:
                got = read_move_file(b, state)
                if got is None:
                    bot.arm.step(30)
                else:
                    mv, hand = got[0], True
        elif mode == "human" and b.turn == chess.WHITE:
            mv, hand = typed.get_move(b), True
        else:
            bot.say(f"{who} is thinking...", "")
            mv = engine_move(eng, b)
        if done:
            continue
        if mv not in b.legal_moves:
            print(f"[chess] illegal move {mv}, stopping")
            break
        san = b.san(mv)
        print(f"[chess] {who.lower()}{' (hand)' if hand else ''}: {san}")
        bot.say(f"{who} plays {san}", "")
        bot.play(mv, hand)

    result = bot.board.result()
    print("[chess] game over:", result, bot.board.outcome())
    bot.say(f"Game over: {result}", str(bot.board.outcome().termination.name).replace("_", " ").lower()
            if bot.board.outcome() else "")
    if eng:
        eng.quit()
    while True:
        bot.arm.step(50)


if __name__ == "__main__":
    main()
