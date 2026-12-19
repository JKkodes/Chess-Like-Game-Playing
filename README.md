# Lite 6 robo-chess in Webots

Needs (in the Python that Webots uses):  pip install chess ikpy

## Three worlds (open one in Webots: File > Open World, then press Play)
- worlds/chess.wbt         Stockfish plays BOTH sides (self-play demo)
- worlds/chess_human.wbt   YOU play white: click once on the 3D view, then type your move,
                           e.g.  e 2 e 4   (Backspace clears). The arm answers as black.
                           Pawn promotions become a queen. On-screen text shows whose turn it is.
- worlds/chess_bridge.wbt  the arm follows moves written by the camera program (play_chess.py)

## Stockfish
Open controllers/chess_controller/stockfish_path.txt, paste the full path of stockfish.exe on a new line
(no # at the start), save, and press Reset in Webots. The console should say "Stockfish ready".
Without it the robot plays random legal moves. Strength: SKILL_LEVEL at the top of chess_controller.py (0-20).

## Restarting
Use the Reset button (circular arrow). Everything starts clean. Fast-forward button = faster demo.

## Layout
- Robot base at world origin. 42 mm squares (84 % of the FIDE 50 mm board), near board edge 95 mm from the robot axis (~3 cm clear of the base), white on the +x side.
- Pieces use FIDE heights scaled the same 84 % (king 85.5 mm ... pawn 45 mm). Tall pieces are gripped higher up so the gripper palm clears their top.
- SCALING: change SQUARE in controllers/chess_controller/layout.py (the only size knob), run `python reach_check.py` (is every square reachable?), then `python make_world.py`.
  Lite 6 reach is 440 mm: with the 3 cm gap to the base, 42 mm squares fit and 44 mm do not.

- Between moves the arm waits in front of the robot, high above the near edge of the board (PARK in chess_controller.py). At start it rises straight up from its folded pose (the fingers start just beside the board, touching nothing).
- Gripper always points straight down, fingers open along world y. Its body is 40x52 mm (slimmed from 60x90) so it fits between the 45 mm squares and never knocks tall neighbours (king/queen/bishop).
- Top-down camera 0.55 m above the board saves controllers/camera_view/overhead.png every second.
- Tunables at the top of chess_controller.py (GLUE = True if a piece slips out of the gripper).

## Vision dataset (step 1 of the camera part)
1. python make_world.py                      (creates worlds/chess_dataset.wbt)
2. Open worlds/chess_dataset.wbt in Webots, press Play (or the fast-forward button). No arm, nothing to type.
   It makes 600 photos by itself (change the number: controllerArgs in the world, or N_IMAGES env var).
   Console prints "[dataset] DONE". Results: robochess/dataset/images/*.jpg + dataset/labels.csv (FEN = the labels).
   Run it again to ADD more images.
3. Zip the `dataset` folder. In Colab upload it together with the three files in vision/ and run:
      !pip install chess pillow
      !python train_cnn.py --data dataset --epochs 15
   First look at debug_grid.jpg that it writes: every red box must sit on one square.
4. Download square_cnn.pt (goes next to play_chess.py, next step).
Classes: empty / white piece / black piece. Piece TYPE is not needed: python-chess already knows the position.
