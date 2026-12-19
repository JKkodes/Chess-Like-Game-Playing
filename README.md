<h1 align="center">♟️ Chess Like Game Playing</h1>

<p align="center">
  <b>A vision-guided chess robot: a UFactory Lite 6 arm that sees the board through a camera and plays against you.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Simulator-Webots%20R2025a-blue" alt="Webots">
  <img src="https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Model-CNN%20(PyTorch)-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Engine-Stockfish%2019-green" alt="Stockfish">
  <img src="https://img.shields.io/badge/Square%20accuracy-99.90%25-brightgreen" alt="Accuracy">
</p>

---

## Overview

A human moves a white piece. An overhead camera photographs the board, a small CNN reads all 64 squares, the program works out which legal move was played, Stockfish chooses the reply, and the robot arm plays it as black. The whole system runs in the Webots simulator.

```mermaid
flowchart LR
    A[Human moves<br/>a white piece] --> B[Overhead camera<br/>640 x 640]
    B --> C[Cut into<br/>64 square crops]
    C --> D[CNN<br/>empty / white / black]
    D --> E[Move matching<br/>python-chess]
    E --> F[Stockfish<br/>picks the reply]
    F --> G[Lite 6 arm<br/>plays the move]
    G -- "state.json: ready" --> B
```

## Features

- **Camera-only perception.** No sensors in the board; the CNN labels each square as empty, white or black. Piece types come from python-chess, which keeps the model tiny (about 323 KB).
- **Move reading from legal moves.** Every legal move is scored against what the camera sees; a move is accepted only with a clear margin and after 3 stable frames.
- **Adjustable opponent.** Stockfish 19, skill level 0 to 20.
- **Safe pick and place.** Hover, grip, lift, move, release, with grip heights chosen per piece so tall pieces are never knocked over. Captured pieces go to parking slots.
- **Busy / ready handshake.** The camera ignores the board while the arm is moving.
- **Self-generated dataset.** Webots creates 600 labelled photos by itself, so nothing is labelled by hand.

## Results

Validation on 5,760 squares from 90 photos the model never saw during training.

| Class | Correct / total |
|---|---|
| Empty | 3,518 / 3,522 |
| White piece | 1,131 / 1,133 |
| Black piece | 1,105 / 1,105 |
| **All squares** | **5,754 / 5,760 (99.90%)** |

> All photos come from the simulator, so accuracy on a real board has not been measured yet (see [Roadmap](#roadmap)).

## Quick start

**Requirements:** [Webots R2025a](https://cyberbotics.com), Python 3, Git, and [Stockfish](https://stockfishchess.org/download/).

```bash
git clone https://github.com/JKkodes/Chess-Like-Game-Playing.git
cd Chess-Like-Game-Playing
pip install chess ikpy numpy pillow torch
```

In Webots set **Tools > Preferences > General > Python command** to the Python where you installed the packages.

**1. Point the project at Stockfish.** Open `controllers/chess_controller/stockfish_path.txt`, paste the full path of `stockfish.exe` on a new line (no `#` at the start) and save. Press **Reset** in Webots; the console should print `Stockfish ready`. Without it the robot plays random legal moves.

**2. Test the install.** In Webots choose *File > Open World*, open `worlds/chess.wbt` and press **Play**. Stockfish plays both sides.

## Play against the robot

Open `worlds/chess_camera.wbt` in Webots and press **Play**. In a command prompt, inside the project folder:

```bash
python play_chess.py
```

Click a white piece in the 3D view, then the square it goes to. About two seconds later the program prints `[camera] you played ...` and the arm answers.

| World | What it does |
|---|---|
| `chess.wbt` | Stockfish plays both sides (self-play demo) |
| `chess_human.wbt` | You play white by typing moves, e.g. `e 2 e 4` |
| `chess_camera.wbt` | Camera mode: the camera reads your move |
| `chess_bridge.wbt` | The arm follows moves written by `play_chess.py` |
| `chess_dataset.wbt` | Generates the CNN training photos |

Use the **Reset** button to restart; fast-forward speeds up the demo.

### See what the CNN sees

```bash
python vision\show_predictions.py --watch
```

This writes `predictions.png` once per second: orange circle = white piece, navy circle = black piece, blue dot = empty square, and a label showing `robot: busy` or `robot: ready`. Add `--save` only briefly: it keeps every picture in the `frames` folder.

### Change the engine strength

Edit `SKILL_LEVEL` (0 to 20, default 8) and `MOVE_TIME` (seconds per move, default 0.2) at the top of `controllers/chess_controller/chess_controller.py`, or set the `SKILL` and `MOVE_TIME` environment variables.

## How it works

**Vision.** The overhead photo is straightened and cut into 64 crops of 64 x 64 px. A 4-block CNN (3x3 conv, BatchNorm, ReLU, 2x2 max-pool; 16, 32, 64, 96 channels) classifies each crop as empty, white or black. It was trained for 15 epochs in Google Colab on 32,640 crops, split by photo so no photo appears in both training and validation.

**Move reading.** For every legal move (plus "nothing happened") the program computes how well the resulting board matches the CNN output. The best move must win by a margin of at least 4 and stay the best for 3 frames in a row.

**Arm control.** Square coordinates become joint angles through inverse kinematics (ikpy). Hover heights, grip heights and the park position are set in `chess_controller.py` and `layout.py`.

**Setup.** 42 mm squares (336 mm board), pieces scaled to 84 % of FIDE height (king 79.8 mm to pawn 42 mm), camera 550 mm above the board. The Lite 6 reach is 440 mm, so 42 mm squares fit and 44 mm do not.

## Train the CNN again (optional)

A trained model, `square_cnn.pt`, is already included. Retrain only if you change the board, camera or pieces.

1. `python make_world.py`
2. Open `worlds/chess_dataset.wbt` in Webots and press Play. It creates 600 photos and prints `[dataset] DONE` (output: `dataset/images` and `dataset/labels.csv`).
3. Zip the `dataset` folder, upload it with the files in `vision/` to Google Colab and run:
   ```
   !pip install chess pillow
   !python train_cnn.py --data dataset --epochs 15
   ```
   First check `debug_grid.jpg`: every red box must sit on one square.
4. Download `square_cnn.pt` and place it next to `play_chess.py`.

## Project structure

```
.
├── play_chess.py            camera program: CNN + move matching
├── make_world.py            builds the Webots worlds
├── reach_check.py           checks the arm can reach every square
├── square_cnn.pt            trained model
├── controllers/
│   ├── chess_controller/    game loop, Stockfish, arm motion (IK)
│   ├── camera_view/         saves overhead.png every 0.5 s
│   └── dataset_gen/         creates the labelled photos
├── vision/                  CNN, training, predictions viewer, confusion matrix
├── worlds/                  Webots worlds (.wbt)
├── meshes/  lite6/  protos/ piece meshes and the Lite 6 model
```

## Roadmap

- [x] Simulation: camera, CNN, move matching, Stockfish and arm working together
- [ ] Photograph a real board with printed board and 3D-printed pieces
- [ ] Fine-tune the CNN on real photos mixed with simulator photos
- [ ] Four-corner calibration to straighten real camera images
- [ ] Control the real Lite 6 with the xArm Python SDK

## Tech stack

Webots R2025a, Python, PyTorch, python-chess, Stockfish 19, ikpy, NumPy, Pillow, Google Colab.

## Team

Javeria Khan, Dur-e-Adan, Ayesha. Course project for Introduction to Computer Vision (ICV).

## Acknowledgements

[Webots](https://cyberbotics.com) · [python-chess](https://python-chess.readthedocs.io/) · [Stockfish](https://stockfishchess.org/) · [ikpy](https://github.com/Phylliade/ikpy) · [UFactory Lite 6](https://docs.lite6.ufactory.cc/)
