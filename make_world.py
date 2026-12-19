"""Regenerates worlds/chess.wbt. Run:  python make_world.py"""
import sys, math, os
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "controllers", "chess_controller"))
import chess
from layout import *
from layout import piece_node

# camera placement: look straight down. Webots camera looks along local +x, local z is image-up.
# rotating by +90deg about y turns +x into -z (down); image-up then points to world +x.
CAM_Z = 0.55

def tiles():
    out = []
    for r in range(8):
        for f in range(8):
            sq = chess.square(f, r)
            x, y = square_xy(sq)
            light = (f + r) % 2 == 1
            col = "0.85 0.78 0.62" if light else "0.48 0.32 0.20"   # dark squares kept mid-tone so black pieces stand out
            out.append(f"Pose {{ translation {x-BOARD_CX:.5f} {y-BOARD_CY:.5f} 0 children [ "
                       f"{shape(col, f'Box {{ size {SQUARE} {SQUARE} 0.0004 }}', 0.9)} ] }}")
    return "\n      ".join(out)

board = chess.Board()
pieces = "\n  ".join(piece_node(sq, board.piece_at(sq)) for sq in chess.SQUARES if board.piece_at(sq))
cx, cy = BOARD_CX, BOARD_CY

world = f'''#VRML_SIM R2023b utf8
EXTERNPROTO "../protos/Lite6.proto"

WorldInfo {{
  basicTimeStep 8
  defaultDamping Damping {{ linear 0.4 angular 0.8 }}
  contactProperties [
    ContactProperties {{ material1 "finger" material2 "piece" coulombFriction [ 4 ] bounce 0 }}
    ContactProperties {{ material1 "piece" material2 "board" coulombFriction [ 1 ] bounce 0 }}
    ContactProperties {{ material1 "piece" material2 "piece" coulombFriction [ 0.5 ] bounce 0 }}
  ]
}}
Viewpoint {{
  orientation -0.3090 0.1356 0.9413 2.3581
  position 0.95 -0.75 0.75
}}
Background {{ skyColor [ 0.62 0.74 0.88 ] }}
DirectionalLight {{ direction -0.4 0.5 -1  intensity 1.6  castShadows FALSE }}
DirectionalLight {{ direction 0.5 -0.4 -0.6 intensity 0.6  castShadows FALSE }}
Solid {{
  name "floor"
  translation 0.3 0 -0.0005
  children [ Shape {{ appearance PBRAppearance {{ baseColor 0.55 0.55 0.58 roughness 1 metalness 0 }}
                      geometry Box {{ size 1.6 1.6 0.001 }} }} ]
  boundingObject Box {{ size 1.6 1.6 0.001 }}
}}

Robot {{
  name "overhead_cam"
  translation {cx} {cy} {CAM_Z}
  rotation 0 1 0 1.5708
  children [
    Camera {{ name "camera" width 640 height 640 fieldOfView 0.75 }}
  ]
  controller "camera_view"
}}

Lite6 {{
  name "lite6"
  controller "chess_controller"
  controllerArgs [ "selfplay" ]
}}

Solid {{
  name "board"
  translation {cx} {cy} {BOARD_TOP/2 - 0.0001}
  contactMaterial "board"
  children [
    Shape {{ appearance PBRAppearance {{ baseColor 0.2 0.12 0.07 roughness 0.8 metalness 0 }}
            geometry Box {{ size {8*SQUARE+2*BORDER} {8*SQUARE+2*BORDER} {BOARD_TOP} }} }}
    Pose {{ translation 0 0 {BOARD_TOP/2} children [
      {tiles()}
    ] }}
  ]
  boundingObject Box {{ size {8*SQUARE+2*BORDER} {8*SQUARE+2*BORDER} {BOARD_TOP} }}
}}

{pieces}
'''
os.makedirs(os.path.join(here, "worlds"), exist_ok=True)
open(os.path.join(here, "worlds", "chess.wbt"), "w").write(world)
for name, arg in (("chess_human.wbt", "human"), ("chess_bridge.wbt", "stream")):
    open(os.path.join(here, "worlds", name), "w").write(world.replace('controllerArgs [ "selfplay" ]', f'controllerArgs [ "{arg}" ]'))
# ---- world for generating the vision dataset: no arm, camera robot runs controllers/dataset_gen ----
ds = world
ds = ds.replace('controller "camera_view"', 'controller "dataset_gen"\n  supervisor TRUE\n  controllerArgs [ "600" ]')
arm_block = 'Lite6 {\n  name "lite6"\n  controller "chess_controller"\n  controllerArgs [ "selfplay" ]\n}\n'
assert arm_block in ds
ds = ds.replace(arm_block, "")
l1 = "DirectionalLight { direction -0.4 0.5 -1  intensity 1.6  castShadows FALSE }"
l2 = "DirectionalLight { direction 0.5 -0.4 -0.6 intensity 0.6  castShadows FALSE }"
assert l1 in ds and l2 in ds and 'dataset_gen' in ds
ds = ds.replace(l1, "DEF KEY_LIGHT " + l1).replace(l2, "DEF FILL_LIGHT " + l2)
open(os.path.join(here, "worlds", "chess_dataset.wbt"), "w").write(ds)
print("wrote chess_dataset.wbt")
print("wrote worlds/chess.wbt, chess_human.wbt, chess_bridge.wbt", len(world), "bytes")
