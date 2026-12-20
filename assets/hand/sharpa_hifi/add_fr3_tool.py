"""The hi-fi hand as mounted on the FR3: right.xml plus the rigid tool between the flange and the palm (the PLA adapter
pieces with the collar, and FR3 link7's collider hull) as collision-only geoms of right_hand_C_MC.

The tool pieces come from the arm-start derive check (fg_newton_p2_20261218,
scripts/functional_grasping/adjustontable/derive_arm_starts.py, ``tool_pieces_palm``: vertices in the palm (C_MC)
frame), exported by its own code into ``fr3_tool_palm.npz`` (``tool_piece_vertices``, ``tool_piece_sizes``). Each piece
is a convex mesh (MuJoCo collides meshes by their convex hulls, as the derive check's GJK does). The tool geoms have
contype 2 / conaffinity 0: they collide with the object (whose conaffinity gets bit 2 in ``scene.opt_env``) and never
with the hand; they carry no mass (the hand bodies have explicit inertials). Not a contact body: ``scene.HandInfo``
leaves them out of the hand-object contacts; ``refine.pose_filters`` requires a clearance.

    python add_fr3_tool.py fr3_tool_palm.npz   # writes right_tool.xml next to right.xml
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
with np.load(sys.argv[1]) as z:
    pieces = np.split(np.asarray(z["tool_piece_vertices"], np.float64), np.cumsum(z["tool_piece_sizes"])[:-1])
xml = (HERE / "right.xml").read_text()
meshes = "".join(f'    <mesh name="tool_{i}" vertex="{" ".join(f"{a:.9f}" for a in p.ravel())}" />\n'
                 for i, p in enumerate(pieces))
geoms = "".join(f'      <geom name="tool_{i}" type="mesh" mesh="tool_{i}" contype="2" conaffinity="0" group="3" '
                f'rgba="0.6 0.6 0.6 0.4" />\n' for i in range(len(pieces)))
body = '    <body name="right_hand_C_MC" pos="0 0 0">\n'
assert xml.count("  <asset>\n") == 1 and xml.count(body) == 1
xml = xml.replace("  <asset>\n", "  <asset>\n" + meshes).replace(body, body + geoms)
(HERE / "right_tool.xml").write_text(xml)
print(len(pieces), "tool pieces ->", HERE / "right_tool.xml")
