#!/usr/bin/env python3
"""Turn a reconstructed mesh into a floating Dexonomy object (DGN_5k layout).

The object is the convex hull of the input mesh, recentred at the hull's
centre of mass with its orientation kept.  This matches how the RL simulation
collides SAM-3D reconstructions such as the store-mouse kit ("1 pieces" in the
kit's collision.json), and avoids sampling contacts on the inside of a thin
reconstructed shell.  Written below ``--out-root``::

    processed_data/<name>/mesh/simplified.obj          hull (sampling, ADMM queries)
    processed_data/<name>/info/simplified.json         mass/density/scale, as DGN
    processed_data/<name>/urdf/coacd.xml               MuJoCo object (one convex piece)
    processed_data/<name>/urdf/meshes/convex_piece_000.obj
    scene_cfg/<name>/floating/scale<NNN>.npy           one per --scales entry
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

COACD_XML = """<mujoco model="MuJoCo Model">
  <compiler angle="radian" meshdir="."/>

  <asset>
    <mesh name="convex_piece_000.obj" file="meshes/convex_piece_000.obj"/>
  </asset>

  <worldbody>
    <body name="object">
      <geom name="object_visual_0" type="mesh" contype="0" conaffinity="0" density="0" mesh="convex_piece_000.obj"/>
      <geom name="object_collision_0" type="mesh" mesh="convex_piece_000.obj"/>
    </body>
  </worldbody>
</mujoco>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mesh", type=Path)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--scales", default="1.0", help="comma-separated uniform scales")
    args = parser.parse_args()

    src = trimesh.load(args.mesh, force="mesh", process=False)
    hull = trimesh.convex.convex_hull(src.vertices)
    hull.fix_normals()
    offset = hull.center_mass.copy()
    hull.apply_translation(-offset)

    pdir = args.out_root / "processed_data" / args.name
    for sub in ["mesh", "info", "urdf/meshes"]:
        (pdir / sub).mkdir(parents=True, exist_ok=True)
    hull.export(pdir / "mesh" / "simplified.obj")
    hull.export(pdir / "urdf" / "meshes" / "convex_piece_000.obj")
    (pdir / "urdf" / "coacd.xml").write_text(COACD_XML)
    info = {
        "gravity_center": hull.center_mass.tolist(),
        "obb": hull.bounding_box_oriented.primitive.extents.tolist(),
        "scale": 1.0,
        "density": 1.0,
        "mass": float(hull.volume),
        "source_mesh": str(args.mesh),
        "source_translation_m": (-offset).tolist(),
        "note": "convex hull of the source mesh, translated by source_translation_m",
    }
    (pdir / "info" / "simplified.json").write_text(json.dumps(info, indent=1))

    sdir = args.out_root / "scene_cfg" / args.name / "floating"
    sdir.mkdir(parents=True, exist_ok=True)
    rel = Path("../../../processed_data") / args.name
    for s in [float(v) for v in args.scales.split(",")]:
        tag = f"scale{int(round(100 * s)):03d}"
        cfg = {
            "scene": {
                args.name: {
                    "file_path": str(rel / "mesh" / "simplified.obj"),
                    "info_path": str(rel / "info" / "simplified.json"),
                    "pose": np.array([0.0, 0, 0, 1, 0, 0, 0]),
                    "scale": np.array([s, s, s]),
                    "type": "rigid_object",
                    "xml_path": str(rel / "urdf" / "coacd.xml"),
                }
            },
            "scene_id": f"{args.name}/floating/{tag}",
            "task": {"obj_name": args.name, "type": "force_closure"},
        }
        np.save(sdir / f"{tag}.npy", cfg)
    ext = hull.bounds[1] - hull.bounds[0]
    print(f"{args.name}: hull volume {hull.volume * 1e6:.1f} cm3, extents {np.round(ext * 1000, 1)} mm, "
          f"{len(hull.vertices)} vertices, recentred by {np.round(-offset, 4)}")


if __name__ == "__main__":
    main()
