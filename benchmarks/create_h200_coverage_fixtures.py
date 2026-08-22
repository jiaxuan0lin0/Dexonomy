#!/usr/bin/env python3
"""Create deterministic convex and non-watertight object fixtures on crane7."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import trimesh


def object_xml(name: str) -> str:
    return f"""<mujoco model="{name}">
  <compiler angle="radian" meshdir="."/>
  <asset>
    <mesh name="{name}" file="../meshes/{name}.obj"/>
  </asset>
  <worldbody>
    <body name="object">
      <geom name="object_visual" type="mesh" contype="0" conaffinity="0" density="0" mesh="{name}"/>
      <geom name="object_collision" type="mesh" mesh="{name}"/>
    </body>
  </worldbody>
</mujoco>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()

    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("ERROR: fixture generation must run inside Slurm")
    if os.uname().nodename.split(".")[0] != "crane7":
        raise SystemExit("ERROR: H200 fixtures must be generated on crane7")
    root = args.output_root.resolve()
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"ERROR: output root is not empty: {root}")

    meshes = {
        "convex_box": trimesh.creation.box(extents=(1.0, 0.8, 0.6)),
        "open_sphere": trimesh.creation.icosphere(subdivisions=3, radius=0.5),
    }
    open_sphere = meshes["open_sphere"]
    face_centers = open_sphere.triangles_center
    open_sphere.update_faces(face_centers[:, 2] < 0.35)
    open_sphere.remove_unreferenced_vertices()

    if not meshes["convex_box"].is_convex:
        raise RuntimeError("convex fixture is not convex")
    if not meshes["convex_box"].is_watertight:
        raise RuntimeError("convex fixture is not watertight")
    if meshes["open_sphere"].is_watertight:
        raise RuntimeError("open fixture is unexpectedly watertight")

    for name, mesh in meshes.items():
        mesh_path = root / "meshes" / f"{name}.obj"
        xml_path = root / "xml" / f"{name}.xml"
        scene_path = root / "scene_cfg" / name / "floating" / "scale005.npy"
        mesh_path.parent.mkdir(parents=True, exist_ok=True)
        xml_path.parent.mkdir(parents=True, exist_ok=True)
        scene_path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(mesh_path)
        xml_path.write_text(object_xml(name))
        np.save(
            scene_path,
            {
                "scene": {
                    name: {
                        "type": "rigid_object",
                        "file_path": f"../../../meshes/{name}.obj",
                        "xml_path": f"../../../xml/{name}.xml",
                        "scale": np.asarray([0.05, 0.05, 0.05]),
                        "pose": np.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
                    }
                },
                "scene_id": f"coverage/{name}/floating/scale005",
                "task": {"type": "force_closure", "obj_name": name},
            },
        )
        print(
            f"{name}: vertices={len(mesh.vertices)} faces={len(mesh.faces)} "
            f"watertight={mesh.is_watertight} convex={mesh.is_convex}"
        )


if __name__ == "__main__":
    main()
