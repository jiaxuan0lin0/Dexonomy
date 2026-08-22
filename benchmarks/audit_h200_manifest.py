#!/usr/bin/env python3
"""Audit mesh-complexity and topology coverage of a fixed H200 manifest."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh

from dexonomy.util.file_util import load_scene_cfg


def percentile(values: list[int], q: float) -> float:
    return float(np.percentile(np.asarray(values), q))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("ERROR: audit must run inside a Slurm allocation")
    if os.uname().nodename.split(".")[0] != "crane7":
        raise SystemExit("ERROR: H200 manifest audit must run on crane7")

    manifest = json.loads(args.manifest.read_text())
    input_root = args.source_root.resolve()
    templates: Counter[str] = Counter()
    scenes: Counter[str] = Counter()
    mesh_paths: set[Path] = set()

    for entry in manifest["entries"]:
        relative = Path(entry["path"])
        templates[relative.parts[0]] += 1
        data = np.load(input_root / relative, allow_pickle=True).item()
        scene_path = Path(data["scene_path"]).resolve()
        scenes[scene_path.as_posix()] += 1
        scene = load_scene_cfg(scene_path)["scene"]
        if len(scene) != 1:
            raise ValueError(f"expected one object in {scene_path}, got {len(scene)}")
        obj_cfg = next(iter(scene.values()))
        mesh_paths.add(Path(obj_cfg["file_path"]).resolve())

    meshes = []
    for mesh_path in sorted(mesh_paths):
        loaded = trimesh.load_mesh(mesh_path, process=False)
        if isinstance(loaded, trimesh.Scene):
            loaded = loaded.to_mesh()
        meshes.append(
            {
                "path": mesh_path.as_posix(),
                "vertices": int(len(loaded.vertices)),
                "faces": int(len(loaded.faces)),
                "watertight": bool(loaded.is_watertight),
                "convex": bool(loaded.is_convex),
            }
        )

    vertex_counts = [item["vertices"] for item in meshes]
    face_counts = [item["faces"] for item in meshes]
    watertight = sum(item["watertight"] for item in meshes)
    convex = sum(item["convex"] for item in meshes)
    report = {
        "schema_version": 1,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "manifest": args.manifest.as_posix(),
        "selected_inputs": len(manifest["entries"]),
        "template_count": len(templates),
        "template_counts": dict(sorted(templates.items())),
        "unique_scene_count": len(scenes),
        "unique_mesh_count": len(meshes),
        "topology": {
            "watertight": watertight,
            "non_watertight": len(meshes) - watertight,
            "convex": convex,
            "non_convex": len(meshes) - convex,
        },
        "vertices": {
            "min": min(vertex_counts),
            "p50": percentile(vertex_counts, 50),
            "p95": percentile(vertex_counts, 95),
            "max": max(vertex_counts),
        },
        "faces": {
            "min": min(face_counts),
            "p50": percentile(face_counts, 50),
            "p95": percentile(face_counts, 95),
            "max": max(face_counts),
        },
        "meshes": meshes,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "meshes"}, indent=2))


if __name__ == "__main__":
    main()
