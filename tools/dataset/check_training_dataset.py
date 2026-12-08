#!/usr/bin/env python3
"""Sanity checks for an exported RL training dataset.

    python -B tools/dataset/check_training_dataset.py --out output/datasets/sharpa_functional_grasp_pilot \
        [--usd-dir DIR] [--objects-root DIR] [--workers 32]

Checks what export_training_grasps.py and export_training_assets.py wrote:

1. usd: one rigid body per file with the expected mass and one convexHull
   collider per convex piece, every collider within the PhysX GPU limits.
2. points vs colliders: distance of the point-cloud points to the collision surface.
3. grasps vs colliders (MuJoCo, kinematic only): the hand at sampled grasps
   around the scaled object built from the USD colliders, compared with the
   original CoACD pieces Dexonomy evaluated on.  A deliberately wrong quaternion
   order is the control: it should put the hand nowhere near the object.

Newton loading is checked by check_training_newton.py.  Needs numpy, scipy,
trimesh, pxr and mujoco.  CPU only; meant for a compute node.  Writes
<out>/check_report.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_training_assets import LARGEST_SCALE, MASS_KG, OBJECTS, gpu_ok, load_vertices  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
HAND_XML = REPO / "assets/hand/sharpa/right.xml"
MARGIN = 0.002  # report hand-object pairs closer than 2 mm
TOUCH = 0.001  # a hand body touches the object when within 1 mm


def summary(values, scale=1.0, digits=2) -> dict:
    values = np.asarray(values, dtype=np.float64) * scale
    if not len(values):
        return {}
    return {k: round(float(np.percentile(values, p)), digits) for k, p in
            (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))}


def usd_colliders(path: Path) -> dict:
    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    colliders, approximations = [], set()
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            approximations.add(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get())
            colliders.append(np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64))
    return {
        "rigid_body": root.HasAPI(UsdPhysics.RigidBodyAPI),
        "mass": UsdPhysics.MassAPI(root).GetMassAttr().Get(),
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
        "up_axis": UsdGeom.GetStageUpAxis(stage),
        "approximations": approximations,
        "colliders": colliders,
    }


def surface_distance(points: np.ndarray, colliders: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Depth inside the collider union (0 outside) and distance outside it (0 inside)."""
    depth = np.zeros(len(points))
    for vertices in colliders:
        planes = ConvexHull(vertices).equations
        depth = np.maximum(depth, -(points @ planes[:, :3].T + planes[:, 3]).max(1))
    inside = depth > 0
    outside = np.zeros(len(points))
    if (~inside).any():
        union = trimesh.util.concatenate([trimesh.convex.convex_hull(v) for v in colliders])
        outside[~inside] = trimesh.proximity.closest_point(union, points[~inside])[1]
    return np.maximum(depth, 0), outside


def hand_object_model(hand_xml: Path, pieces: list[np.ndarray], scale: float):
    import mujoco

    spec = mujoco.MjSpec.from_file(str(hand_xml))
    spec.worldbody.first_body().add_freejoint()
    body = spec.worldbody.add_body(name="object")
    for index, vertices in enumerate(pieces):
        spec.add_mesh(name=f"piece_{index}", uservert=(vertices * scale).ravel().tolist())
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"piece_{index}", margin=MARGIN,
                      contype=1, conaffinity=1)
    return spec.compile()


def grasp_contacts(model, qpos: np.ndarray) -> tuple[float, int]:
    """Deepest penetration (m, >= 0) and number of hand bodies touching the object."""
    import mujoco

    data = mujoco.MjData(model)
    data.qpos[: len(qpos)] = qpos
    mujoco.mj_forward(model, data)
    object_body = model.body("object").id
    penetration, touching = 0.0, set()
    for contact in data.contact[: data.ncon]:
        bodies = model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2]
        if (bodies[0] == object_body) == (bodies[1] == object_body):
            continue
        penetration = max(penetration, -contact.dist)
        if contact.dist <= TOUCH:
            touching.add(int(bodies[1] if bodies[0] == object_body else bodies[0]))
    return penetration, len(touching)


def check_object(job: dict) -> dict:
    name = job["name"]
    usd = usd_colliders(job["usd"])
    problems = []
    if not usd["rigid_body"] or abs(usd["mass"] - MASS_KG) > 1e-6 or usd["approximations"] != {"convexHull"} \
            or len(usd["colliders"]) != job["pieces"] or usd["meters_per_unit"] != 1.0 or usd["up_axis"] != "Z":
        problems.append(f"{name}: rigid body {usd['rigid_body']}, mass {usd['mass']}, {usd['approximations']}, "
                        f"{len(usd['colliders'])}/{job['pieces']} colliders")
    bad = [i for i, v in enumerate(usd["colliders"]) if not gpu_ok(ConvexHull(v))]
    if bad:
        problems.append(f"{name}: {len(bad)} colliders over the GPU limits, e.g. {bad[:5]}")
    depth, outside = surface_distance(job["points"].astype(np.float64), usd["colliders"])

    metrics = defaultdict(list)
    if job["grasps"]:
        folder = job["objects_root"] / name / "urdf/meshes"
        original = [load_vertices(folder / f) for f in sorted(os.listdir(folder))]
        by_scale = defaultdict(list)
        for grasp in job["grasps"]:
            by_scale[grasp[3]].append(grasp)
        for scale, items in by_scale.items():
            models = {"original": hand_object_model(job["hand_xml"], original, scale),
                      "usd": hand_object_model(job["hand_xml"], usd["colliders"], scale)}
            for position, quat_xyzw, joints, _ in items:
                qpos = np.concatenate([position, quat_xyzw[[3, 0, 1, 2]], joints])
                for key, model in models.items():
                    penetration, touching = grasp_contacts(model, qpos)
                    metrics[f"{key}_penetration"].append(penetration)
                    metrics[f"{key}_touching"].append(touching)
                wrong = np.concatenate([position, quat_xyzw, joints])  # x y z w read as w x y z
                metrics["wrong_quaternion_touching"].append(grasp_contacts(models["usd"], wrong)[1])
    return {"problems": problems, "depth": depth.astype(np.float32), "outside": outside.astype(np.float32),
            "metrics": dict(metrics)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--usd-dir", type=Path, help="default: <out>/usd")
    parser.add_argument("--objects-root", type=Path, default=OBJECTS)
    parser.add_argument("--hand-xml", type=Path, default=HAND_XML)
    parser.add_argument("--grasps-per-object", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    started = time.time()
    usd_dir = args.usd_dir or args.out / "usd"

    index = json.loads((args.out / "index.json").read_text())
    objects = dict(np.load(args.out / "objects.npz"))
    grasps = defaultdict(list)
    for info in index["shards"].values():
        shard = dict(np.load(args.out / info["file"]))
        for i, name in enumerate(shard["object_name"]):
            grasps[name].append(i)
        for name, rows in list(grasps.items()):
            if rows and isinstance(rows[0], int):
                pick = rng.choice(len(rows), size=min(args.grasps_per_object, len(rows)), replace=False)
                grasps[name] = [(shard["palm_position_object_m"][rows[k]], shard["palm_quaternion_object_xyzw"][rows[k]],
                                 shard["hand_qpos_rad"][rows[k]], float(shard["obj_scale"][rows[k]])) for k in pick]
    jobs = [{"name": str(name), "usd": usd_dir / f"{name}.usd", "pieces": int(objects["num_convex_pieces"][i]),
             "points": objects["points"][i], "grasps": grasps.get(str(name), []),
             "objects_root": args.objects_root, "hand_xml": args.hand_xml}
            for i, name in enumerate(objects["object_name"])]

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(check_object, jobs, chunksize=2):
            results.append(result)
            if len(results) % 500 == 0:
                print(f"{len(results)}/{len(jobs)} objects checked", flush=True)
    metric = lambda key: [v for r in results for v in r["metrics"].get(key, [])]
    report = {
        "objects": len(jobs),
        "usd_problems": [p for r in results for p in r["problems"]],
        "point_cloud_vs_colliders_mm_at_scale_0.20": {
            "inside_depth": summary(np.concatenate([r["depth"] for r in results]), LARGEST_SCALE * 1000),
            "outside_distance": summary(np.concatenate([r["outside"] for r in results]), LARGEST_SCALE * 1000),
        },
        "grasps_vs_colliders": {
            "grasps": len(metric("usd_touching")),
            "penetration_mm": {k: summary(metric(f"{k}_penetration"), 1000) for k in ("original", "usd")},
            "hand_bodies_touching_mean": {k: round(float(np.mean(metric(f"{k}_touching"))), 2)
                                          for k in ("original", "usd", "wrong_quaternion")},
            "grasps_with_2plus_touching": {k: round(float(np.mean(np.asarray(metric(f"{k}_touching")) >= 2)), 3)
                                           for k in ("original", "usd", "wrong_quaternion")},
        },
    }
    print(json.dumps(report, indent=1), flush=True)

    report["seconds"] = round(time.time() - started, 1)
    (args.out / "check_report.json").write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
