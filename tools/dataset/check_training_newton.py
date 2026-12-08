#!/usr/bin/env python3
"""Drop exported USD objects onto the ground in Newton (CPU), spawned the way Isaac Lab does it.

    python -B tools/dataset/check_training_newton.py --out output/datasets/sharpa_functional_grasp_pilot \
        [--usd-dir DIR] [--objects 16] [--workers 16]

Each object is referenced from its USD file under a prim carrying the grasp
scale (as Isaac Lab's spawner sets it), placed 2 mm above the ground in its
first table pose, and simulated for 1 s with XPBD.  It should stay put.
Reports shape count, shape scale, mass, displacement and rotation, and adds
them to <out>/check_report.json as "newton_drop".

Kept apart from check_training_dataset.py on purpose: once Pillow (PIL) is
loaded in a process, UsdPhysics.LoadUsdPhysicsFromRange crashes, so this
script imports nothing but numpy, newton and pxr, and every drop runs in its
own interpreter (multiprocessing workers hung in Warp on CPU).
"""

from __future__ import annotations

import newton  # noqa: I001  (registers its USD plugins; keep before pxr)
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom


def drop(job: dict, seconds: float = 1.0) -> dict:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    spawned = UsdGeom.Xform.Define(stage, "/World/object")
    spawned.GetPrim().GetReferences().AddReference(job["usd"])
    scale = job["scale"]
    x, y, z, qx, qy, qz, qw = job["pose"]
    spawned.AddTranslateOp().Set(Gf.Vec3d(x * scale, y * scale, z * scale + 0.002))
    spawned.AddOrientOp().Set(Gf.Quatf(qw, qx, qy, qz))
    spawned.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))

    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    builder.add_usd(stage)
    model = builder.finalize(device="cpu")
    shapes = [i for i in range(model.shape_count) if int(model.shape_body.numpy()[i]) == 0]
    solver = newton.solvers.SolverXPBD(model, iterations=10)
    state_0, state_1, control = model.state(), model.state(), model.control()
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    start = state_0.body_q.numpy()[0].copy()
    dt = 1.0 / 1000
    for _ in range(int(seconds / dt)):
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, dt)
        state_0, state_1 = state_1, state_0
    end = state_0.body_q.numpy()[0]
    angle = 2 * np.degrees(np.arccos(min(1.0, abs(float(np.dot(start[3:], end[3:]))))))  # x y z w
    return {
        "object": job["name"], "scale": scale, "pieces": job["pieces"], "shapes": len(shapes),
        "shape_scale": round(float(model.shape_scale.numpy()[shapes[0]][0]), 4),
        "mass": round(float(model.body_mass.numpy()[0]), 4),
        "moved_mm": round(float(np.linalg.norm(end[:3] - start[:3])) * 1000, 2),
        "rotated_deg": round(angle, 2),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--usd-dir", type=Path, help="default: <out>/usd")
    parser.add_argument("--objects", type=int, default=16)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--one", help=argparse.SUPPRESS)  # internal: run one drop given as JSON
    args = parser.parse_args(argv)
    if args.one:
        print(json.dumps(drop(json.loads(args.one))), flush=True)
        return 0
    rng = np.random.default_rng(args.seed)
    usd_dir = args.usd_dir or args.out / "usd"

    index = json.loads((args.out / "index.json").read_text())
    objects = np.load(args.out / "objects.npz")
    names = [str(n) for n in objects["object_name"]]
    pieces = objects["num_convex_pieces"]
    order = sorted(range(len(names)), key=lambda i: -int(pieces[i]))
    chosen = order[:2] + [int(i) for i in rng.choice(order[2:], size=max(0, args.objects - 2), replace=False)]
    scales = {}
    for info in index["shards"].values():
        shard = np.load(args.out / info["file"])
        for name, scale in zip(shard["object_name"], shard["obj_scale"]):
            scales.setdefault(str(name), []).append(float(scale))
    jobs = [{"name": names[i], "usd": str(usd_dir / f"{names[i]}.usd"), "pieces": int(pieces[i]),
             "scale": float(np.median(scales.get(names[i], [0.11]))),
             "pose": [float(v) for v in objects["stable_poses"][i][0]]} for i in chosen]

    def run(job: dict) -> dict:
        done = subprocess.run([sys.executable, "-B", __file__, "--out", str(args.out), "--one", json.dumps(job)],
                              capture_output=True, text=True, timeout=1800)
        if done.returncode != 0:
            return {"object": job["name"], "error": done.stderr.strip().splitlines()[-3:]}
        return json.loads(done.stdout.strip().splitlines()[-1])

    results = [run(jobs[0])]  # compiles and caches the Warp kernels once
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results += list(pool.map(run, jobs[1:]))
    for row in results:
        print(row, flush=True)

    report_path = args.out / "check_report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {}
    report["newton_drop"] = results
    report_path.write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
