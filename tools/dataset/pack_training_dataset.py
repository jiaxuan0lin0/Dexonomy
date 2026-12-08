#!/usr/bin/env python3
"""Pack an exported dataset into the training layout: self-contained shards, no redundancy.

    python tools/dataset/pack_training_dataset.py --build output/datasets/sharpa_functional_grasp_build \
        --out output/datasets/sharpa_functional_grasp [--workers 16]

--build holds what export_training_grasps.py / export_training_assets.py wrote
(shard_XXX.npz, objects.npz, index.json); --out receives meta.json and, per
shard, the shard's objects together with their grasps:

    object_name                  [M]           str
    points                       [M, 2048, 3]  float32  point cloud, object frame, scale 1
    rest_quat_xyzw               [M, 13, 4]    float32  orientations resting stably on a table (NaN padded)
    rest_height                  [M, 13]       float32  object origin above the table top, scale 1
    object_mass_kg               [M]           float32  mass, as in the USD and Dexonomy's evaluation
    object_index                 [N]           int16    row of the object table
    obj_scale                    [N]           float32
    palm_position_object_m       [N, 3]        float32  palm in the object frame, metres, already scaled
    palm_quaternion_object_xyzw  [N, 4]        float32
    hand_qpos_rad                [N, 22]       float32
    contact_offset               [N+1]         int32    grasp i owns contact rows contact_offset[i]:contact_offset[i+1]
    contact_link                 [C]           uint8    index into meta.json "contact_links"
    contact_point_object_m       [C, 3]        float32  on the object surface, object frame, metres, already scaled
    contact_normal_object        [C, 3]        float32  contact normal, out of the object towards the hand
    squeeze_joint_torque_nm      [N, 22]       float32  joint torques for squeezing, N m

usd.tar (usd/<object_name>.usd) is expected in --out already.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

MASS_KG = 0.1  # export_training_assets.MASS_KG: Dexonomy's obj_mass, also written into every USD
META = {
    "joint_names": None,  # filled from the build index
    "contact_links": None,  # filled from the build index
    "frame": "object frame: the object sits at the origin with identity rotation; x y z in metres",
    "quaternion": "x y z w, w >= 0",
    "scale": "points, rest_height and the USD geometry are at scale 1: multiply by obj_scale and spawn the USD "
             "with scale = obj_scale; palm_position_object_m is already scaled",
    "rest": "rest_quat_xyzw / rest_height: orientations in which the object rests on a table and the height of its "
            "origin above the table top for each; randomize x, y and yaw yourself (q = q_yaw * q_rest)",
    "usd": "usd.tar -> usd/<object_name>.usd: one rigid body (0.1 kg, friction 0.6), convex colliders within the "
           "PhysX GPU limits",
    "mass": "object_mass_kg: each object's mass in kg (the same value is in its USD)",
    "friction": {
        "note": "friction coefficients Dexonomy used, [tangential, torsional], the same for every grasp",
        "init_filter_qp": [0.2, 0.001],
        "grasp_optimization_qp": [0.1, 0.0],
        "grasp_filter_qp_and_squeeze_forces": [0.6, 0.0],
        "evaluation_mujoco_every_geom": [0.6, 0.02],
        "usd_material": 0.6,
    },
    "contacts": "contact_*: the hand-object contacts Dexonomy found at each stored grasp (hand collision geoms vs the "
                "object's convex pieces, closer than 2 mm), one row per contact: grasp i owns rows "
                "contact_offset[i]:contact_offset[i+1]; contact_link indexes contact_links; the point lies on the "
                "object surface (object frame, already scaled); the normal points out of the object towards the hand "
                "(the surface normal on a face of a convex piece, in between on an edge or corner); "
                "the stored hand pose keeps a gap of about 1 mm to these points",
    "squeeze": "squeeze_joint_torque_nm: the joint torques (N m, joint_names order) Dexonomy's evaluation squeezes "
               "with: its QP contact forces (scaled x10) mapped to the joints at the stored grasp; with your joint "
               "stiffness kp the position target is hand_qpos_rad + torque / kp, clipped to the joint limits",
}


def pack_shard(job: tuple[Path, Path, str, list[str], dict]) -> tuple[str, int, int]:
    build, out, key, names, objects = job
    shard = np.load(build / f"shard_{key}.npz")
    row = {name: i for i, name in enumerate(names)}
    object_index = np.array([row[str(n)] for n in shard["object_name"]], dtype=np.int16)
    poses = np.stack([objects[name] for name in names])
    arrays = {
        "object_name": np.array(names),
        "points": np.stack([objects["points:" + name] for name in names]),
        "rest_quat_xyzw": poses[:, :, 3:7],
        "rest_height": poses[:, :, 2],
        "object_mass_kg": np.full(len(names), MASS_KG, dtype=np.float32),
        "object_index": object_index,
        "obj_scale": shard["obj_scale"],
        "palm_position_object_m": shard["palm_position_object_m"],
        "palm_quaternion_object_xyzw": shard["palm_quaternion_object_xyzw"],
        "hand_qpos_rad": shard["hand_qpos_rad"],
        "contact_offset": shard["contact_offset"],
        "contact_link": shard["contact_link"],
        "contact_point_object_m": shard["contact_point_object_m"],
        "contact_normal_object": shard["contact_normal_object"],
        "squeeze_joint_torque_nm": shard["squeeze_joint_torque_nm"],
    }
    partial = out / f".shard_{key}.{os.getpid()}.partial.npz"
    np.savez_compressed(partial, **arrays)
    os.replace(partial, out / f"shard_{key}.npz")
    return key, len(names), len(object_index)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)

    index = json.loads((args.build / "index.json").read_text())
    store = np.load(args.build / "objects.npz")
    row = {str(n): i for i, n in enumerate(store["object_name"])}
    points, poses = store["points"], store["stable_poses"]
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for key, info in sorted(index["shards"].items()):
        names = sorted(info["objects"])
        objects = {name: poses[row[name]] for name in names} | {"points:" + n: points[row[n]] for n in names}
        jobs.append((args.build, args.out, key, names, objects))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        packed = list(pool.map(pack_shard, jobs))

    total_objects, total_grasps = sum(p[1] for p in packed), sum(p[2] for p in packed)
    expected = sum(info["grasps"] for info in index["shards"].values())
    if total_grasps != expected or total_objects != len(row):
        raise RuntimeError(f"packed {total_objects} objects / {total_grasps} grasps, expected {len(row)} / {expected}")
    meta = dict(META, joint_names=index["joint_names"], contact_links=index["contact_links"])
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"packed {len(packed)} shards, {total_objects} objects, {total_grasps} grasps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
