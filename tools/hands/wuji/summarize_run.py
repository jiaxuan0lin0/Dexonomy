#!/usr/bin/env python3
"""Summarise a Dexonomy run: per-template counts and grasp quality.

* ``init``: records written by ``op=init``; ``init_strict`` counts those that
  meet Dexonomy's own init filters as configured in ``config/op/init.yaml``:
  loss (squared contact distance < ``pos_thre`` -- note the square, 0.001 m^2
  is ~3.2 cm -- and squared normal error < ``normal_thre``), collision (no
  skeleton segment crosses the object surface) and the init QP (friction
  0.2/0.001, error < 0.01).  ``op=init`` pads each scene up to ``n_final``
  records even when fewer pass, so the two numbers can differ.
* ``admm``: records that passed GraspADMM's filters (``grasp_data``).
* ``eval``: records that passed the MuJoCo evaluation (``succ_grasp``).
* For the evaluated successes: MuJoCo contacts stored by GraspADMM (``ho_c``),
  the deepest hand-object penetration, and whether any joint left its control
  range (flexion joints must stay >= -0.1 rad).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from transforms3d import quaternions as tq

from dexonomy.qp.qp_single import ContactQP
from dexonomy.util.file_util import load_scene_cfg, load_yaml


def skeleton_world(model, skt: dict, qpos: np.ndarray) -> np.ndarray:
    """Skeleton segments (N, 2, 3) in the world frame at a grasp qpos."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos[7:]
    mujoco.mj_kinematics(model, data)
    root_r, root_t = tq.quat2mat(qpos[3:7]), qpos[:3]
    segs = []
    for body, rows in skt.items():
        bid = model.body(body).id
        r, t = data.xmat[bid].reshape(3, 3), data.xpos[bid]
        for row in rows:
            ends = [root_r @ (r @ np.asarray(e) + t) + root_t for e in (row[:3], row[3:])]
            segs.append(ends)
    return np.array(segs)


def skeleton_crosses(mesh: trimesh.Trimesh, segs: np.ndarray) -> bool:
    """Dexonomy's check_mesh: a ray along a segment hits the surface within it."""
    start, delta = segs[:, 0], segs[:, 1] - segs[:, 0]
    length = np.linalg.norm(delta, axis=1)
    keep = length > 1e-9
    locs, ray_idx, _ = mesh.ray.intersects_location(start[keep], delta[keep] / length[keep, None])
    if len(locs) == 0:
        return False
    hit_len = np.linalg.norm(locs - start[keep][ray_idx], axis=1)
    return bool(np.any(hit_len <= length[keep][ray_idx]))


def object_mesh(scene_path: str) -> trimesh.Trimesh:
    cfg = load_scene_cfg(scene_path)
    obj = cfg["scene"][cfg["task"]["obj_name"]]
    mesh = trimesh.load(obj["file_path"], force="mesh")
    mesh.apply_scale(obj["scale"])
    pose = np.asarray(obj["pose"], float)
    mesh.apply_transform(np.block([[tq.quat2mat(pose[3:]), pose[:3, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))
    return mesh


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--hand-dir", type=Path, default=Path("assets/hand/wuji"))
    parser.add_argument("--xml", type=Path, default=None, help="hand MJCF (default: <hand-dir>/right.xml)")
    parser.add_argument("--pos-thre", type=float, default=0.001)
    parser.add_argument("--normal-thre", type=float, default=0.3)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.xml or args.hand_dir / "right.xml"))
    skt = load_yaml(str(args.hand_dir / "skeleton.yaml"))
    lo, hi = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    meshes: dict[str, trimesh.Trimesh] = {}
    summary = {}
    for tdir in sorted((args.run_dir / "init_data").iterdir()):
        t = tdir.name
        inits = sorted(tdir.rglob("*.npy"))
        strict = 0
        qp = ContactQP(miu_coef=[0.2, 0.001])
        for p in inits:
            d = np.load(p, allow_pickle=True).item()
            h, o = d["hand_cpn_w"], d["obj_cpn_w"]
            dist2 = ((h[:, :3] - o[:, :3]) ** 2).sum(1).max()
            nerr = (((h[:, 3:] + o[:, 3:]) ** 2).sum(1)).max()
            mesh = meshes.setdefault(d["scene_path"], object_mesh(d["scene_path"]))
            crosses = skeleton_crosses(mesh, skeleton_world(model, skt, d["grasp_qpos"][0]))
            _, qp_err = qp.solve(o[:, :3], -o[:, 3:], d["ext_wrench"], d["ext_center"])
            strict += int(dist2 < args.pos_thre and nerr < args.normal_thre and not crosses and qp_err < 0.01)
        admm = sorted((args.run_dir / "grasp_data" / t).rglob("*.npy"))
        succ = sorted((args.run_dir / "succ_grasp" / t).rglob("*.npy"))
        ncon, depth, bodies, out_of_range, min_flex = [], [], Counter(), 0, []
        for p in succ:
            d = np.load(p, allow_pickle=True).item()
            ho = d["ho_c"]
            ncon.append(len(ho["dist"]))
            depth.append(float(np.min(ho["dist"])) if len(ho["dist"]) else 0.0)
            bodies.update(set(ho["bn1"]))
            q = d["grasp_qpos"][0, 7:]
            # 2 mrad tolerance: MuJoCo joint limits are soft and settle ~1 mrad past the stop.
            out_of_range += int(np.any(q < lo - 2e-3) or np.any(q > hi + 2e-3))
            min_flex.append(float(q[[2, 3] + [4 + 4 * f + k for f in range(4) for k in (0, 2, 3)]].min()))
        summary[t] = {
            "init": len(inits), "init_strict": strict, "admm": len(admm), "eval": len(succ),
            "succ_mean_contacts": round(float(np.mean(ncon)), 1) if ncon else None,
            "succ_min_contact_dist_mm": round(1000 * float(np.min(depth)), 3) if depth else None,
            "succ_out_of_ctrlrange": out_of_range,
            "succ_min_flexion_rad": round(float(np.min(min_flex)), 3) if min_flex else None,
            "succ_contact_bodies": dict(bodies.most_common()),
        }
        print(t, json.dumps({k: v for k, v in summary[t].items() if k != "succ_contact_bodies"}))
    total = {k: sum(v[k] for v in summary.values()) for k in ["init", "init_strict", "admm", "eval"]}
    summary["total"] = total
    print("total", total)
    if args.out is not None:
        args.out.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
