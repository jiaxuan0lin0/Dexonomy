#!/usr/bin/env python3
"""GraspADMM initialised from retargeted video grasps (Wuji right hand).

``prepare`` turns every demo grasp (``demo_grasps.json``: object mesh,
``T_object_r_wrist``, 20 joints) into init records for four experiments

* ``video_<scene>``: the video's wrist pose relative to the object,
* ``placed_<scene>``: only the video's wrist orientation and joints; the wrist
  is translated so the pinch point (mean of thumb/index/middle tips) sits
  5 mm above the object's top at its centre of mass,

with ``<scene>`` ``floating`` (object alone) or ``table`` (plus a horizontal
plane at the object's lowest point; the demo objects' frames are z-up, so the
object frame is used as the world).  Copy 0 is the (clamped) pose itself,
copies 1.. add wrist/joint noise.  Every experiment directory is mirrored as
``<exp>_prior`` for a run with the pose regulariser (``prior_qpos`` = the
unperturbed pose of the mode).

``analyse`` reads GraspADMM / eval outputs of all experiments and writes a
per-grasp summary plus the successful grasps for the simulator (object-frame
wrist pose, joints by name, squeeze joints, pre-grasp poses).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh

from dexonomy.sim import HandCfg, MuJoCo_OptEnv
from dexonomy.util.demo_init import (
    HandKit,
    build_object,
    init_record,
    jitter,
    matrix_from_pose7,
    place_pinch_over_top,
    pose7_from_matrix,
    pose_change,
)
from dexonomy.util.file_util import load_scene_cfg

MODES = ("video", "placed")
SCENES = ("floating", "table")


def exp_names(prior_too: bool = True) -> list[str]:
    names = [f"{m}_{s}" for m in MODES for s in SCENES]
    return names + [n + "_prior" for n in names] if prior_too else names


def init_min_dist(xml: str, record: dict) -> float:
    """Deepest hand-object penetration (<0) or 0.001 if nothing within 1 mm."""
    env = MuJoCo_OptEnv(hand_cfg=HandCfg(xml_path=xml, freejoint=True),
                        scene_cfg=load_scene_cfg(record["scene_path"]))
    env.reset_qpos(record["grasp_qpos"][0])
    ho, _ = env.get_contacts()
    return float(np.min(ho["dist"])) if len(ho["dist"]) else 0.001


def prepare(args) -> None:
    demo = json.loads(Path(args.demo_json).read_text())
    hand = HandKit(args.hand_dir, "right")
    out = Path(args.out_root)
    report = {"jitter": {"trans_sigma_m": args.trans_sigma, "rot_sigma_deg": args.rot_sigma,
                         "joint_sigma_rad": args.joint_sigma, "copies": args.copies},
              "contact_rule": {"rule": args.rule, "near_m": args.near, "far_m": args.far}, "grasps": {}}
    for g in demo["grasps"]:
        if not g["object"].startswith("Mouse"):
            report["grasps"][g["name"]] = {"skipped": "articulated drawer tray: GraspADMM supports rigid objects only"}
            continue
        T_demo = np.asarray(g["T_object_r_wrist"], dtype=np.float64)
        q_raw = hand.joints_from_named(g["r_joints"])
        q_demo, dq = hand.clamp(q_raw)
        entry = {"object": g["object"], "clamp_change_rad": {n.removeprefix("r_"): round(float(c), 4)
                                                             for n, c in zip(hand.joint_names, dq) if abs(c) > 1e-9},
                 "clamp_max_abs_rad": round(float(np.abs(dq).max()), 4)}
        mesh = trimesh.load(str(g["object_mesh"]), force="mesh", process=False)
        for scene in SCENES:
            table_z = float(mesh.bounds[0][2]) if scene == "table" else None
            obj = build_object(mesh, g["object"], out / "objects", table_z=table_z, pieces=args.pieces)
            scene_str = str(obj["scene_path"])
            for mode in MODES:
                T_base = T_demo if mode == "video" else place_pinch_over_top(hand, obj, T_demo, q_demo)
                base_qpos = np.concatenate([pose7_from_matrix(T_base), q_demo])
                # Same noise for every mode and scene of a grasp, so they compare.
                rng = np.random.default_rng(args.seed + int(g["frame"]))
                exp = f"{mode}_{scene}"
                rows = {}
                for k in range(args.copies):
                    if k == 0:
                        T, q = T_base, q_demo
                    else:
                        T, q = jitter(T_base, q_demo, rng, args.trans_sigma, args.rot_sigma, args.joint_sigma)
                        q, _ = hand.clamp(q)
                    rec, cs = init_record(hand, obj, T, q, g["name"], prior_qpos=base_qpos, near=args.near,
                                          far=args.far, scene_path_str=scene_str, rule=args.rule)
                    for suffix in ("", "_prior"):
                        d = out / "runs" / f"{exp}{suffix}_wuji" / "init_data" / g["name"] / obj["scene_id"]
                        d.mkdir(parents=True, exist_ok=True)
                        np.save(d / f"{k}_grasp.npy", rec)
                    if k == 0:
                        rows = {"contacts": cs.hand_cbody, "contact_dist_mm": np.round(cs.distance * 1000, 1).tolist(),
                                "required_groups": len(cs.required_cbody),
                                "init_min_dist_mm": round(1000 * init_min_dist(str(hand.xml), rec), 2)}
                        if mode == "placed":
                            dt, dr = pose_change(T_demo, T_base)
                            rows["placed_vs_video_wrist_mm"] = round(1000 * dt, 1)
                entry[exp] = rows
        report["grasps"][g["name"]] = entry
        print(g["name"], json.dumps(entry)[:600], flush=True)
    (out / "prepare_report.json").write_text(json.dumps(report, indent=1))


def analyse(args) -> None:
    out = Path(args.out_root)
    hand = HandKit(args.hand_dir, "right")
    demo = {g["name"]: g for g in json.loads(Path(args.demo_json).read_text())["grasps"]}
    summary, export = {}, []
    for exp in sorted(p.name.removesuffix("_wuji") for p in (out / "runs").glob("*_wuji")):
        run = out / "runs" / f"{exp}_wuji"
        if not (run / "init_data").is_dir():
            continue
        summary[exp] = {}
        for gdir in sorted((run / "init_data").iterdir()):
            name = gdir.name
            g = demo[name]
            T_demo = np.asarray(g["T_object_r_wrist"], dtype=np.float64)
            q_demo, _ = hand.clamp(hand.joints_from_named(g["r_joints"]))
            rows = []
            for ip in sorted(gdir.rglob("*_grasp.npy"), key=lambda p: int(p.stem.split("_")[0])):
                k = int(ip.stem.split("_")[0])
                rec = np.load(ip, allow_pickle=True).item()
                T_ref = matrix_from_pose7(rec["prior_qpos"][:7])
                gp = Path(str(ip).replace("/init_data/", "/grasp_data/"))
                sp = Path(str(ip).replace("/init_data/", "/succ_grasp/"))
                row = {"k": k, "admm": gp.is_file(), "eval": sp.is_symlink() or sp.is_file()}
                if row["admm"]:
                    gd = np.load(gp, allow_pickle=True).item()
                    qpos = np.asarray(gd["grasp_qpos"][0], dtype=np.float64)
                    T = matrix_from_pose7(qpos[:7])
                    dt, dr = pose_change(T_demo, T)
                    dtr, drr = pose_change(T_ref, T)
                    dq = qpos[7:] - q_demo
                    row.update(wrist_mm=1000 * dt, wrist_deg=dr, ref_wrist_mm=1000 * dtr, ref_wrist_deg=drr,
                               joint_max=float(np.abs(dq).max()), joint_mean=float(np.abs(dq).mean()),
                               n_contacts=len(gd["ho_c"]["dist"]), bodies=sorted(set(gd["ho_c"]["bn1"])))
                    if row["eval"]:
                        sq = np.asarray(gd["squeeze_qpos"][0], dtype=np.float64)
                        pre = np.asarray(gd["pregrasp_qpos"], dtype=np.float64).reshape(-1, qpos.size)
                        export.append({
                            "experiment": exp, "grasp": name, "object": g["object"], "copy": k,
                            "init_mode": exp.split("_")[0], "scene": exp.split("_")[1],
                            "regularised": exp.endswith("_prior"),
                            "T_object_r_wrist": T.tolist(),
                            "r_joints": hand.named_joints(qpos[7:]),
                            "squeeze_r_joints": hand.named_joints(sq[7:]),
                            "pregrasp": [{"T_object_r_wrist": matrix_from_pose7(p[:7]).tolist(),
                                          "r_joints": hand.named_joints(p[7:])} for p in pre],
                            "change_from_demo": {"wrist_mm": round(1000 * dt, 1), "wrist_deg": round(dr, 1),
                                                 "joint_max_rad": round(float(np.abs(dq).max()), 3)},
                            "contact_bodies": row["bodies"],
                        })
                rows.append(row)
            ok = [r for r in rows if r["eval"]]
            raw = rows[0]
            stat = {
                "copies": len(rows), "admm": sum(r["admm"] for r in rows), "eval": len(ok),
                "copy0": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in raw.items()},
            }
            if ok:
                for key in ("wrist_mm", "wrist_deg", "ref_wrist_mm", "ref_wrist_deg", "joint_max", "joint_mean", "n_contacts"):
                    stat[f"median_{key}"] = round(float(np.median([r[key] for r in ok])), 3)
                stat["contact_bodies"] = dict(Counter(b for r in ok for b in r["bodies"]).most_common())
            summary[exp][name] = stat
            print(exp, name, {k: v for k, v in stat.items() if k not in ("copy0", "contact_bodies")}, flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "successful_grasps.json").write_text(json.dumps({
        "frame": "object frame of demo_grasps.json (z up; T_object_r_wrist of the r_wrist root of right.xml)",
        "joints": "radians, names without the r_ prefix, as in demo_grasps.json",
        "grasps": export}, indent=1))
    print("exported", len(export), "successful grasps")


def pick_result(run: Path, name: str, T_ref: np.ndarray):
    """Copy 0 if it passed eval, else the passing copy closest to ``T_ref``."""
    best = None
    for gp in sorted((run / "grasp_data" / name).rglob("*_grasp.npy")):
        sp = Path(str(gp).replace("/grasp_data/", "/succ_grasp/"))
        if not (sp.is_symlink() or sp.is_file()):
            continue
        qpos = np.asarray(np.load(gp, allow_pickle=True).item()["grasp_qpos"][0], dtype=np.float64)
        k = int(gp.stem.split("_")[0])
        score = -1.0 if k == 0 else pose_change(T_ref, matrix_from_pose7(qpos[:7]))[0]
        if best is None or score < best[0]:
            best = (score, k, qpos)
    return best


def render(args) -> None:
    from render_scene_poses import render as render_rows

    out = Path(args.out_root)
    hand = HandKit(args.hand_dir, "right")
    figs = out / "figs"
    for g in json.loads(Path(args.demo_json).read_text())["grasps"]:
        if not g["object"].startswith("Mouse"):
            continue
        name, T_demo = g["name"], np.asarray(g["T_object_r_wrist"], dtype=np.float64)
        rows = []
        for exp, label in [("video_table", "video pose (ADMM start)"), ("video_table", "video -> ADMM"),
                           ("video_table_prior", "video -> ADMM + prior"), ("placed_table", "placed start"),
                           ("placed_table", "placed -> ADMM")]:
            run = out / "runs" / f"{exp}_wuji"
            if "->" not in label:
                init = next((run / "init_data" / name).rglob("0_grasp.npy"))
                rows.append((label, np.asarray(np.load(init, allow_pickle=True).item()["grasp_qpos"][0], np.float64)))
                continue
            picked = pick_result(run, name, T_demo)
            if picked is None:
                continue
            _, k, qpos = picked
            dt, dr = pose_change(T_demo, matrix_from_pose7(qpos[:7]))
            rows.append((f"{label} (copy {k}, {1000 * dt:.0f} mm/{dr:.0f} deg from video)", qpos))
        scene = next((out / "objects" / "scene_cfg" / g["object"] / "table").glob("*.npy"))
        render_rows(str(scene), str(hand.xml), rows, figs / f"{name}_{g['object']}_compare.png")
        print("rendered", name, len(rows), "rows", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=["prepare", "analyse", "render"])
    parser.add_argument("--demo-json", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--hand-dir", default="assets/hand/wuji")
    parser.add_argument("--copies", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trans-sigma", type=float, default=0.005)
    parser.add_argument("--rot-sigma", type=float, default=5.0)
    parser.add_argument("--joint-sigma", type=float, default=0.05)
    parser.add_argument("--near", type=float, default=0.02)
    parser.add_argument("--far", type=float, default=0.10)
    parser.add_argument("--rule", choices=["per_digit", "ray", "near"], default="per_digit")
    parser.add_argument("--pieces", choices=["hull", "parts"], default="parts")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args)
    elif args.action == "analyse":
        analyse(args)
    else:
        render(args)


if __name__ == "__main__":
    main()
