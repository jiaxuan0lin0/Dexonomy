"""Dexonomy's grasp stage on our reference grasps, in the original or the realistic settings.

``init``: one Dexonomy init file per reference grasp (instead of the template initialisation): the grasp's palm pose
and hand shape (the shard's grasp or P3's searched contact candidate) as ``grasp_qpos``; as the contact set the
grasp's own Dexonomy contact links (``contact_link`` of the shard row: the grasp type's contact semantics), each paired
with the closest hand-object point pair of that link at the pose (hi-fi hand colliders vs the Newton object pieces);
``required_cbody`` one group per reference finger (any link of that finger) and the palm when it is a contact link.

``run``: per init file, in one of three modes,

* ``orig``: Dexonomy's stage as published (gen_grasp.py): the contact springs pull the hand's contact points to the
  object's (mocap-welded free hand, fixed object, 1 mm target distance), then the filters (joint limits, no hand-hand
  or hand-object penetration, the required bodies within 2 mm, the force-closure QP of qp_single.ContactQP with
  miu_coef [0.6, 0.02]) and the squeeze torque J^T(10 f_QP).
* ``realistic``: the same springs with a 0.3 mm target distance (the hand target closes to contact) and the hi-fi
  colliders, hand-hand contact allowed (our rule), hand-object penetration up to 0.3 mm (the load test's gate), then the
  realistic program (``robust_qp``) with the training's contact settings (``physics``): pair friction per surface
  class (DP shell under the pad = pad, coverage maps), pad-only force-dependent torsion, the object's own masses, the
  six-direction gravity wrench (force and moment about the COM), joint torques inside E_j; the feed-forward tau_A
  holds the nominal mass, tau_N the DR upper mass.
* ``qp_only``: the realistic filters and program at the init pose, no springs (the feed-forward of the given pose).

Every mode also records the other squeeze (orig QP torque and realistic program) at its final pose.

    python -m dexonomy.realistic.refine init --shard .../shard_000.npz --p3-final .../final.npz --objects work/objects \
        --source p3 --output work/init_p3
    python -m dexonomy.realistic.refine run --init work/init_p3 --mode realistic --workers 16 --output work/out_real
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
import traceback
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from dexonomy.qp.qp_single import ContactQP  # noqa: E402
from dexonomy.realistic import physics as phy  # noqa: E402
from dexonomy.realistic import scene as sc  # noqa: E402
from dexonomy.realistic.robust_qp import RobustGraspModel, solve  # noqa: E402

MODES = {
    "orig": {"cdist": 0.001, "hand_margin": 0.001, "spring": True},
    "realistic": {"cdist": 0.0003, "hand_margin": 0.0, "spring": True},
    "qp_only": {"cdist": 0.0003, "hand_margin": 0.0, "spring": False},
}
SPRING_STEP, SPRING_SUBSTEP = 20, 10  # op/grasp.yaml
CONTACT_THRE = 0.002  # op/grasp.yaml filter.contact.thre
INIT_SEARCH = 0.02  # init: closest point pair of a contact link within 20 mm
REAL_PEN_TOL = 0.0003  # realistic: hand-object penetration tolerance (the load test gate)
REAL_LIMIT_TOL = 0.02  # realistic: joint-limit tolerance [rad] before the output is clamped


# ------------------------------------------------------------------------------------------------------------- init


def build_init(args) -> None:
    with np.load(args.shard, allow_pickle=False) as npz:
        data = {k: np.asarray(npz[k]) for k in ("palm_position_object_m", "palm_quaternion_object_xyzw",
                                                 "hand_qpos_grasp_rad", "contact_offset", "contact_link", "joint_names")}
    if tuple(str(n) for n in data["joint_names"]) != phy.JOINT_NAMES:
        raise ValueError("joint order")
    links = json.loads((args.shard.parent / "meta.json").read_text())["contact_links"]
    index = json.loads((args.objects / "index.json").read_text())
    cell_of_row = np.asarray(index["cell_of_row"])
    rows = np.arange(index["rows"])
    if args.source == "p3":
        with np.load(args.p3_final, allow_pickle=False) as f:
            if not np.array_equal(np.asarray(f["rows"]), rows):
                raise ValueError("P3 final rows differ")
            hand = np.asarray(f["hand_target_rad"], np.float64)
            palm_p = np.asarray(f["palm_position_object_m"], np.float64)
            palm_q = np.asarray(f["palm_quaternion_object_xyzw"], np.float64)
    else:
        hand = data["hand_qpos_grasp_rad"][rows].astype(np.float64)
        palm_p = data["palm_position_object_m"][rows].astype(np.float64)
        palm_q = data["palm_quaternion_object_xyzw"][rows].astype(np.float64)
    args.output.mkdir(parents=True, exist_ok=True)
    obj_xml = {}
    for o in index["objects"]:
        obj_xml[o["cell"]] = sc.write_object_mjcf(args.objects / o["file"], args.objects / "mjcf" / o["key"])
    envs = {}
    off = data["contact_offset"].astype(np.int64)
    for r in rows:  # the pilot's grasps (an offline tool)
        cell = int(cell_of_row[r])
        if cell not in envs:
            envs[cell] = sc.opt_env(str(obj_xml[cell]), 0.0, 0.0)
        env = envs[cell]
        info = sc.HandInfo(env._model)
        qpos = np.concatenate([palm_p[r], sc.quat_xyzw_to_wxyz(palm_q[r]), hand[r]])
        env.reset_qpos(qpos)
        con = sc.raw_contacts(env, info, INIT_SEARCH)
        shard_links = sorted({links[i] for i in data["contact_link"][off[r]:off[r + 1]]}, key=links.index)
        best = {}
        for c in con:
            if c["link"] in shard_links and (c["link"] not in best or c["dist"] < best[c["link"]]["dist"]):
                best[c["link"]] = c
        cbody = [ln for ln in shard_links if ln in best]
        ref_fingers = sorted({phy.finger_of_link(ln) for ln in shard_links})
        required = [[ln for ln in links if phy.finger_of_link(ln) == f] for f in ref_fingers if f >= 0]
        if -1 in ref_fingers:
            required.append([ln for ln in links if phy.finger_of_link(ln) == -1])
        o = index["objects"][cell]
        with np.load(args.objects / o["file"], allow_pickle=False) as od:
            com = np.asarray(od["com_m"], np.float64)
            m_nom, m_max = float(od["mass_nominal_kg"]), float(od["mass_max_kg"])
        np.save(args.output / f"row_{r:04d}.npy", {
            "row": int(r), "source": args.source, "cell": cell, "object_key": o["key"], "obj_xml": str(obj_xml[cell]),
            "hand_name": "sharpa_hifi", "tmpl_name": "reference",
            "grasp_qpos": qpos[None].astype(np.float32),
            "hand_cbody": cbody,
            "hand_cpn_w": np.array([np.concatenate([best[ln]["hand_point"], best[ln]["normal"]]) for ln in cbody]).reshape(-1, 6),
            "obj_cpn_w": np.array([np.concatenate([best[ln]["obj_point"], best[ln]["normal"]]) for ln in cbody]).reshape(-1, 6),
            "init_link_dist_m": np.array([best[ln]["dist"] for ln in cbody]),
            "shard_links": shard_links, "missing_links": [ln for ln in shard_links if ln not in best],
            "required_cbody": required,
            "ext_center": com, "ext_wrench": np.zeros(6),
            "mass_nominal_kg": m_nom, "mass_max_kg": m_max, "n_evo": np.zeros(1, np.float32)})
    print(f"[init] {len(rows)} init files in {args.output}")


# -------------------------------------------------------------------------------------------------------------- run


def orig_squeeze(env, info, ho: dict, com: np.ndarray) -> tuple[bool, float, np.ndarray]:
    """Dexonomy's force-closure QP (miu_coef [0.6, 0.02], ext wrench 0) and squeeze torque J^T(10 f)."""
    m, d = env._model, env._data
    if len(ho["dist"]) == 0:
        return False, 1.0, np.zeros(22)
    wrench, err = ContactQP(miu_coef=[0.6, 0.02]).solve(ho["pos"].astype(np.float64), ho["normal"].astype(np.float64),
                                                        np.zeros(6), com)
    if wrench is None:
        return False, float(err), np.zeros(22)
    qfrc = np.zeros(m.nv)
    for bn, p, w in zip(ho["bn1"], ho["pos"], 10 * wrench):  # contacts of the grasp
        mujoco.mj_applyFT(m, d, w[:3].astype(np.float64), np.zeros(3), p.astype(np.float64),
                          m.body(sc.HAND_PREFIX + bn).id, qfrc)
    return bool(err <= 1e-3), float(err), qfrc[info.finger_dof]


def realistic_program(env, info, com, m_nom, m_max) -> dict:
    con = [c for c in sc.raw_contacts(env, info, CONTACT_THRE)]
    cs = sc.contact_set(env, info, con)
    model = RobustGraspModel(cs, com)
    out = {"n_contacts": len(cs), "contact_links": sorted(set(cs.link)),
           "contact_surface_counts": np.bincount(cs.surface, minlength=3)[:3] if len(cs) else np.zeros(3, np.int64),
           "balanced_directions": int(model.ok_directions.sum() if len(cs) else 0)}
    for tag, mass, fric in (("A", m_nom, 1.0), ("N", m_max, 1.0), ("B", m_max, 0.5)):
        best, rec = solve(cs, com, "load", mass, fric)
        out[f"alpha_{tag}"] = best.alpha if best.feasible else 0.0
        out[f"lever_iters_{tag}"] = rec["iterations"]
        has_lever = best.feasible and best.levers is not None and bool(model.torsion.any())
        out[f"pad_lever_mm_{tag}"] = float(1e3 * best.levers[1:, model.torsion].mean()) if has_lever else float("nan")
        if tag == "B":
            continue
        ff, _ = solve(cs, com, "ff", mass, fric)
        out[f"feasible_{tag}"] = ff.feasible
        if ff.feasible:
            tau = ff.tau_ff
        elif best.feasible and best.alpha > 0:
            tau = best.tau_ff
        else:
            tau = None
        out[f"tau_{tag}"] = np.zeros(22) if tau is None else np.clip(tau, -phy.EFFORT_BOUND_NM, phy.EFFORT_BOUND_NM)
        out[f"tau_{tag}_source"] = "min_ff" if ff.feasible else ("max_load" if tau is not None else "none")
        out[f"squeeze_normal_sum_{tag}"] = float(ff.normal_n.sum()) if ff.feasible else float("nan")
    return out


def run_one(param) -> dict:
    path, mode = param
    t0 = time.time()
    try:
        g = np.load(path, allow_pickle=True).item()
        cfg = MODES[mode]
        env = sc.opt_env(g["obj_xml"], cfg["cdist"], cfg["hand_margin"])
        info = sc.HandInfo(env._model)
        env.reset_qpos(g["grasp_qpos"][0].astype(np.float64))
        env.set_obj_margin(cfg["cdist"])
        steps = 0
        if cfg["spring"] and len(g["hand_cbody"]) > 0:
            hand_cpn_b = env.transform_cpn_w2b(g["hand_cbody"], g["hand_cpn_w"])
            prev = None
            for ii in range(SPRING_STEP):  # gen_grasp.py's loop
                diff = env.apply_contact_forces(g["hand_cbody"], hand_cpn_b, g["obj_cpn_w"])
                env.step_sim(SPRING_SUBSTEP)
                steps += 1
                if ii == 0 or np.max(prev - diff) > 1e-4:
                    prev = np.copy(diff)
                    continue
                prev = np.copy(diff)
                ho, hh = env.get_contacts(CONTACT_THRE)
                tol = 0.0 if mode == "orig" else -REAL_PEN_TOL
                hh_ok = mode != "orig" or len(hh["dist"]) == 0 or min(hh["dist"]) >= 0.0
                if hh_ok and (len(ho["dist"]) == 0 or min(ho["dist"]) >= tol):
                    break
        qpos = np.array(env.get_hand_qpos(), np.float64)
        joints = qpos[7:]
        lo, hi = info.joint_range[:, 0], info.joint_range[:, 1]
        limit_tol = 0.0 if mode == "orig" else REAL_LIMIT_TOL
        limit_ok = bool(np.all((joints >= lo - limit_tol) & (joints <= hi + limit_tol)))
        if mode != "orig":
            qpos[7:] = np.clip(joints, lo, hi)
            env.reset_qpos(qpos)
            env.set_obj_margin(cfg["cdist"])
        ho, hh = env.get_contacts(CONTACT_THRE)
        min_ho = float(min(ho["dist"])) if len(ho["dist"]) else float("inf")
        min_hh = float(min(hh["dist"])) if len(hh["dist"]) else float("inf")
        coll_ok = (min_ho >= 0.0 and min_hh >= 0.0) if mode == "orig" else min_ho >= -REAL_PEN_TOL
        touching = set(ho["bn1"])
        contact_ok = len(ho["dist"]) > 0 and all(touching & set(grp) for grp in g["required_cbody"])
        com = np.asarray(g["ext_center"], np.float64)
        orig_ok, orig_err, tau_orig = orig_squeeze(env, info, ho, com)
        real = realistic_program(env, info, com, g["mass_nominal_kg"], g["mass_max_kg"])
        qp_ok = orig_ok if mode == "orig" else bool(real["feasible_A"])
        palm_p = qpos[:3]
        palm_q = sc.quat_wxyz_to_xyzw(qpos[3:7] / np.linalg.norm(qpos[3:7]))
        return {"row": g["row"], "ok": True, "mode": mode, "hand_rad": qpos[7:], "palm_position_object_m": palm_p,
                "palm_quaternion_object_xyzw": palm_q, "limit_ok": limit_ok, "collision_ok": bool(coll_ok),
                "contact_ok": bool(contact_ok), "qp_ok": qp_ok, "accepted": bool(limit_ok and coll_ok and contact_ok and qp_ok),
                "min_ho_dist_m": min_ho, "min_hh_dist_m": min_hh, "orig_qp_ok": orig_ok, "orig_qp_err": orig_err,
                "tau_orig": tau_orig, "spring_steps": steps, "seconds": time.time() - t0,
                "missing_links": len(g["missing_links"]), **real}
    except Exception:  # one grasp's failure is recorded, the batch continues
        return {"row": int(Path(path).stem.split("_")[1]), "ok": False, "error": traceback.format_exc(),
                "seconds": time.time() - t0}


def run(args) -> None:
    paths = sorted(str(p) for p in args.init.glob("row_*.npy"))
    if args.rows is not None:
        paths = paths[:args.rows]
    t0 = time.time()
    with multiprocessing.Pool(args.workers) as pool:
        res = list(pool.imap(run_one, [(p, args.mode) for p in paths], chunksize=1))
    bad = [r for r in res if not r["ok"]]
    for r in bad[:5]:
        print(f"[run] row {r['row']} failed:\n{r['error']}")
    good = [r for r in res if r["ok"]]
    args.output.mkdir(parents=True, exist_ok=True)
    keys = [k for k in good[0] if k not in ("ok", "mode", "contact_links")]
    arrays = {}
    for k in keys:
        vals = [r[k] for r in good]
        arrays[k] = np.asarray(vals) if not isinstance(vals[0], str) else np.asarray(vals, dtype=str)
    arrays["contact_links"] = np.asarray([";".join(r["contact_links"]) for r in good])
    np.savez_compressed(args.output / "refined.npz", **arrays, mode=args.mode, effort_bound=phy.EFFORT_BOUND_NM)
    wall = time.time() - t0
    summary = {"mode": args.mode, "grasps": len(res), "errors": len(bad), "wall_s": round(wall, 1),
               "cpu_s": round(float(sum(r["seconds"] for r in res)), 1), "workers": args.workers}
    for k in ("limit_ok", "collision_ok", "contact_ok", "qp_ok", "accepted", "orig_qp_ok", "feasible_A", "feasible_N"):
        if k in arrays:
            summary[k] = float(np.mean(arrays[k]))
    for k in ("alpha_A", "alpha_N", "alpha_B"):
        summary[f"{k}_p10_p50_p90"] = np.percentile(arrays[k], (10, 50, 90)).round(3).tolist()
    for k in ("pad_lever_mm_A", "pad_lever_mm_N", "pad_lever_mm_B", "lever_iters_A", "lever_iters_N", "lever_iters_B"):
        if k in arrays and np.isfinite(arrays[k]).any():
            summary[f"{k}_p10_p50_p90"] = np.nanpercentile(arrays[k], (10, 50, 90)).round(3).tolist()
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    p.add_argument("--shard", type=Path, required=True)
    p.add_argument("--p3-final", type=Path, default=None)
    p.add_argument("--objects", type=Path, required=True)
    p.add_argument("--source", choices=("p3", "orig"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("run")
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--mode", choices=tuple(MODES), required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--rows", type=int, default=None)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_init(args) if args.cmd == "init" else run(args)


if __name__ == "__main__":
    main()
