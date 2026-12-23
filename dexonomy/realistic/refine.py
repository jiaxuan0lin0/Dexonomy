"""Dexonomy's grasp stage on our reference grasps, in the original or the realistic settings.

``init``: one Dexonomy init file per reference grasp (instead of the template initialisation): the grasp's palm pose
and hand shape (the shard's grasp or a searched contact candidate) as ``grasp_qpos``; as the contact set the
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
    "cells": {"cdist": 0.0003, "hand_margin": 0.0, "spring": True},  # the 3 x 3 cell objective (run_cells_one)
    "free": {"cdist": 0.0003, "hand_margin": 0.0, "spring": True},  # v2: the cell objective with free palm / contacts
    "union": {"cdist": 0.0003, "hand_margin": 0.0, "spring": True},  # v1's and v2's candidates, one objective
    "evolve": {"cdist": 0.0003, "hand_margin": 0.0, "spring": True},  # the union, then epochs around the top-k
}
EVO_EPOCHS = 2  # evolve: epochs after the union round (user 12-18: the union is epoch 1, then epochs 2 and 3)
EVO_TOPK, EVO_CHILDREN = 4, 8  # evolve: parents per epoch and children per parent
EVO_PALM = (0.015, 15.0)  # evolve: epoch-1 palm offset (m, deg), times EVO_SHRINK per epoch
EVO_SLIDE = 0.020  # evolve: epoch-1 contact-target slide (m), times EVO_SHRINK per epoch
EVO_SHRINK = 0.6
EVO_REPORT = (0, 1, 2)  # evolve: rounds whose best candidate is written out (prefix e<round>_; round 0 = the union)
MIN_CONTACT_FINGERS = 2  # v2 candidates: at least two fingers in contact (the acceptance test in training rejects fewer)
SPRING_STEP, SPRING_SUBSTEP = 20, 10  # op/grasp.yaml
CONTACT_THRE = 0.002  # op/grasp.yaml filter.contact.thre
INIT_SEARCH = 0.02  # init: closest point pair of a contact link within 20 mm
REAL_PEN_TOL = 0.0003  # realistic: hand-object penetration tolerance (the load test gate)
REAL_LIMIT_TOL = 0.02  # realistic: joint-limit tolerance [rad] before the output is clamped
CELL_RADII_M = (0.003, 0.006, 0.010)  # cells: how far a contact target may slide along the surface
CELL_CANDIDATES = 24  # cells: slid-target candidates per grasp (plus the init pose and its own targets)
FREE_SLIDES_M = (0.005, 0.010, 0.020, 0.030, 0.050)  # free: a finger's contact targets slid together by up to these
FREE_PALM = ((0.0, 0.0), (0.005, 5.0), (0.015, 15.0), (0.030, 30.0))  # free: palm start offsets (m, deg) up to
FREE_CANDIDATES = 80  # free: target set x slide x palm candidates per grasp (plus the source grasp and plain closing)
FREE_BACKOFF_M = 0.005  # free: every other candidate starts with the palm backed off this far from the object
# union / evolve: the arrays of candidates.npz and the shape of one row
CANDIDATE_FIELDS = {"hand_rad": (22,), "palm_position_object_m": (3,), "palm_quaternion_object_xyzw": (4,),
                    "tau_qp": (22,), "tau_cells": (22,), "alpha": (), "palm_deviation": (), "pregrasp_rad": (22,)}
EXTRA_SEARCH = 0.04  # init: a non-contact finger's alternative target, its DP's closest object point within 40 mm


# ------------------------------------------------------------------------------------------------------------- init


def build_init(args) -> None:
    with np.load(args.shard, allow_pickle=False) as npz:
        data = {k: np.asarray(npz[k]) for k in ("palm_position_object_m", "palm_quaternion_object_xyzw",
                                                 "hand_qpos_grasp_rad", "hand_qpos_pregrasp_rad", "contact_offset",
                                                 "contact_link", "contact_point_object_m", "joint_names")}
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
        far = sc.raw_contacts(env, info, EXTRA_SEARCH)
        extra = {}
        for c in far:  # an alternative target per finger that did not touch: its DP's closest object point
            f = phy.finger_of_link(c["link"])
            if f >= 0 and f not in ref_fingers and c["link"].endswith("_DP") and (f not in extra or c["dist"] < extra[f]["dist"]):
                extra[f] = c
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
            "extra_cbody": [c["link"] for c in extra.values()],
            "extra_hand_cpn_w": np.array([np.concatenate([c["hand_point"], c["normal"]]) for c in extra.values()]).reshape(-1, 6),
            "extra_obj_cpn_w": np.array([np.concatenate([c["obj_point"], c["normal"]]) for c in extra.values()]).reshape(-1, 6),
            "shard_links": shard_links, "missing_links": [ln for ln in shard_links if ln not in best],
            "required_cbody": required,
            "ext_center": com, "ext_wrench": np.zeros(6),
            "hand_grasp_source": data["hand_qpos_grasp_rad"][r].astype(np.float64),
            "hand_pregrasp_source": data["hand_qpos_pregrasp_rad"][r].astype(np.float64),
            "link_index": {ln: links.index(ln) for ln in links},
            "source_points_by_finger": {f: data["contact_point_object_m"][off[r]:off[r + 1]][
                np.array([phy.finger_of_link(links[i]) == f for i in data["contact_link"][off[r]:off[r + 1]]])
            ].astype(np.float64) for f in ref_fingers},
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
    out = {"n_contacts": len(cs), "contact_links": ";".join(sorted(set(cs.link))),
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


def spring_to(env, g: dict, obj_cpn_w: np.ndarray, mode: str, hand_cpn_b: np.ndarray | None = None) -> int:
    """gen_grasp.py's contact springs: the hand's contact points pulled to the object points ``obj_cpn_w`` (the hand
    points in their body frames: from ``g`` at the current pose unless given)."""
    steps = 0
    if len(g["hand_cbody"]) == 0:
        return steps
    if hand_cpn_b is None:
        hand_cpn_b = env.transform_cpn_w2b(g["hand_cbody"], g["hand_cpn_w"])
    prev = None
    for ii in range(SPRING_STEP):  # gen_grasp.py's loop
        diff = env.apply_contact_forces(g["hand_cbody"], hand_cpn_b, obj_cpn_w)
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
    return steps


TOOL_CLEARANCE_M = 0.003  # the flange-to-palm tool (adapter, link7) at least 3 mm from the object (12-20 wrist request)
REAL_SELF_PEN_TOL = 1e-3  # hand self-penetration (finger-finger, finger-palm; the hi-fi hulls) at most 1 mm (user 12-18, as P3)


def self_penetration(env) -> float:
    """The deepest hand-hand penetration [m] at the current pose (0 if none)."""
    _, hh = env.get_contacts(CONTACT_THRE)
    return float(max(0.0, -min(hh["dist"]))) if len(hh["dist"]) else 0.0


def pose_filters(env, info, g: dict, mode: str) -> dict:
    """Joint limits (realistic: tolerance, then clamped), collisions and the required contact bodies at the hand's
    current pose; leaves the env at the (clamped) pose."""
    cfg = MODES[mode]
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
    tool = sc.tool_clearance(env, info)
    coll_ok = (min_ho >= 0.0 and min_hh >= 0.0) if mode == "orig" else (min_ho >= -REAL_PEN_TOL and
                                                                         min_hh >= -REAL_SELF_PEN_TOL)
    coll_ok = coll_ok and tool >= TOOL_CLEARANCE_M
    touching = set(ho["bn1"])
    contact_ok = len(ho["dist"]) > 0 and all(touching & set(grp) for grp in g["required_cbody"])
    return {"qpos": qpos, "ho": ho, "limit_ok": limit_ok, "collision_ok": bool(coll_ok), "contact_ok": bool(contact_ok),
            "min_ho_dist_m": min_ho, "min_hh_dist_m": min_hh, "tool_clearance_m": tool}


def pose_record(qpos: np.ndarray) -> dict:
    return {"hand_rad": qpos[7:], "palm_position_object_m": qpos[:3],
            "palm_quaternion_object_xyzw": sc.quat_wxyz_to_xyzw(qpos[3:7] / np.linalg.norm(qpos[3:7]))}


def run_one(param) -> dict:
    path, mode = param[:2]
    if mode == "cells":
        return run_cells_one(param)
    if mode == "free":
        return run_free_one(param)
    if mode == "union":
        return run_union_one(param)
    if mode == "evolve":
        return run_evolve_one(param)
    t0 = time.time()
    try:
        g = np.load(path, allow_pickle=True).item()
        cfg = MODES[mode]
        env = sc.opt_env(g["obj_xml"], cfg["cdist"], cfg["hand_margin"])
        info = sc.HandInfo(env._model)
        env.reset_qpos(g["grasp_qpos"][0].astype(np.float64))
        env.set_obj_margin(cfg["cdist"])
        steps = spring_to(env, g, g["obj_cpn_w"], mode) if cfg["spring"] else 0
        f = pose_filters(env, info, g, mode)
        com = np.asarray(g["ext_center"], np.float64)
        orig_ok, orig_err, tau_orig = orig_squeeze(env, info, f["ho"], com)
        real = realistic_program(env, info, com, g["mass_nominal_kg"], g["mass_max_kg"])
        qp_ok = orig_ok if mode == "orig" else bool(real["feasible_A"])
        return {"row": g["row"], "ok": True, "mode": mode, **pose_record(f["qpos"]),
                **{k: f[k] for k in ("limit_ok", "collision_ok", "contact_ok", "min_ho_dist_m", "min_hh_dist_m")},
                "qp_ok": qp_ok, "accepted": bool(f["limit_ok"] and f["collision_ok"] and f["contact_ok"] and qp_ok),
                "orig_qp_ok": orig_ok, "orig_qp_err": orig_err, "tau_orig": tau_orig, "spring_steps": steps,
                "seconds": time.time() - t0, "missing_links": len(g["missing_links"]), **real}
    except Exception:  # one grasp's failure is recorded, the batch continues
        return {"row": int(Path(path).stem.split("_")[1]), "ok": False, "error": traceback.format_exc(),
                "seconds": time.time() - t0}


# --------------------------------------------------------------------------------------- the 3 x 3 cell objective


def cell_program(cs, com: np.ndarray, cells: list[dict], masses: list[float]) -> dict:
    """Per physics cell (the start filter's 3 x 3 grid at each cell's middle: median mass of the mass bin, median
    friction factor g of the friction bin) the largest load factor alpha of the full gravity wrench (``solve``,
    the training's contact settings); held: alpha >= 1. Score: the probability-weighted number of held cells; margin:
    the probability-weighted min(alpha, 2) / 2 (the tie-break)."""
    alpha = np.zeros(len(cells))
    for i, c in enumerate(cells):  # the nine cells (a fixed grid)
        res, _ = solve(cs, com, "load", masses[c["mass_bin"]], c["g_mid"])
        alpha[i] = res.alpha if res.feasible else 0.0
    p = np.array([c["probability"] for c in cells])
    held = alpha >= 1.0
    return {"alpha": alpha, "held": held, "score": float(p @ held), "margin": float(p @ (np.minimum(alpha, 2.0) / 2.0))}


def cell_feedforward(cs, com: np.ndarray, cells: list[dict], masses: list[float], ev: dict) -> tuple[np.ndarray, int, str]:
    """The feed-forward direction of a grasp (the training scales it by a ladder rung per cell): the least squeeze that
    holds the most demanding held cell (largest mass / g); with no held cell, the largest-load squeeze of the easiest."""
    need = np.array([masses[c["mass_bin"]] / c["g_mid"] for c in cells])
    if ev["held"].any():
        i = int(np.flatnonzero(ev["held"])[np.argmax(need[ev["held"]])])
        res, _ = solve(cs, com, "ff", masses[cells[i]["mass_bin"]], cells[i]["g_mid"])
        if res.feasible:
            return np.clip(res.tau_ff, -phy.EFFORT_BOUND_NM, phy.EFFORT_BOUND_NM), i, "min_ff"
    i = int(np.argmax(ev["alpha"]))
    res, _ = solve(cs, com, "load", masses[cells[i]["mass_bin"]], cells[i]["g_mid"])
    if res.feasible and res.alpha > 0:
        return np.clip(res.tau_ff, -phy.EFFORT_BOUND_NM, phy.EFFORT_BOUND_NM), i, "max_load"
    return np.zeros(22), -1, "none"


def qp_feedforward(env, info, ho: dict, cs, com: np.ndarray, tau_need: np.ndarray) -> tuple[np.ndarray, float]:
    """The squeeze direction of Dexonomy's force-closure QP (qp_single.ContactQP: every contact's normal pressure <= 1,
    their sum >= 1, net wrench 0) on the grasp's own contacts, with the training's friction (the smallest pair mu of the
    contacts, no torsion) instead of miu_coef [0.6, 0.02]: J^T f, every contact loaded. Scaled to the need of the cells
    (the largest |tau_j / E_j| of ``tau_need``, the least squeeze of the most demanding held cell; 1 if it is zero),
    clamped to E_j. Returns the torque (22,) and the QP's wrench error."""
    m, d = env._model, env._data
    if len(ho["dist"]) == 0:
        return np.zeros(22), 1.0
    mu = float(np.min(cs.mu))
    wrench, err = ContactQP(miu_coef=[mu, 0.0]).solve(ho["pos"].astype(np.float64), ho["normal"].astype(np.float64),
                                                      np.zeros(6), com)
    if wrench is None:
        return np.zeros(22), 1.0
    qfrc = np.zeros(m.nv)
    for bn, p, w in zip(ho["bn1"], ho["pos"], wrench):  # contacts of the grasp
        mujoco.mj_applyFT(m, d, w[:3].astype(np.float64), np.zeros(3), p.astype(np.float64),
                          m.body(sc.HAND_PREFIX + bn).id, qfrc)
    direction = qfrc[info.finger_dof]
    E = phy.EFFORT_BOUND_NM
    load = np.abs(direction / E).max()
    if load <= 0:
        return np.zeros(22), float(err)
    need = np.abs(tau_need / E).max()
    tau = direction * ((need if need > 0 else 1.0) / load)
    return np.clip(tau, -E, E), float(err)


def surface_point(env, info, start: np.ndarray, direction: np.ndarray) -> float:
    """Distance along ``direction`` from ``start`` to the first object surface (object meshes only), -1 if none."""
    m, d = env._model, env._data
    best = -1.0
    for gid in np.flatnonzero(info.geom_is_obj):  # the object's convex pieces
        dist = mujoco.mj_rayMesh(m, d, int(gid), start, direction)
        if dist >= 0 and (best < 0 or dist < best):
            best = dist
    return best


def perturb_targets(env, info, obj_cpn_w: np.ndarray, radius: float, rng: np.random.Generator) -> np.ndarray:
    """Each contact target slid along the object surface by up to ``radius`` (random direction in its tangent plane,
    uniform in the disc), projected back onto the surface by a ray along its normal; its normal from a three-ray plane.
    A target whose projection fails or lands farther than 2 radius + 3 mm keeps its place."""
    out = obj_cpn_w.copy()
    for k, (p, n) in enumerate(zip(obj_cpn_w[:, :3], obj_cpn_w[:, 3:])):  # the grasp's few contact targets
        n = n / np.linalg.norm(n)
        frame = contact_frames_one(n)
        phi, rad = rng.uniform(0, 2 * np.pi), radius * np.sqrt(rng.uniform())
        target = p + rad * (np.cos(phi) * frame[:, 1] + np.sin(phi) * frame[:, 2])
        hits = []
        for du, dv in ((0.0, 0.0), (7e-4, 0.0), (0.0, 7e-4)):  # the point and two neighbours for the normal
            start = target + du * frame[:, 1] + dv * frame[:, 2] - 0.015 * n
            dist = surface_point(env, info, start, n.copy())
            hits.append(None if dist < 0 else start + dist * n)
        if any(h is None for h in hits) or np.linalg.norm(hits[0] - p) > 2 * radius + 3e-3:
            continue
        normal = np.cross(hits[1] - hits[0], hits[2] - hits[0])
        if np.linalg.norm(normal) < 1e-12:
            continue
        normal /= np.linalg.norm(normal)
        out[k, :3], out[k, 3:] = hits[0], normal if normal @ n > 0 else -normal
    return out


def contact_frames_one(n: np.ndarray) -> np.ndarray:
    guess = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = np.cross(n, guess)
    t1 /= np.linalg.norm(t1)
    return np.stack([n, t1, np.cross(n, t1)], -1)


FINGER_JOINTS = [[j for j, n in enumerate(phy.JOINT_NAMES) if f"_{f}_" in n] for f in phy.FINGERS]
PREGRASP_GAP = 0.001  # the pregrasp: every finger ~1 mm from the object
PREGRASP_T_MAX = 3.0  # at most three times the source pregrasp offset


def finger_separations(env, info, margin: float = 0.02) -> np.ndarray:
    """(5,) the smallest hand-object signed distance of each finger's colliders (margin if none within it)."""
    sep = np.full(len(phy.FINGERS), margin)
    for c in sc.raw_contacts(env, info, margin):  # the hand-object pairs within the margin
        f = phy.finger_of_link(c["link"])
        if f >= 0:
            sep[f] = min(sep[f], c["dist"])
    return sep


OPEN_JOINTS = np.array([("_FE" in n and "CMC" not in n) or n.endswith(("_IP", "_PIP", "_DIP")) for n in phy.JOINT_NAMES])
OPEN_RAD = 0.3  # the generic opening direction: the finger's flexion joints (not the CMC) back by 0.3 rad per unit t
PREGRASP_GRID = 24  # opening multiples scanned in (0, PREGRASP_T_MAX]


def pregrasp(env, info, qpos: np.ndarray, g: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Every finger opened alone from the contact hand until it is PREGRASP_GAP from the object, with the hand's
    self-penetration within REAL_SELF_PEN_TOL along the way: along the source (pregrasp - grasp) offset, else (no offset,
    or it does not open the finger to the gap) along the generic opening (flexion joints back). The smallest multiple
    t that reaches the gap (grid scan, then bisection); if neither direction reaches it, the feasible multiple with the
    largest separation (t = 0: the contact hand). Returns the hand (22,), t (5,; -1 where the generic direction was
    used, as -t), the fingers' separations (5,) and the pregrasp hand's self-penetration."""
    source = g["hand_pregrasp_source"] - g["hand_grasp_source"]
    lo_lim, hi_lim = info.joint_range[:, 0], info.joint_range[:, 1]
    base = qpos[7:].copy()
    hand = base.copy()
    t_out = np.zeros(len(phy.FINGERS))

    margin = 0.02  # finger_separations' margin: MuJoCo's distances change slightly with it
    env.set_obj_margin(margin, temporal=True)

    def probe(h: np.ndarray, f: int) -> tuple[float, bool]:
        """``finger_separations``[f] and the self-penetration test at a hand, from the kinematics and one collision pass:
        full mj_forward steps would take most of the search's time here."""
        m, d = env._model, env._data
        d.qpos[:29] = np.concatenate([qpos[:7], np.clip(h, lo_lim, hi_lim)])
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        g1, g2, dist = d.contact.geom1, d.contact.geom2, d.contact.dist
        hand1, hand2 = info.geom_is_hand[g1], info.geom_is_hand[g2]
        to_object = ((info.geom_finger[g1] == f) & info.geom_is_obj[g2]) | ((info.geom_finger[g2] == f) & info.geom_is_obj[g1])
        sep = float(dist[to_object].min(initial=margin))
        return sep, bool((-dist[hand1 & hand2].astype(np.float32) <= REAL_SELF_PEN_TOL).all())

    for f, joints in enumerate(FINGER_JOINTS):  # five fingers
        generic = np.zeros(22)
        generic[joints] = -OPEN_RAD * OPEN_JOINTS[joints]
        directions = [d for d in (source * np.isin(np.arange(22), joints), generic) if np.abs(d).max() > 1e-6]
        sep0, _ = probe(base, f)
        if sep0 >= PREGRASP_GAP:
            continue
        best = (sep0, 0.0, 0)  # (separation, t, direction index)
        done = False
        for di, d in enumerate(directions):  # the source offset first, then the generic opening
            prev = 0.0
            for t in np.linspace(0, PREGRASP_T_MAX, PREGRASP_GRID + 1)[1:]:  # scan, stop at a self-penetration
                sep, ok = probe(base + t * d, f)
                if not ok:
                    break
                if sep > best[0]:
                    best = (sep, t, di)
                if sep >= PREGRASP_GAP:
                    lo, hi = prev, t
                    for _ in range(8):  # bisection between the last two scanned multiples
                        mid = 0.5 * (lo + hi)
                        sep_m, ok_m = probe(base + mid * d, f)
                        if sep_m >= PREGRASP_GAP and ok_m:
                            hi = mid
                        else:
                            lo = mid
                    best, done = (PREGRASP_GAP, hi, di), True
                    break
                prev = t
            if done:
                break
        _, t, di = best
        if t > 0:
            hand[joints] = base[joints] + t * directions[di][joints]
        t_out[f] = t if (t == 0 or directions[di] is not generic) else -t
    env.set_obj_margin(env._cfg.obj_margin, temporal=True)
    hand = np.clip(hand, lo_lim, hi_lim)
    env.reset_qpos(np.concatenate([qpos[:7], hand]))
    self_pen = self_penetration(env)
    while self_pen > REAL_SELF_PEN_TOL:  # fingers opened alone may meet each other: close back the finger that helps most
        trials = []
        for f, joints in enumerate(FINGER_JOINTS):  # five fingers
            if np.any(hand[joints] != base[joints]):
                trial = hand.copy()
                trial[joints] = base[joints]
                env.reset_qpos(np.concatenate([qpos[:7], trial]))
                trials.append((self_penetration(env), f, trial))
        if not trials:
            break
        self_pen, f, hand = min(trials, key=lambda x: x[0])
        t_out[f] = 0.0
    env.reset_qpos(np.concatenate([qpos[:7], hand]))
    sep = finger_separations(env, info)
    env.reset_qpos(qpos)
    return hand, t_out, sep, self_pen


LINK_ALIAS = {"right_thumb_MCP_VL": "right_thumb_MC"}  # hi-fi body without a slot in the package's contact_links: its parent


def contact_slots(env, info, g: dict) -> dict:
    """Per source contact link (its slot = the link's index in the package's contact_links) the closest hand-object point
    pair at the current pose within INIT_SEARCH: the object point, the normal out of the object, the signed distance."""
    L = len(g["link_index"])
    used = np.zeros(L, bool)
    point, normal, dist = np.zeros((L, 3)), np.zeros((L, 3)), np.full(L, INIT_SEARCH)
    wanted = {LINK_ALIAS.get(ln, ln) for ln in g["shard_links"]} & set(g["link_index"])
    best = {}
    for c in sc.raw_contacts(env, info, INIT_SEARCH):  # the hand-object pairs within the search radius
        ln = LINK_ALIAS.get(c["link"], c["link"])
        if ln in wanted and (ln not in best or c["dist"] < best[ln]["dist"]):
            best[ln] = c
    for ln, c in best.items():  # the wanted contact links
        k = g["link_index"][ln]
        used[k], point[k], normal[k], dist[k] = True, c["obj_point"], -c["normal"], c["dist"]
    return {"contact_slot_used": used, "contact_slot_point_m": point, "contact_slot_normal_out": normal,
            "contact_slot_dist_m": dist, "contact_links_missing": len(wanted) - len(best)}


def quat_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def perturb_palm(qpos: np.ndarray, trans: float, rot_deg: float, rng: np.random.Generator) -> np.ndarray:
    """The palm moved by a random translation (uniform in a ball of radius ``trans``) and a random rotation (axis
    uniform, angle uniform up to ``rot_deg``) about its own origin; the fingers as they are."""
    q = qpos.copy()
    if trans <= 0 and rot_deg <= 0:
        return q
    v = rng.normal(size=3)
    q[:3] += trans * rng.uniform() ** (1 / 3) * v / np.linalg.norm(v)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    ang = np.radians(rot_deg) * rng.uniform()
    dq = np.concatenate([[np.cos(ang / 2)], np.sin(ang / 2) * axis])
    q[3:7] = quat_mul_wxyz(dq, q[3:7] / np.linalg.norm(q[3:7]))
    return q


def slide_finger_targets(env, info, obj_cpn_w: np.ndarray, groups: np.ndarray, radius: float,
                         rng: np.random.Generator) -> np.ndarray:
    """Each finger's contact targets slid together along the object surface: one random offset (uniform in a ball of
    radius ``radius``) per finger, its tangential part at each target, projected back onto the surface by a ray along
    the target's normal (from outside by max(15 mm, radius)); a target whose projection fails keeps its place."""
    out = obj_cpn_w.copy()
    offsets = {}
    for f in np.unique(groups):  # the grasp's few fingers
        v = rng.normal(size=3)
        offsets[f] = radius * rng.uniform() ** (1 / 3) * v / np.linalg.norm(v)
    back = max(0.015, radius)
    for k, (p, n) in enumerate(zip(obj_cpn_w[:, :3], obj_cpn_w[:, 3:])):  # the grasp's few contact targets
        n = n / np.linalg.norm(n)
        frame = contact_frames_one(n)
        off = offsets[groups[k]]
        target = p + off - (off @ n) * n
        hits = []
        for du, dv in ((0.0, 0.0), (7e-4, 0.0), (0.0, 7e-4)):  # the point and two neighbours for the normal
            start = target + du * frame[:, 1] + dv * frame[:, 2] - back * n
            dist = surface_point(env, info, start, n.copy())
            hits.append(None if dist < 0 else start + dist * n)
        if any(h is None for h in hits) or np.linalg.norm(hits[0] - p) > 2 * radius + 3e-3:
            continue
        normal = np.cross(hits[1] - hits[0], hits[2] - hits[0])
        if np.linalg.norm(normal) < 1e-12:
            continue
        normal /= np.linalg.norm(normal)
        out[k, :3], out[k, 3:] = hits[0], normal if normal @ n > 0 else -normal
    return out


def finger_changes(env, info, g: dict) -> dict:
    """Information on how far the grasp moved: the fingers in contact (within CONTACT_THRE; palm = -1) against the source
    grasp's, and for every source finger still touching the distance from its nearest contact to its source contacts."""
    con = sc.raw_contacts(env, info, CONTACT_THRE)
    now = {phy.finger_of_link(c["link"]) for c in con}
    src = set(g["source_points_by_finger"])
    dev = []
    for f in sorted(src & now):  # the source fingers still touching
        pts = np.array([c["obj_point"] for c in con if phy.finger_of_link(c["link"]) == f])
        ref = g["source_points_by_finger"][f]
        if len(ref):
            dev.append(float(np.min(np.linalg.norm(pts[:, None] - ref[None], axis=-1))))
    return {"fingers_lost": len(src - now), "fingers_added": len(now - src),
            "finger_set_changed": bool(src != now), "contact_dev_mm_max": 1e3 * max(dev) if dev else np.nan,
            "contact_dev_mm_mean": 1e3 * float(np.mean(dev)) if dev else np.nan}


def contact_link_set(env, info) -> list[str]:
    """The hand links in contact (within CONTACT_THRE) at the current pose."""
    return sorted({c["link"] for c in sc.raw_contacts(env, info, CONTACT_THRE)})


def finish_choice(env, info, g: dict, best: dict, cells: list[dict], masses: list[float], com: np.ndarray) -> dict:
    """The chosen candidate's outputs: feed-forward (cells, QP), the contact slots of the links actually in contact,
    pregrasp, self-penetration, and how far the grasp moved."""
    cfg = MODES["realistic"]
    env.reset_qpos(best["qpos"])
    env.set_obj_margin(cfg["cdist"])
    cs = sc.contact_set(env, info, sc.raw_contacts(env, info, CONTACT_THRE))
    if not best["ok"]:
        best = best | cell_program(cs, com, cells, masses)
    tau, tau_cell, tau_source = cell_feedforward(cs, com, cells, masses, best)
    f_best = pose_filters(env, info, g, "realistic")
    tau_qp, qp_err = qp_feedforward(env, info, f_best["ho"], cs, com, tau)
    links = contact_link_set(env, info)
    slots = contact_slots(env, info, g | {"shard_links": links})  # one entry per link in contact
    moved = finger_changes(env, info, g)
    pre, pre_t, pre_sep, pre_self_pen = pregrasp(env, info, best["qpos"], g)
    f = best["filters"]
    return {**pose_record(best["qpos"]),
            **{k: f[k] for k in ("limit_ok", "collision_ok", "contact_ok", "min_ho_dist_m", "min_hh_dist_m")},
            "accepted": bool(best["ok"]), "cell_alpha": best["alpha"], "cell_held": best["held"],
            "cell_score": best["score"], "cell_margin": best["margin"], "chosen_candidate": best["k"],
            "chosen_radius_mm": 1e3 * best["radius"], "chosen_palm_level": best.get("palm", 0),
            "chosen_extra": bool(best.get("extra", False)), "chosen_backoff": bool(best.get("backoff", False)),
            "tau_cells": tau, "tau_cells_cell": tau_cell, "tau_cells_source": tau_source,
            "tau_qp": tau_qp, "tau_qp_err": qp_err, "pregrasp_rad": pre, "pregrasp_open_t": pre_t,
            "pregrasp_separation_m": pre_sep, "pregrasp_self_penetration_m": pre_self_pen,
            "self_penetration_m": max(0.0, -f["min_hh_dist_m"]), "contact_links": ";".join(links),
            "links_added": len(set(links) - set(g["shard_links"])),
            "links_lost": len(set(g["shard_links"]) - set(links)), **moved, **slots}


def candidate_rows(env, info, g: dict, evals: list[dict], cells: list[dict], masses: list[float],
                   com: np.ndarray) -> dict:
    """The CANDIDATE_FIELDS of every valid candidate of a source row, in the order of the search. ``alpha`` is the load
    factor at the nominal mass and friction x1, which no cell of the grid need have."""
    rows = []
    for e in evals:  # a row's candidates (some 100)
        if not e["ok"]:
            continue
        fin = finish_choice(env, info, g, e, cells, masses, com)  # leaves the env at the candidate's pose
        cs = sc.contact_set(env, info, sc.raw_contacts(env, info, CONTACT_THRE))
        load, _ = solve(cs, com, "load", g["mass_nominal_kg"], 1.0)
        rows.append(fin | {"alpha": load.alpha if load.feasible else 0.0, "palm_deviation": e["dev"]})
    return {k: np.array([r[k] for r in rows], np.float32).reshape(-1, *shape) for k, shape in CANDIDATE_FIELDS.items()}


def contact_fingers(env, info) -> int:
    """The number of fingers (not the palm) in contact within CONTACT_THRE."""
    return len({phy.finger_of_link(c["link"]) for c in sc.raw_contacts(env, info, CONTACT_THRE)} - {-1})


def pose_deviation(qpos: np.ndarray, q_src: np.ndarray) -> float:
    """Palm displacement from the source grasp: millimetres plus degrees (1 mm ~ 1 deg), the union's tie-break."""
    turn = 2 * np.arccos(min(1.0, abs(float(qpos[3:7] @ q_src[3:7]) / np.linalg.norm(qpos[3:7]) / np.linalg.norm(q_src[3:7]))))
    return 1e3 * float(np.linalg.norm(qpos[:3] - q_src[:3])) + np.degrees(turn)


def candidate_rng(stream: int, row: int, seed: int) -> np.random.Generator:
    """The random numbers of one candidate generator (``stream``) for one source row. Seed 0 draws as before there was a
    seed; any other seed is mixed in, not added: row + seed would repeat the draws of another row."""
    return np.random.default_rng(stream + row if seed == 0 else np.random.SeedSequence((stream, row, seed)))


def cells_candidates(env, info, g: dict, cells, masses, com, n_candidates: int, seed: int) -> list[dict]:
    """v1's candidates (run_cells_one): the source pose, the springs to its own targets, the springs to targets slid
    3 / 6 / 10 mm; the source's required fingers must touch."""
    cfg = MODES["realistic"]
    rng = candidate_rng(1000, int(g["row"]), seed)
    evals = []
    for k in range(n_candidates + 2):  # candidate 0: init pose, 1: own targets, then slid targets
        env.reset_qpos(g["grasp_qpos"][0].astype(np.float64))
        env.set_obj_margin(cfg["cdist"])
        radius = 0.0 if k < 2 else CELL_RADII_M[(k - 2) % len(CELL_RADII_M)]
        steps = 0
        if k >= 1:
            targets = g["obj_cpn_w"] if k == 1 else perturb_targets(env, info, g["obj_cpn_w"], radius, rng)
            steps = spring_to(env, g, targets, "realistic")
        f = pose_filters(env, info, g, "realistic")
        ok = f["limit_ok"] and f["collision_ok"] and f["contact_ok"]
        ev = {"family": "v1", "k": k, "radius": radius, "ok": ok, "qpos": f["qpos"], "filters": f, "steps": steps}
        if ok:
            cs = sc.contact_set(env, info, sc.raw_contacts(env, info, CONTACT_THRE))
            ev |= cell_program(cs, com, cells, masses)
        evals.append(ev)
    return evals


def free_candidates(env, info, g: dict, cells, masses, com, n_candidates: int, min_fingers: int, seed: int) -> list[dict]:
    """v2's candidates (run_free_one's docstring): from the open source pregrasp, no required contact set."""
    g = g | {"required_cbody": []}  # no required contact set
    cfg = MODES["realistic"]
    rng = candidate_rng(3000, int(g["row"]), seed)
    q_grasp = g["grasp_qpos"][0].astype(np.float64)
    com_ = com
    env.reset_qpos(q_grasp)
    cbody = list(g["hand_cbody"]) + list(g["extra_cbody"])
    hand_cpn_w = np.concatenate([g["hand_cpn_w"].reshape(-1, 6), g["extra_hand_cpn_w"].reshape(-1, 6)])
    obj_cpn_w = np.concatenate([g["obj_cpn_w"].reshape(-1, 6), g["extra_obj_cpn_w"].reshape(-1, 6)])
    hand_cpn_b = env.transform_cpn_w2b(cbody, hand_cpn_w) if cbody else np.zeros((0, 6))
    groups = np.array([phy.finger_of_link(ln) for ln in cbody])
    n_own = len(g["hand_cbody"])
    away = q_grasp[:3] - (g["obj_cpn_w"][:, :3].mean(0) if n_own else com_)
    away = away / max(np.linalg.norm(away), 1e-9)
    n_sets, n_sl, n_palm = 2, len(FREE_SLIDES_M), len(FREE_PALM)
    evals = []
    for k in range(n_candidates + 2):  # 0: the source grasp, 1: plain closing, then set x slide x palm x backoff
        radius, palm, extra, backoff = 0.0, 0, False, False
        q = q_grasp.copy()
        if k >= 1:
            q[7:] = g["hand_pregrasp_source"]  # the open hand, no contact
        if k >= 2:
            i = k - 2
            radius = FREE_SLIDES_M[i % n_sl]
            palm = (i // n_sl) % n_palm
            extra = bool((i // (n_sl * n_palm)) % n_sets) and len(g["extra_cbody"]) > 0
            backoff = bool(i % 2)
            q = perturb_palm(q, *FREE_PALM[palm], rng)
            if backoff:
                q[:3] += FREE_BACKOFF_M * away
        env.reset_qpos(q)  # the mocap (loose weld) at the start pose, as gen_grasp
        env.set_obj_margin(cfg["cdist"])
        if k >= 1 and len(cbody):
            use = np.arange(len(cbody)) if extra else np.arange(n_own)
            targets = obj_cpn_w[use]
            if k >= 2:
                targets = slide_finger_targets(env, info, targets, groups[use], radius, rng)
            steps = spring_to(env, {"hand_cbody": [cbody[j] for j in use]}, targets, "realistic", hand_cpn_b[use])
        else:
            steps = 0
        f = pose_filters(env, info, g, "realistic")
        ok = f["limit_ok"] and f["collision_ok"] and f["contact_ok"]
        if ok and min_fingers:
            ok = contact_fingers(env, info) >= min_fingers
        ev = {"family": "v2", "k": k, "radius": radius, "palm": palm, "extra": extra, "backoff": backoff, "ok": ok,
              "qpos": f["qpos"], "filters": f, "steps": steps}
        if ok:
            cs = sc.contact_set(env, info, sc.raw_contacts(env, info, CONTACT_THRE))
            ev |= cell_program(cs, com, cells, masses)
        evals.append(ev)
    return evals


DIAG_CLASSES = ("held", "unbalanced", "torsion", "torque_bound", "friction", "torque_and_friction", "placement")


def diagnose_cells(cs, com: np.ndarray, cells: list[dict], masses: list[float], alpha: np.ndarray) -> dict:
    """Why a cell fails (alpha < 1) at a pose, with the torsion levers at r_min (as the iteration starts): the contact
    set cannot balance a load direction at all ('unbalanced'); else the first relaxation that holds it: pad torsion levers
    at r_max ('torsion'), joint torque bounds x100 ('torque_bound'), friction x2 ('friction'), both ('torque_and_friction');
    none ('placement': the contacts' positions and normals). Returns per cell the class index and the relaxed alphas."""
    n = len(cells)
    cls = np.zeros(n, np.int8)
    rel = np.full((n, 4), np.nan)  # torsion r_max, E x100, mu x2, E x100 + mu x2
    if len(cs) == 0:
        cls[alpha < 1.0] = 1
        return {"class": cls, "relaxed_alpha": rel}
    base = RobustGraspModel(cs, com)
    if not base.ok_directions.all():
        cls[alpha < 1.0] = 1
        return {"class": cls, "relaxed_alpha": rel}
    lev_max = np.where(base.torsion, phy.TORSION_MAX, 0.0)
    m_t = RobustGraspModel(cs, com, levers=lev_max)
    m_e = RobustGraspModel(cs, com, effort=100.0 * phy.EFFORT_BOUND_NM)
    al = lambda r: r.alpha if r.feasible else 0.0  # noqa: E731
    for i, c in enumerate(cells):  # the nine cells (a fixed grid)
        if alpha[i] >= 1.0:
            continue
        m, gf = masses[c["mass_bin"]], c["g_mid"]
        rel[i] = [al(m_t.max_load(m, gf, np.broadcast_to(lev_max, (7, len(cs))))), al(m_e.max_load(m, gf)),
                  al(base.max_load(m, 2 * gf)), al(m_e.max_load(m, 2 * gf))]
        hit = np.flatnonzero(rel[i] >= 1.0)
        cls[i] = 2 + int(hit[0]) if len(hit) else 6
    return {"class": cls, "relaxed_alpha": rel}


def contact_springs_at(env, info, qpos: np.ndarray) -> tuple[list, np.ndarray, np.ndarray, np.ndarray]:
    """Spring attachments of a pose's actual contacts (within CONTACT_THRE): per link its closest hand-object pair; the
    hand points in their body frames, the object points (and normals) in the world, the links' fingers."""
    env.reset_qpos(qpos)
    best = {}
    for c in sc.raw_contacts(env, info, CONTACT_THRE):  # the pose's contact rows
        if c["link"] not in best or c["dist"] < best[c["link"]]["dist"]:
            best[c["link"]] = c
    cbody = list(best)
    if not cbody:
        return [], np.zeros((0, 6)), np.zeros((0, 6)), np.zeros(0, int)
    hand_w = np.array([np.concatenate([c["hand_point"], c["normal"]]) for c in best.values()])
    obj_w = np.array([np.concatenate([c["obj_point"], c["normal"]]) for c in best.values()])
    return cbody, env.transform_cpn_w2b(cbody, hand_w), obj_w, np.array([phy.finger_of_link(ln) for ln in cbody])


def evolve_children(env, info, g: dict, parent: dict, n: int, palm: tuple, slide: float, rng, cells, masses, com,
                    epoch: int) -> list[dict]:
    """Children of a candidate: its hand opened by the source pregrasp offset (no contact), its palm moved by up to
    ``palm``, the springs to its own contacts slid together per finger by up to ``slide``; v2 filters (no required set,
    at least MIN_CONTACT_FINGERS fingers)."""
    cfg = MODES["realistic"]
    g_free = g | {"required_cbody": []}
    cbody, hb, ow, groups = contact_springs_at(env, info, parent["qpos"])
    if not cbody:
        return []
    lo, hi = info.joint_range[:, 0], info.joint_range[:, 1]
    opening = g["hand_pregrasp_source"] - g["hand_grasp_source"]
    out = []
    for _ in range(n):  # a few children per parent
        q = parent["qpos"].copy()
        q[7:] = np.clip(q[7:] + opening, lo, hi)
        q = perturb_palm(q, *palm, rng)
        env.reset_qpos(q)  # the mocap (loose weld) at the start pose, as gen_grasp
        env.set_obj_margin(cfg["cdist"])
        targets = slide_finger_targets(env, info, ow, groups, slide, rng)
        steps = spring_to(env, {"hand_cbody": cbody}, targets, "realistic", hb)
        f = pose_filters(env, info, g_free, "realistic")
        ok = f["limit_ok"] and f["collision_ok"] and f["contact_ok"] and contact_fingers(env, info) >= MIN_CONTACT_FINGERS
        ev = {"family": "evo", "k": -epoch, "radius": slide, "ok": ok, "qpos": f["qpos"], "filters": f, "steps": steps}
        if ok:
            cs = sc.contact_set(env, info, sc.raw_contacts(env, info, CONTACT_THRE))
            ev |= cell_program(cs, com, cells, masses)
        out.append(ev)
    return out


def run_evolve_one(param) -> dict:
    """The union round (epoch 0) and EVO_EPOCHS epochs (user 12-18): each re-centres on the current top EVO_TOPK
    candidates (union key: score, smaller palm deviation, margin) with EVO_CHILDREN children each (new open starts,
    palm offsets and contact-target slides around them, Dexonomy spring closing), the radii x EVO_SHRINK per epoch;
    the incumbent stays in the pool, so the model score never falls. Outputs: the best of epochs EVO_REPORT (prefix
    e<epoch>_), per-epoch best scores and CPU seconds, the union candidates' records (saturation, spring steps), and
    the failing cells' diagnosis at the epoch-0 and last-epoch choices."""
    path, mode, cells, cell_masses, (n_v1, n_v2), seed, keep_all = param
    t0 = time.time()
    try:
        g = np.load(path, allow_pickle=True).item()
        cfg = MODES["realistic"]
        env = sc.opt_env(g["obj_xml"], cfg["cdist"], cfg["hand_margin"])
        info = sc.HandInfo(env._model)
        com = np.asarray(g["ext_center"], np.float64)
        masses = cell_masses[g["object_key"]]
        q_src = g["grasp_qpos"][0].astype(np.float64)
        rng = candidate_rng(5000, int(g["row"]), seed)
        pool = cells_candidates(env, info, g, cells, masses, com, n_v1, seed)
        pool += free_candidates(env, info, g, cells, masses, com, n_v2, MIN_CONTACT_FINGERS, seed)
        union = list(pool)
        key = lambda e: (round(e["score"], 6), -e["dev"], e["margin"])  # noqa: E731
        for e in pool:
            e["dev"] = pose_deviation(e["qpos"], q_src)
        valid = lambda: [e for e in pool if e["ok"]]  # noqa: E731
        best = {0: max(valid(), key=key) if valid() else pool[0]}
        seconds = [time.time() - t0]
        for ep in range(1, EVO_EPOCHS + 1):  # a few epochs
            t1 = time.time()
            shrink = EVO_SHRINK ** (ep - 1)
            parents = sorted(valid(), key=key, reverse=True)[:EVO_TOPK]
            for par in parents:  # the top-k
                kids = evolve_children(env, info, g, par, EVO_CHILDREN, (EVO_PALM[0] * shrink, EVO_PALM[1] * shrink),
                                       EVO_SLIDE * shrink, rng, cells, masses, com, ep)
                for kid in kids:
                    kid["dev"] = pose_deviation(kid["qpos"], q_src)
                pool += kids
            best[ep] = max(valid(), key=key) if valid() else pool[0]
            seconds.append(time.time() - t1)
        out = {"row": g["row"], "ok": True, "mode": "evolve",
               "epoch_best_score": np.array([best[e].get("score", 0.0) for e in range(EVO_EPOCHS + 1)]),
               "epoch_best_margin": np.array([best[e].get("margin", 0.0) for e in range(EVO_EPOCHS + 1)]),
               "epoch_seconds": np.array(seconds), "pool_size": len(pool),
               "cand_family": np.array([e["family"] == "v2" for e in union]),
               "cand_ok": np.array([e["ok"] for e in union]),
               "cand_score": np.array([e.get("score", np.nan) for e in union]),
               "cand_margin": np.array([e.get("margin", np.nan) for e in union]),
               "cand_dev": np.array([e["dev"] for e in union]),
               "cand_steps": np.array([e["steps"] for e in union]),
               "cand_held": np.array([e.get("held", np.zeros(len(cells), bool)) for e in union]),
               "evo_steps": np.array([e["steps"] for e in pool[len(union):]] + [-1] * (EVO_EPOCHS * EVO_TOPK * EVO_CHILDREN
                                                                                        - (len(pool) - len(union)))),
               "evo_ok": np.array([e["ok"] for e in pool[len(union):]] + [False] * (EVO_EPOCHS * EVO_TOPK * EVO_CHILDREN
                                                                                    - (len(pool) - len(union)))),
               "init_ok": bool(union[0]["ok"]), "init_cell_score": union[0].get("score", np.nan),
               "init_self_penetration_m": max(0.0, -union[0]["filters"]["min_hh_dist_m"]),
               "missing_links": len(g["missing_links"]), "shard_links": ";".join(g["shard_links"])}
        for e in EVO_REPORT:  # the reported epochs
            b = best[e]
            fin = finish_choice(env, info, g, b, cells, masses, com)
            out |= {f"e{e}_{k}": v for k, v in fin.items()}
            out[f"e{e}_chosen_family"] = {"v1": 1, "v2": 2, "evo": 3}[b["family"]]
            out[f"e{e}_palm_deviation"] = b["dev"]
            out[f"e{e}_chosen_steps"] = b["steps"]
            if e in (0, EVO_EPOCHS):  # the diagnosis at the first and last choice
                env.reset_qpos(b["qpos"])
                env.set_obj_margin(cfg["cdist"])
                cs = sc.contact_set(env, info, sc.raw_contacts(env, info, CONTACT_THRE))
                d = diagnose_cells(cs, com, cells, masses, fin["cell_alpha"])
                out[f"e{e}_diag_class"], out[f"e{e}_diag_relaxed_alpha"] = d["class"], d["relaxed_alpha"]
                out[f"e{e}_n_contacts"], out[f"e{e}_n_fingers"] = len(cs), contact_fingers(env, info)
        if keep_all:
            out["candidate_rows"] = candidate_rows(env, info, g, pool, cells, masses, com)
        out["seconds"] = time.time() - t0
        return out
    except Exception:  # one grasp's failure is recorded, the batch continues
        return {"row": int(Path(path).stem.split("_")[1]), "ok": False, "error": traceback.format_exc(),
                "seconds": time.time() - t0}


def run_union_one(param) -> dict:
    """The union (coordinator 12-18): v1's 26 candidates (source fingers kept) and v2's 82 (Dexonomy-native freedom,
    at least MIN_CONTACT_FINGERS fingers in contact) per row, one 3 x 3 objective; ties go to the smaller palm deviation
    from the source grasp, then the margin: a row moves only where the model sees a gain."""
    path, mode, cells, cell_masses, (n_v1, n_v2), seed, keep_all = param
    t0 = time.time()
    try:
        g = np.load(path, allow_pickle=True).item()
        cfg = MODES["realistic"]
        env = sc.opt_env(g["obj_xml"], cfg["cdist"], cfg["hand_margin"])
        info = sc.HandInfo(env._model)
        com = np.asarray(g["ext_center"], np.float64)
        masses = cell_masses[g["object_key"]]
        q_src = g["grasp_qpos"][0].astype(np.float64)
        ev1 = cells_candidates(env, info, g, cells, masses, com, n_v1, seed)
        ev2 = free_candidates(env, info, g, cells, masses, com, n_v2, MIN_CONTACT_FINGERS, seed)
        evals = ev1 + ev2
        for e in evals:  # the tie-break
            e["dev"] = pose_deviation(e["qpos"], q_src)
        valid = [e for e in evals if e["ok"]]
        key = lambda e: (round(e["score"], 6), -e["dev"], e["margin"])  # noqa: E731
        best = max(valid, key=key) if valid else ev1[0]
        v1_valid = [e for e in ev1 if e["ok"]]
        v1_best = max(v1_valid, key=key) if v1_valid else None
        nan9 = np.full(len(cells), np.nan)
        out = {"row": g["row"], "ok": True, "mode": "union", "candidates": len(evals), "candidates_valid": len(valid),
               "candidates_valid_v1": len(v1_valid), "chosen_family": best["family"],
               "v1_best_score": v1_best["score"] if v1_best else np.nan,
               "v1_best_held": v1_best["held"].astype(float) if v1_best else nan9,
               "init_ok": bool(ev1[0]["ok"]), "init_cell_score": ev1[0].get("score", np.nan),
               "init_self_penetration_m": max(0.0, -ev1[0]["filters"]["min_hh_dist_m"]),
               "missing_links": len(g["missing_links"]), "shard_links": ";".join(g["shard_links"]),
               "palm_deviation": best["dev"]}
        out |= finish_choice(env, info, g, best, cells, masses, com)
        if keep_all:
            out["candidate_rows"] = candidate_rows(env, info, g, evals, cells, masses, com)
        out["seconds"] = time.time() - t0
        return out
    except Exception:  # one grasp's failure is recorded, the batch continues
        return {"row": int(Path(path).stem.split("_")[1]), "ok": False, "error": traceback.format_exc(),
                "seconds": time.time() - t0}


def run_free_one(param) -> dict:
    """v2, Dexonomy-native freedom (coordinator 12-18): no required contact set (any hand body may touch, at least one
    contact); every candidate starts WITHOUT contact, as gen_init: the source palm (6-DoF offset within FREE_PALM, every
    other candidate backed off FREE_BACKOFF_M from the object) with the source pregrasp hand, and gen_grasp's contact
    springs close the free-joint hand (the loose mocap weld at the start) onto the targets: the source contacts, half the
    candidates also an alternative target per finger that did not touch (its DP's closest object point), each finger's
    targets slid together by up to FREE_SLIDES_M. Scored with all actual contacts; no region limit (user 12-18).
    Candidate 0 is the source grasp itself, 1 the plain closing onto the source targets. Best (score, then margin)."""
    path, mode, cells, cell_masses, n_candidates, seed, _ = param
    t0 = time.time()
    try:
        g = np.load(path, allow_pickle=True).item()
        g = g | {"required_cbody": []}  # no required contact set
        cfg = MODES["realistic"]
        env = sc.opt_env(g["obj_xml"], cfg["cdist"], cfg["hand_margin"])
        info = sc.HandInfo(env._model)
        com = np.asarray(g["ext_center"], np.float64)
        masses = cell_masses[g["object_key"]]
        rng = candidate_rng(3000, int(g["row"]), seed)
        q_grasp = g["grasp_qpos"][0].astype(np.float64)
        env.reset_qpos(q_grasp)
        cbody = list(g["hand_cbody"]) + list(g["extra_cbody"])
        hand_cpn_w = np.concatenate([g["hand_cpn_w"].reshape(-1, 6), g["extra_hand_cpn_w"].reshape(-1, 6)])
        obj_cpn_w = np.concatenate([g["obj_cpn_w"].reshape(-1, 6), g["extra_obj_cpn_w"].reshape(-1, 6)])
        hand_cpn_b = env.transform_cpn_w2b(cbody, hand_cpn_w) if cbody else np.zeros((0, 6))
        groups = np.array([phy.finger_of_link(ln) for ln in cbody])
        n_own = len(g["hand_cbody"])
        away = q_grasp[:3] - (g["obj_cpn_w"][:, :3].mean(0) if n_own else com)
        away = away / max(np.linalg.norm(away), 1e-9)
        n_sets, n_sl, n_palm = 2, len(FREE_SLIDES_M), len(FREE_PALM)
        evals = []
        for k in range(n_candidates + 2):  # 0: the source grasp, 1: plain closing, then set x slide x palm x backoff
            radius, palm, extra, backoff = 0.0, 0, False, False
            q = q_grasp.copy()
            if k >= 1:
                q[7:] = g["hand_pregrasp_source"]  # the open hand, no contact
            if k >= 2:
                i = k - 2
                radius = FREE_SLIDES_M[i % n_sl]
                palm = (i // n_sl) % n_palm
                extra = bool((i // (n_sl * n_palm)) % n_sets) and len(g["extra_cbody"]) > 0
                backoff = bool(i % 2)
                q = perturb_palm(q, *FREE_PALM[palm], rng)
                if backoff:
                    q[:3] += FREE_BACKOFF_M * away
            env.reset_qpos(q)  # the mocap (loose weld) at the start pose, as gen_grasp
            env.set_obj_margin(cfg["cdist"])
            if k >= 1 and len(cbody):
                use = np.arange(len(cbody)) if extra else np.arange(n_own)
                targets = obj_cpn_w[use]
                if k >= 2:
                    targets = slide_finger_targets(env, info, targets, groups[use], radius, rng)
                spring_to(env, {"hand_cbody": [cbody[j] for j in use]}, targets, "realistic", hand_cpn_b[use])
            f = pose_filters(env, info, g, "realistic")
            ok = f["limit_ok"] and f["collision_ok"] and f["contact_ok"]
            ev = {"k": k, "radius": radius, "palm": palm, "extra": extra, "backoff": backoff, "ok": ok, "qpos": f["qpos"],
                  "filters": f}
            if ok:
                cs = sc.contact_set(env, info, sc.raw_contacts(env, info, CONTACT_THRE))
                ev |= cell_program(cs, com, cells, masses)
            evals.append(ev)
        valid = [e for e in evals if e["ok"]]
        best = max(valid, key=lambda e: (e["score"], e["margin"])) if valid else evals[0]
        out = {"row": g["row"], "ok": True, "mode": "free", "candidates": len(evals), "candidates_valid": len(valid),
               "init_ok": bool(evals[0]["ok"]), "init_cell_score": evals[0].get("score", np.nan),
               "close_ok": bool(evals[1]["ok"]), "close_cell_score": evals[1].get("score", np.nan),
               "init_self_penetration_m": max(0.0, -evals[0]["filters"]["min_hh_dist_m"]),
               "missing_links": len(g["missing_links"]), "shard_links": ";".join(g["shard_links"]),
               "extra_fingers": len(g["extra_cbody"])}
        out |= finish_choice(env, info, g, best, cells, masses, com)
        out["seconds"] = time.time() - t0
        return out
    except Exception:  # one grasp's failure is recorded, the batch continues
        return {"row": int(Path(path).stem.split("_")[1]), "ok": False, "error": traceback.format_exc(),
                "seconds": time.time() - t0}


def run_cells_one(param) -> dict:
    """The 3 x 3 cell objective: candidates that keep the grasp's contact links (its contact semantics): the init pose,
    the springs to its own targets, and the springs to targets slid along the surface by up to 3 / 6 / 10 mm; each
    candidate that passes the realistic filters is scored by ``cell_program``; the best (score, then margin) wins."""
    path, mode, cells, cell_masses, n_candidates, seed, _ = param
    t0 = time.time()
    try:
        g = np.load(path, allow_pickle=True).item()
        cfg = MODES["realistic"]
        env = sc.opt_env(g["obj_xml"], cfg["cdist"], cfg["hand_margin"])
        info = sc.HandInfo(env._model)
        com = np.asarray(g["ext_center"], np.float64)
        masses = cell_masses[g["object_key"]]
        rng = candidate_rng(1000, int(g["row"]), seed)
        evals = []
        for k in range(n_candidates + 2):  # candidate 0: init pose, 1: own targets, then slid targets
            env.reset_qpos(g["grasp_qpos"][0].astype(np.float64))
            env.set_obj_margin(cfg["cdist"])
            radius = 0.0 if k < 2 else CELL_RADII_M[(k - 2) % len(CELL_RADII_M)]
            if k >= 1:
                targets = g["obj_cpn_w"] if k == 1 else perturb_targets(env, info, g["obj_cpn_w"], radius, rng)
                spring_to(env, g, targets, "realistic")
            f = pose_filters(env, info, g, "realistic")
            ok = f["limit_ok"] and f["collision_ok"] and f["contact_ok"]
            ev = {"k": k, "radius": radius, "ok": ok, "qpos": f["qpos"], "filters": f}
            if ok:
                cs = sc.contact_set(env, info, sc.raw_contacts(env, info, CONTACT_THRE))
                ev |= cell_program(cs, com, cells, masses)
            evals.append(ev)
        valid = [e for e in evals if e["ok"]]
        best = max(valid, key=lambda e: (e["score"], e["margin"])) if valid else evals[0]
        env.reset_qpos(best["qpos"])
        env.set_obj_margin(cfg["cdist"])
        cs = sc.contact_set(env, info, sc.raw_contacts(env, info, CONTACT_THRE))
        if not best["ok"]:
            best |= cell_program(cs, com, cells, masses)
        tau, tau_cell, tau_source = cell_feedforward(cs, com, cells, masses, best)
        f_best = pose_filters(env, info, g, "realistic")
        tau_qp, qp_err = qp_feedforward(env, info, f_best["ho"], cs, com, tau)
        slots = contact_slots(env, info, g)
        pre, pre_t, pre_sep, pre_self_pen = pregrasp(env, info, best["qpos"], g)
        nan9 = np.full(len(cells), np.nan)
        e0, e1 = evals[0], evals[1]
        f = best["filters"]
        return {"row": g["row"], "ok": True, "mode": "cells", **pose_record(best["qpos"]),
                **{k: f[k] for k in ("limit_ok", "collision_ok", "contact_ok", "min_ho_dist_m", "min_hh_dist_m")},
                "accepted": bool(best["ok"]), "qp_ok": bool(best["ok"]), "orig_qp_ok": False,
                "cell_alpha": best["alpha"], "cell_held": best["held"], "cell_score": best["score"],
                "cell_margin": best["margin"], "chosen_candidate": best["k"], "chosen_radius_mm": 1e3 * best["radius"],
                "candidates_valid": len(valid), "candidates": len(evals),
                "init_ok": bool(e0["ok"]), "init_cell_alpha": e0.get("alpha", nan9), "init_cell_score": e0.get("score", np.nan),
                "spring_ok": bool(e1["ok"]), "spring_cell_alpha": e1.get("alpha", nan9),
                "spring_cell_score": e1.get("score", np.nan), "tau_cells": tau, "tau_cells_cell": tau_cell,
                "tau_cells_source": tau_source, "tau_qp": tau_qp, "tau_qp_err": qp_err, "pregrasp_rad": pre, "pregrasp_open_t": pre_t,
                "pregrasp_separation_m": pre_sep, "pregrasp_self_penetration_m": pre_self_pen,
                "self_penetration_m": max(0.0, -f["min_hh_dist_m"]),
                "init_self_penetration_m": max(0.0, -e0["filters"]["min_hh_dist_m"]), **slots, "seconds": time.time() - t0,
                "missing_links": len(g["missing_links"])}
    except Exception:  # one grasp's failure is recorded, the batch continues
        return {"row": int(Path(path).stem.split("_")[1]), "ok": False, "error": traceback.format_exc(),
                "seconds": time.time() - t0}


def run(args) -> None:
    global SPRING_STEP
    SPRING_STEP = args.spring_steps  # the closing's step cap (forked workers inherit it)
    paths = sorted(str(p) for p in args.init.glob("row_*.npy"))
    if args.rows is not None:
        paths = paths[:args.rows]
    t0 = time.time()
    if args.mode in ("cells", "free", "union", "evolve"):
        if args.cells is None:
            raise ValueError("--mode cells / free needs --cells (export_cells.py's grid)")
        grid = json.loads(args.cells.read_text())
        cell_masses = {Path(f).stem: o["mass_mid_kg"] for f, o in grid["objects"].items()}
        n_cand = {"cells": args.candidates, "free": FREE_CANDIDATES, "union": (CELL_CANDIDATES, FREE_CANDIDATES),
                  "evolve": (CELL_CANDIDATES, FREE_CANDIDATES)}[args.mode]
        params = [(p, args.mode, grid["cells"], cell_masses, n_cand, args.seed, not args.winner_only) for p in paths]
    else:
        params = [(p, args.mode) for p in paths]
    with multiprocessing.Pool(args.workers) as pool:
        res = list(pool.imap(run_one, params, chunksize=1))
    bad = [r for r in res if not r["ok"]]
    for r in bad[:5]:
        print(f"[run] row {r['row']} failed:\n{r['error']}")
    good = [r for r in res if r["ok"]]
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode in ("union", "evolve") and not args.winner_only:
        cand = [r.pop("candidate_rows") for r in good]
        np.savez_compressed(args.output / "candidates.npz", row=np.repeat([r["row"] for r in good], [len(c["alpha"]) for c in cand]),
                            **{k: np.concatenate([c[k] for c in cand]) for k in CANDIDATE_FIELDS}, seed=args.seed)
    keys = [k for k in good[0] if k not in ("ok", "mode")]
    arrays = {}
    for k in keys:
        vals = [r[k] for r in good]
        arrays[k] = np.asarray(vals) if not isinstance(vals[0], str) else np.asarray(vals, dtype=str)
    np.savez_compressed(args.output / "refined.npz", **arrays, mode=args.mode, seed=args.seed,
                        effort_bound=phy.EFFORT_BOUND_NM)
    wall = time.time() - t0
    summary = {"mode": args.mode, "seed": args.seed, "grasps": len(res), "errors": len(bad), "wall_s": round(wall, 1),
               "cpu_s": round(float(sum(r["seconds"] for r in res)), 1), "workers": args.workers}
    for k in ("limit_ok", "collision_ok", "contact_ok", "qp_ok", "accepted", "orig_qp_ok", "feasible_A", "feasible_N"):
        if k in arrays:
            summary[k] = float(np.mean(arrays[k]))
    for k in ("alpha_A", "alpha_N", "alpha_B"):
        if k in arrays:
            summary[f"{k}_p10_p50_p90"] = np.percentile(arrays[k], (10, 50, 90)).round(3).tolist()
    if args.mode == "cells":
        summary |= {"cell_score_mean": float(arrays["cell_score"].mean()),
                    "init_cell_score_mean_valid": float(np.nanmean(arrays["init_cell_score"])),
                    "init_ok": float(arrays["init_ok"].mean()), "spring_ok": float(arrays["spring_ok"].mean()),
                    "spring_cell_score_mean_valid": float(np.nanmean(arrays["spring_cell_score"])),
                    "cell_held_rate": arrays["cell_held"].mean(0).round(3).tolist(),
                    "chosen_candidate_hist": {"init": int((arrays["chosen_candidate"] == 0).sum()),
                                              "own_targets": int((arrays["chosen_candidate"] == 1).sum()),
                                              **{f"slid_{r:g}mm": int(((arrays["chosen_candidate"] >= 2)
                                                                       & (arrays["chosen_radius_mm"].round() == r)).sum())
                                                 for r in (3, 6, 10)}},
                    "candidates_valid_mean": float(arrays["candidates_valid"].mean())}
    if args.mode == "union":
        v2 = arrays["chosen_family"] == "v2"
        acc = arrays["accepted"]
        summary |= {
            "cell_score_mean": float(arrays["cell_score"].mean()),
            "cell_held_rate": arrays["cell_held"].mean(0).round(3).tolist(),
            "v1_best_cell_score_mean": float(np.nanmean(arrays["v1_best_score"])),
            "v1_best_cell_held_rate": np.nanmean(arrays["v1_best_held"], 0).round(3).tolist(),
            "chosen_v1": int((~v2 & acc).sum()), "chosen_v2": int((v2 & acc).sum()),
            "candidates_valid_mean": float(arrays["candidates_valid"].mean()),
            "rows_finger_set_changed": int(arrays["finger_set_changed"][acc].sum()),
            "rows_fingers_lost": int((arrays["fingers_lost"][acc] > 0).sum()),
            "rows_fingers_added": int((arrays["fingers_added"][acc] > 0).sum()),
            "rows_link_set_changed": int(((arrays["links_added"] + arrays["links_lost"])[acc] > 0).sum())}
    if args.mode == "free":
        moved = arrays["chosen_candidate"] >= 2
        acc = arrays["accepted"]
        summary |= {
            "cell_score_mean": float(arrays["cell_score"].mean()),
            "cell_held_rate": arrays["cell_held"].mean(0).round(3).tolist(),
            "candidates_valid_mean": float(arrays["candidates_valid"].mean()),
            "close_ok": float(arrays["close_ok"].mean()),
            "close_cell_score_mean_valid": float(np.nanmean(arrays["close_cell_score"])),
            "chosen": {"source_grasp": int((arrays["chosen_candidate"] == 0).sum()),
                       "plain_close": int((arrays["chosen_candidate"] == 1).sum()),
                       **{f"slide_{r * 1e3:g}mm": int((moved & np.isclose(arrays["chosen_radius_mm"], r * 1e3)).sum())
                          for r in FREE_SLIDES_M},
                       **{f"palm_{i}": int((moved & (arrays["chosen_palm_level"] == i)).sum()) for i in range(len(FREE_PALM))},
                       "extra_targets": int((moved & arrays["chosen_extra"]).sum()),
                       "backoff": int((moved & arrays["chosen_backoff"]).sum())},
            "rows_finger_set_changed": int(arrays["finger_set_changed"][acc].sum()),
            "rows_fingers_lost": int((arrays["fingers_lost"][acc] > 0).sum()),
            "rows_fingers_added": int((arrays["fingers_added"][acc] > 0).sum()),
            "rows_link_set_changed": int(((arrays["links_added"] + arrays["links_lost"])[acc] > 0).sum()),
            "contact_dev_mm_max_p50_p90": np.nanpercentile(arrays["contact_dev_mm_max"][acc], (50, 90)).round(2).tolist()}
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
    p.add_argument("--cells", type=Path, default=None, help="cells mode: the 3 x 3 grid (export_cells.py)")
    p.add_argument("--candidates", type=int, default=CELL_CANDIDATES, help="cells mode: slid-target candidates")
    p.add_argument("--spring-steps", type=int, default=SPRING_STEP, help="the spring closing's step cap (op/grasp.yaml: 20)")
    p.add_argument("--seed", type=int, default=0, help="another seed draws other candidates (cells, free, union, evolve)")
    p.add_argument("--winner-only", action="store_true", help="union, evolve: do not write candidates.npz (faster)")
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_init(args) if args.cmd == "init" else run(args)


if __name__ == "__main__":
    main()
