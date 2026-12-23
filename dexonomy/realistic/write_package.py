"""Write the re-optimised grasps in the format of their source grasps, for the table builders of the training.

Same rows, row order and objects as the source package; every row-aligned array finite. A row whose optimisation
found no candidate passing the realistic filters (``dexo_success`` False) keeps the source grasp. Replaced per row:
palm pose, ``hand_qpos_grasp_rad`` (the optimised contact hand), ``hand_qpos_pregrasp_rad`` (each finger opened ~1 mm
from the contact hand), ``squeeze_joint_torque_nm`` (the feed-forward direction of the same optimisation) and the
contact CSR (one entry per source contact link at the optimised contact hand; normal out of the object towards the
hand). The source values stay as ``*_prev``; the 3 x 3 cell statistics as ``dexo_*``.

    python -m dexonomy.realistic.write_package --source SOURCE --refined OUT/refined/refined.npz \
        --cells full/cells.json --training-physics assets/hand/sharpa_hifi/training_physics --output package/<name>
"""

from __future__ import annotations

import argparse
import datetime
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

REPLACED = ("palm_position_object_m", "palm_quaternion_object_xyzw", "hand_qpos_grasp_rad", "hand_qpos_pregrasp_rad",
            "squeeze_joint_torque_nm")
CONTACT = ("contact_offset", "contact_link", "contact_point_object_m", "contact_normal_object")
OBJECT_ARRAYS = ("object_name", "points", "rest_quat_xyzw", "rest_height", "object_mass_kg")
ROW_COPIED = ("object_index", "obj_scale", "done", "joint_names")
STALE = ("palm_shift_mm", "hand_qpos_grasp_oldhand_rad", "palm_shift_oldhand_mm", "grasp_contact_force_n",
         "grasp_applied_torque_nm", "grasp_command_rad", "grasp_min_separation_m", "grasp_pad_contact_force_n",
         "grasp_contact_present")  # measured on the source grasp: kept as *_prev


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--refined", type=Path, required=True)
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument("--training-physics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--refine-args", default="", help="the refine run's options, recorded in meta.dexo")
    parser.add_argument("--ff-field", choices=("tau_qp", "tau_cells"), default="tau_qp",
                        help="the feed-forward direction: tau_qp (all-contact QP at the new contacts, scaled to the cells' "
                             "need) or tau_cells (the least squeeze of the most demanding held cell)")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists: never overwritten")
    src = dict(np.load(args.source / "shard_000.npz", allow_pickle=False))
    meta = json.loads((args.source / "meta.json").read_text())
    rf = dict(np.load(args.refined, allow_pickle=False))
    if str(rf["mode"]) == "evolve":  # its last round's choice (e<round>_*), under the names of the other modes
        last = max(k[:3] for k in rf if k.startswith("e") and k[1].isdigit())
        rf |= {k[3:]: v for k, v in rf.items() if k.startswith(last)}
        rf["chosen_family"] = np.array(["", "v1", "v2", "evo"])[rf["chosen_family"]]
    N = len(src["object_index"])
    rows = rf["row"]
    if len(np.unique(rows)) != len(rows) or rows.min() < 0 or rows.max() >= N:
        raise ValueError("the refined rows must be distinct source rows")
    n = len(rows)
    for k, v in list(rf.items()):  # rows the refine lost to an error: not optimised (dexo_success False)
        if k != "row" and v.ndim >= 1 and len(v) == n:
            full = np.zeros((N,) + v.shape[1:], v.dtype)
            if v.dtype.kind == "f":
                full[:] = np.nan
            elif v.dtype.kind in "iu":
                full[:] = -1
            full[rows] = v
            rf[k] = full
    rf["row"] = np.arange(N)
    print(f"refined rows {n} of {N}")
    from dexonomy.realistic import physics as phy

    if tuple(str(n) for n in src["joint_names"]) != phy.JOINT_NAMES:
        raise ValueError("the source's joint order differs from the refine's")
    ok = rf["accepted"].astype(bool)

    out = {k: src[k] for k in OBJECT_ARRAYS + ROW_COPIED}
    for k in REPLACED + CONTACT + STALE:
        out[f"{k}_prev"] = src[k]
    new = {"palm_position_object_m": rf["palm_position_object_m"], "palm_quaternion_object_xyzw": rf["palm_quaternion_object_xyzw"],
           "hand_qpos_grasp_rad": rf["hand_rad"], "hand_qpos_pregrasp_rad": rf["pregrasp_rad"],
           "squeeze_joint_torque_nm": rf["tau_cells"]}
    for k, v in new.items():
        out[k] = np.where(ok.reshape(-1, *([1] * (v.ndim - 1))), v, src[k]).astype(np.float32)
    # the feed-forward: the optimisation's where it holds at least one cell, else the source torque
    ff_optimised = ok & rf["cell_held"].any(1) & (rf["tau_cells_source"] == "min_ff")
    if args.ff_field == "tau_qp":
        ff_optimised &= np.abs(rf["tau_qp"]).max(1) > 0
    out["squeeze_joint_torque_nm"] = np.where(ff_optimised[:, None], rf[args.ff_field],
                                              src["squeeze_joint_torque_nm"]).astype(np.float32)
    out["dexo_ff_optimised"] = ff_optimised
    q = out["palm_quaternion_object_xyzw"]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    out["palm_quaternion_object_xyzw"] = (q * np.where(q[:, 3:] < 0, -1.0, 1.0)).astype(np.float32)

    # the candidate family per row: 1 v1 (source fingers kept), 2 v2 (Dexonomy-native freedom), 3 an evolved child,
    # 0 not optimised
    if "chosen_family" in rf:
        fam = np.select([rf["chosen_family"] == "v2", rf["chosen_family"] == "evo"], [2, 3], 1)
        family = np.where(ok, fam, 0).astype(np.int8)
    else:
        family = np.where(ok, 1, 0).astype(np.int8)
    # contact CSR: optimised rows from the refined link slots (ascending link index), others the source entries
    offset, link, point, normal, dist = [0], [], [], [], []
    so = src["contact_offset"]
    for r in range(N):  # rows of the package (an offline writer)
        if ok[r]:
            slots = np.flatnonzero(rf["contact_slot_used"][r])
            link += slots.tolist()
            point += rf["contact_slot_point_m"][r, slots].tolist()
            normal += rf["contact_slot_normal_out"][r, slots].tolist()
            dist += rf["contact_slot_dist_m"][r, slots].tolist()
            # a source link with no hand-object pair within 20 mm at the new pose (the hi-fi hand's link sits farther
            # than the source hand's): its source entries, so contact_link stays complete
            sl = slice(so[r], so[r + 1])
            # (a v2-family row of the union keeps its new contact set: the links actually in contact)
            keep = ~np.isin(src["contact_link"][sl], slots) & (family[r] == 1)
            link += src["contact_link"][sl][keep].tolist()
            point += src["contact_point_object_m"][sl][keep].tolist()
            normal += src["contact_normal_object"][sl][keep].tolist()
            dist += [float("nan")] * int(keep.sum())
        else:
            sl = slice(so[r], so[r + 1])
            link += src["contact_link"][sl].tolist()
            point += src["contact_point_object_m"][sl].tolist()
            normal += src["contact_normal_object"][sl].tolist()
            dist += [float("nan")] * (so[r + 1] - so[r])
        offset.append(len(link))
    out["contact_offset"] = np.asarray(offset, np.int32)
    out["contact_link"] = np.asarray(link, np.uint8)
    out["contact_point_object_m"] = np.asarray(point, np.float32).reshape(-1, 3)
    out["contact_normal_object"] = np.asarray(normal, np.float32).reshape(-1, 3)
    dist = np.asarray(dist, np.float32)
    out["dexo_contact_dist_m"] = np.where(np.isfinite(dist), dist, -1.0).astype(np.float32)  # -1: a source entry

    cells = json.loads(args.cells.read_text())

    def stat(v, dtype, none=-1):
        """A dexo_* statistic of the optimised rows; `none` where a row is not optimised (or the value is undefined)."""
        v = np.asarray(v, np.float64)
        v = np.where(ok.reshape(-1, *([1] * (v.ndim - 1))) & np.isfinite(v), v, none)
        return v.astype(dtype)

    out["dexo_success"] = ok
    out["dexo_family"] = family
    for k in ("fingers_lost", "fingers_added"):  # how far the grasp moved (union / free runs)
        if k in rf:
            out[f"dexo_{k}"] = stat(rf[k], np.int8)
    if "contact_dev_mm_max" in rf:
        out["dexo_contact_dev_mm_max"] = stat(rf["contact_dev_mm_max"], np.float32)
    out["dexo_cell_alpha"] = stat(rf["cell_alpha"], np.float32)
    out["dexo_cell_held"] = ok[:, None] & rf["cell_held"].astype(bool)
    out["dexo_cell_score"] = stat(rf["cell_score"], np.float32)
    out["dexo_cell_margin"] = stat(rf["cell_margin"], np.float32)
    out["dexo_cell_probability"] = np.asarray([c["probability"] for c in cells["cells"]], np.float32)
    out["dexo_init_cell_score"] = stat(rf["init_cell_score"], np.float32)
    out["dexo_candidate"] = stat(rf["chosen_candidate"], np.int16)
    out["dexo_target_radius_mm"] = stat(rf["chosen_radius_mm"], np.float32)
    out["dexo_ff_cell"] = stat(np.where(ff_optimised, rf["tau_cells_cell"], -1), np.int16)
    out["dexo_pregrasp_open_t"] = stat(rf["pregrasp_open_t"], np.float32)
    out["dexo_pregrasp_separation_m"] = stat(rf["pregrasp_separation_m"], np.float32)
    # hand self-penetration (finger-finger, finger-palm; hi-fi hulls) of the stored grasp: optimised rows at the
    # optimised hand, the others at the source grasp (the refine's init pose); the pregrasp's likewise (-1: not measured)
    out["dexo_self_penetration_m"] = np.nan_to_num(np.where(ok, rf["self_penetration_m"], rf["init_self_penetration_m"]),
                                                   nan=-1.0).astype(np.float32)
    out["dexo_pregrasp_self_penetration_m"] = stat(rf["pregrasp_self_penetration_m"], np.float32)
    dp = out["palm_position_object_m"] - src["palm_position_object_m"]
    out["dexo_palm_shift_mm"] = (1e3 * np.linalg.norm(dp, axis=1)).astype(np.float32)
    dot = np.abs((out["palm_quaternion_object_xyzw"] * src["palm_quaternion_object_xyzw"]).sum(1)).clip(0, 1)
    out["dexo_palm_turn_deg"] = np.degrees(2 * np.arccos(dot)).astype(np.float32)
    out["dexo_finger_change_rad_max"] = np.abs(out["hand_qpos_grasp_rad"] - src["hand_qpos_grasp_rad"]).max(1).astype(np.float32)

    # checks: rows, objects, finiteness of every row-aligned float array
    for k in OBJECT_ARRAYS + ROW_COPIED:  # copied verbatim (rest_* keep the source's NaN padding of the per-object rests)
        if not np.array_equal(out[k], src[k], equal_nan=out[k].dtype.kind == "f"):
            raise RuntimeError(f"{k} differs from the source")
    for k, v in out.items():
        if k not in OBJECT_ARRAYS and v.dtype.kind == "f" and not np.isfinite(v).all():
            raise RuntimeError(f"{k} has non-finite values")
    if len(out["contact_offset"]) != N + 1 or out["contact_offset"][-1] != len(out["contact_link"]):
        raise RuntimeError("contact CSR")

    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / "shard_000.npz", **out)
    for name in ("entries.csv", "grasps.csv"):
        shutil.copy2(args.source / name, args.output / name)
    repo = Path(__file__).resolve().parents[2]
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    physics = {n: json.loads((args.training_physics / f"{n}.json").read_text()) for n in ("config", "torsion")}
    meta |= {
        "dataset_name": args.output.name, "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "schema_version": 2, "training_target_field": "hand_qpos_grasp_rad",
        "source_package": {"path": str(args.source), "dataset_name": meta.get("dataset_name")},
        "contacts": "contact_*: the hand-object contacts of the stored contact hand (hand_qpos_grasp_rad at the stored palm "
                    "pose), one row per contact link (dexo_family 1: the links in contact within 2 mm plus every source "
                    "contact link; dexo_family 2 / 3: the links in contact within 2 mm, the new contact set; right_thumb_MCP_VL "
                    "is recorded as right_thumb_MC): the closest hand-object "
                    "point pair of that link (hand collision geoms of the Sharpa hi-fi hand vs the object's convex pieces), "
                    "the point on the object surface (object frame, scaled), the normal out of the object towards the hand; "
                    "dexo_contact_dist_m its signed distance (-1: a source entry: a dexo_success False row, or a source link "
                    "with no hand-object pair within 20 mm at the new pose).",
        "squeeze": ("squeeze_joint_torque_nm: the feed-forward direction of the same optimisation at the stored contact hand, "
                    + ("Dexonomy's force-closure QP (every contact's normal pressure <= 1, their sum >= 1, net wrench 0) on "
                       "the grasp's contacts with the training friction (the smallest pair mu, no torsion), J^T f, scaled so "
                       "its largest |tau_j / E_j| equals that of the least squeeze holding the most demanding held 3 x 3 cell "
                       "(dexo_ff_cell)" if args.ff_field == "tau_qp" else
                       "the least squeeze (sum of (tau_j / E_j)^2) that holds the object in its most demanding held 3 x 3 cell "
                       "(dexo_ff_cell)")
                    + ", clamped to E_j (dexo_ff_optimised True); the source package's upstream torque where dexo_success is "
                      "False or no cell is held (dexo_ff_optimised False). The training scales it by a ladder rung."),
        "pose_naming": "hand_qpos_grasp_rad: the optimised contact hand (closes to contact, penetration <= 0.3 mm); "
                       "hand_qpos_pregrasp_rad: every finger opened from it along the source (pregrasp - grasp) offset until "
                       "it is ~1 mm from the object (dexo_pregrasp_open_t, dexo_pregrasp_separation_m).",
        "dexo": {"rule": "Dexonomy grasp stage with the training's contact physics: per grasp 26 candidates keeping its "
                         "contact links (init pose, the springs to its own contact targets, the springs to targets slid "
                         "3 / 6 / 10 mm along the surface); the best by the probability-weighted number of the 3 x 3 cells "
                         "(start filter grid at the cells' middles) in which the full gravity wrench (force and moment about "
                         "the COM, six directions) is held with joint torques inside E_j; tie-break the margin",
                 "cells": {k: cells[k] for k in ("cells", "rule", "source", "friction_bin_probability", "g_mid", "mass_u_mid")},
                 "physics": {"config_source": physics["config"]["source"], "torsion_source": physics["torsion"]["source"],
                             "pair_mu": physics["config"]["pair_mu"], "torsion": {k: physics["torsion"][k] for k in
                                                                                  ("rule", "gain", "exponent", "r_min", "r_max")},
                             "pad_ke": physics["config"]["pad_ke"], "solver": physics["config"]["solver"]},
                 "dexonomy_commit": commit, "refine_args": args.refine_args, "success_rows": int(ok.sum()),
                 "family_rows": {"v1": int((family == 1).sum()), "v2": int((family == 2).sum()),
                                 "evolved": int((family == 3).sum())},
                 "ff_optimised_rows": int(ff_optimised.sum()), "ff_field": args.ff_field,
                 "ff_rule": "no held cell or dexo_success False: the source torque",
                 "cell_score_mean_success_rows": float(out["dexo_cell_score"][ok].mean()) if ok.any() else None,
                 "cell_held_rate_success_rows": out["dexo_cell_held"][ok].mean(0).round(4).tolist() if ok.any() else None},
    }
    if "label_gap_check" in meta:  # measured on the source grasp
        meta["label_gap_check_prev"] = meta.pop("label_gap_check")
    meta["extra_fields"] = dict(meta.get("extra_fields", {})) | {
        "dexo_*": "the 3 x 3 cell optimisation's statistics (meta dexo); -1 where a row is not optimised", "*_prev": "the source package's values"}
    (args.output / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({"rows": N, "success": int(ok.sum()), "contacts": int(len(out["contact_link"])),
                      "cell_score_mean_success_rows": meta["dexo"]["cell_score_mean_success_rows"]}))


if __name__ == "__main__":
    main()
