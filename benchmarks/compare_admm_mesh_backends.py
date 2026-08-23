#!/usr/bin/env python3
"""Compare fixed-manifest ADMM outputs from two object mesh-query backends."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

try:
    from stage_fixed_manifest import balanced_prefix
except ModuleNotFoundError:  # Imported as benchmarks.compare_admm_mesh_backends.
    from benchmarks.stage_fixed_manifest import balanced_prefix


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values),
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": float(array.max()),
    }


def count_nonfinite(value: Any) -> int:
    if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number):
        return int((~np.isfinite(value)).sum())
    if isinstance(value, dict):
        return sum(count_nonfinite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(count_nonfinite(item) for item in value)
    return 0


def qp_residual(data: dict) -> float | None:
    contacts = data.get("ho_c", {})
    wrench = np.asarray(contacts.get("wrench", []), dtype=np.float64)
    if wrench.size == 0:
        return None
    external = np.asarray(data["ext_wrench"], dtype=np.float64)
    return float(np.linalg.norm(wrench.reshape(-1, 6).sum(axis=0) / 10 + external))


def output_metrics(data: dict) -> dict[str, Any]:
    contacts = data.get("ho_c", {})
    distance = np.asarray(contacts.get("dist", []), dtype=np.float64)
    return {
        "qpos": np.asarray(data["grasp_qpos"], dtype=np.float64),
        "contact_points": np.asarray(contacts.get("pos", []), dtype=np.float64),
        "contact_normals": np.asarray(contacts.get("normal", []), dtype=np.float64),
        "contact_distance": distance,
        "contact_bodies": list(contacts.get("bn1", [])),
        "qp_residual": qp_residual(data),
    }


def array_delta(left: np.ndarray, right: np.ndarray) -> tuple[float | None, float | None]:
    if left.shape != right.shape:
        return None, None
    delta = left - right
    return float(np.linalg.norm(delta)), float(np.max(np.abs(delta), initial=0.0))


def success_by_group(paths: set[Path], expected: list[Path], index: int) -> dict[str, dict]:
    totals = Counter(path.parts[index] for path in expected)
    successes = Counter(path.parts[index] for path in paths)
    return {
        key: {
            "inputs": totals[key],
            "successes": successes[key],
            "success_rate": successes[key] / totals[key],
        }
        for key in sorted(totals)
    }


def load_worker_metrics(path: Path | None) -> dict:
    return json.loads(path.read_text()) if path else {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--baseline-root", required=True, type=Path)
    parser.add_argument("--candidate-root", required=True, type=Path)
    parser.add_argument("--baseline-eval-root", type=Path)
    parser.add_argument("--candidate-eval-root", type=Path)
    parser.add_argument("--baseline-metrics", type=Path)
    parser.add_argument("--candidate-metrics", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mismatch-csv", required=True, type=Path)
    parser.add_argument("--mismatch-manifest", required=True, type=Path)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("ERROR: comparison must run inside Slurm")

    manifest = json.loads(args.manifest.read_text())
    entries = balanced_prefix(manifest["entries"], args.limit)
    expected = [Path(entry["path"]) for entry in entries]
    baseline_success = {path for path in expected if (args.baseline_root / path).is_file()}
    candidate_success = {path for path in expected if (args.candidate_root / path).is_file()}
    baseline_only = baseline_success - candidate_success
    candidate_only = candidate_success - baseline_success
    common = sorted(baseline_success & candidate_success)

    qpos_l2, qpos_max = [], []
    contact_l2, contact_max = [], []
    baseline_penetration, candidate_penetration = [], []
    baseline_contact_distance, candidate_contact_distance = [], []
    baseline_qp_residual, candidate_qp_residual = [], []
    qp_residual_delta = []
    mismatch_rows = []
    nonfinite_baseline = 0
    nonfinite_candidate = 0
    key_mismatches = 0

    for relative in expected:
        baseline_flag = relative in baseline_success
        candidate_flag = relative in candidate_success
        if baseline_flag != candidate_flag:
            mismatch_rows.append(
                {
                    "path": relative.as_posix(),
                    "classification": "B" if baseline_flag else "C",
                    "baseline_success": baseline_flag,
                    "candidate_success": candidate_flag,
                    "qpos_l2": "",
                    "qpos_max_abs": "",
                    "contact_point_l2": "",
                    "contact_point_max_abs": "",
                    "qp_residual_baseline": "",
                    "qp_residual_candidate": "",
                    "contact_path_changed": "",
                    "review_status": "REVIEW_REQUIRED",
                }
            )

    for relative in common:
        baseline = np.load(args.baseline_root / relative, allow_pickle=True).item()
        candidate = np.load(args.candidate_root / relative, allow_pickle=True).item()
        nonfinite_baseline += count_nonfinite(baseline)
        nonfinite_candidate += count_nonfinite(candidate)
        key_mismatches += int(baseline.keys() != candidate.keys())
        bm, cm = output_metrics(baseline), output_metrics(candidate)
        q_l2, q_max = array_delta(bm["qpos"], cm["qpos"])
        c_l2, c_max = array_delta(bm["contact_points"], cm["contact_points"])
        if q_l2 is not None:
            qpos_l2.append(q_l2)
            qpos_max.append(q_max)
        if c_l2 is not None:
            contact_l2.append(c_l2)
            contact_max.append(c_max)
        baseline_contact_distance.extend(np.abs(bm["contact_distance"]).tolist())
        candidate_contact_distance.extend(np.abs(cm["contact_distance"]).tolist())
        baseline_penetration.extend(np.maximum(-bm["contact_distance"], 0).tolist())
        candidate_penetration.extend(np.maximum(-cm["contact_distance"], 0).tolist())
        if bm["qp_residual"] is not None:
            baseline_qp_residual.append(bm["qp_residual"])
        if cm["qp_residual"] is not None:
            candidate_qp_residual.append(cm["qp_residual"])
        if bm["qp_residual"] is not None and cm["qp_residual"] is not None:
            qp_residual_delta.append(abs(bm["qp_residual"] - cm["qp_residual"]))
        contact_path_changed = (
            bm["contact_bodies"] != cm["contact_bodies"]
            or c_l2 is None
            or (c_max is not None and c_max > 1.0e-6)
        )
        qp_changed = (
            bm["qp_residual"] is None
            or cm["qp_residual"] is None
            or abs(bm["qp_residual"] - cm["qp_residual"]) > 1.0e-8
        )
        if q_max is not None and q_max > 0:
            classification = "F" if contact_path_changed else ("E" if qp_changed else "A")
            mismatch_rows.append(
                {
                    "path": relative.as_posix(),
                    "classification": classification,
                    "baseline_success": True,
                    "candidate_success": True,
                    "qpos_l2": q_l2,
                    "qpos_max_abs": q_max,
                    "contact_point_l2": c_l2,
                    "contact_point_max_abs": c_max,
                    "qp_residual_baseline": bm["qp_residual"],
                    "qp_residual_candidate": cm["qp_residual"],
                    "contact_path_changed": contact_path_changed,
                    "review_status": "REVIEW_REQUIRED",
                }
            )

    total = len(expected)
    baseline_eval = set()
    candidate_eval = set()
    if args.baseline_eval_root and args.candidate_eval_root:
        baseline_eval = {path for path in expected if (args.baseline_eval_root / path).is_file()}
        candidate_eval = {path for path in expected if (args.candidate_eval_root / path).is_file()}

    report = {
        "schema_version": 1,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "total_inputs": total,
        "baseline_success_count": len(baseline_success),
        "candidate_success_count": len(candidate_success),
        "success_flag_agreement": 1 - (len(baseline_only) + len(candidate_only)) / total,
        "success_rate_difference_percentage_points": 100
        * (len(candidate_success) - len(baseline_success))
        / total,
        "baseline_eval_success_count": len(baseline_eval) if args.baseline_eval_root else None,
        "candidate_eval_success_count": len(candidate_eval) if args.candidate_eval_root else None,
        "eval_success_flag_agreement": (
            1 - len(baseline_eval ^ candidate_eval) / total if args.baseline_eval_root else None
        ),
        "baseline_only_count": len(baseline_only),
        "candidate_only_count": len(candidate_only),
        "common_success_count": len(common),
        "qpos_l2": distribution(qpos_l2),
        "qpos_max_abs": distribution(qpos_max),
        "contact_point_l2": distribution(contact_l2),
        "contact_point_max_abs": distribution(contact_max),
        "penetration_baseline": distribution(baseline_penetration),
        "penetration_candidate": distribution(candidate_penetration),
        "contact_distance_baseline": distribution(baseline_contact_distance),
        "contact_distance_candidate": distribution(candidate_contact_distance),
        "qp_residual_baseline": distribution(baseline_qp_residual),
        "qp_residual_candidate": distribution(candidate_qp_residual),
        "qp_residual_absolute_delta": distribution(qp_residual_delta),
        "nonfinite_baseline": nonfinite_baseline,
        "nonfinite_candidate": nonfinite_candidate,
        "key_mismatch_count": key_mismatches,
        "mismatch_count": len(mismatch_rows),
        "classification_counts": dict(
            Counter(row["classification"] for row in mismatch_rows)
        ),
        "success_by_template_baseline": success_by_group(baseline_success, expected, 0),
        "success_by_template_candidate": success_by_group(candidate_success, expected, 0),
        "success_by_object_baseline": success_by_group(baseline_success, expected, 1),
        "success_by_object_candidate": success_by_group(candidate_success, expected, 1),
        "baseline_runtime_metrics": load_worker_metrics(args.baseline_metrics),
        "candidate_runtime_metrics": load_worker_metrics(args.candidate_metrics),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    args.mismatch_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.mismatch_csv.open("w", newline="") as stream:
        fields = (
            list(mismatch_rows[0])
            if mismatch_rows
            else ["path", "classification"]
        )
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(mismatch_rows)
    mismatch_paths = {row["path"] for row in mismatch_rows}
    mismatch_manifest = {
        "schema_version": 1,
        "source_manifest": args.manifest.as_posix(),
        "selected_files": len(mismatch_paths),
        "entries": [entry for entry in entries if entry["path"] in mismatch_paths],
    }
    args.mismatch_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.mismatch_manifest.write_text(json.dumps(mismatch_manifest, indent=2) + "\n")
    compact = {
        key: value
        for key, value in report.items()
        if not key.startswith("success_by_")
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
