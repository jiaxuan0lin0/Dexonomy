#!/usr/bin/env python3
"""Compare success flags and numeric outputs for a fixed grasp manifest."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def require_slurm() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("ERROR: benchmark must run inside a Slurm allocation")


def percentile_summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None, "p99": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--baseline-root", required=True, type=Path)
    parser.add_argument("--candidate-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    require_slurm()
    manifest = json.loads(args.manifest.read_text())
    expected = [Path(entry["path"]) for entry in manifest["entries"]]
    baseline_success = {path for path in expected if (args.baseline_root / path).is_file()}
    candidate_success = {
        path for path in expected if (args.candidate_root / path).is_file()
    }
    common = sorted(baseline_success & candidate_success)
    baseline_only = sorted(baseline_success - candidate_success)
    candidate_only = sorted(candidate_success - baseline_success)

    qpos_l2: list[float] = []
    qpos_max_abs: list[float] = []
    nonfinite_baseline = 0
    nonfinite_candidate = 0
    key_mismatches: list[str] = []
    shape_mismatches: list[str] = []
    for relative in common:
        baseline = np.load(args.baseline_root / relative, allow_pickle=True).item()
        candidate = np.load(args.candidate_root / relative, allow_pickle=True).item()
        nonfinite_baseline += count_nonfinite(baseline)
        nonfinite_candidate += count_nonfinite(candidate)
        if baseline.keys() != candidate.keys():
            key_mismatches.append(relative.as_posix())
        baseline_qpos = np.asarray(baseline["grasp_qpos"], dtype=np.float64)
        candidate_qpos = np.asarray(candidate["grasp_qpos"], dtype=np.float64)
        if baseline_qpos.shape != candidate_qpos.shape:
            shape_mismatches.append(relative.as_posix())
            continue
        delta = baseline_qpos - candidate_qpos
        qpos_l2.append(float(np.linalg.norm(delta)))
        qpos_max_abs.append(float(np.max(np.abs(delta))))

    total = len(expected)
    report = {
        "schema_version": 1,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "manifest": args.manifest.as_posix(),
        "total_inputs": total,
        "baseline_success": len(baseline_success),
        "candidate_success": len(candidate_success),
        "baseline_success_rate": len(baseline_success) / total,
        "candidate_success_rate": len(candidate_success) / total,
        "success_rate_difference_percentage_points": 100
        * (len(candidate_success) - len(baseline_success))
        / total,
        "success_flag_agreement": 1
        - (len(baseline_only) + len(candidate_only)) / total,
        "baseline_only": [path.as_posix() for path in baseline_only],
        "candidate_only": [path.as_posix() for path in candidate_only],
        "common_successes": len(common),
        "qpos_l2": percentile_summary(qpos_l2),
        "qpos_max_abs": percentile_summary(qpos_max_abs),
        "nonfinite_baseline": nonfinite_baseline,
        "nonfinite_candidate": nonfinite_candidate,
        "key_mismatch_count": len(key_mismatches),
        "key_mismatches": key_mismatches,
        "qpos_shape_mismatch_count": len(shape_mismatches),
        "qpos_shape_mismatches": shape_mismatches,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
