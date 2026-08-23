#!/usr/bin/env python3
"""Compare four sharded outputs with a validated single-GPU reference."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

try:
    from compare_admm_mesh_backends import count_nonfinite, output_metrics
except ModuleNotFoundError:  # Imported as benchmarks.compare_multigpu_outputs.
    from benchmarks.compare_admm_mesh_backends import count_nonfinite, output_metrics


ERROR_PATTERN = re.compile(
    r"Traceback|CUDA error|device-side|MuJoCo.*unstable", re.IGNORECASE
)


def require_compute_node() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("ERROR: comparison must run inside Slurm")
    if os.uname().nodename.split(".")[0] != "crane7":
        raise SystemExit("ERROR: H200 comparison must run on crane7")


def indexed_files(roots: list[Path], subdir: str) -> tuple[dict[Path, Path], list[str]]:
    index: dict[Path, Path] = {}
    duplicates = []
    for root in roots:
        directory = root / subdir
        if not directory.exists():
            continue
        for path in directory.rglob("*.npy"):
            relative = path.relative_to(directory)
            if relative in index:
                duplicates.append(relative.as_posix())
            else:
                index[relative] = path
    return index, sorted(duplicates)


def bitwise_equal(left: Any, right: Any) -> bool:
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return (
            left.dtype == right.dtype
            and left.shape == right.shape
            and left.tobytes() == right.tobytes()
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            bitwise_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, type(left)):
        return len(left) == len(right) and all(
            bitwise_equal(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right


def max_delta(left: Any, right: Any) -> float:
    left_array = np.asarray(left, dtype=np.float64)
    right_array = np.asarray(right, dtype=np.float64)
    if left_array.shape != right_array.shape:
        return float("inf")
    return float(np.max(np.abs(left_array - right_array), initial=0.0))


def metric_totals(artifact_roots: list[Path]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    query_per_input = []
    unstable = 0
    for root in artifact_roots:
        metrics = json.loads((root / "mesh-query-metrics.json").read_text())
        for key, value in metrics["counts"].items():
            counts[key] = counts.get(key, 0) + int(value)
        query_per_input.append(float(metrics["query_per_grasp"]))
        stdout = (root / "stdout.txt").read_text()
        unstable += len(ERROR_PATTERN.findall(stdout))
    return {
        "counts": counts,
        "queries_per_input_per_shard": query_per_input,
        "error_or_instability_log_match_count": unstable,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--candidate-run-root", required=True, type=Path)
    parser.add_argument("--reference-artifact-root", required=True, type=Path)
    parser.add_argument("--candidate-artifact-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--combined-index", type=Path)
    parser.add_argument("--shards", type=int, default=4, choices=[4])
    args = parser.parse_args()
    require_compute_node()

    manifest = json.loads(args.manifest.read_text())
    expected = {Path(entry["path"]) for entry in manifest["entries"]}
    candidate_roots = [args.candidate_run_root / f"gpu_{index}" for index in range(4)]
    artifact_roots = [args.candidate_artifact_root / f"gpu_{index}" for index in range(4)]

    candidate_init, init_duplicates = indexed_files(candidate_roots, "init_data")
    candidate_grasp, grasp_duplicates = indexed_files(candidate_roots, "grasp_data")
    candidate_eval, eval_duplicates = indexed_files(candidate_roots, "succ_grasp")
    reference_grasp = {
        relative: args.reference_root / "grasp_data" / relative
        for relative in expected
        if (args.reference_root / "grasp_data" / relative).is_file()
    }
    reference_eval = {
        relative
        for relative in expected
        if (args.reference_root / "succ_grasp" / relative).is_file()
    }

    reference_only = sorted(set(reference_grasp) - set(candidate_grasp))
    candidate_only = sorted(set(candidate_grasp) - set(reference_grasp))
    eval_reference_only = sorted(reference_eval - set(candidate_eval))
    eval_candidate_only = sorted(set(candidate_eval) - reference_eval)
    common = sorted(set(reference_grasp) & set(candidate_grasp))

    non_bitwise = []
    field_mismatches = []
    shape_mismatches = []
    qpos_max = 0.0
    contact_max = 0.0
    qp_max = 0.0
    reference_nonfinite = 0
    candidate_nonfinite = 0
    for relative in common:
        reference = np.load(reference_grasp[relative], allow_pickle=True).item()
        candidate = np.load(candidate_grasp[relative], allow_pickle=True).item()
        reference_nonfinite += count_nonfinite(reference)
        candidate_nonfinite += count_nonfinite(candidate)
        if reference.keys() != candidate.keys():
            field_mismatches.append(relative.as_posix())
        if not bitwise_equal(reference, candidate):
            non_bitwise.append(relative.as_posix())
        reference_qpos = np.asarray(reference["grasp_qpos"])
        candidate_qpos = np.asarray(candidate["grasp_qpos"])
        if reference_qpos.shape != candidate_qpos.shape:
            shape_mismatches.append(relative.as_posix())
        else:
            qpos_max = max(qpos_max, max_delta(reference_qpos, candidate_qpos))
        reference_contact = np.asarray(reference.get("ho_c", {}).get("pos", []))
        candidate_contact = np.asarray(candidate.get("ho_c", {}).get("pos", []))
        if reference_contact.shape != candidate_contact.shape:
            shape_mismatches.append(relative.as_posix())
        else:
            contact_max = max(
                contact_max, max_delta(reference_contact, candidate_contact)
            )
        reference_qp = output_metrics(reference)["qp_residual"]
        candidate_qp = output_metrics(candidate)["qp_residual"]
        if reference_qp is None or candidate_qp is None:
            if reference_qp != candidate_qp:
                shape_mismatches.append(relative.as_posix())
        else:
            qp_max = max(qp_max, abs(reference_qp - candidate_qp))

    candidate_metrics = metric_totals(artifact_roots)
    reference_metrics = metric_totals([args.reference_artifact_root])
    candidate_counts = candidate_metrics["counts"]
    reference_counts = reference_metrics["counts"]
    processed_missing = sorted(expected - set(candidate_init))
    processed_extra = sorted(set(candidate_init) - expected)
    exact = all(
        (
            not init_duplicates,
            not grasp_duplicates,
            not eval_duplicates,
            not processed_missing,
            not processed_extra,
            not reference_only,
            not candidate_only,
            not eval_reference_only,
            not eval_candidate_only,
            not non_bitwise,
            not field_mismatches,
            not shape_mismatches,
            qpos_max == 0,
            contact_max == 0,
            qp_max == 0,
            candidate_nonfinite == reference_nonfinite,
            candidate_counts.get("qp_failure_count", 0)
            == reference_counts.get("qp_failure_count", 0),
            candidate_counts.get("terminated_count", 0)
            == reference_counts.get("terminated_count", 0),
            candidate_metrics["error_or_instability_log_match_count"]
            == reference_metrics["error_or_instability_log_match_count"],
            all(value == 200 for value in candidate_metrics["queries_per_input_per_shard"]),
        )
    )
    report = {
        "schema_version": 1,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "manifest": args.manifest.as_posix(),
        "total_inputs": len(expected),
        "processed_input_count": len(candidate_init),
        "processed_duplicate_count": len(init_duplicates),
        "processed_missing_count": len(processed_missing),
        "processed_extra_count": len(processed_extra),
        "reference_grasp_count": len(reference_grasp),
        "candidate_grasp_count": len(candidate_grasp),
        "grasp_duplicate_count": len(grasp_duplicates),
        "success_flag_changed_count": len(reference_only) + len(candidate_only),
        "reference_eval_count": len(reference_eval),
        "candidate_eval_count": len(candidate_eval),
        "eval_duplicate_count": len(eval_duplicates),
        "eval_success_flag_changed_count": len(eval_reference_only) + len(eval_candidate_only),
        "common_grasp_count": len(common),
        "non_bitwise_identical_output_count": len(non_bitwise),
        "output_field_mismatch_count": len(field_mismatches),
        "output_shape_mismatch_count": len(set(shape_mismatches)),
        "qpos_max_abs_difference": qpos_max,
        "contact_max_abs_difference_m": contact_max,
        "qp_residual_max_abs_difference": qp_max,
        "reference_nonfinite_count": reference_nonfinite,
        "candidate_nonfinite_count": candidate_nonfinite,
        "reference_termination_count": reference_counts.get("terminated_count", 0),
        "candidate_termination_count": candidate_counts.get("terminated_count", 0),
        "reference_qp_failure_count": reference_counts.get("qp_failure_count", 0),
        "candidate_qp_failure_count": candidate_counts.get("qp_failure_count", 0),
        "reference_error_or_instability_log_match_count": reference_metrics[
            "error_or_instability_log_match_count"
        ],
        "candidate_error_or_instability_log_match_count": candidate_metrics[
            "error_or_instability_log_match_count"
        ],
        "candidate_queries_per_input_per_shard": candidate_metrics[
            "queries_per_input_per_shard"
        ],
        "candidate_query_count": candidate_counts.get("query_count", 0),
        "bitwise_correct": exact,
        "details": {
            "processed_duplicates": init_duplicates,
            "processed_missing": [path.as_posix() for path in processed_missing],
            "processed_extra": [path.as_posix() for path in processed_extra],
            "reference_only_grasps": [path.as_posix() for path in reference_only],
            "candidate_only_grasps": [path.as_posix() for path in candidate_only],
            "reference_only_eval": [path.as_posix() for path in eval_reference_only],
            "candidate_only_eval": [path.as_posix() for path in eval_candidate_only],
            "non_bitwise_outputs": non_bitwise,
            "field_mismatches": field_mismatches,
            "shape_mismatches": sorted(set(shape_mismatches)),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.combined_index:
        index_entries = []
        for relative in sorted(expected):
            init_path = candidate_init.get(relative)
            if init_path is None:
                continue
            shard_name = init_path.relative_to(args.candidate_run_root).parts[0]
            index_entries.append(
                {
                    "path": relative.as_posix(),
                    "shard": shard_name,
                    "init_path": init_path.as_posix(),
                    "grasp_path": (
                        candidate_grasp[relative].as_posix()
                        if relative in candidate_grasp
                        else None
                    ),
                    "eval_path": (
                        candidate_eval[relative].as_posix()
                        if relative in candidate_eval
                        else None
                    ),
                }
            )
        index = {
            "schema_version": 1,
            "run_root": args.candidate_run_root.as_posix(),
            "entry_count": len(index_entries),
            "note": "Index only; no result file was copied or moved.",
            "entries": index_entries,
        }
        args.combined_index.parent.mkdir(parents=True, exist_ok=True)
        args.combined_index.write_text(json.dumps(index, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not exact:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
