#!/usr/bin/env python3
"""Build the Stage-1 10k mesh-query validation JSON and mismatch CSV."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from compare_admm_mesh_backends import count_nonfinite, output_metrics
from summarize_h200_baseline import parse_mpstat, parse_time
from dexonomy.util.file_util import load_scene_cfg


ERROR_PATTERN = re.compile(
    r"Traceback|CUDA error|device-side|\bNaN\b|\bInf\b|MuJoCo.*unstable",
    re.IGNORECASE,
)


def key_values(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key] = value
    return result


def path_set(root: Path, expected: list[Path]) -> set[Path]:
    return {relative for relative in expected if (root / relative).is_file()}


def dmon_details(path: Path) -> dict[str, Any]:
    rows = [
        line.split()
        for line in path.read_text().splitlines()
        if line and not line.startswith("#")
    ]
    sm = np.asarray([float(row[4]) for row in rows])
    fb = np.asarray([float(row[14]) for row in rows])
    active = fb > 100
    active_fb = fb[active]
    midpoint = len(active_fb) // 2
    quarter = len(active_fb) // 4
    third = active_fb[midpoint : midpoint + quarter]
    fourth = active_fb[midpoint + quarter :]
    return {
        "sample_count": len(rows),
        "sample_interval_seconds": 2,
        "active_gpu_sm_percent_mean": float(sm[active].mean()),
        "gpu_sm_percent_max": float(sm.max()),
        "gpu_fb_mib_max": float(fb.max()),
        "late_third_quarter_fb_mib_median": float(np.median(third)),
        "late_fourth_quarter_fb_mib_median": float(np.median(fourth)),
        "late_plateau_growth_mib": float(np.median(fourth) - np.median(third)),
    }


def run_record(run: Path) -> dict[str, Any]:
    summary = key_values(run / "summary.txt")
    eval_summary = key_values(run / "eval-summary.txt")
    runtime = json.loads((run / "mesh-query-metrics.json").read_text())
    logs = (run / "stdout.txt").read_text() + (run / "eval-stdout.txt").read_text()
    counts = runtime["counts"]
    elapsed = float(summary["elapsed_seconds"])
    eval_elapsed = float(eval_summary["eval_elapsed_seconds"])
    return {
        "processed_inputs": int(summary["input_count"]),
        "grasp_outputs": int(summary["success_count"]),
        "eval_successes": int(eval_summary["eval_success_count"]),
        "elapsed_seconds": elapsed,
        "eval_elapsed_seconds": eval_elapsed,
        "initialization_per_second": float(summary["initialization_per_second"]),
        "grasp_output_per_second": float(summary["successful_grasp_per_second"]),
        "eval_success_per_grasp_second": int(eval_summary["eval_success_count"])
        / elapsed,
        "eval_stage_success_per_second": int(eval_summary["eval_success_count"])
        / eval_elapsed,
        "gpu_sm_percent_mean": float(summary["gpu_sm_percent_mean"]),
        "gpu_sm_percent_max": float(summary["gpu_sm_percent_max"]),
        "gpu_fb_mib_mean": float(summary["gpu_fb_mib_mean"]),
        "gpu_fb_mib_max": float(summary["gpu_fb_mib_max"]),
        "system_telemetry": {
            **parse_time(run / "time.txt"),
            **parse_mpstat(run / "mpstat.txt"),
        },
        "termination_count": counts.get("terminated_count", 0),
        "termination_reasons": {
            "qp_solver_failure": counts.get("qp_failure_count", 0),
        },
        "qp_failure_count": counts.get("qp_failure_count", 0),
        "grasp_filter_failure_count": counts.get(
            "grasp_filter_failure_count", 0
        ),
        "pregrasp_filter_failure_count": counts.get(
            "pregrasp_filter_failure_count", 0
        ),
        "error_or_instability_log_match_count": len(ERROR_PATTERN.findall(logs)),
        "query_count": counts.get("query_count", 0),
        "queries_per_input": runtime["query_per_grasp"],
        "cache_hit": counts.get("cache_hit", 0),
        "cache_miss": counts.get("cache_miss", 0),
        "cache_hit_rate": runtime["cache_hit_rate"],
        "bvh_build_count": counts.get("wp_mesh_build_count", 0),
        "cache_eviction_count": counts.get("cache_eviction", 0),
        "h2d_transfer_count": counts.get("h2d_transfer_count", 0),
        "d2h_transfer_count": counts.get("d2h_transfer_count", 0),
        "cuda_synchronization_count": counts.get("cuda_sync_count", 0),
        "cache_entries_across_workers": runtime["cache_entries"],
        "cache_tensor_bytes_across_workers": runtime["cache_tensor_bytes"],
        "timings_seconds_sum_across_workers": runtime[
            "timings_seconds_sum_across_workers"
        ],
        "gpu_monitor": dmon_details(run / "nvidia-dmon.txt"),
    }


def group_record(indices: list[int], flags: dict[str, np.ndarray]) -> dict[str, Any]:
    selected = np.asarray(indices, dtype=np.int64)
    count = len(selected)
    result: dict[str, Any] = {"sample_count": count, "small_sample": count < 30}
    for outcome in ("grasp", "eval"):
        baseline = flags[f"baseline_{outcome}"][selected]
        candidate = flags[f"candidate_{outcome}"][selected]
        result[outcome] = {
            "baseline_successes": int(baseline.sum()),
            "candidate_successes": int(candidate.sum()),
            "baseline_success_rate": float(baseline.mean()),
            "candidate_success_rate": float(candidate.mean()),
            "candidate_minus_baseline_percentage_points": float(
                100 * (candidate.mean() - baseline.mean())
            ),
            "absolute_difference_percentage_points": float(
                100 * abs(candidate.mean() - baseline.mean())
            ),
        }
    return result


def mesh_bucket(triangle_count: int) -> str:
    if triangle_count < 1000:
        return "lt_1000"
    if triangle_count < 2000:
        return "1000_1999"
    if triangle_count < 4000:
        return "2000_3999"
    if triangle_count < 8000:
        return "4000_7999"
    return "ge_8000"


def numeric_equal(left: Any, right: Any) -> bool:
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return left.dtype == right.dtype and np.array_equal(left, right)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            numeric_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, type(left)):
        return len(left) == len(right) and all(
            numeric_equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def max_array_delta(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape:
        return float("inf")
    return float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64)), initial=0))


def repeatability(expected: list[Path], roots: list[Path]) -> dict[str, Any]:
    init_sets = [path_set(root / "init_data", expected) for root in roots]
    grasp_sets = [path_set(root / "grasp_data", expected) for root in roots]
    eval_sets = [path_set(root / "succ_grasp", expected) for root in roots]
    common = sorted(set.intersection(*grasp_sets))
    non_bitwise = set()
    field_mismatch = set()
    contact_shape_mismatch = set()
    max_qpos = 0.0
    max_contact = 0.0
    max_qp = 0.0
    for relative in common:
        data = [
            np.load(root / "grasp_data" / relative, allow_pickle=True).item()
            for root in roots
        ]
        for left_index, right_index in ((0, 1), (0, 2), (1, 2)):
            left, right = data[left_index], data[right_index]
            if left.keys() != right.keys():
                field_mismatch.add(relative)
            if not numeric_equal(left, right):
                non_bitwise.add(relative)
            max_qpos = max(
                max_qpos,
                max_array_delta(left["grasp_qpos"], right["grasp_qpos"]),
            )
            left_contact = np.asarray(left.get("ho_c", {}).get("pos", []))
            right_contact = np.asarray(right.get("ho_c", {}).get("pos", []))
            if left_contact.shape != right_contact.shape:
                contact_shape_mismatch.add(relative)
            else:
                max_contact = max(
                    max_contact, max_array_delta(left_contact, right_contact)
                )
            left_qp = output_metrics(left)["qp_residual"]
            right_qp = output_metrics(right)["qp_residual"]
            if left_qp is not None and right_qp is not None:
                max_qp = max(max_qp, abs(left_qp - right_qp))
    return {
        "run_count": len(roots),
        "processed_sets_identical": all(item == init_sets[0] for item in init_sets[1:]),
        "grasp_output_sets_identical": all(
            item == grasp_sets[0] for item in grasp_sets[1:]
        ),
        "eval_success_sets_identical": all(
            item == eval_sets[0] for item in eval_sets[1:]
        ),
        "processed_count_each": [len(item) for item in init_sets],
        "grasp_count_each": [len(item) for item in grasp_sets],
        "eval_count_each": [len(item) for item in eval_sets],
        "success_flag_changed_count": len(set.union(*grasp_sets) - set.intersection(*grasp_sets)),
        "output_field_mismatch_count": len(field_mismatch),
        "non_bitwise_identical_output_count": len(non_bitwise),
        "contact_shape_mismatch_count": len(contact_shape_mismatch),
        "qpos_max_abs_difference": max_qpos,
        "contact_position_max_abs_difference_m": max_contact,
        "qp_residual_max_abs_difference": max_qp,
    }


def output_threshold_margins(path: Path) -> tuple[float | None, float | None]:
    if not path.is_file():
        return None, None
    data = np.load(path, allow_pickle=True).item()
    metrics = output_metrics(data)
    distance = np.abs(metrics["contact_distance"])
    contact_margin = 0.002 - float(distance.max()) if distance.size else None
    qp_margin = (
        0.001 - metrics["qp_residual"]
        if metrics["qp_residual"] is not None
        else None
    )
    return contact_margin, qp_margin


def geometry_stage_fields(
    evidence: dict[str, str], source: str, prefix: str
) -> dict[str, Any]:
    """Flatten raw Trimesh/Warp FP64-audit evidence for a mismatch stage."""
    keys = (
        "point_count",
        "trimesh_wrong_count",
        "warp_wrong_count",
        "trimesh_max_error_m",
        "warp_raw_max_error_m",
        "trimesh_errors_m",
        "warp_raw_errors_m",
    )
    if not evidence.get(source):
        return {f"{prefix}_{key}": "" for key in keys}
    payload = json.loads(evidence[source])
    return {
        f"{prefix}_{key}": (
            json.dumps(payload[key], separators=(",", ":"))
            if isinstance(payload[key], list)
            else payload[key]
        )
        for key in keys
    }


def cache_progress_proxy(
    expected: list[Path], actual_final_hit_rate: float
) -> dict[str, Any]:
    caches = [OrderedDict() for _ in range(16)]
    hit = miss = 0
    checkpoints = []
    for index, relative in enumerate(expected, 1):
        key = relative.parts[1:4]
        cache = caches[(index - 1) % 16]
        if key in cache:
            hit += 1
            cache.move_to_end(key)
        else:
            miss += 1
            cache[key] = None
            if len(cache) > 32:
                cache.popitem(last=False)
        if index % 1000 == 0:
            checkpoints.append(
                {
                    "processed_inputs": index,
                    "round_robin_proxy_cumulative_hit_rate": hit / (hit + miss),
                }
            )
    return {
        "actual_progress_series_available": False,
        "actual_final_cumulative_hit_rate": actual_final_hit_rate,
        "limitation": (
            "Worker metric files contain cumulative counters and are overwritten "
            "after each input; no periodic snapshots were retained."
        ),
        "proxy_note": (
            "The series below is a non-gating 16-worker round-robin manifest-order "
            "LRU32 locality replay, not the actual dynamic imap_unordered schedule."
        ),
        "checkpoints": checkpoints,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--baseline-output-root", required=True, type=Path)
    parser.add_argument("--candidate-output-root", required=True, type=Path)
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--geometry-csv", required=True, type=Path)
    parser.add_argument("--geometry-json", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    expected = [Path(entry["path"]) for entry in manifest["entries"]]
    if len(expected) != 10_000 or len(set(expected)) != 10_000:
        raise ValueError("manifest must contain exactly 10,000 unique paths")

    baseline_run = args.artifact_root / "benchmark_stage1_10k_trimesh_clean"
    candidate_run = args.artifact_root / "benchmark_stage1_10k_warp_raw_clean"
    baseline = run_record(baseline_run)
    candidate = run_record(candidate_run)
    comparison = json.loads(args.comparison.read_text())
    geometry = json.loads(args.geometry_json.read_text())

    flags = {
        "baseline_grasp": np.asarray(
            [(args.baseline_output_root / "grasp_data" / path).is_file() for path in expected]
        ),
        "candidate_grasp": np.asarray(
            [(args.candidate_output_root / "grasp_data" / path).is_file() for path in expected]
        ),
        "baseline_eval": np.asarray(
            [(args.baseline_output_root / "succ_grasp" / path).is_file() for path in expected]
        ),
        "candidate_eval": np.asarray(
            [(args.candidate_output_root / "succ_grasp" / path).is_file() for path in expected]
        ),
    }

    template_indices: dict[str, list[int]] = defaultdict(list)
    object_indices: dict[str, list[int]] = defaultdict(list)
    object_representative: dict[str, Path] = {}
    for index, relative in enumerate(expected):
        template_indices[relative.parts[0]].append(index)
        object_indices[relative.parts[1]].append(index)
        object_representative.setdefault(relative.parts[1], relative)

    object_metadata = {}
    for object_name, relative in object_representative.items():
        data = np.load(
            args.baseline_output_root / "init_data" / relative, allow_pickle=True
        ).item()
        scene = load_scene_cfg(data["scene_path"])["scene"]
        _, config = next(iter(scene.items()))
        mesh = trimesh.load_mesh(config["file_path"])
        object_metadata[object_name] = {
            "triangle_count": int(len(mesh.faces)),
            "triangle_bucket": mesh_bucket(len(mesh.faces)),
            "watertight": bool(mesh.is_watertight),
            "convexity": "convex" if mesh.is_convex else "concave",
            "mesh_path": str(config["file_path"]),
        }

    stratified_indices: dict[str, dict[str, list[int]]] = {
        "triangle_bucket": defaultdict(list),
        "convexity": defaultdict(list),
        "watertight": defaultdict(list),
    }
    for object_name, indices in object_indices.items():
        metadata = object_metadata[object_name]
        stratified_indices["triangle_bucket"][metadata["triangle_bucket"]].extend(indices)
        stratified_indices["convexity"][metadata["convexity"]].extend(indices)
        stratified_indices["watertight"][str(metadata["watertight"]).lower()].extend(indices)

    strata = {
        "template": {
            key: group_record(value, flags) for key, value in sorted(template_indices.items())
        },
        "object": {
            key: {
                **group_record(value, flags),
                "mesh": object_metadata[key],
            }
            for key, value in sorted(object_indices.items())
        },
    }
    for dimension, groups in stratified_indices.items():
        strata[dimension] = {
            key: group_record(value, flags) for key, value in sorted(groups.items())
        }

    repeat_roots = [
        Path(f"output_h200_bench/h200_stage1b_formalperf_warp_raw_r{repeat}_sharpa")
        for repeat in (1, 2, 3)
    ]
    repeat_manifest = json.loads(
        Path("benchmarks/manifests/h200_correctness_3300.json").read_text()
    )
    repeat_expected = [Path(entry["path"]) for entry in repeat_manifest["entries"]]
    reproducibility = repeatability(repeat_expected, repeat_roots)

    with args.geometry_csv.open(newline="") as stream:
        geometry_rows = {row["path"]: row for row in csv.DictReader(stream)}
    mismatch_rows = []
    with (candidate_run / "mismatches.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            relative = Path(row["path"])
            evidence = geometry_rows.get(row["path"], {})
            baseline_contact_margin, baseline_qp_margin = output_threshold_margins(
                args.baseline_output_root / "grasp_data" / relative
            )
            candidate_contact_margin, candidate_qp_margin = output_threshold_margins(
                args.candidate_output_root / "grasp_data" / relative
            )
            margins = [
                value
                for value in (baseline_contact_margin, candidate_contact_margin)
                if value is not None
            ]
            qp_margins = [
                value
                for value in (baseline_qp_margin, candidate_qp_margin)
                if value is not None
            ]
            near_threshold = (
                bool(margins) and min(margins) <= 2.0e-5
            ) or (bool(qp_margins) and min(qp_margins) <= 1.0e-5)
            mismatch_rows.append(
                {
                    "template": relative.parts[0],
                    "object": relative.parts[1],
                    **row,
                    "baseline_eval_success": relative
                    in path_set(args.baseline_output_root / "succ_grasp", [relative]),
                    "candidate_eval_success": relative
                    in path_set(args.candidate_output_root / "succ_grasp", [relative]),
                    "geometry_classification": evidence.get(
                        "geometry_classification", ""
                    ),
                    "trimesh_wrong_point_count": evidence.get(
                        "trimesh_wrong_point_count", ""
                    ),
                    "warp_wrong_point_count": evidence.get(
                        "warp_wrong_point_count", ""
                    ),
                    **geometry_stage_fields(evidence, "initial", "initial"),
                    **geometry_stage_fields(
                        evidence, "baseline_output", "baseline_final"
                    ),
                    **geometry_stage_fields(
                        evidence, "candidate_output", "candidate_final"
                    ),
                    "baseline_contact_filter_margin_m": baseline_contact_margin,
                    "candidate_contact_filter_margin_m": candidate_contact_margin,
                    "baseline_qp_filter_margin": baseline_qp_margin,
                    "candidate_qp_filter_margin": candidate_qp_margin,
                    "near_filter_threshold": near_threshold,
                    "review_status": "REVIEW_REQUIRED",
                }
            )
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(mismatch_rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(mismatch_rows)

    all_nonfinite = {}
    for name, root, success in (
        ("trimesh", args.baseline_output_root, flags["baseline_grasp"]),
        ("warp_raw", args.candidate_output_root, flags["candidate_grasp"]),
    ):
        total = 0
        for relative in np.asarray(expected, dtype=object)[success]:
            total += count_nonfinite(
                np.load(root / "grasp_data" / relative, allow_pickle=True).item()
            )
        all_nonfinite[name] = total
    baseline["nonfinite_output_value_count"] = all_nonfinite["trimesh"]
    candidate["nonfinite_output_value_count"] = all_nonfinite["warp_raw"]

    contact_deltas = {
        f"p{percentile}": comparison["contact_distance_candidate"][f"p{percentile}"]
        - comparison["contact_distance_baseline"][f"p{percentile}"]
        for percentile in (50, 95, 99)
    }
    qp_deltas = {
        f"p{percentile}": comparison["qp_residual_candidate"][f"p{percentile}"]
        - comparison["qp_residual_baseline"][f"p{percentile}"]
        for percentile in (50, 95, 99)
    }
    speedup = baseline["elapsed_seconds"] / candidate["elapsed_seconds"]
    old_partial_root = Path(
        "output_h200_bench/h200_final10k_p16_r1_sharpa/grasp_data"
    )
    old_partial_paths = {
        path.relative_to(old_partial_root)
        for path in old_partial_root.rglob("*.npy")
    }
    eval_difference_pp = 100 * (
        comparison["candidate_eval_success_count"]
        - comparison["baseline_eval_success_count"]
    ) / comparison["total_inputs"]
    gates = {
        "success_flag_agreement": {
            "requirement": ">= 0.99",
            "result": comparison["success_flag_agreement"],
            "pass": comparison["success_flag_agreement"] >= 0.99,
        },
        "grasp_success_rate_absolute_difference_pp": {
            "requirement": "<= 0.5",
            "result": abs(comparison["success_rate_difference_percentage_points"]),
            "pass": abs(comparison["success_rate_difference_percentage_points"]) <= 0.5,
        },
        "eval_success_rate_absolute_difference_pp": {
            "requirement": "<= 0.5",
            "result": abs(eval_difference_pp),
            "pass": abs(eval_difference_pp) <= 0.5,
        },
        "qp_failure_rate_increase_pp": {
            "requirement": "<= 0.1",
            "result": 100 * (candidate["qp_failure_count"] - baseline["qp_failure_count"]) / 10000,
            "pass": candidate["qp_failure_count"] - baseline["qp_failure_count"] <= 10,
        },
        "nonfinite_increase": {
            "requirement": "= 0",
            "result": all_nonfinite["warp_raw"] - all_nonfinite["trimesh"],
            "pass": all_nonfinite["warp_raw"] == all_nonfinite["trimesh"],
        },
        "mujoco_unstable_increase": {
            "requirement": "= 0",
            "result": candidate["error_or_instability_log_match_count"] - baseline["error_or_instability_log_match_count"],
            "pass": candidate["error_or_instability_log_match_count"] == 0,
        },
        "penetration_not_worse": {
            "requirement": "candidate <= baseline",
            "result": comparison["penetration_candidate"]["max"] - comparison["penetration_baseline"]["max"],
            "pass": comparison["penetration_candidate"]["max"] <= comparison["penetration_baseline"]["max"],
        },
        "contact_distance_quantile_deltas_m": {
            "requirement": "p50/p95/p99 <= 2e-6 m",
            "result": contact_deltas,
            "pass": all(value <= 2.0e-6 for value in contact_deltas.values()),
        },
        "qp_residual_quantile_deltas": {
            "requirement": "p50/p95/p99 <= 1e-5",
            "result": qp_deltas,
            "pass": all(value <= 1.0e-5 for value in qp_deltas.values()),
        },
        "warp_geometry": {
            "requirement": "p99 <= 2e-6 m and max <= 2e-5 m",
            "result": {
                "p99_m": geometry["warp_raw_error_distribution_m"]["p99"],
                "max_m": geometry["warp_raw_error_distribution_m"]["max"],
            },
            "pass": geometry["warp_raw_error_distribution_m"]["p99"] <= 2.0e-6
            and geometry["warp_raw_error_distribution_m"]["max"] <= 2.0e-5,
        },
        "scale_speedup": {
            "requirement": ">= 1.2x",
            "result": speedup,
            "pass": speedup >= 1.2,
        },
        "queries_per_input": {
            "requirement": "= 200",
            "result": candidate["queries_per_input"],
            "pass": candidate["queries_per_input"] == 200,
        },
    }
    all_gates_pass = all(gate["pass"] for gate in gates.values())
    report = {
        "schema_version": 1,
        "slurm_job_id": "62186",
        "node": "crane7",
        "gpu": "NVIDIA H200 NVL",
        "commit": "39358976d7f12124462418058db6c7b8a6ba9552",
        "manifest": args.manifest.as_posix(),
        "manifest_entry_count": len(expected),
        "manifest_unique_path_count": len(set(expected)),
        "old_partial_output_count_preserved": len(old_partial_paths),
        "old_partial_input_path_overlap": len(set(expected) & old_partial_paths),
        "old_partial_output_reused_count": 0,
        "run_order": ["trimesh", "warp_raw"],
        "cache_control": (
            "Both runs checksum-read all 10,000 source NPY files during staging "
            "before the timed command; measured I/O wait remained negligible."
        ),
        "configuration": {
            "hand": "sharpa",
            "operation": "grasp_admm",
            "step": 100,
            "substep": 10,
            "step_obj": 1,
            "step_hand": 1,
            "rho_admm": 1.0e3,
            "lr_obj": 2.0e-4,
            "process_per_gpu": 16,
            "mesh_cache_size": 32,
            "gpu_count": 1,
            "thread_environment": {
                "OMP_NUM_THREADS": 1,
                "MKL_NUM_THREADS": 1,
                "OPENBLAS_NUM_THREADS": 1,
                "NUMEXPR_NUM_THREADS": 1,
            },
            "default_backend": "trimesh",
            "algorithm_or_filter_change": False,
        },
        "backends": {"trimesh": baseline, "warp_raw": candidate},
        "scale_validation_speedup": speedup,
        "comparison": comparison,
        "geometry_audit": geometry,
        "gates": gates,
        "all_gates_pass": all_gates_pass,
        "stage_1_status": "PASS_10K" if all_gates_pass else "FAILED_GATE",
        "recommended_backend": "warp_raw" if all_gates_pass else "trimesh",
        "production_default_change": "PENDING_USER_DECISION",
        "mismatch_classification_counts": comparison["classification_counts"],
        "geometry_classification_counts": geometry["geometry_classification_counts"],
        "mismatch_review": {
            "row_count": len(mismatch_rows),
            "review_required_count": sum(
                row["review_status"] == "REVIEW_REQUIRED" for row in mismatch_rows
            ),
            "near_filter_threshold_count": sum(
                bool(row["near_filter_threshold"]) for row in mismatch_rows
            ),
            "bc_near_filter_threshold_count": sum(
                row["classification"] in ("B", "C")
                and bool(row["near_filter_threshold"])
                for row in mismatch_rows
            ),
        },
        "stratified_statistics": strata,
        "cache_hit_rate_progress": cache_progress_proxy(
            expected, candidate["cache_hit_rate"]
        ),
        "warp_3300_repeatability": reproducibility,
        "notes": {
            "small_sample_definition": "sample_count < 30; never a standalone hard gate",
            "numactl": "numactl was unavailable; lscpu and nvidia-smi topology were recorded",
            "system_peak_memory": "maximum RSS is the /usr/bin/time command-process peak, not node-wide aggregate RSS",
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "stage_1_status": report["stage_1_status"],
                "speedup": speedup,
                "all_gates_pass": all_gates_pass,
                "mismatch_rows": len(mismatch_rows),
                "repeatability": reproducibility,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
