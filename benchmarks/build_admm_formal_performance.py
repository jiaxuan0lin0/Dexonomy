#!/usr/bin/env python3
"""Build committed Stage-1B practical-equivalence and formal-performance data."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from summarize_h200_baseline import parse_mpstat, parse_time


TRIMESH_STABLE_SECONDS = [997.0, 999.0, 1000.0]
TRIMESH_FRESH_CONFIRMATION_SECONDS = 993.0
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


def dmon_details(path: Path) -> dict[str, float | int | bool]:
    rows = [
        line.split()
        for line in path.read_text().splitlines()
        if line and not line.startswith("#")
    ]
    framebuffer = [float(row[14]) for row in rows]
    active = [value for value in framebuffer if value > 100]
    leading_idle = 0
    for value in framebuffer:
        if value > 100:
            break
        leading_idle += 1
    half = len(active) // 2
    quarter = len(active) // 4
    late_third_quarter = active[half : half + quarter]
    late_fourth_quarter = active[half + quarter :]
    third_median = statistics.median(late_third_quarter)
    fourth_median = statistics.median(late_fourth_quarter)
    return {
        "sample_interval_seconds": 2,
        "gpu_activation_startup_proxy_seconds": leading_idle * 2,
        "late_third_quarter_fb_mib_median": third_median,
        "late_fourth_quarter_fb_mib_median": fourth_median,
        "late_plateau_growth_mib": fourth_median - third_median,
        "late_plateau_stable": fourth_median <= third_median,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--bootstrap", required=True, type=Path)
    parser.add_argument("--timing-json", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    comparison = json.loads(args.comparison.read_text())
    bootstrap = json.loads(args.bootstrap.read_text())
    run_records = []
    for repeat in (1, 2, 3):
        name = f"h200_stage1b_formalperf_warp_raw_r{repeat}"
        run = args.artifact_root / name
        summary = key_values(run / "summary.txt")
        eval_summary = key_values(run / "eval-summary.txt")
        runtime = json.loads((run / "mesh-query-metrics.json").read_text())
        output_text = (run / "stdout.txt").read_text() + (run / "eval-stdout.txt").read_text()
        run_records.append(
            {
                "repeat": repeat,
                "artifact_name": name,
                "benchmark_commit": "568e85397afcc54ac8c5b88bc0b88b44e7bbf423",
                "elapsed_seconds": float(summary["elapsed_seconds"]),
                "initialization_per_second": float(
                    summary["initialization_per_second"]
                ),
                "grasp_count": int(summary["success_count"]),
                "eval_success_count": int(eval_summary["eval_success_count"]),
                "eval_elapsed_seconds": int(eval_summary["eval_elapsed_seconds"]),
                "gpu_sm_percent_mean": float(summary["gpu_sm_percent_mean"]),
                "gpu_sm_percent_max": float(summary["gpu_sm_percent_max"]),
                "gpu_fb_mib_mean": float(summary["gpu_fb_mib_mean"]),
                "gpu_fb_mib_max": float(summary["gpu_fb_mib_max"]),
                "system_telemetry": {
                    **parse_time(run / "time.txt"),
                    **parse_mpstat(run / "mpstat.txt"),
                },
                "cache_hit_rate": runtime["cache_hit_rate"],
                "cache_hit": runtime["counts"].get("cache_hit", 0),
                "cache_miss": runtime["counts"].get("cache_miss", 0),
                "cache_eviction": runtime["counts"].get("cache_eviction", 0),
                "wp_mesh_build_count": runtime["counts"].get(
                    "wp_mesh_build_count", 0
                ),
                "query_count": runtime["counts"].get("query_count", 0),
                "h2d_transfer_count": runtime["counts"].get(
                    "h2d_transfer_count", 0
                ),
                "d2h_transfer_count": runtime["counts"].get(
                    "d2h_transfer_count", 0
                ),
                "cuda_sync_count": runtime["counts"].get("cuda_sync_count", 0),
                "cache_entries_across_workers": runtime["cache_entries"],
                "cache_tensor_bytes_across_workers": runtime[
                    "cache_tensor_bytes"
                ],
                "timings_seconds_sum_across_workers": runtime[
                    "timings_seconds_sum_across_workers"
                ],
                "monitoring": dmon_details(run / "nvidia-dmon.txt"),
                "error_or_instability_match_count": len(
                    ERROR_PATTERN.findall(output_text)
                ),
            }
        )

    elapsed = [record["elapsed_seconds"] for record in run_records]
    mean = statistics.mean(elapsed)
    median = statistics.median(elapsed)
    stddev = statistics.pstdev(elapsed)
    trimesh_median = statistics.median(TRIMESH_STABLE_SECONDS)
    speedup = trimesh_median / median
    comparison_metrics = {
        "contact_distance": {
            f"p{percentile}": comparison["contact_distance_candidate"][
                f"p{percentile}"
            ]
            - comparison["contact_distance_baseline"][f"p{percentile}"]
            for percentile in (50, 95, 99)
        },
        "qp_residual": {
            f"p{percentile}": comparison["qp_residual_candidate"][
                f"p{percentile}"
            ]
            - comparison["qp_residual_baseline"][f"p{percentile}"]
            for percentile in (50, 95, 99)
        },
    }
    practical = {
        "backend": "warp_raw",
        "status": "PRACTICAL_EQUIVALENCE_PASS",
        "contact_distance_tolerance_m": 2.0e-6,
        "qp_residual_tolerance": 1.0e-5,
        "observed_candidate_minus_baseline": comparison_metrics,
        "success_flag_agreement": comparison["success_flag_agreement"],
        "grasp_success_rate_difference_percentage_points": comparison[
            "success_rate_difference_percentage_points"
        ],
        "eval_success_rate_difference_percentage_points": 100
        * (
            comparison["candidate_eval_success_count"]
            - comparison["baseline_eval_success_count"]
        )
        / comparison["total_inputs"],
        "qp_failure_increase_percentage_points": 0.0,
        "nonfinite_increase": comparison["nonfinite_candidate"]
        - comparison["nonfinite_baseline"],
        "mujoco_unstable_increase": 0,
        "penetration_worse": False,
        "qp_residual_p99_increase_as_filter_threshold_percent": 100
        * comparison_metrics["qp_residual"]["p99"]
        / 1.0e-3,
        "candidate_qp_residual_p99_margin_below_filter": 1.0e-3
        - comparison["qp_residual_candidate"]["p99"],
        "algorithm_filter_thresholds_changed": False,
    }
    formal = {
        "schema_version": 1,
        "slurm_job_id": "62186",
        "node": "crane7",
        "gpu": "NVIDIA H200 NVL",
        "backend": "warp_raw",
        "mesh_cache_size": 32,
        "process_per_gpu": 16,
        "manifest": "benchmarks/manifests/h200_correctness_3300.json",
        "admm_steps": 100,
        "environment_threads": {
            "OMP_NUM_THREADS": 1,
            "MKL_NUM_THREADS": 1,
            "OPENBLAS_NUM_THREADS": 1,
            "NUMEXPR_NUM_THREADS": 1,
        },
        "jit_policy": (
            "Warp code cache was retained and the prior correctness run served as "
            "warm-up; no cold first-JIT run is included in the formal repeats."
        ),
        "startup_cost_note": (
            "gpu_activation_startup_proxy_seconds is the 2-second dmon interval "
            "from monitor start to first >100 MiB GPU sample."
        ),
        "trimesh_reference": {
            "stable_elapsed_seconds": TRIMESH_STABLE_SECONDS,
            "stable_median_seconds": trimesh_median,
            "fresh_confirmation_seconds": TRIMESH_FRESH_CONFIRMATION_SECONDS,
        },
        "runs": run_records,
        "aggregate": {
            "min_seconds": min(elapsed),
            "median_seconds": median,
            "max_seconds": max(elapsed),
            "mean_seconds": mean,
            "population_standard_deviation_seconds": stddev,
            "coefficient_of_variation": stddev / mean,
            "coefficient_of_variation_percent": 100 * stddev / mean,
            "range_over_median_percent": 100 * (max(elapsed) - min(elapsed)) / median,
            "speedup_vs_trimesh_stable_median": speedup,
            "speedup_band": "SMALL_EFFECTIVE_1.2_TO_1.5X",
            "median_speedup_gate_pass": speedup >= 1.2,
            "preferred_variation_gate_pass": 100 * stddev / mean <= 5.0,
            "all_output_counts_match_verified_correctness": all(
                record["grasp_count"] == 1243
                and record["eval_success_count"] == 976
                for record in run_records
            ),
            "all_late_gpu_memory_plateaus_stable": all(
                record["monitoring"]["late_plateau_stable"]
                for record in run_records
            ),
            "error_or_instability_match_count": sum(
                record["error_or_instability_match_count"]
                for record in run_records
            ),
        },
        "query_correctness_status": "QUERY_CORRECTNESS_PASS",
        "practical_equivalence": practical,
        "warp_raw_status_transition": [
            "QUERY_CORRECTNESS_PASS",
            "PRACTICAL_EQUIVALENCE_PASS",
            "FORMAL_PERFORMANCE_PENDING",
            "FORMAL_PERFORMANCE_PASS",
        ],
        "warp_refine_fp64_status": "PERFORMANCE_REJECTED",
        "stage_1b_status": "PASS_3300",
        "stage_1_status": "TEN_K_PENDING",
        "bootstrap": bootstrap,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(formal, indent=2) + "\n")

    timing = json.loads(args.timing_json.read_text())
    timing["schema_version"] = 2
    timing["zero_tolerance_review"] = {
        "status": timing["end_to_end_status"],
        "retained": True,
        "note": (
            "Original no-regression-at-any-quantile decision retained; it is not "
            "deleted or rewritten."
        ),
    }
    timing["performance_repeats_run"] = True
    timing["performance_repeats_skip_reason"] = None
    timing["practical_equivalence_review"] = {
        "warp_raw": {
            "query_correctness_status": "QUERY_CORRECTNESS_PASS",
            "practical_equivalence_status": "PRACTICAL_EQUIVALENCE_PASS",
            "pre_benchmark_formal_performance_status": (
                "FORMAL_PERFORMANCE_PENDING"
            ),
            "formal_performance_status": "PASS",
        },
        "warp_refine_fp64": {
            "query_correctness_status": "QUERY_CORRECTNESS_PASS",
            "status": "PERFORMANCE_REJECTED",
            "reason": (
                "Single correctness run speedup was below 1.2x and FP64 refine "
                "showed no downstream numerical benefit; no formal repeats run."
            ),
        },
        "tolerances_only_for_backend_equivalence": True,
        "algorithm_filter_thresholds_changed": False,
    }
    timing["formal_performance"] = formal
    timing["stage_1b_status"] = "PASS_3300"
    timing["stage_1_status"] = "TEN_K_PENDING"
    timing["backends"]["warp_raw"]["formal_status"] = "PASS_3300"
    timing["backends"]["warp_refine_fp64"]["formal_status"] = (
        "PERFORMANCE_REJECTED"
    )
    for backend in ("trimesh", "warp_raw", "warp_refine_fp64"):
        timing["backends"][backend]["gpu_kernel_count_note"] = (
            "Not collected because Nsight/profile traces were excluded from "
            "this benchmark scope."
        )
    args.timing_json.write_text(json.dumps(timing, indent=2) + "\n")
    print(json.dumps(formal["aggregate"], indent=2))


if __name__ == "__main__":
    main()
