#!/usr/bin/env python3
"""Build compact committed Stage-1B CSV and JSON artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from summarize_h200_baseline import parse_mpstat, parse_time


BACKENDS = ("trimesh", "warp_raw", "warp_refine_fp64")


def key_values(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key] = value
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    args = parser.parse_args()

    prefix = "h200_stage1b_correctness3300_"
    comparisons = {}
    metrics = {}
    summaries = {}
    eval_summaries = {}
    system_telemetry = {}
    for backend in BACKENDS:
        run = args.artifact_root / f"{prefix}{backend}_r1"
        metrics[backend] = json.loads((run / "mesh-query-metrics.json").read_text())
        summaries[backend] = key_values(run / "summary.txt")
        eval_summaries[backend] = key_values(run / "eval-summary.txt")
        system_telemetry[backend] = {
            **parse_time(run / "time.txt"),
            **parse_mpstat(run / "mpstat.txt"),
        }
        if backend != "trimesh":
            comparisons[backend] = json.loads((run / "comparison.json").read_text())

    combined_rows = []
    for backend in BACKENDS[1:]:
        run = args.artifact_root / f"{prefix}{backend}_r1"
        with (run / "flag-mismatch-geometry.csv").open(newline="") as stream:
            geometry = {row["path"]: row for row in csv.DictReader(stream)}
        with (run / "mismatches.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                evidence = geometry.get(row["path"], {})
                combined_rows.append(
                    {
                        "backend": backend,
                        **row,
                        "geometry_classification": evidence.get(
                            "geometry_classification", ""
                        ),
                        "trimesh_wrong_point_count": evidence.get(
                            "trimesh_wrong_point_count", ""
                        ),
                        "warp_wrong_point_count": evidence.get(
                            "warp_wrong_point_count", ""
                        ),
                    }
                )
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(combined_rows[0]))
        writer.writeheader()
        writer.writerows(combined_rows)

    baseline_seconds = float(summaries["trimesh"]["elapsed_seconds"])
    timing = {
        "schema_version": 1,
        "slurm_job_id": "62186",
        "node": "crane7",
        "gpu": "NVIDIA H200 NVL",
        "process_per_gpu": 16,
        "admm_steps": 100,
        "manifest": "benchmarks/manifests/h200_correctness_3300.json",
        "query_correctness_status": "QUERY_CORRECTNESS_PASS",
        "end_to_end_status": "CORRECTNESS_GATE_NOT_PASSED",
        "performance_repeats_run": False,
        "performance_repeats_skip_reason": (
            "Both Warp candidates increased final QP-residual p99; "
            "warp_refine_fp64 also increased contact-distance p50"
        ),
        "microbenchmark_speedup": 21.990538686685063,
        "backends": {},
    }
    for backend in BACKENDS:
        summary = summaries[backend]
        eval_summary = eval_summaries[backend]
        runtime = metrics[backend]
        elapsed = float(summary["elapsed_seconds"])
        item = {
            "elapsed_seconds_r1": elapsed,
            "speedup_vs_fresh_trimesh_r1": baseline_seconds / elapsed,
            "processed_count": int(summary["input_count"]),
            "grasp_count": int(summary["success_count"]),
            "eval_success_count": int(eval_summary["eval_success_count"]),
            "initialization_per_second": float(summary["initialization_per_second"]),
            "successful_grasp_per_second": float(
                summary["successful_grasp_per_second"]
            ),
            "gpu_sm_percent_mean": float(summary["gpu_sm_percent_mean"]),
            "gpu_fb_mib_mean": float(summary["gpu_fb_mib_mean"]),
            "gpu_fb_mib_max": float(summary["gpu_fb_mib_max"]),
            "system_telemetry": system_telemetry[backend],
            "query_count": runtime["counts"].get("query_count", 0),
            "query_per_grasp": runtime["query_per_grasp"],
            "cache_hit_rate": runtime["cache_hit_rate"],
            "cache_miss": runtime["counts"].get("cache_miss", 0),
            "cache_eviction": runtime["counts"].get("cache_eviction", 0),
            "wp_mesh_build_count": runtime["counts"].get(
                "wp_mesh_build_count", 0
            ),
            "cache_entries_across_workers": runtime["cache_entries"],
            "cache_tensor_bytes_across_workers": runtime["cache_tensor_bytes"],
            "h2d_transfer_count": runtime["counts"].get(
                "h2d_transfer_count", 0
            ),
            "d2h_transfer_count": runtime["counts"].get(
                "d2h_transfer_count", 0
            ),
            "cuda_sync_count": runtime["counts"].get("cuda_sync_count", 0),
            "gpu_kernel_count": None,
            "gpu_kernel_count_note": (
                "Not collected because formal performance repeats were gated off; "
                "Nsight traces were prohibited"
            ),
            "timings_seconds_sum_across_workers": runtime[
                "timings_seconds_sum_across_workers"
            ],
            "dtype_evidence": runtime["dtypes"],
        }
        if backend in comparisons:
            comparison = comparisons[backend]
            item["correctness"] = {
                "success_flag_agreement": comparison["success_flag_agreement"],
                "success_rate_difference_percentage_points": comparison[
                    "success_rate_difference_percentage_points"
                ],
                "eval_success_flag_agreement": comparison[
                    "eval_success_flag_agreement"
                ],
                "baseline_only_count": comparison["baseline_only_count"],
                "candidate_only_count": comparison["candidate_only_count"],
                "nonfinite_count": comparison["nonfinite_candidate"],
                "penetration_baseline": comparison["penetration_baseline"],
                "penetration_candidate": comparison["penetration_candidate"],
                "contact_distance_baseline": comparison[
                    "contact_distance_baseline"
                ],
                "contact_distance_candidate": comparison[
                    "contact_distance_candidate"
                ],
                "qp_residual_baseline": comparison["qp_residual_baseline"],
                "qp_residual_candidate": comparison["qp_residual_candidate"],
                "qpos_l2": comparison["qpos_l2"],
                "qpos_max_abs": comparison["qpos_max_abs"],
                "contact_point_l2": comparison["contact_point_l2"],
                "contact_point_max_abs": comparison["contact_point_max_abs"],
                "classification_counts": comparison["classification_counts"],
                "success_by_template_baseline": comparison[
                    "success_by_template_baseline"
                ],
                "success_by_template_candidate": comparison[
                    "success_by_template_candidate"
                ],
                "success_by_object_baseline": comparison[
                    "success_by_object_baseline"
                ],
                "success_by_object_candidate": comparison[
                    "success_by_object_candidate"
                ],
            }
        timing["backends"][backend] = item
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(timing, indent=2) + "\n")
    print(
        json.dumps(
            {
                "mismatch_rows": len(combined_rows),
                "output_csv": args.output_csv.as_posix(),
                "output_json": args.output_json.as_posix(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
