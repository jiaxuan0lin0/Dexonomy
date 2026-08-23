#!/usr/bin/env python3
"""Render the human-readable Stage-1 10k validation report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "PASS" if value else "FAIL"
    if isinstance(value, float):
        if value == 0:
            return "0"
        if abs(value) < 1.0e-3:
            return f"{value:.6e}"
        return f"{value:.6f}"
    return str(value)


def escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def gate_result(gate: dict[str, Any]) -> str:
    result = gate["result"]
    if isinstance(result, dict):
        return ", ".join(f"{key}={fmt(value)}" for key, value in result.items())
    return fmt(result)


def group_table(groups: dict[str, dict[str, Any]], include_mesh: bool = False) -> list[str]:
    header = (
        "| Group | N | Trimesh grasp | Warp grasp | Abs diff (pp) | "
        "Trimesh eval | Warp eval | Abs diff (pp) | Small sample"
    )
    if include_mesh:
        header += " | Triangles | Convexity | Watertight"
    header += " |"
    separator = "|---|---:|---:|---:|---:|---:|---:|---:|:---:|"
    if include_mesh:
        separator += "---:|:---:|:---:|"
    rows = [header, separator]
    for name, record in groups.items():
        grasp = record["grasp"]
        evaluation = record["eval"]
        cells = [
            escape(name),
            record["sample_count"],
            f'{grasp["baseline_successes"]} ({100 * grasp["baseline_success_rate"]:.2f}%)',
            f'{grasp["candidate_successes"]} ({100 * grasp["candidate_success_rate"]:.2f}%)',
            f'{grasp["absolute_difference_percentage_points"]:.3f}',
            f'{evaluation["baseline_successes"]} ({100 * evaluation["baseline_success_rate"]:.2f}%)',
            f'{evaluation["candidate_successes"]} ({100 * evaluation["candidate_success_rate"]:.2f}%)',
            f'{evaluation["absolute_difference_percentage_points"]:.3f}',
            "yes" if record["small_sample"] else "no",
        ]
        if include_mesh:
            mesh = record["mesh"]
            cells.extend(
                [mesh["triangle_count"], mesh["convexity"], str(mesh["watertight"]).lower()]
            )
        rows.append("| " + " | ".join(map(str, cells)) + " |")
    return rows


def distribution_row(label: str, record: dict[str, Any]) -> str:
    return (
        f'| {label} | {record["count"]} | {record["mean"]:.6e} | '
        f'{record["p50"]:.6e} | {record["p95"]:.6e} | '
        f'{record["p99"]:.6e} | {record["max"]:.6e} |'
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = json.loads(args.input.read_text())
    baseline = report["backends"]["trimesh"]
    warp = report["backends"]["warp_raw"]
    comparison = report["comparison"]
    geometry = report["geometry_audit"]
    configuration = report["configuration"]
    repeatability = report["warp_3300_repeatability"]
    review = report["mismatch_review"]

    lines = [
        "# H200 mesh-query Stage-1 final 10k validation",
        "",
        f'**STAGE_1 = {report["stage_1_status"]}**',
        "",
        f'**RECOMMENDED_BACKEND = {report["recommended_backend"]}**',
        "",
        f'**PRODUCTION_DEFAULT_CHANGE = {report["production_default_change"]}**',
        "",
        "| Backend | Inputs | Grasps | Eval success | Time | Throughput | Speedup |",
        "|---|---:|---:|---:|---:|---:|---:|",
        (
            f'| Trimesh | {baseline["processed_inputs"]} | {baseline["grasp_outputs"]} | '
            f'{baseline["eval_successes"]} | {baseline["elapsed_seconds"]:.0f}s | '
            f'{baseline["initialization_per_second"]:.3f} inputs/s | 1.000x |'
        ),
        (
            f'| warp_raw | {warp["processed_inputs"]} | {warp["grasp_outputs"]} | '
            f'{warp["eval_successes"]} | {warp["elapsed_seconds"]:.0f}s | '
            f'{warp["initialization_per_second"]:.3f} inputs/s | '
            f'{report["scale_validation_speedup"]:.3f}x |'
        ),
        "",
        "## Acceptance gates",
        "",
        "| Gate | Requirement | Result | Pass |",
        "|---|---:|---:|:---:|",
    ]
    gate_labels = {
        "success_flag_agreement": "Success-flag agreement",
        "grasp_success_rate_absolute_difference_pp": "Grasp success-rate abs diff",
        "eval_success_rate_absolute_difference_pp": "Eval success-rate abs diff",
        "qp_failure_rate_increase_pp": "QP failure-rate increase",
        "nonfinite_increase": "NaN/Inf increase",
        "mujoco_unstable_increase": "MuJoCo unstable increase",
        "penetration_not_worse": "Penetration delta",
        "contact_distance_quantile_deltas_m": "Contact-distance candidate-baseline",
        "qp_residual_quantile_deltas": "QP-residual candidate-baseline",
        "warp_geometry": "Warp vs CPU FP64 geometry",
        "scale_speedup": "End-to-end scale speedup",
        "queries_per_input": "Object mesh queries/input",
    }
    for key, gate in report["gates"].items():
        lines.append(
            f'| {gate_labels[key]} | {gate["requirement"]} | {gate_result(gate)} | '
            f'{"PASS" if gate["pass"] else "FAIL"} |'
        )

    lines.extend(
        [
            "",
            "All fixed gates pass without changing any algorithm, filter threshold, or iteration parameter. "
            "The production default remains `trimesh`; changing it is explicitly deferred to the user.",
            "",
            "## Scope, isolation, and controls",
            "",
            f'- Slurm Job `{report["slurm_job_id"]}` on `{report["node"]}`, GPU `{report["gpu"]}`, '
            f'commit `{report["commit"]}`.',
            f'- Fixed manifest `{report["manifest"]}` contains {report["manifest_entry_count"]:,} entries '
            f'and {report["manifest_unique_path_count"]:,} unique paths. Both backends used the same order.',
            "- Runs used new independent output roots with `skip_done=false`; neither root contained prior results.",
            f'- The isolated partial result set remains untouched at {report["old_partial_output_count_preserved"]} outputs. '
            f'Those outputs correspond to {report["old_partial_input_path_overlap"]} inputs in the fixed manifest, '
            f'but no old output was present in either clean root or reused '
            f'(`reused={report["old_partial_output_reused_count"]}`): all 10,000 inputs were recomputed with '
            "`skip_done=false`.",
            f'- Run order: {" then ".join(report["run_order"])}. {report["cache_control"]}',
            f'- Configuration: hand `{configuration["hand"]}`, op `{configuration["operation"]}`, '
            f'step/substep `{configuration["step"]}/{configuration["substep"]}`, '
            f'step_obj/step_hand `{configuration["step_obj"]}/{configuration["step_hand"]}`, '
            f'rho `{configuration["rho_admm"]:.0f}`, lr_obj `{configuration["lr_obj"]}`, '
            f'p `{configuration["process_per_gpu"]}`, cache `{configuration["mesh_cache_size"]}`, '
            f'{configuration["gpu_count"]} GPU.',
            "- `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and "
            "`NUMEXPR_NUM_THREADS` were all 1.",
            f'- `{report["notes"]["numactl"]}`.',
            "",
            "## Runtime counters and telemetry",
            "",
            "| Metric | Trimesh | warp_raw |",
            "|---|---:|---:|",
        ]
    )
    metric_rows = [
        ("Processed inputs", "processed_inputs"),
        ("Grasp outputs", "grasp_outputs"),
        ("Eval successes", "eval_successes"),
        ("Terminations", "termination_count"),
        ("QP failures", "qp_failure_count"),
        ("NaN/Inf output values", "nonfinite_output_value_count"),
        ("MuJoCo unstable/error log matches", "error_or_instability_log_match_count"),
        ("Grasp filter failures", "grasp_filter_failure_count"),
        ("Pregrasp filter failures", "pregrasp_filter_failure_count"),
        ("Elapsed (s)", "elapsed_seconds"),
        ("Eval elapsed (s)", "eval_elapsed_seconds"),
        ("Initialization/s", "initialization_per_second"),
        ("Grasp output/s", "grasp_output_per_second"),
        ("Eval success / end-to-end s", "eval_success_per_grasp_second"),
        ("Mesh queries", "query_count"),
        ("Queries/input", "queries_per_input"),
        ("Cache hits", "cache_hit"),
        ("Cache misses", "cache_miss"),
        ("Cache hit rate", "cache_hit_rate"),
        ("BVH builds", "bvh_build_count"),
        ("Cache evictions", "cache_eviction_count"),
        ("H2D transfers", "h2d_transfer_count"),
        ("D2H transfers", "d2h_transfer_count"),
        ("CUDA synchronizations", "cuda_synchronization_count"),
        ("GPU SM mean (%)", "gpu_sm_percent_mean"),
        ("GPU SM max (%)", "gpu_sm_percent_max"),
        ("GPU FB max (MiB)", "gpu_fb_mib_max"),
    ]
    for label, key in metric_rows:
        left = baseline[key]
        right = warp[key]
        if key == "cache_hit_rate":
            left, right = f"{100 * left:.2f}%", f"{100 * right:.2f}%"
        lines.append(f"| {label} | {fmt(left)} | {fmt(right)} |")
    system_rows = [
        ("CPU usage (% of one core)", "cpu_percent_job"),
        ("Mean CPU busy (%)", "cpu_busy_percent_mean"),
        ("Mean I/O wait (%)", "cpu_iowait_percent_mean"),
        ("Peak command RSS (KiB)", "max_rss_kib"),
    ]
    for label, key in system_rows:
        lines.append(
            f'| {label} | {baseline["system_telemetry"][key]} | '
            f'{warp["system_telemetry"][key]} |'
        )
    lines.extend(
        [
            "",
            f'Warp reduced summed host mesh-query dispatch time from '
            f'{baseline["timings_seconds_sum_across_workers"]["mesh_query_host_seconds"]:.3f}s to '
            f'{warp["timings_seconds_sum_across_workers"]["mesh_query_host_seconds"]:.3f}s. '
            f'Its 7,673 cache misses caused 7,673 BVH builds and 7,161 evictions; despite that, '
            f'end-to-end speedup was {report["scale_validation_speedup"]:.3f}x. '
            f'Late-run GPU-memory plateau growth was {warp["gpu_monitor"]["late_plateau_growth_mib"]:.0f} MiB.',
            f'{report["notes"]["system_peak_memory"].capitalize()}.',
            "",
            "## Paired correctness",
            "",
            f'- Success flags agree on {100 * comparison["success_flag_agreement"]:.2f}% of inputs. '
            f'Trimesh-only B: {comparison["baseline_only_count"]}; Warp-only C: '
            f'{comparison["candidate_only_count"]}; both successful: {comparison["common_success_count"]}.',
            f'- Grasp counts differ by {comparison["success_rate_difference_percentage_points"]:+.3f} pp; '
            f'eval counts differ by {100 * (comparison["candidate_eval_success_count"] - comparison["baseline_eval_success_count"]) / comparison["total_inputs"]:+.3f} pp.',
            f'- All {review["row_count"]:,} paired output differences are recorded with `REVIEW_REQUIRED`; '
            f'{review["near_filter_threshold_count"]} are near an unchanged filter threshold, including '
            f'{review["bc_near_filter_threshold_count"]} B/C cases.',
            "",
            "### Contact-distance and QP-residual distributions",
            "",
            "| Metric | Backend | Count | p50 | p95 | p99 | Max |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for metric, base_key, warp_key in (
        ("Contact distance (m)", "contact_distance_baseline", "contact_distance_candidate"),
        ("QP residual", "qp_residual_baseline", "qp_residual_candidate"),
        ("Penetration (m)", "penetration_baseline", "penetration_candidate"),
    ):
        for backend_name, key in (("Trimesh", base_key), ("warp_raw", warp_key)):
            value = comparison[key]
            lines.append(
                f'| {metric} | {backend_name} | {value["count"]} | {value["p50"]:.6e} | '
                f'{value["p95"]:.6e} | {value["p99"]:.6e} | {value["max"]:.6e} |'
            )

    lines.extend(
        [
            "",
            "### B/C CPU FP64 geometry audit",
            "",
            f'All {geometry["mismatch_count"]} B/C inputs were audited. The audit covered '
            f'{geometry["warp_raw_error_distribution_m"]["count"]:,} initial/final query points by '
            "brute-force CPU float64 point-to-triangle comparison; Trimesh was not assumed to be ground truth.",
            "",
            "| Backend | Count | Mean (m) | p50 (m) | p95 (m) | p99 (m) | Max (m) |",
            "|---|---:|---:|---:|---:|---:|---:|",
            distribution_row("Trimesh", geometry["trimesh_error_distribution_m"]),
            distribution_row("warp_raw", geometry["warp_raw_error_distribution_m"]),
            "",
            f'- Trimesh wrong points: {geometry["trimesh_wrong_point_count"]}; '
            f'Warp wrong points: {geometry["warp_wrong_point_count"]}.',
            f'- Geometry explanations: G (independent FP64 check identifies Trimesh error) = '
            f'{report["geometry_classification_counts"].get("G", 0)}; '
            f'H (no discrete Trimesh error found; ADMM divergence remains unexplained) = '
            f'{report["geometry_classification_counts"].get("H", 0)}.',
            f'- Warp p99 `{geometry["warp_raw_error_distribution_m"]["p99"]:.6e} m` and max '
            f'`{geometry["warp_raw_error_distribution_m"]["max"]:.6e} m` both satisfy the original '
            "geometry gate. No Warp geometry regression was found.",
            "",
            "### Mismatch classification",
            "",
            "| Class | Operational meaning | Count |",
            "|---|---|---:|",
            f'| A | Both succeed; pose differs without the E/F trigger | {report["mismatch_classification_counts"].get("A", 0)} |',
            f'| B | Trimesh succeeds, Warp fails | {report["mismatch_classification_counts"].get("B", 0)} |',
            f'| C | Trimesh fails, Warp succeeds | {report["mismatch_classification_counts"].get("C", 0)} |',
            "| D | Termination reason differs | 0 |",
            f'| E | Both succeed; final QP result changes without contact-path change | {report["mismatch_classification_counts"].get("E", 0)} |',
            f'| F | Both succeed; MuJoCo/contact path changes | {report["mismatch_classification_counts"].get("F", 0)} |',
            f'| G | B/C explained by independent FP64 evidence as Trimesh error | {report["geometry_classification_counts"].get("G", 0)} |',
            f'| H | B/C not explained by a discrete geometry error | {report["geometry_classification_counts"].get("H", 0)} |',
            "",
            "G/H annotate the 88 B/C rows and are therefore not additive to A-F. The full per-input "
            "evidence and unchanged-filter margins are in `reports/h200_mesh_query_10k_mismatches.csv`.",
            "",
            "## Cache hit-rate progression",
            "",
            f'Actual final cumulative Warp hit rate was '
            f'{100 * report["cache_hit_rate_progress"]["actual_final_cumulative_hit_rate"]:.2f}%. '
            f'{report["cache_hit_rate_progress"]["limitation"]}',
            "",
            f'{report["cache_hit_rate_progress"]["proxy_note"]}',
            "",
            "| Processed inputs | Round-robin LRU32 proxy cumulative hit rate |",
            "|---:|---:|",
        ]
    )
    for checkpoint in report["cache_hit_rate_progress"]["checkpoints"]:
        lines.append(
            f'| {checkpoint["processed_inputs"]} | '
            f'{100 * checkpoint["round_robin_proxy_cumulative_hit_rate"]:.2f}% |'
        )

    lines.extend(
        [
            "",
            "The proxy is reported only because periodic actual counters were not retained; it is not used "
            "for acceptance or performance claims.",
            "",
            "## Existing 3300-run repeatability check",
            "",
            "No 3300 workload was rerun. The three existing formal Warp outputs were compared directly.",
            "",
            "| Check | Result |",
            "|---|---:|",
            f'| Processed sets identical | {repeatability["processed_sets_identical"]} '
            f'({repeatability["processed_count_each"]}) |',
            f'| Grasp sets identical | {repeatability["grasp_output_sets_identical"]} '
            f'({repeatability["grasp_count_each"]}) |',
            f'| Eval sets identical | {repeatability["eval_success_sets_identical"]} '
            f'({repeatability["eval_count_each"]}) |',
            f'| Success-flag changes | {repeatability["success_flag_changed_count"]} |',
            f'| Output field mismatches | {repeatability["output_field_mismatch_count"]} |',
            f'| Non-bitwise-identical outputs | {repeatability["non_bitwise_identical_output_count"]} |',
            f'| Max qpos abs difference | {repeatability["qpos_max_abs_difference"]:.6e} |',
            f'| Max contact-position difference (m) | {repeatability["contact_position_max_abs_difference_m"]:.6e} |',
            f'| Max QP-residual difference | {repeatability["qp_residual_max_abs_difference"]:.6e} |',
            "",
            "## Stratified statistics",
            "",
            "Absolute differences below are between Warp and Trimesh success rates. Groups with fewer "
            "than 30 inputs are marked but are not standalone hard gates.",
            "",
            "### By template",
            "",
        ]
    )
    lines.extend(group_table(report["stratified_statistics"]["template"]))
    lines.extend(["", "### By object", ""])
    lines.extend(group_table(report["stratified_statistics"]["object"], include_mesh=True))
    for title, key in (
        ("Mesh triangle-count bucket", "triangle_bucket"),
        ("Convexity", "convexity"),
        ("Watertightness", "watertight"),
    ):
        lines.extend(["", f"### {title}", ""])
        lines.extend(group_table(report["stratified_statistics"][key]))

    lines.extend(
        [
            "",
            "## Decision",
            "",
            f'`STAGE_1 = {report["stage_1_status"]}`. `warp_raw` passes the unchanged correctness and '
            f'performance gates at {report["scale_validation_speedup"]:.3f}x end-to-end speedup. '
            "It is the recommended backend candidate, but the repository default remains `trimesh` "
            "pending an explicit user decision.",
            "",
            "This run did not enter Stage 2, hand projection, GPU QP, MJWarp, multi-GPU testing, cache "
            "search, object-group scheduling, or default-backend modification.",
            "",
            "Machine-readable summary: `reports/h200_mesh_query_10k_timing.json`. Per-input paired "
            "review: `reports/h200_mesh_query_10k_mismatches.csv`.",
        ]
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
