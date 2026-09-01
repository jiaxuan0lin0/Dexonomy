#!/usr/bin/env python3
"""Lab-only real p48 saturation gate using the production scene chunker.

This is deliberately a thin adapter around the already exact p40 forkserver
gate.  It changes only the bounded worker count and restores the production
assignment function object.  For 330 records production computes split size
seven and therefore emits exactly 48 non-empty canonical chunks.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from tools.accel_lab import grasp_forkserver_real_p40_gate as base

WORKERS = 48
REFERENCE_WORKERS = 40
R2_WALL_SECONDS = 76.866922
MINIMUM_MEANINGFUL_SPEEDUP_VS_R2 = 1.03
GPU_MEMORY_LIMIT_MIB = 76 * 1024
P56_ELIGIBLE_GPU_PEAK_MIB = 64 * 1024
ESTIMATED_GPU_PEAK_GIB = 51.07 * WORKERS / 37
ALLOWED_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_forkserver_real_p48"
)
_PRODUCTION_ASSIGNMENT = None
_PRODUCTION_GRASP = None
_BASE_REFERENCE_GATE = None


def _static_gate() -> dict[str, object]:
    source = (REPOSITORY / "dexonomy/op/gen_grasp_admm.py").read_text()
    checks = {
        "production_assignment_function_object_retained": (
            _PRODUCTION_ASSIGNMENT is None
            or _PRODUCTION_GRASP._assign_scene_units_to_gpus
            is _PRODUCTION_ASSIGNMENT
        ),
        "production_ceil_chunker_contract_retained": (
            "split_size = max(1, (total_records + target_tasks - 1) // target_tasks)"
            in source
        ),
        "p48_arithmetic_is_exact": (330 + 48 - 1) // 48 == 7
        and (330 + 7 - 1) // 7 == 48,
        "fixed_scope": base.INPUTS == 330 and base.EXPECTED_QP_CALLS == 33000,
    }
    return {"passed": all(checks.values()), "checks": checks}


def _assignment_audit(inventory, cfg_dict, grasp, baseline):
    scene = grasp.SceneInputUnit(inventory.scene_key, inventory.refs)
    loads = [0]
    assignments = _PRODUCTION_ASSIGNMENT(
        (scene,),
        cfg_dict=cfg_dict,
        gpu_ids=(base.GPU_ID,),
        process_per_gpu=WORKERS,
        gpu_loads=loads,
        test_target_tasks_per_worker=1,
    )
    chunks = assignments[0]
    sizes = tuple(len(chunk.params) for chunk in chunks)
    flattened = tuple(param[0] for chunk in chunks for param in chunk.params)
    raw_sha, nc_mix = baseline._read_selected_raw(flattened)
    checks = {
        "production_function_object_used": grasp._assign_scene_units_to_gpus
        is _PRODUCTION_ASSIGNMENT,
        "exactly_48_nonempty_chunks": len(chunks) == WORKERS and all(sizes),
        "production_sizes_are_47x7_plus_1x1": sizes == (7,) * 47 + (1,),
        "canonical_union_and_order_exact": flattened == inventory.refs,
        "relative_paths_exact": tuple(x.logical_path for x in flattened)
        == inventory.relative_paths,
        "raw_hashes_exact": dict(sorted(raw_sha.items())) == inventory.raw_sha256,
        "official_nc_mix_exact": dict(sorted(nc_mix.items())) == inventory.nc_mix,
        "gpu_load_exact": loads == [base.INPUTS],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "chunk_count": len(chunks),
        "chunk_sizes": list(sizes),
        "canonical_relative_order_sha256": baseline._order_sha256(
            tuple(x.logical_path for x in flattened)
        ),
    }


def _r2_gate(r2_root: Path, _assignment):
    report_path = r2_root / "report.json"
    report = json.loads(report_path.read_text())
    checks = {
        "r2_exact": report.get("scientific_output_comparison", {}).get("exact")
        is True,
        "r2_wall_matches_locked_baseline": abs(
            float(report.get("candidate_run", {}).get("wall_seconds"))
            - R2_WALL_SECONDS
        ) < 1e-5,
    }
    return {"passed": all(checks.values()), "checks": checks}


def _locked_p40_reference_gate(reference_root: Path, baseline):
    """Audit the completed p40 reference under its original worker count.

    The imported base gate intentionally keys one reference assertion off its
    module-level ``WORKERS`` value.  The p48 candidate needs 48 there for all
    candidate/runtime assertions, but the immutable historical reference was
    and must remain a 40-worker run.  Narrowly restore 40 only while reading
    that reference, then put 48 back before any candidate setup begins.
    """

    if _BASE_REFERENCE_GATE is None:
        raise RuntimeError("base p40 reference gate was not installed")
    candidate_workers = base.WORKERS
    if candidate_workers != WORKERS:
        raise RuntimeError("p48 worker scope changed before reference audit")
    base.WORKERS = REFERENCE_WORKERS
    try:
        return _BASE_REFERENCE_GATE(reference_root, baseline)
    finally:
        base.WORKERS = candidate_workers


def run(args):
    # Configure only this imported lab module.  Production remains byte-for-byte
    # untouched and its original assignment callable is installed by base.run.
    global _PRODUCTION_ASSIGNMENT, _PRODUCTION_GRASP, _BASE_REFERENCE_GATE
    from dexonomy.op import gen_grasp_admm as production_grasp

    _PRODUCTION_GRASP = production_grasp
    _PRODUCTION_ASSIGNMENT = production_grasp._assign_scene_units_to_gpus
    original_base_state = {
        "WORKERS": base.WORKERS,
        "ALLOWED_OUTPUT_PARENT": base.ALLOWED_OUTPUT_PARENT,
        "_static_gate": base._static_gate,
        "_assignment_audit": base._assignment_audit,
        "_r2_scientific_rejudgment": base._r2_scientific_rejudgment,
        "_exact_quotient_remainder_scene_chunks": (
            base._exact_quotient_remainder_scene_chunks
        ),
        "_reference_gate": base._reference_gate,
    }
    _BASE_REFERENCE_GATE = base._reference_gate
    base.WORKERS = WORKERS
    base.ALLOWED_OUTPUT_PARENT = ALLOWED_PARENT
    base._static_gate = _static_gate
    base._assignment_audit = _assignment_audit
    base._r2_scientific_rejudgment = _r2_gate
    base._exact_quotient_remainder_scene_chunks = _PRODUCTION_ASSIGNMENT
    base._reference_gate = _locked_p40_reference_gate
    try:
        report = base.run(args)
    finally:
        for name, value in original_base_state.items():
            setattr(base, name, value)
    run_report = report["candidate_run"]
    gpu = run_report.get("gpu", {})
    peak_mib = gpu.get("memory_used_mib", {}).get("max")
    gpu_errors = gpu.get("errors", [])
    sidecars = run_report.get("cpu_worker_sidecars", {})
    wall = float(run_report["wall_seconds"])
    speedup_vs_r2 = R2_WALL_SECONDS / wall
    p48_checks = {
        "48_of_48_ready": report.get("forkserver_startup", {}).get(
            "worker_pid_count"
        ) == WORKERS,
        "48_of_48_sidecars": sidecars.get("unique_worker_pid_count") == WORKERS
        and sidecars.get("worker_file_count") == WORKERS,
        "gpu_peak_observed": peak_mib is not None,
        "gpu_peak_below_76_gib": peak_mib is not None
        and float(peak_mib) < GPU_MEMORY_LIMIT_MIB,
        "no_gpu_sampler_errors_or_oom": not gpu_errors,
        "base_scientific_gate_exact": report.get("passed") is True,
    }
    performance_checks = {
        "faster_than_p40_r2_by_at_least_3_percent": (
            speedup_vs_r2 >= MINIMUM_MEANINGFUL_SPEEDUP_VS_R2
        ),
    }
    report["schema_version"] = 1
    report["kind"] = "dexonomy_grasp_forkserver_real_p48_production_chunker_gate"
    report["p48_resource_gate"] = {
        "passed": all(p48_checks.values()),
        "checks": p48_checks,
        "gpu_memory_peak_mib": peak_mib,
        "gpu_memory_limit_mib": GPU_MEMORY_LIMIT_MIB,
        "preflight_linear_peak_estimate_gib": ESTIMATED_GPU_PEAK_GIB,
        "maximum_worker_rss_kib": sidecars.get("maximum_worker_rss_kib"),
        "child_cpu_seconds": run_report.get("child_cpu_seconds_all_spawned_children"),
        "child_cpu_utilization_fraction_of_allocated": run_report.get(
            "child_cpu_utilization_fraction_of_allocated"
        ),
    }
    report["p48_performance_gate"] = {
        "passed": all(performance_checks.values()),
        "checks": performance_checks,
        "minimum_meaningful_speedup_vs_r2": MINIMUM_MEANINGFUL_SPEEDUP_VS_R2,
    }
    report["performance"]["speedup_vs_exact_forkserver_p40_r2"] = speedup_vs_r2
    report["performance"]["forkserver_p40_r2_wall_seconds"] = R2_WALL_SECONDS
    report["scope"].update({
        "outer_workers": WORKERS,
        "lab_chunk_count": WORKERS,
        "lab_chunk_sizes": [7] * 47 + [1],
    })
    report["passed"] = report["passed"] and all(p48_checks.values())
    report["p56_eligible"] = (
        report["passed"]
        and all(performance_checks.values())
        and peak_mib is not None
        and float(peak_mib) <= P56_ELIGIBLE_GPU_PEAK_MIB
    )
    if report["passed"] and all(performance_checks.values()):
        report["decision"] = "retain_p48_meaningful_exact_gain"
    elif report["passed"]:
        report["decision"] = "stop_p48_exact_but_no_meaningful_gain"
    else:
        report["decision"] = "stop_p48_resource_or_scientific_failure"
    base._write_json_atomic(args.artifact_root / "report.json", report)
    return report


def main() -> None:
    parser = base._parser()
    parser.description = __doc__
    args = parser.parse_args()
    if args.static_only:
        print(json.dumps(_static_gate(), indent=2, sort_keys=True))
        return
    if args.workers != WORKERS:
        raise ValueError("p48 gate requires --workers 48")
    report = run(args)
    print(json.dumps({
        "decision": report["decision"],
        "passed": report["passed"],
        "wall_seconds": report["candidate_run"]["wall_seconds"],
        "speedup_vs_p40_r2": report["performance"][
            "speedup_vs_exact_forkserver_p40_r2"
        ],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
