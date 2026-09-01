#!/usr/bin/env python3
"""Persistent-pool throughput gate for the raw-exact NC16 p15 x B2 path.

The full r1 A/B/A gate already proves all 100-step scientific boundaries are
raw exact.  This follow-up does not repeat three expensive cold trace runs.
Instead, one spawn/MPS pool captures the scalar and B2 graphs once per PID,
then executes scalar A1, hybrid B2 and scalar A2 as work-conserving queues of
thirty real same-scene pairs.  More tasks than workers expose steady stream
throughput instead of the single fixed-pair straggler in r1.

This is a lab-only timing gate.  It never starts Slurm/MPS, edits production,
writes input records, or touches the original templates.  The companion shell
launcher supplies one private MPS server inside an existing crane5 child step.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import statistics
import sys
import time
import traceback
from typing import Any, Mapping, Sequence


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from tools.accel_lab import grasp_dual_h100_homogeneous_nc16_aba_gate as inventory_gate
from tools.accel_lab import grasp_nc16_hybrid_owner_aba_gate as r1_gate
from tools.accel_lab import grasp_nc16_wide_steady_aba_gate as wide_gate
from tools.accel_lab import grasp_persistent_owner_gate as owner_gate


WORKERS = r1_gate.OWNER_PROCESSES
OWNER_BATCH = r1_gate.OWNER_BATCH
ADMM_STEPS = r1_gate.ADMM_STEPS
NC = r1_gate.NC
TASK_COUNT = 30
TOTAL_LANES = TASK_COUNT * OWNER_BATCH
EXPECTED_JOB_ID = r1_gate.EXPECTED_JOB_ID
EXPECTED_GPU_UUID = r1_gate.EXPECTED_GPU_UUID
MODE_ORDER = ("scalar_a1", "hybrid_b2", "scalar_a2")
ORDER_SEEDS = {"scalar_a1": 2026082701, "hybrid_b2": 2026082702,
               "scalar_a2": 2026082703}
AUTHORITY_REPORT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_nc16_hybrid_owner_aba/"
      "job62495_b2_r1/report.json"
)
ALLOWED_OUTPUT_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/"
      "grasp_nc16_hybrid_owner_throughput"
)
LAUNCHER = (
    REPOSITORY
    / "tools/accel_lab/run_grasp_nc16_hybrid_owner_throughput_gate.sh"
)


GateError = wide_gate.GateError
_require = wide_gate._require
_load_json = wide_gate._load_json
_write_json_fresh = wide_gate._write_json_fresh
_sha256_file = wide_gate._sha256_file


def fresh_artifact_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    allowed = ALLOWED_OUTPUT_PARENT.resolve()
    _require(resolved != allowed and allowed in resolved.parents,
             f"artifact must be a fresh child of {allowed}")
    _require(not resolved.exists() and not resolved.is_symlink(),
             f"artifact already exists: {resolved}")
    return resolved


def _authority_snapshot() -> dict[str, str]:
    return {str(AUTHORITY_REPORT.relative_to(REPOSITORY)):
            _sha256_file(AUTHORITY_REPORT)}


def authority_contract() -> dict[str, Any]:
    report = _load_json(AUTHORITY_REPORT)
    perf = report["performance"]
    exact = report["exactness"]
    fast = report["fast_path"]
    checks = {
        "r1_gate_passed": bool(report["passed"]),
        "full_100_step_raw_exact": bool(exact["passed"]),
        "both_traced_waves_raw_exact": all(
            bool(value)
            for value in exact["per_lane_full_100_step_raw_trace"].values()
        ),
        "r1_fast_path_passed": bool(fast["passed"]),
        "r1_zero_fallback": bool(fast["zero_fallback"]),
        "r1_zero_early_stop": bool(fast["zero_early_stop"]),
        "r1_zero_oom": bool(fast["zero_oom"]),
        "r1_a_bracket_stable": bool(perf["a_stable_at_10_percent"]),
        "r1_topology_matches": (
            int(report["scope"]["owner_processes"]) == WORKERS
            and int(report["scope"]["owner_batch"]) == OWNER_BATCH
            and int(report["scope"]["admm_steps"]) == ADMM_STEPS
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "report": str(AUTHORITY_REPORT.relative_to(REPOSITORY)),
        "sha256": _sha256_file(AUTHORITY_REPORT),
        "r1_performance": dict(perf),
    }


def corrected_r1_diagnosis() -> dict[str, Any]:
    report = _load_json(AUTHORITY_REPORT)
    perf = report["performance"]
    evidence = report["evidence_model"]
    predicted = evidence["recommended"]
    b_wave = next(
        wave for wave in report["mode_reports"]["hybrid_owner"]["waves"]
        if wave["name"] == "steady_timing"
    )
    a_fast = min(
        float(perf["scalar_a1_steady_timing_seconds"]),
        float(perf["scalar_a2_steady_timing_seconds"]),
    )
    b_wall = float(perf["hybrid_owner_steady_timing_seconds"])
    task_mean = float(b_wave["owner_task_wall_seconds"]["mean"])
    task_max = float(b_wave["owner_task_wall_seconds"]["max"])
    predicted_wall = float(predicted["host_linear_wall_seconds"])
    return {
        "invalid_assumption": (
            "The old model multiplied the measured B8 owner wall by 2/8. "
            "That incorrectly scales 100 Python waves, graph launches, Warp "
            "queries and CPU/GPU synchronization as if every cost were per-lane."
        ),
        "old_expected_speedup_interval": list(predicted["expected_speedup_interval"]),
        "old_host_linear_wall_seconds": predicted_wall,
        "observed_b2_wall_seconds": b_wall,
        "old_wall_underprediction_factor": b_wall / predicted_wall,
        "observed_r1_speedup": float(perf["conservative_speedup_min_a_over_b"]),
        "fixed_pair_task_mean_seconds": task_mean,
        "fixed_pair_task_max_seconds": task_max,
        "fixed_pair_max_over_mean": task_max / task_mean,
        "single_batch_optimistic_dynamic_floor_seconds": task_mean,
        "single_batch_optimistic_dynamic_speedup_ceiling": a_fast / task_mean,
        "gpu_util_percent": {
            "scalar_a1": float(next(
                wave for wave in report["mode_reports"]["scalar_before"]["waves"]
                if wave["name"] == "steady_timing"
            )["gpu_telemetry"]["gpu_util_percent"]["mean"]),
            "hybrid_b2": float(b_wave["gpu_telemetry"]["gpu_util_percent"]["mean"]),
            "scalar_a2": float(next(
                wave for wave in report["mode_reports"]["scalar_after"]["waves"]
                if wave["name"] == "steady_timing"
            )["gpu_telemetry"]["gpu_util_percent"]["mean"]),
        },
        "synchronization_chain": [
            "wide preprocess then grasp_batch.detach().cpu().numpy() GPU sync",
            "wait for both Clarabel futures before residual/backward/commit",
            "run both Sharpa projection and MuJoCo hand steps serially per owner",
        ],
    }


def throughput_plan(
    inventory: inventory_gate.HomogeneousInventory,
) -> dict[str, Any]:
    scene_indices = tuple(r1_gate.screen_gate.SCENE_SPREAD_ORDER[:TASK_COUNT])
    _require(len(scene_indices) == TASK_COUNT
             and len(set(scene_indices)) == TASK_COUNT,
             "throughput plan needs thirty unique scenes")
    tasks: list[dict[str, Any]] = []
    lanes: list[dict[str, Any]] = []
    for task_index, scene_index in enumerate(scene_indices):
        scene = inventory.scenes[int(scene_index)]
        records = []
        for record_index in (0, 1):
            ref = scene.refs[record_index]
            lane = len(lanes)
            item = {
                "lane": lane,
                "task_index": task_index,
                "scene_index": int(scene_index),
                "record_index": record_index,
                "scene_key": list(scene.scene_key),
                "bundle_path": str(ref.bundle_path),
                "logical_path": str(ref.logical_path),
                "logical_input_path": str(scene.logical_paths[record_index]),
                "raw_sha256": str(inventory.raw_sha256[ref.logical_path]),
            }
            lanes.append(item)
            records.append(item)
        tasks.append({
            "task_index": task_index,
            "scene_index": int(scene_index),
            "scene_key": list(scene.scene_key),
            "records": records,
        })
    return {
        "task_count": len(tasks),
        "lane_count": len(lanes),
        "unique_scene_count": len({tuple(task["scene_key"]) for task in tasks}),
        "unique_record_count": len({lane["logical_path"] for lane in lanes}),
        "tasks": tasks,
        "lanes": lanes,
    }


def mode_task_order(mode: str) -> tuple[int, ...]:
    _require(mode in MODE_ORDER, f"unknown mode {mode}")
    values = list(range(TASK_COUNT))
    random.Random(ORDER_SEEDS[mode]).shuffle(values)
    return tuple(values)


def static_audit() -> dict[str, Any]:
    inventory = inventory_gate.load_homogeneous_inventory()
    plan = throughput_plan(inventory)
    authority = authority_contract()
    orders = {mode: list(mode_task_order(mode)) for mode in MODE_ORDER}
    checks = {
        "r1_is_valid_exactness_authority": bool(authority["passed"]),
        "thirty_real_pair_tasks": (
            plan["task_count"] == TASK_COUNT
            and plan["lane_count"] == TOTAL_LANES
            and plan["unique_scene_count"] == TASK_COUNT
            and plan["unique_record_count"] == TOTAL_LANES
        ),
        "every_task_is_one_same_scene_pair": all(
            len(task["records"]) == OWNER_BATCH
            and len({tuple(item["scene_key"]) for item in task["records"]}) == 1
            for task in plan["tasks"]
        ),
        "queue_has_more_tasks_than_workers": TASK_COUNT > WORKERS,
        "orders_are_complete_permutations": all(
            sorted(order) == list(range(TASK_COUNT)) for order in orders.values()
        ),
        "mode_orders_are_distinct": len({tuple(order) for order in orders.values()}) == 3,
        "single_persistent_pool": True,
        "only_two_graph_warm_phases": True,
        "full_100_steps_no_early_stop": ADMM_STEPS == 100,
        "original_template_count_is_33": wide_gate._template_snapshot()["count"] == 33,
        "launcher_exists": LAUNCHER.is_file(),
    }
    return {
        "schema": "dexonomy-sharpa-nc16-hybrid-throughput-static-v1",
        "passed": all(checks.values()),
        "checks": checks,
        "scope": {
            "worker_processes": WORKERS,
            "owner_batch": OWNER_BATCH,
            "task_count_per_measured_mode": TASK_COUNT,
            "lane_count_per_measured_mode": TOTAL_LANES,
            "admm_steps": ADMM_STEPS,
            "mode_order": list(MODE_ORDER),
            "dispatch": "imap_unordered chunksize=1",
            "pool_lifetime": "one pool for warm scalar, warm B2, A1, B, A2",
            "cold_trace_repetitions": 0,
            "graph_capture_phases": ["warm_scalar", "warm_hybrid_b2"],
        },
        "authority": authority,
        "corrected_r1_diagnosis": corrected_r1_diagnosis(),
        "orders": orders,
        "plan": plan,
        "immutability": {
            "production_sources": wide_gate._source_snapshot(),
            "original_templates": wide_gate._template_snapshot(),
            "authority_report": _authority_snapshot(),
        },
    }


class _ImmediateBarrier:
    """Process-local barrier replacement for work-conserving measured tasks."""

    @staticmethod
    def wait(timeout: float | None = None) -> int:
        del timeout
        return 0


def _pool_initializer(barrier, expected_uuid: str) -> None:
    # Reuse the already-certified r1 task implementations and their persistent
    # per-process graph/owner state.  Only measured dispatch replaces the wave
    # barrier with an immediate process-local object.
    r1_gate._hybrid_pool_initializer(barrier, expected_uuid)
    wide_gate._scalar_pool_initializer(barrier, expected_uuid)


def _dispatch_task(payload: Mapping[str, Any]) -> dict[str, Any]:
    action = str(payload["action"])
    task = dict(payload.get("task", {}))
    started = time.perf_counter()
    if action == "scalar":
        result = wide_gate._scalar_chunk_task(task)
    elif action == "hybrid":
        real_barrier = r1_gate._HYBRID_BARRIER
        if not bool(payload.get("barrier", False)):
            r1_gate._HYBRID_BARRIER = _ImmediateBarrier()
        try:
            result = r1_gate._hybrid_owner_task(task)
        finally:
            r1_gate._HYBRID_BARRIER = real_barrier
    elif action == "close":
        result = r1_gate._hybrid_owner_task({"action": "close"})
    else:
        raise GateError(f"unknown pool action: {action}")
    return {
        "action": action,
        "task_index": payload.get("task_index"),
        "pid": int(result["pid"]),
        "service_seconds": time.perf_counter() - started,
        "result": result,
    }


def _task_payload(
    task: Mapping[str, Any], *, action: str, config: Mapping[str, Any],
    gpu: int, barrier: bool, name: str,
) -> dict[str, Any]:
    return {
        "action": action,
        "task_index": int(task["task_index"]),
        "barrier": bool(barrier),
        "task": {
            "name": str(name),
            "owner_index": int(task["task_index"]),
            "scene_key": list(task["scene_key"]),
            "records": list(task["records"]),
            "config": config,
            "gpu": int(gpu),
            "trace_enabled": False,
            "trace_root": "unused-no-trace",
            "barrier": bool(barrier),
        },
    }


def _barrier_warm(
    pool, plan: Mapping[str, Any], *, action: str,
    config: Mapping[str, Any], gpu: int,
) -> dict[str, Any]:
    # Fifteen blocking tasks force exactly one warm/capture task into every PID.
    seed_task = plan["tasks"][0]
    payloads = [
        _task_payload(seed_task, action=action, config=config, gpu=gpu,
                      barrier=True,
                      name="cold_trace" if action == "hybrid" else "warm_scalar")
        for _ in range(WORKERS)
    ]
    started = time.perf_counter()
    reports = list(pool.map(_dispatch_task, payloads, chunksize=1))
    wall = time.perf_counter() - started
    pids = {int(item["pid"]) for item in reports}
    barrier_indices = sorted(
        int(item["result"]["barrier_index"]) for item in reports
    )
    _require(len(pids) == WORKERS and barrier_indices == list(range(WORKERS)),
             f"{action} did not warm every persistent PID")
    if action == "hybrid":
        captures = sum(
            int(item["result"]["owner_diagnostics_delta"]
                ["graph_capture_by_nc"].get(str(NC), 0))
            for item in reports
        )
    else:
        captures = sum(
            int(lane["runtime_delta"]["counts"].get(
                "qp_cuda_graph_cache_miss_count", 0))
            for item in reports for lane in item["result"]["lanes"]
        )
    _require(captures == WORKERS,
             f"{action} graph captures {captures} != {WORKERS}")
    return {
        "action": action,
        "wall_seconds": wall,
        "worker_pids": sorted(pids),
        "graph_capture_count": captures,
        "task_count": len(reports),
        "included_in_performance": False,
    }


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    _require(bool(ordered), "percentile received no values")
    index = min(len(ordered) - 1, max(0, int(round(
        fraction * (len(ordered) - 1)
    ))))
    return ordered[index]


def summarize_queue(
    mode: str, wall_seconds: float, reports: Sequence[Mapping[str, Any]],
    telemetry: Mapping[str, Any],
) -> dict[str, Any]:
    _require(mode in MODE_ORDER and wall_seconds > 0.0,
             "invalid measured queue")
    _require(len(reports) == TASK_COUNT, "measured queue lost a task")
    indices = sorted(int(item["task_index"]) for item in reports)
    _require(indices == list(range(TASK_COUNT)),
             "measured queue duplicated or omitted a task")
    pids = {int(item["pid"]) for item in reports}
    _require(len(pids) == WORKERS,
             f"measured queue used only {len(pids)}/{WORKERS} PIDs")
    service = [float(item["service_seconds"]) for item in reports]
    counts = Counter(int(item["pid"]) for item in reports)
    graph_misses = 0
    fallback = 0
    early_stop = 0
    oom = 0
    if mode.startswith("scalar"):
        for item in reports:
            for lane in item["result"]["lanes"]:
                runtime_counts = lane["runtime_delta"]["counts"]
                graph_misses += int(runtime_counts.get(
                    "qp_cuda_graph_cache_miss_count", 0
                ))
                fallback += int(runtime_counts.get(
                    "qp_cuda_graph_fallback_count", 0
                ))
                early_stop += int(lane["terminated"])
                oom += int(lane["oom_count"])
    else:
        for item in reports:
            result = item["result"]
            graph_misses += sum(
                int(value) for value in result["owner_diagnostics_delta"]
                ["graph_capture_by_nc"].values()
            )
            fallback += int(result["fallback_count"])
            early_stop += int(result["early_stop_count"])
            oom += int(result["oom_count"])
    _require(graph_misses == fallback == early_stop == oom == 0,
             "measured queue left the warm exact fast path")
    work_floor = sum(service) / WORKERS
    return {
        "mode": mode,
        "wall_seconds": float(wall_seconds),
        "task_count": TASK_COUNT,
        "lane_count": TOTAL_LANES,
        "dynamic_lane_steps": TOTAL_LANES * ADMM_STEPS,
        "lane_steps_per_second": TOTAL_LANES * ADMM_STEPS / wall_seconds,
        "worker_pids": sorted(pids),
        "tasks_per_pid": {str(pid): int(count) for pid, count in sorted(counts.items())},
        "service_seconds": {
            "sum": sum(service),
            "mean": statistics.fmean(service),
            "min": min(service),
            "p50": _percentile(service, 0.50),
            "p90": _percentile(service, 0.90),
            "max": max(service),
        },
        "work_conserving_floor_seconds": work_floor,
        "scheduling_and_tail_tax_seconds": max(0.0, wall_seconds - work_floor),
        "scheduling_efficiency": min(1.0, work_floor / wall_seconds),
        "graph_capture_miss_count": graph_misses,
        "fallback_count": fallback,
        "early_stop_count": early_stop,
        "oom_count": oom,
        "fast_path_contract_passed": True,
        "gpu_telemetry": telemetry,
    }


def summarize_performance(
    a1: Mapping[str, Any], candidate: Mapping[str, Any],
    a2: Mapping[str, Any],
) -> dict[str, Any]:
    walls = tuple(float(item["wall_seconds"]) for item in (a1, candidate, a2))
    _require(all(value > 0.0 for value in walls), "timing wall must be positive")
    a_mean = statistics.fmean((walls[0], walls[2]))
    spread = abs(walls[0] - walls[2]) / a_mean
    speedup = min(walls[0], walls[2]) / walls[1]
    return {
        "scalar_a1_wall_seconds": walls[0],
        "hybrid_b2_wall_seconds": walls[1],
        "scalar_a2_wall_seconds": walls[2],
        "a_relative_spread": spread,
        "a_stable_at_10_percent": spread <= 0.10,
        "conservative_speedup_min_a_over_b": speedup,
        "formula": "min(A1,A2) / B for identical sixty-lane queues",
        "profitable_at_1p08": speedup >= 1.08,
        "all_graph_capture_excluded": True,
        "raw_exactness_reused_from_authority": True,
    }


def _run_controller(args: argparse.Namespace) -> int:
    artifact = fresh_artifact_root(args.artifact_root)
    _require(os.environ.get("SLURM_JOB_ID", os.environ.get("SLURM_JOBID"))
             == EXPECTED_JOB_ID, f"runtime is pinned to job {EXPECTED_JOB_ID}")
    _require(int(os.environ.get("SLURM_CPUS_PER_TASK", "0") or 0) == 60,
             "runtime requires exactly 60 allocated CPUs")
    environment = wide_gate._validate_child_environment(
        {"expected_gpu_uuid": str(args.expected_gpu_uuid)}
    )
    artifact.mkdir(parents=True)
    static = static_audit()
    _require(static["passed"], f"static audit failed: {static['checks']}")
    _write_json_fresh(artifact / "static_audit.json", static)
    plan = static["plan"]
    input_before = wide_gate._selected_input_snapshot(plan)
    source_before = wide_gate._source_snapshot()
    templates_before = wide_gate._template_snapshot()
    authority_before = _authority_snapshot()

    context = mp.get_context("spawn")
    barrier = context.Barrier(WORKERS)
    pool = context.Pool(
        processes=WORKERS,
        initializer=_pool_initializer,
        initargs=(barrier, str(args.expected_gpu_uuid)),
    )
    warm_reports: list[dict[str, Any]] = []
    mode_reports: dict[str, Any] = {}
    controller_started = time.perf_counter()
    try:
        warm_scalar_config = wide_gate._wave_config(
            artifact / "warm_scalar", int(args.gpu), WORKERS
        )
        warm_reports.append(_barrier_warm(
            pool, plan, action="scalar", config=warm_scalar_config,
            gpu=int(args.gpu),
        ))
        warm_hybrid_config = wide_gate._wave_config(
            artifact / "warm_hybrid_b2", int(args.gpu), WORKERS
        )
        warm_reports.append(_barrier_warm(
            pool, plan, action="hybrid", config=warm_hybrid_config,
            gpu=int(args.gpu),
        ))
        warm_pid_set = set(warm_reports[0]["worker_pids"])
        _require(set(warm_reports[1]["worker_pids"]) == warm_pid_set,
                 "scalar and B2 were not warmed in the same PID set")

        for mode in MODE_ORDER:
            action = "hybrid" if mode == "hybrid_b2" else "scalar"
            mode_root = artifact / mode
            config = wide_gate._wave_config(mode_root, int(args.gpu), WORKERS)
            by_index = {int(task["task_index"]): task for task in plan["tasks"]}
            payloads = [
                _task_payload(
                    by_index[index], action=action, config=config,
                    gpu=int(args.gpu), barrier=False, name="steady_timing",
                )
                for index in mode_task_order(mode)
            ]
            sampler = owner_gate._GpuSampler(str(args.expected_gpu_uuid), 0.10)
            sampler.start()
            started = time.perf_counter()
            reports = list(pool.imap_unordered(
                _dispatch_task, payloads, chunksize=1
            ))
            wall = time.perf_counter() - started
            telemetry = sampler.finish()
            _require(not telemetry["errors"] and telemetry["sample_count"] >= 1,
                     f"GPU telemetry failed for {mode}: {telemetry}")
            mode_reports[mode] = summarize_queue(mode, wall, reports, telemetry)
            _require(set(mode_reports[mode]["worker_pids"]) == warm_pid_set,
                     f"{mode} did not retain the warmed PID set")

        close_reports = list(pool.map(
            _dispatch_task,
            [{"action": "close"} for _ in range(WORKERS)],
            chunksize=1,
        ))
        _require(
            {int(item["pid"]) for item in close_reports} == warm_pid_set
            and all(bool(item["result"]["closed"]) for item in close_reports),
            "not every persistent B2 owner closed cleanly",
        )
    finally:
        pool.close()
        pool.join()

    performance = summarize_performance(
        mode_reports["scalar_a1"], mode_reports["hybrid_b2"],
        mode_reports["scalar_a2"],
    )
    immutability = {
        "selected_inputs_unchanged": (
            wide_gate._selected_input_snapshot(plan) == input_before
        ),
        "production_sources_unchanged": wide_gate._source_snapshot() == source_before,
        "original_33_templates_unchanged": wide_gate._template_snapshot() == templates_before,
        "authority_report_unchanged": _authority_snapshot() == authority_before,
    }
    passed = bool(
        performance["a_stable_at_10_percent"]
        and all(item["fast_path_contract_passed"] for item in mode_reports.values())
        and all(immutability.values())
        and static["authority"]["passed"]
    )
    report = {
        "schema": "dexonomy-sharpa-nc16-hybrid-throughput-v1",
        "passed": passed,
        "artifact_root": str(artifact),
        "scope": static["scope"],
        "environment": environment,
        "authority": static["authority"],
        "corrected_r1_diagnosis": static["corrected_r1_diagnosis"],
        "warmup": warm_reports,
        "mode_reports": mode_reports,
        "performance": performance,
        "immutability": immutability,
        "controller_wall_seconds": time.perf_counter() - controller_started,
        "decision": (
            "hybrid_b2_stream_profitable" if passed and performance["profitable_at_1p08"]
            else "hybrid_b2_stream_not_profitable" if passed
            else "inconclusive_unstable_a_or_fast_path"
        ),
    }
    _write_json_fresh(artifact / "report.json", report)
    print(json.dumps({"passed": passed, "decision": report["decision"],
                      "report": str(artifact / "report.json")}, sort_keys=True))
    return 0 if passed else 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    static = sub.add_parser("static-audit")
    static.add_argument("--output", type=Path)
    run = sub.add_parser("run")
    run.add_argument("artifact_root", type=Path)
    run.add_argument("--gpu", type=int, default=0)
    run.add_argument("--expected-gpu-uuid", default=EXPECTED_GPU_UUID)
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        if args.command == "static-audit":
            report = static_audit()
            if args.output is not None:
                _write_json_fresh(args.output.resolve(), report)
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0 if report["passed"] else 2
        if args.command == "run":
            return _run_controller(args)
        raise GateError(f"unknown command: {args.command}")
    except Exception as error:
        traceback.print_exc()
        print(json.dumps({"passed": False, "error": str(error)}, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
