#!/usr/bin/env python3
"""Full-100-step raw-exact gate for the NC16 p15 x B2 hybrid topology.

The current production reference is fifteen independent scalar MPS workers.
The rejected B32 experiment replaced all of them with one wide owner and made
the CPU/MuJoCo part serial.  This lab-only gate keeps the same fifteen MPS
processes, but gives every process one exact two-lane owner.  The two lanes are
different real records from the same scene, so Warp grouping never crosses a
mesh and the host work remains parallel across fifteen processes.

Each fresh A/B/A mode runs a cold traced wave, a graph-warm traced wave and an
untraced timing replay.  Every traced lane covers all four scientific
boundaries for all 100 ADMM steps.  A1, B and A2 must have identical raw trace
manifests.  There is no early stop, fallback, OOM allowance or relaxed numeric
comparison.  Only ``min(A1, A2) / B`` is reported and the A bracket must drift
by at most ten percent.

This file never starts Slurm or MPS and never edits production code, packed
inputs, the original 33 templates or prior reports.  Use the companion
launcher only inside a dedicated one-H100/60-CPU child step of job 62495.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback
from typing import Any, Mapping, Sequence


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from dexonomy.util.packed_dataset import PackedRecordRef
from tools.accel_lab import grasp_dual_h100_homogeneous_nc16_aba_gate as inventory_gate
from tools.accel_lab import grasp_nc16_gpu_island_width_gate as screen_gate
from tools.accel_lab import grasp_nc16_wide_steady_aba_gate as wide_gate
from tools.accel_lab import grasp_persistent_owner_gate as owner_gate


ADMM_STEPS = 100
NC = 16
OWNER_PROCESSES = 15
OWNER_BATCH = 2
TOTAL_LANES = OWNER_PROCESSES * OWNER_BATCH
CPU_SOLVER_WORKERS_PER_OWNER = OWNER_BATCH
EXPECTED_JOB_ID = wide_gate.EXPECTED_JOB_ID
EXPECTED_GPU_UUID = wide_gate.EXPECTED_GPU_UUID
TEMPLATE_NAME = wide_gate.TEMPLATE_NAME
MODE_ORDER = ("scalar_before", "hybrid_owner", "scalar_after")
WAVE_DEFINITIONS = wide_gate.WAVE_DEFINITIONS
TRACE_PHASES = wide_gate.TRACE_PHASES
ALLOWED_OUTPUT_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_nc16_hybrid_owner_aba"
)
LAUNCHER = REPOSITORY / "tools/accel_lab/run_grasp_nc16_hybrid_owner_aba_gate.sh"
THREE_STEP_REPORT = wide_gate.THREE_STEP_REPORT
FULL_B32_REPORT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_nc16_wide_steady_aba/"
    "job62495_b32_r1/report.json"
)
B8_BREAKDOWN_REPORT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/"
    "persistent_owner_breakdown_nc16_w8_job62495_r1/report.json"
)
AUTHORITY_REPORTS = (THREE_STEP_REPORT, FULL_B32_REPORT, B8_BREAKDOWN_REPORT)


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
    return {str(path.relative_to(REPOSITORY)): _sha256_file(path)
            for path in AUTHORITY_REPORTS}


def hybrid_plan(
    inventory: inventory_gate.HomogeneousInventory, wave: str
) -> dict[str, Any]:
    """Thirty unique real lanes as fifteen same-scene B2 owner tasks."""

    _require(wave in ("cold", "steady"), f"unknown wave: {wave}")
    record_indices = (2, 3) if wave == "cold" else (0, 1)
    scene_indices = tuple(screen_gate.SCENE_SPREAD_ORDER[:OWNER_PROCESSES])
    _require(len(scene_indices) == OWNER_PROCESSES
             and len(set(scene_indices)) == OWNER_PROCESSES,
             "hybrid scene inventory is not fifteen unique scenes")
    lanes: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    for owner_index, scene_index in enumerate(scene_indices):
        scene = inventory.scenes[int(scene_index)]
        group_lanes = []
        for record_index in record_indices:
            lane = len(lanes)
            ref = scene.refs[int(record_index)]
            lanes.append(
                {
                    "lane": lane,
                    "owner_index": owner_index,
                    "scene_index": int(scene_index),
                    "record_index": int(record_index),
                    "scene_key": list(scene.scene_key),
                    "bundle_path": str(ref.bundle_path),
                    "logical_path": str(ref.logical_path),
                    "logical_input_path": str(scene.logical_paths[int(record_index)]),
                    "raw_sha256": str(inventory.raw_sha256[ref.logical_path]),
                }
            )
            group_lanes.append(lane)
        groups.append(
            {
                "owner_index": owner_index,
                "scene_key": list(scene.scene_key),
                "lanes": group_lanes,
            }
        )
    return {
        "wave": wave,
        "width": TOTAL_LANES,
        "contact_count": NC,
        "owner_processes": OWNER_PROCESSES,
        "owner_batch": OWNER_BATCH,
        "unique_lane_count": len({item["logical_path"] for item in lanes}),
        "unique_scene_count": len({tuple(item["scene_key"]) for item in lanes}),
        "maximum_lanes_per_scene": max(
            Counter(tuple(item["scene_key"]) for item in lanes).values()
        ),
        "geometry_groups": groups,
        "lanes": lanes,
    }


def evidence_model() -> dict[str, Any]:
    """Read-only, conservative topology model from completed crane5 gates."""

    screen = _load_json(THREE_STEP_REPORT)
    full = _load_json(FULL_B32_REPORT)
    breakdown = _load_json(B8_BREAKDOWN_REPORT)
    screen_interpretation = wide_gate.interpret_three_step_report()
    _require(bool(screen["passed"]) and bool(full["passed"])
             and bool(breakdown["passed"]), "an authority report did not pass")
    _require(int(screen["scope"]["dynamic_steps"]) == 3,
             "width screen is no longer the three-step authority")
    _require(int(full["scope"]["admm_steps"]) == ADMM_STEPS
             and int(full["scope"]["width"]) == 32,
             "full B32 authority changed")
    _require(int(breakdown["scope"]["admm_steps"]) == ADMM_STEPS
             and int(breakdown["scope"]["width"]) == 8,
             "B8 breakdown authority changed")

    p15_wall = min(
        float(full["performance"]["scalar_a1_steady_timing_seconds"]),
        float(full["performance"]["scalar_a2_steady_timing_seconds"]),
    )
    p15_report = full["mode_reports"]["scalar_after"]
    p15_timing = wide_gate._wave(p15_report, "steady_timing")
    p15_util = float(p15_timing["gpu_telemetry"]["gpu_util_percent"]["mean"])
    p15_memory = float(p15_timing["gpu_telemetry"]["memory_used_mib"]["max"])
    p15_power = float(p15_timing["gpu_telemetry"]["power_watts"]["max"])
    p15_lane_steps_per_second = 32 * ADMM_STEPS / p15_wall
    utilization_capacity = p15_lane_steps_per_second / (p15_util / 100.0)

    b32_wave = wide_gate._wave(full["mode_reports"]["wide_owner"], "steady_timing")
    b8_wave = next(
        item for item in breakdown["waves"] if item["name"] == "serial_measured"
    )
    b8_wall = float(b8_wave["wall_seconds"])
    b8_memory = float(breakdown["gpu_telemetry"]["memory_used_mib"]["max"])
    estimated_context_memory = max(p15_memory, OWNER_PROCESSES * b8_memory)

    alternatives = []
    for processes, batch in ((15, 2), (8, 4), (4, 8)):
        lanes = processes * batch
        host_linear_wall = b8_wall * batch / 8.0
        current_equivalent_wall = lanes * ADMM_STEPS / p15_lane_steps_per_second
        alternatives.append(
            {
                "processes": processes,
                "batch": batch,
                "lanes": lanes,
                "cpu_execution_slots": processes * (1 + batch),
                "estimated_memory_mib": processes * b8_memory,
                "host_linear_wall_seconds": host_linear_wall,
                "host_linear_speedup_vs_current_p15_throughput": (
                    current_equivalent_wall / host_linear_wall
                ),
                "ideal_lane_steps_per_second": lanes * ADMM_STEPS / host_linear_wall,
            }
        )

    hybrid = alternatives[0]
    gpu_capacity_wall = TOTAL_LANES * ADMM_STEPS / utilization_capacity
    current_width30_wall = TOTAL_LANES * ADMM_STEPS / p15_lane_steps_per_second
    return {
        "authorities": _authority_snapshot(),
        "three_step_screen": {
            "raw_exact_all_widths": all(
                bool(item["raw_trace_a1_b_a2_exact"])
                for item in screen_interpretation["rows"]
            ),
            "stable_a_bracket_any_width": any(
                bool(item["a_stable_at_10_percent"])
                for item in screen_interpretation["rows"]
            ),
            "rows": [
                {
                    "width": int(item["width"]),
                    "a_relative_spread": float(item["a_relative_spread"]),
                    "conservative_gpu_component_speedup": float(
                        item["conservative_gpu_component_speedup"]
                    ),
                    "conservative_object_speedup": float(
                        item["conservative_object_speedup"]
                    ),
                }
                for item in screen_interpretation["rows"]
            ],
            "interpretation": (
                "B8 showed a raw-exact 16.96x GPU-component screen, but every "
                "three-step A bracket drifted beyond 10%; full-100 B32 then "
                "measured only 0.140x endpoint. Component capacity is therefore "
                "not an endpoint speed claim."
            ),
        },
        "observed": {
            "p15_b32_wall_seconds": p15_wall,
            "p15_lane_steps_per_second": p15_lane_steps_per_second,
            "p15_gpu_util_mean_percent": p15_util,
            "p15_gpu_memory_peak_mib": p15_memory,
            "p15_power_peak_watts": p15_power,
            "b32_wall_seconds": float(b32_wave["wall_seconds"]),
            "b32_object_host_seconds": float(
                b32_wave["stage_host_seconds"]["wide_object_host_seconds"]
            ),
            "b32_hand_mujoco_dual_host_seconds": float(
                b32_wave["stage_host_seconds"]["hand_mujoco_dual_host_seconds"]
            ),
            "b32_gpu_util_mean_percent": float(
                b32_wave["gpu_telemetry"]["gpu_util_percent"]["mean"]
            ),
            "b32_gpu_memory_peak_mib": float(
                b32_wave["gpu_telemetry"]["memory_used_mib"]["max"]
            ),
            "b8_serial_owner_wall_seconds": b8_wall,
            "b8_serial_object_host_seconds": float(
                b8_wave["wide_object_100step_host_seconds"]
            ),
            "b8_serial_hand_wall_seconds": float(
                b8_wave["hand_mujoco_dual_100step_wall_seconds"]
            ),
            "b8_owner_memory_peak_mib": b8_memory,
        },
        "alternatives": alternatives,
        "recommended": {
            **hybrid,
            "same_mps_context_count_as_p15": True,
            "current_width30_wall_from_p15_throughput_seconds": current_width30_wall,
            "gpu_utilization_linear_capacity_lane_steps_per_second": (
                utilization_capacity
            ),
            "gpu_capacity_floor_wall_seconds": gpu_capacity_wall,
            "gpu_capacity_ceiling_speedup": current_width30_wall / gpu_capacity_wall,
            "estimated_peak_memory_mib": estimated_context_memory,
            "expected_speedup_interval": [1.6, 2.1],
            "reason": (
                "P15xB2 preserves all fifteen host/MuJoCo process lanes and the "
                "current MPS context count. P8xB4 and P4xB8 surrender host "
                "parallelism faster than their measured batching gain recovers it."
            ),
        },
    }


def static_audit() -> dict[str, Any]:
    inventory = inventory_gate.load_homogeneous_inventory()
    plans = {wave: hybrid_plan(inventory, wave) for wave in ("cold", "steady")}
    model = evidence_model()
    cold_paths = {item["logical_path"] for item in plans["cold"]["lanes"]}
    steady_paths = {item["logical_path"] for item in plans["steady"]["lanes"]}
    alternatives = model["alternatives"]
    checks = {
        "full_100_steps": ADMM_STEPS == owner_gate.ADMM_STEPS == 100,
        "p15_x_b2_is_thirty_real_unique_lanes": all(
            plan["unique_lane_count"] == TOTAL_LANES
            and plan["unique_scene_count"] == OWNER_PROCESSES
            and plan["maximum_lanes_per_scene"] == OWNER_BATCH
            for plan in plans.values()
        ),
        "each_owner_is_one_same_scene_pair": all(
            len(group["lanes"]) == OWNER_BATCH
            and len({tuple(plan["lanes"][lane]["scene_key"])
                     for lane in group["lanes"]}) == 1
            for plan in plans.values()
            for group in plan["geometry_groups"]
        ),
        "cold_and_steady_records_are_disjoint": not cold_paths & steady_paths,
        "cpu_slots_leave_fifteen_of_sixty_free": (
            OWNER_PROCESSES * (1 + CPU_SOLVER_WORKERS_PER_OWNER) == 45
        ),
        "same_mps_process_count_as_current_p15": OWNER_PROCESSES == 15,
        "model_ranks_p15_b2_above_p8_b4_above_p4_b8": (
            alternatives[0]["host_linear_speedup_vs_current_p15_throughput"]
            > alternatives[1]["host_linear_speedup_vs_current_p15_throughput"]
            > alternatives[2]["host_linear_speedup_vs_current_p15_throughput"]
        ),
        "estimated_memory_below_one_quarter_h100": (
            model["recommended"]["estimated_peak_memory_mib"] < 20 * 1024
        ),
        "original_template_count_is_33": wide_gate._template_snapshot()["count"] == 33,
        "launcher_exists": LAUNCHER.is_file(),
    }
    return {
        "schema": "dexonomy-sharpa-nc16-hybrid-owner-aba-static-v1",
        "passed": all(checks.values()),
        "checks": checks,
        "scope": {
            "owner_processes": OWNER_PROCESSES,
            "owner_batch": OWNER_BATCH,
            "total_lanes": TOTAL_LANES,
            "cpu_solver_workers_per_owner": CPU_SOLVER_WORKERS_PER_OWNER,
            "cpu_execution_slots": 45,
            "allocated_cpus": 60,
            "admm_steps_per_lane_per_wave": ADMM_STEPS,
            "mode_order": list(MODE_ORDER),
            "waves": [dict(item) for item in WAVE_DEFINITIONS],
            "steady_speedup_formula": "min(A1, A2) / B",
            "maximum_a_relative_spread": 0.10,
            "fallback_allowed": False,
            "early_stop_allowed": False,
            "oom_allowed": False,
        },
        "scientific_contract": {
            "exactness": "cold_trace and steady_trace A1 == B == A2, raw hashes",
            "trace_rows_per_lane_per_wave": ADMM_STEPS * len(TRACE_PHASES),
            "candidate": (
                "fifteen independent MPS processes; one persistent exact B2 owner "
                "and one same-scene lane pair per process"
            ),
            "timing": (
                "untraced graph-warm replay only; min(A1,A2)/B; A drift <=10%"
            ),
        },
        "plans": plans,
        "evidence_model": model,
        "immutability": {
            "production_sources": wide_gate._source_snapshot(),
            "original_templates": wide_gate._template_snapshot(),
            "authority_reports": _authority_snapshot(),
        },
    }


_HYBRID_BARRIER = None
_HYBRID_EXPECTED_UUID: str | None = None
_HYBRID_OWNER: wide_gate._WallOwner | None = None
_HYBRID_PREVIOUS_OWNER: Mapping[str, Any] | None = None
_HYBRID_INITIALIZED = False


def _hybrid_pool_initializer(barrier, expected_uuid: str) -> None:
    global _HYBRID_BARRIER, _HYBRID_EXPECTED_UUID
    global _HYBRID_OWNER, _HYBRID_PREVIOUS_OWNER, _HYBRID_INITIALIZED
    _HYBRID_BARRIER = barrier
    _HYBRID_EXPECTED_UUID = str(expected_uuid)
    _HYBRID_OWNER = None
    _HYBRID_PREVIOUS_OWNER = None
    _HYBRID_INITIALIZED = False


def _hybrid_owner_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """One persistent MPS process owns one complete same-scene B2 wave."""

    global _HYBRID_OWNER, _HYBRID_PREVIOUS_OWNER, _HYBRID_INITIALIZED
    import torch
    from dexonomy.op import gen_grasp_admm as grasp

    _require(_HYBRID_BARRIER is not None and _HYBRID_EXPECTED_UUID is not None,
             "hybrid worker globals are absent")
    if task.get("action") == "close":
        barrier_index = int(_HYBRID_BARRIER.wait(timeout=1800.0))
        _require(_HYBRID_OWNER is not None, "hybrid owner disappeared before close")
        _HYBRID_OWNER.close()
        _HYBRID_OWNER = None
        return {"pid": os.getpid(), "barrier_index": barrier_index, "closed": True}

    records = list(task["records"])
    _require(len(records) == OWNER_BATCH, "hybrid task is not exactly B2")
    _require(len({tuple(item["scene_key"]) for item in records}) == 1,
             "hybrid task crossed scene geometry")
    refs = tuple(PackedRecordRef(item["bundle_path"], item["logical_path"])
                 for item in records)
    if not _HYBRID_INITIALIZED:
        grasp._ensure_isolated_grasp_worker(
            (refs[0], task["config"], int(task["gpu"]))
        )
        owner_gate._assert_current_torch_uuid(_HYBRID_EXPECTED_UUID)
        _HYBRID_INITIALIZED = True
    barrier_index = int(_HYBRID_BARRIER.wait(timeout=1800.0))

    task_started = time.perf_counter()
    states = tuple(
        grasp._prepare_batch2_grasp_state((ref, task["config"], int(task["gpu"])))
        for ref in refs
    )
    owner_gate._assert_state_contract(states, OWNER_BATCH, NC)
    if _HYBRID_OWNER is None:
        _HYBRID_OWNER = wide_gate._WallOwner(
            width=OWNER_BATCH,
            device=states[0].device,
            cpu_workers=CPU_SOLVER_WORKERS_PER_OWNER,
            sequential_clarabel_shadow=False,
            fault_stage="none",
            fault_step=-1,
        )
    runtime_before = screen_gate._runtime_snapshot(states)
    trace = owner_gate._TraceBook(enabled=bool(task["trace_enabled"]))
    timer: dict[str, float] = defaultdict(float)
    groups = ((0, 1),)
    _HYBRID_OWNER.begin_wave()
    for step in range(ADMM_STEPS):
        screen_gate._wide_step(states, _HYBRID_OWNER, step, trace, groups, timer)
    phase = _HYBRID_OWNER.finish_wave()
    _require(all(not state.terminated and state.iteration == ADMM_STEPS
                 for state in states), "hybrid owner did not finish 100 steps")
    runtime_after = screen_gate._runtime_snapshot(states)
    runtime_delta = screen_gate._runtime_delta(runtime_before, runtime_after)
    current_owner = wide_gate._owner_counter_snapshot(_HYBRID_OWNER)
    owner_delta = wide_gate._owner_counter_delta(
        current_owner, _HYBRID_PREVIOUS_OWNER
    )
    _HYBRID_PREVIOUS_OWNER = current_owner
    expected_graphs = {str(NC): 1} if task["name"] == "cold_trace" else {}
    fast_path = all(
        (
            owner_delta["wide_wave_attempt_count"] == ADMM_STEPS,
            owner_delta["wide_wave_commit_count"] == ADMM_STEPS,
            owner_delta["wide_wave_rollback_count"] == 0,
            owner_delta["ordered_scalar_fallback_lane_count"] == 0,
            owner_delta["parallel_clarabel_call_count"] == OWNER_BATCH * ADMM_STEPS,
            owner_delta["sequential_shadow_call_count"] == 0,
            owner_delta["graph_capture_by_nc"] == expected_graphs,
        )
    )
    _require(fast_path, f"hybrid owner violated fast path: {owner_delta}")
    trace_lanes = []
    if bool(task["trace_enabled"]):
        payload = trace.payload()
        wide_gate._trace_contract(payload, OWNER_BATCH)
        for local_lane, item in enumerate(records):
            trace_lanes.append(
                wide_gate._write_lane_trace(
                    Path(task["trace_root"]), int(item["lane"]), payload,
                    source_lane=local_lane,
                )
            )
    else:
        _require(not trace.payload(), "untraced hybrid wave emitted trace rows")
    report = {
        "pid": os.getpid(),
        "barrier_index": barrier_index,
        "owner_index": int(task["owner_index"]),
        "scene_key": list(records[0]["scene_key"]),
        "lanes": [int(item["lane"]) for item in records],
        "wall_seconds": time.perf_counter() - task_started,
        "completed_steps_per_lane": ADMM_STEPS,
        "fast_path_contract_passed": fast_path,
        "owner_diagnostics_delta": owner_delta,
        "runtime_delta": runtime_delta,
        "phase_calls": phase,
        "stage_host_seconds": dict(sorted(timer.items())),
        "trace_lanes": trace_lanes,
        "fallback_count": 0,
        "early_stop_count": 0,
        "oom_count": 0,
    }
    del states, trace
    gc.collect()
    return report


def _hybrid_tasks(
    plan: Mapping[str, Any], config: Mapping[str, Any], wave_root: Path,
    definition: Mapping[str, Any], gpu: int,
) -> list[dict[str, Any]]:
    by_lane = {int(item["lane"]): item for item in plan["lanes"]}
    tasks = []
    for group in plan["geometry_groups"]:
        tasks.append(
            {
                "name": str(definition["name"]),
                "owner_index": int(group["owner_index"]),
                "records": [by_lane[int(lane)] for lane in group["lanes"]],
                "config": config,
                "gpu": int(gpu),
                "trace_enabled": bool(definition["trace_enabled"]),
                "trace_root": str(wave_root / "trace_lanes"),
            }
        )
    _require(len(tasks) == OWNER_PROCESSES, "hybrid wave lost an owner task")
    return tasks


def _aggregate_hybrid_wave(
    task_reports: Sequence[Mapping[str, Any]], *, trace_enabled: bool,
    expected_graph_captures: int,
) -> dict[str, Any]:
    _require(len(task_reports) == OWNER_PROCESSES,
             "hybrid wave did not return fifteen owners")
    _require(sorted(int(item["barrier_index"]) for item in task_reports)
             == list(range(OWNER_PROCESSES)), "hybrid barrier was incomplete")
    pids = {int(item["pid"]) for item in task_reports}
    _require(len(pids) == OWNER_PROCESSES,
             f"hybrid wave used only {len(pids)}/15 worker processes")
    lanes = sorted(lane for item in task_reports for lane in item["lanes"])
    _require(lanes == list(range(TOTAL_LANES)),
             "hybrid wave lost or duplicated a lane")
    graph_captures = sum(
        int(item["owner_diagnostics_delta"]["graph_capture_by_nc"].get(str(NC), 0))
        for item in task_reports
    )
    fast_path = all(
        bool(item["fast_path_contract_passed"])
        and int(item["fallback_count"]) == 0
        and int(item["early_stop_count"]) == 0
        and int(item["oom_count"]) == 0
        for item in task_reports
    ) and graph_captures == int(expected_graph_captures)
    _require(fast_path, "hybrid aggregate violated exact fast path")
    traces = sorted(
        (trace for item in task_reports for trace in item["trace_lanes"]),
        key=lambda value: int(value["lane"]),
    )
    if trace_enabled:
        _require(len(traces) == TOTAL_LANES, "hybrid trace lost a lane")
    else:
        _require(not traces, "untraced hybrid timing wrote traces")
    return {
        "lane_count": TOTAL_LANES,
        "owner_process_count": OWNER_PROCESSES,
        "owner_batch": OWNER_BATCH,
        "worker_pids": sorted(pids),
        "dynamic_lane_steps": TOTAL_LANES * ADMM_STEPS,
        "completed_steps_per_lane": ADMM_STEPS,
        "fast_path_contract_passed": fast_path,
        "graph_capture_miss_count": graph_captures,
        "fallback_count": 0,
        "early_stop_count": 0,
        "oom_count": 0,
        "trace_lanes": traces,
        "trace_manifest": wide_gate._trace_manifest(traces) if traces else None,
        "owner_task_wall_seconds": {
            "min": min(float(item["wall_seconds"]) for item in task_reports),
            "max": max(float(item["wall_seconds"]) for item in task_reports),
            "mean": statistics.fmean(
                float(item["wall_seconds"]) for item in task_reports
            ),
        },
    }


def _hybrid_child(spec: Mapping[str, Any]) -> dict[str, Any]:
    context = mp.get_context("spawn")
    barrier = context.Barrier(OWNER_PROCESSES)
    child_started = time.perf_counter()
    cold_sampler = owner_gate._GpuSampler(str(spec["expected_gpu_uuid"]), 0.10)
    cold_sampler.start()
    pool = context.Pool(
        processes=OWNER_PROCESSES,
        initializer=_hybrid_pool_initializer,
        initargs=(barrier, str(spec["expected_gpu_uuid"])),
    )
    waves = []
    warm_pid_set: set[int] = set()
    try:
        for definition in WAVE_DEFINITIONS:
            name = str(definition["name"])
            wave_root = Path(spec["mode_root"]) / name
            config = wide_gate._wave_config(
                wave_root, int(spec["gpu"]), OWNER_PROCESSES
            )
            plan = spec["plans"][str(definition["plan_wave"])]
            tasks = _hybrid_tasks(plan, config, wave_root, definition, int(spec["gpu"]))
            sampler = cold_sampler if name == "cold_trace" else owner_gate._GpuSampler(
                str(spec["expected_gpu_uuid"]), 0.10
            )
            if name != "cold_trace":
                sampler.start()
            started = child_started if name == "cold_trace" else time.perf_counter()
            reports = list(pool.map(_hybrid_owner_task, tasks, chunksize=1))
            wall = time.perf_counter() - started
            telemetry = sampler.finish()
            _require(not telemetry["errors"] and telemetry["sample_count"] >= 1,
                     f"GPU telemetry failed for hybrid/{name}: {telemetry}")
            summary = _aggregate_hybrid_wave(
                reports,
                trace_enabled=bool(definition["trace_enabled"]),
                expected_graph_captures=(OWNER_PROCESSES if name == "cold_trace" else 0),
            )
            if name == "cold_trace":
                warm_pid_set = set(summary["worker_pids"])
            else:
                _require(set(summary["worker_pids"]) == warm_pid_set,
                         "hybrid owner PID set changed after cold wave")
            waves.append({**definition, **summary,
                          "wall_seconds": wall, "gpu_telemetry": telemetry})
        close_reports = list(
            pool.map(_hybrid_owner_task,
                     [{"action": "close"} for _ in range(OWNER_PROCESSES)],
                     chunksize=1)
        )
        _require({int(item["pid"]) for item in close_reports} == warm_pid_set
                 and all(item["closed"] for item in close_reports),
                 "not every hybrid owner closed cleanly")
    finally:
        pool.close()
        pool.join()
    return {
        "mode": str(spec["mode"]),
        "topology": (
            "15 persistent MPS processes x exact same-scene B2 owner; two "
            "Clarabel threads per owner; canonical lane commit order"
        ),
        "owner_processes": OWNER_PROCESSES,
        "owner_batch": OWNER_BATCH,
        "cpu_solver_workers_per_owner": CPU_SOLVER_WORKERS_PER_OWNER,
        "warm_worker_pids": sorted(warm_pid_set),
        "waves": waves,
        "child_total_seconds": time.perf_counter() - child_started,
    }


def _baseline_child(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Current scalar p15 path, with one fair same-scene task per PID/wave."""

    context = mp.get_context("spawn")
    barrier = context.Barrier(OWNER_PROCESSES)
    child_started = time.perf_counter()
    cold_sampler = owner_gate._GpuSampler(str(spec["expected_gpu_uuid"]), 0.10)
    cold_sampler.start()
    pool = context.Pool(
        processes=OWNER_PROCESSES,
        initializer=wide_gate._scalar_pool_initializer,
        initargs=(barrier, str(spec["expected_gpu_uuid"])),
    )
    waves = []
    warm_pid_set: set[int] = set()
    try:
        for definition in WAVE_DEFINITIONS:
            name = str(definition["name"])
            wave_root = Path(spec["mode_root"]) / name
            config = wide_gate._wave_config(
                wave_root, int(spec["gpu"]), OWNER_PROCESSES
            )
            plan = spec["plans"][str(definition["plan_wave"])]
            # Exactly fifteen scene tasks exist.  Put the existing scalar task
            # barrier on every wave, not only cold, so one process cannot take
            # a second pair while another PID is idle.  Barrier wait remains
            # inside the measured wall and changes no scientific operation.
            tasks = wide_gate._plan_scene_tasks(
                plan, config, wave_root, gpu=int(spec["gpu"]),
                trace_enabled=bool(definition["trace_enabled"]),
                cold_barrier=True,
            )
            _require(len(tasks) == OWNER_PROCESSES,
                     "scalar p15 wave is not exactly one task per worker")
            sampler = cold_sampler if name == "cold_trace" else owner_gate._GpuSampler(
                str(spec["expected_gpu_uuid"]), 0.10
            )
            if name != "cold_trace":
                sampler.start()
            started = child_started if name == "cold_trace" else time.perf_counter()
            task_reports = list(
                pool.map(wide_gate._scalar_chunk_task, tasks, chunksize=1)
            )
            wall = time.perf_counter() - started
            telemetry = sampler.finish()
            _require(not telemetry["errors"] and telemetry["sample_count"] >= 1,
                     f"GPU telemetry failed for scalar/{name}: {telemetry}")
            barrier_indices = sorted(
                int(item["barrier_index"]) for item in task_reports
            )
            _require(barrier_indices == list(range(OWNER_PROCESSES)),
                     f"scalar p15 barrier incomplete: {barrier_indices}")
            summary = wide_gate._aggregate_scalar_wave(
                task_reports, width=TOTAL_LANES,
                trace_enabled=bool(definition["trace_enabled"]),
                expected_graph_misses=(OWNER_PROCESSES if name == "cold_trace" else 0),
            )
            if name == "cold_trace":
                warm_pid_set = set(summary["worker_pids"])
            else:
                _require(set(summary["worker_pids"]) == warm_pid_set,
                         "scalar p15 PID set changed after cold wave")
            waves.append({**definition, **summary,
                          "wall_seconds": wall, "gpu_telemetry": telemetry})
    finally:
        pool.close()
        pool.join()
    return {
        "mode": str(spec["mode"]),
        "topology": (
            "current scalar exact-CUDA p15 MPS pool; fifteen same-scene tasks "
            "per wave; task-start barrier is inside measured wall"
        ),
        "baseline_workers": OWNER_PROCESSES,
        "warm_worker_pids": sorted(warm_pid_set),
        "waves": waves,
        "child_total_seconds": time.perf_counter() - child_started,
    }


def _child(spec_path: Path) -> int:
    spec = _load_json(spec_path)
    environment = wide_gate._validate_child_environment(spec)
    if spec["mode"] in ("scalar_before", "scalar_after"):
        report = _baseline_child(spec)
    elif spec["mode"] == "hybrid_owner":
        report = _hybrid_child(spec)
    else:
        raise GateError(f"unknown mode: {spec['mode']}")
    report["environment"] = environment
    _write_json_fresh(Path(spec["mode_root"]) / "child_report.json", report)
    print(json.dumps({"mode": spec["mode"], "completed": True}, sort_keys=True))
    return 0


def _run_child(spec_path: Path) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    started = time.perf_counter()
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "child", str(spec_path)],
        cwd=str(REPOSITORY), text=True, capture_output=True, check=False,
    )
    execution = {
        "returncode": int(completed.returncode),
        "outer_wall_seconds": time.perf_counter() - started,
        "stdout_tail": completed.stdout[-4000:],
        "stderr_tail": completed.stderr[-16000:],
        "cuda_oom_detected": "out of memory" in (
            completed.stdout + completed.stderr
        ).lower(),
    }
    if completed.returncode:
        return None, execution
    spec = _load_json(spec_path)
    return _load_json(Path(spec["mode_root"]) / "child_report.json"), execution


def summarize_performance(a1: float, candidate: float, a2: float) -> dict[str, Any]:
    values = tuple(float(value) for value in (a1, candidate, a2))
    _require(all(value > 0.0 for value in values),
             f"timing values must be positive: {values}")
    a_mean = statistics.fmean((values[0], values[2]))
    spread = abs(values[0] - values[2]) / a_mean
    return {
        "scalar_a1_steady_timing_seconds": values[0],
        "scalar_a2_steady_timing_seconds": values[2],
        "hybrid_owner_steady_timing_seconds": values[1],
        "a_relative_spread": spread,
        "a_stable_at_10_percent": spread <= 0.10,
        "conservative_speedup_min_a_over_b": min(values[0], values[2]) / values[1],
        "formula": "min(A1, A2) / B",
        "trace_or_hash_overhead_included": False,
        "all_process_start_and_graph_capture_excluded_from_steady": True,
    }


def _run_controller(args: argparse.Namespace) -> int:
    artifact = fresh_artifact_root(args.artifact_root)
    _require(int(args.owner_processes) == OWNER_PROCESSES
             and int(args.owner_batch) == OWNER_BATCH,
             "certification topology is fixed at p15 x B2")
    _require(os.environ.get("SLURM_JOB_ID", os.environ.get("SLURM_JOBID"))
             == EXPECTED_JOB_ID, f"runtime is pinned to job {EXPECTED_JOB_ID}")
    _require(int(os.environ.get("SLURM_CPUS_PER_TASK", "0") or 0) == 60,
             "runtime requires exactly 60 allocated CPUs")
    environment = wide_gate._validate_child_environment(
        {"expected_gpu_uuid": str(args.expected_gpu_uuid)}
    )
    artifact.mkdir(parents=True)
    controller_started = time.perf_counter()
    static = static_audit()
    _require(static["passed"], f"static audit failed: {static['checks']}")
    _write_json_fresh(artifact / "static_audit.json", static)
    inventory = inventory_gate.load_homogeneous_inventory()
    plans = {wave: hybrid_plan(inventory, wave) for wave in ("cold", "steady")}
    input_before = wide_gate._selected_input_snapshot(plans["cold"], plans["steady"])
    source_before = wide_gate._source_snapshot()
    templates_before = wide_gate._template_snapshot()
    authority_before = _authority_snapshot()

    mode_reports: dict[str, Any] = {}
    executions: dict[str, Any] = {}
    failure = None
    for mode in MODE_ORDER:
        mode_root = artifact / mode
        spec = {
            "mode": mode,
            "mode_root": str(mode_root),
            "width": TOTAL_LANES,
            "gpu": int(args.gpu),
            "expected_gpu_uuid": str(args.expected_gpu_uuid),
            "cpu_solver_workers": CPU_SOLVER_WORKERS_PER_OWNER,
            "plans": plans,
        }
        spec_path = artifact / f"{mode}_spec.json"
        _write_json_fresh(spec_path, spec)
        child, execution = _run_child(spec_path)
        executions[mode] = execution
        if child is None:
            failure = {"mode": mode, "execution": execution}
            break
        mode_reports[mode] = child
        _require(wide_gate._selected_input_snapshot(plans["cold"], plans["steady"])
                 == input_before, "selected packed records changed")
        _require(wide_gate._source_snapshot() == source_before,
                 "production source changed")
        _require(wide_gate._template_snapshot() == templates_before,
                 "original 33 templates changed")
        _require(_authority_snapshot() == authority_before,
                 "an authority report changed")

    exact_by_wave: dict[str, bool] = {}
    performance = None
    fast_path = False
    if failure is None and len(mode_reports) == len(MODE_ORDER):
        for name in ("cold_trace", "steady_trace"):
            manifests = [wide_gate._wave(mode_reports[mode], name)["trace_manifest"]
                         for mode in MODE_ORDER]
            exact_by_wave[name] = bool(
                manifests[0] == manifests[1] == manifests[2]
                and len(manifests[0]) == TOTAL_LANES
            )
        fast_path = all(
            bool(wave["fast_path_contract_passed"])
            and int(wave["fallback_count"]) == 0
            and int(wave["early_stop_count"]) == 0
            and int(wave["oom_count"]) == 0
            for mode in MODE_ORDER for wave in mode_reports[mode]["waves"]
        )
        performance = summarize_performance(
            float(wide_gate._wave(mode_reports["scalar_before"], "steady_timing")["wall_seconds"]),
            float(wide_gate._wave(mode_reports["hybrid_owner"], "steady_timing")["wall_seconds"]),
            float(wide_gate._wave(mode_reports["scalar_after"], "steady_timing")["wall_seconds"]),
        )

    immutability = {
        "selected_inputs_unchanged": (
            wide_gate._selected_input_snapshot(plans["cold"], plans["steady"])
            == input_before
        ),
        "production_sources_unchanged": wide_gate._source_snapshot() == source_before,
        "original_33_templates_unchanged": wide_gate._template_snapshot() == templates_before,
        "authority_reports_unchanged": _authority_snapshot() == authority_before,
    }
    exact = bool(exact_by_wave) and all(exact_by_wave.values())
    bracket_stable = bool(performance and performance["a_stable_at_10_percent"])
    passed = bool(failure is None and exact and fast_path and bracket_stable
                  and all(immutability.values()))
    profitable = bool(
        passed and performance
        and performance["conservative_speedup_min_a_over_b"] > 1.0
    )
    report = {
        "schema": "dexonomy-sharpa-nc16-hybrid-owner-aba-v1",
        "passed": passed,
        "artifact_root": str(artifact),
        "failure": failure,
        "scope": {
            "owner_processes": OWNER_PROCESSES,
            "owner_batch": OWNER_BATCH,
            "total_lanes": TOTAL_LANES,
            "admm_steps": ADMM_STEPS,
            "allocated_cpus": 60,
            "cpu_execution_slots": 45,
            "mode_order": list(MODE_ORDER),
            "waves": [dict(item) for item in WAVE_DEFINITIONS],
            "unique_real_records_per_set": TOTAL_LANES,
            "same_scene_pairs": True,
            "cold_and_steady_record_sets_disjoint": True,
        },
        "environment": environment,
        "mode_reports": mode_reports,
        "executions": executions,
        "exactness": {"per_lane_full_100_step_raw_trace": exact_by_wave,
                      "passed": exact},
        "fast_path": {
            "passed": fast_path,
            "zero_fallback": fast_path,
            "zero_early_stop": fast_path,
            "zero_oom": fast_path,
            "cold_scalar_graph_captures": OWNER_PROCESSES,
            "cold_hybrid_graph_captures": OWNER_PROCESSES,
            "steady_new_graph_captures": 0,
        },
        "performance": performance,
        "immutability": immutability,
        "evidence_model": evidence_model(),
        "controller_wall_seconds": time.perf_counter() - controller_started,
        "decision": (
            "hybrid_p15_b2_steady_profitable" if profitable
            else "hybrid_p15_b2_steady_not_profitable" if passed
            else "inconclusive_unstable_a_bracket" if exact and fast_path and not bracket_stable
            else "reject_failed_exactness_or_fast_path"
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
    run.add_argument("--owner-processes", type=int, default=OWNER_PROCESSES)
    run.add_argument("--owner-batch", type=int, default=OWNER_BATCH)
    child = sub.add_parser("child", help=argparse.SUPPRESS)
    child.add_argument("spec", type=Path)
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
        if args.command == "child":
            return _child(args.spec.resolve())
        raise GateError(f"unknown command: {args.command}")
    except Exception as error:
        traceback.print_exc()
        print(json.dumps({"passed": False, "error": str(error)}, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
