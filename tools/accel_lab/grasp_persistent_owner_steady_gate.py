#!/usr/bin/env python3
"""Lab-only warm steady-state extension of the persistent-owner timing gate.

The frozen exact gate remains the sole numerical authority.  This tool runs a
production/owner/production bracket in three fresh child processes.  Each
child performs one unmeasured warm wave followed by at least three measured
waves over the same eight real inputs.  Every wave gets fresh grasp state and
a fresh output tree, while the mode's real process-local CUDA/graph caches are
retained.

Production uses the unchanged current worker body in one persistent
``multiprocessing.Pool``.  A reusable barrier forces exactly one task through
each worker every wave.  This is important: CUDA contexts and graph caches are
process-local, so warming one worker cannot stand in for warming its peers.

This file has no production entry point and refuses to overwrite artifacts.
It never changes Slurm state, production defaults, templates, or Git.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import multiprocessing as mp
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any


REPOSITORY = Path(__file__).resolve().parents[2]
LAB_DIR = Path(__file__).resolve().parent
for entry in (str(REPOSITORY), str(LAB_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import grasp_persistent_owner_gate as base


_PRODUCTION_WAVE_BARRIER = None
_PRODUCTION_EXPECTED_UUID = None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def _metric_delta(current: dict, previous: dict | None) -> dict:
    """Subtract cumulative worker metrics at adjacent wave boundaries."""

    previous = previous or {}
    result = {}
    for section in ("counts", "timings_seconds"):
        current_values = current.get(section, {})
        previous_values = previous.get(section, {})
        values = {
            key: current_values.get(key, 0) - previous_values.get(key, 0)
            for key in set(current_values).union(previous_values)
        }
        if any(value < -1e-9 for value in values.values()):
            raise RuntimeError(
                f"Cumulative production metrics moved backwards: {section}={values}"
            )
        result[section] = values
    return result


def _counter_snapshot(diagnostics: dict) -> dict:
    return {
        "wide_wave_attempt_count": int(diagnostics["wide_wave_attempt_count"]),
        "wide_wave_commit_count": int(diagnostics["wide_wave_commit_count"]),
        "wide_wave_rollback_count": int(diagnostics["wide_wave_rollback_count"]),
        "ordered_scalar_fallback_lane_count": int(
            diagnostics["ordered_scalar_fallback_lane_count"]
        ),
        "parallel_clarabel_call_count": int(
            diagnostics["parallel_clarabel_call_count"]
        ),
        "sequential_shadow_call_count": int(
            diagnostics["sequential_shadow_call_count"]
        ),
        "graph_capture_by_nc": {
            str(key): int(value)
            for key, value in diagnostics["graph_capture_by_nc"].items()
        },
    }


def _counter_delta(current: dict, previous: dict | None) -> dict:
    previous = previous or {}
    scalar_keys = (
        "wide_wave_attempt_count",
        "wide_wave_commit_count",
        "wide_wave_rollback_count",
        "ordered_scalar_fallback_lane_count",
        "parallel_clarabel_call_count",
        "sequential_shadow_call_count",
    )
    result = {
        key: int(current.get(key, 0)) - int(previous.get(key, 0))
        for key in scalar_keys
    }
    current_graphs = current.get("graph_capture_by_nc", {})
    previous_graphs = previous.get("graph_capture_by_nc", {})
    result["graph_capture_by_nc"] = {
        key: int(current_graphs.get(key, 0)) - int(previous_graphs.get(key, 0))
        for key in set(current_graphs).union(previous_graphs)
        if int(current_graphs.get(key, 0)) - int(previous_graphs.get(key, 0))
    }
    if any(value < 0 for key, value in result.items() if key != "graph_capture_by_nc"):
        raise RuntimeError(f"Owner diagnostics moved backwards: {result}")
    return result


def _production_pool_initializer(barrier, expected_uuid: str) -> None:
    global _PRODUCTION_WAVE_BARRIER, _PRODUCTION_EXPECTED_UUID
    _PRODUCTION_WAVE_BARRIER = barrier
    _PRODUCTION_EXPECTED_UUID = str(expected_uuid)
    os.environ["DEXONOMY_OWNER_EXPECTED_GPU_UUID"] = str(expected_uuid)


def _production_wave_task(chunk):
    """One unchanged production task plus a per-wave worker-coverage barrier."""

    if _PRODUCTION_WAVE_BARRIER is None or _PRODUCTION_EXPECTED_UUID is None:
        raise RuntimeError("Steady production worker was not initialized")
    result = base._uuid_checked_production_worker(chunk)
    # Every task blocks here. With exactly width tasks and width pool workers,
    # no process can claim a second task, proving every process handled one.
    barrier_index = _PRODUCTION_WAVE_BARRIER.wait(timeout=1800.0)
    return {
        "pid": os.getpid(),
        "barrier_index": int(barrier_index),
        "result_paths": list(result),
    }


def _validate_child_environment(spec: dict) -> tuple[str, dict[str, str | None]]:
    mps_pipe = os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
    if not mps_pipe or not Path(mps_pipe).is_dir():
        raise RuntimeError("Steady gate requires an allocation-local MPS pipe")
    thread_env = {
        name: os.environ.get(name)
        for name in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    }
    if any(value != "1" for value in thread_env.values()):
        raise RuntimeError(f"Native CPU threads are not pinned to one: {thread_env}")
    expected = str(spec["expected_gpu_uuid"])
    observed = base._gpu_uuid(expected)
    if base._normal_uuid(observed) != base._normal_uuid(expected):
        raise RuntimeError(f"GPU UUID mismatch: {observed} != {expected}")
    return observed, thread_env


def _production_child(spec: dict) -> dict:
    from tools.check_grasp_scene_local_64_ab_exact import (
        _aggregate_worker_metrics,
    )
    from dexonomy.op import gen_grasp_admm as grasp

    width = int(spec["width"])
    gpu = int(spec["gpu"])
    context = mp.get_context("spawn")
    barrier = context.Barrier(width)
    pool = context.Pool(
        processes=width,
        initializer=_production_pool_initializer,
        initargs=(barrier, spec["expected_gpu_uuid"]),
    )
    wave_reports = []
    previous_metrics = None
    worker_pid_set = None
    try:
        for wave in spec["waves"]:
            chunks = tuple(
                grasp.SceneTaskChunk(
                    tuple(spec["scene_key"]),
                    lane,
                    ((path, wave["config"], gpu),),
                )
                for lane, path in enumerate(spec["input_paths"])
            )
            started = time.perf_counter()
            task_reports = list(
                pool.imap_unordered(_production_wave_task, chunks, chunksize=1)
            )
            wall = time.perf_counter() - started
            pids = {int(item["pid"]) for item in task_reports}
            if len(pids) != width:
                raise RuntimeError(
                    f"Wave did not visit every production worker: {sorted(pids)}"
                )
            if worker_pid_set is None:
                worker_pid_set = pids
            elif pids != worker_pid_set:
                raise RuntimeError(
                    f"Production pool PID set changed: {sorted(worker_pid_set)} -> "
                    f"{sorted(pids)}"
                )
            result_paths = [
                path
                for item in task_reports
                for path in item["result_paths"]
            ]
            if len(result_paths) != width or set(result_paths) != set(
                spec["input_paths"]
            ):
                raise RuntimeError("Production wave returned the wrong input paths")
            metrics = _aggregate_worker_metrics(
                Path(wave["output_root"]) / "runtime_metrics"
            )
            if int(metrics.get("unique_worker_pid_count", 0)) != width:
                raise RuntimeError("Runtime metrics did not cover every pool worker")
            delta = _metric_delta(metrics, previous_metrics)
            previous_metrics = metrics
            counts = delta["counts"]
            expected_qp = width * base.ADMM_STEPS
            if int(counts.get("qp_call_count", 0)) != expected_qp:
                raise RuntimeError(
                    f"Production wave QP count != {expected_qp}: {counts}"
                )
            if int(counts.get("terminated_count", 0)) != 0:
                raise RuntimeError("Production wave terminated early")
            capture_misses = int(
                counts.get("qp_cuda_graph_cache_miss_count", 0)
            )
            expected_misses = width if wave["kind"] == "warm" else 0
            if capture_misses != expected_misses:
                raise RuntimeError(
                    f"Production {wave['kind']} capture misses={capture_misses}, "
                    f"expected={expected_misses}"
                )
            wave_reports.append(
                {
                    "name": wave["name"],
                    "kind": wave["kind"],
                    "included_in_statistics": wave["kind"] == "measured",
                    "wall_seconds": wall,
                    "worker_pids": sorted(pids),
                    "worker_pid_count": len(pids),
                    "barrier_indices": sorted(
                        int(item["barrier_index"]) for item in task_reports
                    ),
                    "result_count": len(result_paths),
                    "metrics_cumulative": metrics,
                    "metrics_delta": delta,
                }
            )
    finally:
        pool.close()
        pool.join()
    return {
        "mode": "production_steady",
        "waves": wave_reports,
        "persistent_worker_pids": sorted(worker_pid_set or ()),
        "worker_process_model": (
            "one persistent spawn Pool with width independent CUDA processes; "
            "the per-wave barrier proves one task per process and does not share "
            "any Python/CUDA cache across PIDs"
        ),
    }


def _owner_child(spec: dict) -> dict:
    import torch
    from omegaconf import OmegaConf
    from tools.check_grasp_scene_local_64_ab_exact import (
        _aggregate_worker_metrics,
    )
    from dexonomy.op import gen_grasp_admm as grasp

    width = int(spec["width"])
    nc = int(spec["nc"])
    gpu = int(spec["gpu"])
    grasp.init_worker(gpu, True)
    observed_uuid = base._assert_current_torch_uuid(spec["expected_gpu_uuid"])
    owner = None
    wave_reports = []
    previous_metrics = None
    previous_owner = None
    try:
        for wave in spec["waves"]:
            config = OmegaConf.create(wave["config"])
            torch.cuda.synchronize()
            started = time.perf_counter()
            states = tuple(
                grasp._prepare_batch2_grasp_state((path, config, gpu))
                for path in spec["input_paths"]
            )
            base._assert_state_contract(states, width, nc)
            if owner is None:
                owner = base._PersistentNcOwner(
                    width=width,
                    device=states[0].device,
                    cpu_workers=int(spec["cpu_solver_workers"]),
                    sequential_clarabel_shadow=False,
                    fault_stage="none",
                    fault_step=-1,
                )
            trace = base._TraceBook(enabled=False)
            for step in range(base.ADMM_STEPS):
                base._wide_wave(states, owner, step, trace)
                for state in states:
                    if state.terminated:
                        raise RuntimeError("Owner state terminated early")
                    grasp._advance_batch2_hand_dual(state)
            if any(
                state.terminated or state.iteration != base.ADMM_STEPS
                for state in states
            ):
                raise RuntimeError("Owner wave did not complete exactly 100 steps")
            results = [grasp._finalize_batch2_grasp_state(state) for state in states]
            torch.cuda.synchronize()
            wall = time.perf_counter() - started
            metrics = _aggregate_worker_metrics(
                Path(wave["output_root"]) / "runtime_metrics"
            )
            metric_delta = _metric_delta(metrics, previous_metrics)
            previous_metrics = metrics
            current_owner = _counter_snapshot(owner.diagnostics)
            owner_delta = _counter_delta(current_owner, previous_owner)
            previous_owner = current_owner
            expected_graph_delta = (
                {str(nc): 1} if wave["kind"] == "warm" else {}
            )
            owner_contract = all(
                (
                    owner_delta["wide_wave_attempt_count"] == base.ADMM_STEPS,
                    owner_delta["wide_wave_commit_count"] == base.ADMM_STEPS,
                    owner_delta["wide_wave_rollback_count"] == 0,
                    owner_delta["ordered_scalar_fallback_lane_count"] == 0,
                    owner_delta["parallel_clarabel_call_count"]
                    == width * base.ADMM_STEPS,
                    owner_delta["sequential_shadow_call_count"] == 0,
                    owner_delta["graph_capture_by_nc"] == expected_graph_delta,
                )
            )
            if not owner_contract:
                raise RuntimeError(
                    f"Owner wave violated steady fast path: {owner_delta}"
                )
            wave_reports.append(
                {
                    "name": wave["name"],
                    "kind": wave["kind"],
                    "included_in_statistics": wave["kind"] == "measured",
                    "wall_seconds": wall,
                    "result_count": len(results),
                    "owner_diagnostics_cumulative": current_owner,
                    "owner_diagnostics_delta": owner_delta,
                    "metrics_cumulative": metrics,
                    "metrics_delta": metric_delta,
                    "fast_path_contract_passed": owner_contract,
                }
            )
            del results, states
            gc.collect()
    finally:
        if owner is not None:
            owner.close()
    return {
        "mode": "owner_steady",
        "waves": wave_reports,
        "gpu_uuid": observed_uuid,
        "worker_process_model": (
            "one persistent GPU owner and bounded Clarabel ThreadPool; fresh "
            "grasp states per wave, one retained NC graph cache"
        ),
    }


def _child(spec_path: Path) -> dict:
    spec = _load_json(spec_path)
    observed_uuid, thread_env = _validate_child_environment(spec)
    if spec["mode"] == "production_steady":
        result = _production_child(spec)
    elif spec["mode"] == "owner_steady":
        result = _owner_child(spec)
    else:
        raise ValueError(f"Unknown steady child mode: {spec['mode']}")
    result.update(
        {
            "observed_gpu_uuid": observed_uuid,
            "mps_pipe": os.environ["CUDA_MPS_PIPE_DIRECTORY"],
            "native_thread_environment": thread_env,
            "child_pid": os.getpid(),
        }
    )
    _atomic_json(Path(spec["mode_root"]) / "child_report.json", result)
    return result


def _run_child(spec_path: Path) -> dict:
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "child", str(spec_path)],
        cwd=str(REPOSITORY),
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            f"Steady child failed: {spec_path}\nSTDOUT:\n{completed.stdout}\n"
            f"STDERR:\n{completed.stderr}"
        )
    spec = _load_json(spec_path)
    return _load_json(Path(spec["mode_root"]) / "child_report.json")


def _median_mad(values: list[float]) -> dict:
    median = statistics.median(values)
    deviations = [abs(value - median) for value in values]
    return {
        "values_seconds": values,
        "median_seconds": median,
        "mad_seconds": statistics.median(deviations),
        "min_seconds": min(values),
        "max_seconds": max(values),
    }


def _production_model_audit(width: int) -> dict:
    path = REPOSITORY / "dexonomy/op/gen_grasp_admm.py"
    source = path.read_text(encoding="utf-8")
    fragments = (
        "pools = [",
        "pool_factory(processes=process_per_gpu)",
        "current_window = first_window",
        "current_window = next(window_iterator)",
        "def _ensure_isolated_grasp_worker(param)",
        "if _ISOLATED_WORKER_GPU_ID is None:",
    )
    missing = [fragment for fragment in fragments if fragment not in source]
    return {
        "passed": not missing,
        "source": str(path),
        "source_sha256": _sha256(path),
        "required_fragments": list(fragments),
        "missing_fragments": missing,
        "production_topology": (
            "one multiprocessing.Pool per GPU, retained across assignment "
            "windows; each pool member owns an independent CUDA context and "
            "process-global graph/mesh/MuJoCo caches"
        ),
        "steady_gate_topology": (
            f"one persistent Pool of {width}; a reusable {width}-party barrier "
            "forces exactly one task through every PID in warm and measured waves"
        ),
        "no_cross_worker_cache_assumption": True,
    }


def _run(args: argparse.Namespace) -> dict:
    input_root = args.input_root.resolve()
    profile = args.profile_config.resolve()
    exact_root = args.exact_artifact_root.resolve()
    artifact = args.artifact_root.resolve()
    if artifact.exists():
        raise FileExistsError(f"Refusing to overwrite artifact root: {artifact}")
    if not input_root.is_dir() or not profile.is_file():
        raise FileNotFoundError("Input root or profile is missing")
    if args.measured_waves < 3:
        raise ValueError("Steady timing requires at least three measured waves")
    allocated_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "0") or 0)
    required_cpus = max(args.width, args.cpu_solver_workers)
    if allocated_cpus < required_cpus:
        raise RuntimeError(
            f"Steady timing needs at least {required_cpus} CPUs, got {allocated_cpus}"
        )

    exact_report_path = exact_root / "report.json"
    exact = _load_json(exact_report_path)
    if not exact.get("passed") or exact.get("performance_claim_allowed"):
        raise RuntimeError("A passing exact-only authority is required")
    if exact.get("gate_source_sha256") != _sha256(Path(base.__file__)):
        raise RuntimeError("Frozen exact gate source no longer matches its proof")
    scope = exact["scope"]
    if (
        scope["fault_stage"] != "none"
        or int(scope["nc"]) != args.nc
        or int(scope["width"]) != args.width
        or int(scope["admm_steps"]) != base.ADMM_STEPS
    ):
        raise RuntimeError("Steady scope differs from frozen exact authority")

    scene_key, input_paths = base._select_same_nc(
        input_root, args.nc, args.width
    )
    selected = {path: _sha256(Path(path)) for path in input_paths}
    if selected != exact["gates"]["selected_inputs_immutable"]["sha256"]:
        raise RuntimeError("Selected input bytes differ from exact authority")
    exact_scalar = base._scientific_manifest(exact_root / "scalar")
    exact_candidate = base._scientific_manifest(exact_root / "candidate")
    if not exact_scalar or exact_scalar != exact_candidate:
        raise RuntimeError("Frozen scalar/candidate scientific trees differ")

    authority_before = base._snapshot_files(exact_root)
    templates = REPOSITORY / "assets/hand/sharpa/init_tmpl"
    templates_before = base._snapshot_files(templates, "*.npy")
    if len(templates_before) != 33:
        raise RuntimeError("Original Sharpa template inventory is not 33")
    production_before = {
        str(path): _sha256(path) for path in base.PRODUCTION_DEPENDENCIES
    }
    if production_before != exact["gates"]["production_dependencies_immutable"][
        "sha256"
    ]:
        raise RuntimeError("Production dependencies differ from exact authority")
    process_model = _production_model_audit(args.width)
    if not process_model["passed"]:
        raise RuntimeError(f"Production process model drifted: {process_model}")

    artifact.mkdir(parents=True)
    mode_reports = {}
    mode_order = ("production_before", "owner", "production_after")
    for label in mode_order:
        mode_root = artifact / label
        mode_root.mkdir()
        waves = []
        for ordinal in range(args.measured_waves + 1):
            kind = "warm" if ordinal == 0 else "measured"
            name = "warm" if ordinal == 0 else f"measured_{ordinal:02d}"
            output_root = mode_root / name
            output_root.mkdir()
            config = base._timing_config(
                profile, input_root, output_root, args.gpu, args.width
            )
            waves.append(
                {
                    "name": name,
                    "kind": kind,
                    "output_root": str(output_root),
                    "config": config,
                }
            )
        child_mode = "owner_steady" if label == "owner" else "production_steady"
        spec = {
            "mode": child_mode,
            "mode_root": str(mode_root),
            "scene_key": list(scene_key),
            "input_paths": list(input_paths),
            "gpu": int(args.gpu),
            "expected_gpu_uuid": args.expected_gpu_uuid,
            "width": int(args.width),
            "nc": int(args.nc),
            "cpu_solver_workers": int(args.cpu_solver_workers),
            "waves": waves,
        }
        spec_path = artifact / f"{label}_spec.json"
        _atomic_json(spec_path, spec)
        sampler = base._GpuSampler(args.expected_gpu_uuid)
        sampler.start()
        try:
            child = _run_child(spec_path)
        finally:
            telemetry = sampler.finish()
        if telemetry["errors"] or telemetry["sample_count"] < 1:
            raise RuntimeError(f"GPU telemetry failed for {label}: {telemetry}")
        for wave, wave_report in zip(waves, child["waves"]):
            observed = base._scientific_manifest(Path(wave["output_root"]))
            wave_report["scientific_file_count"] = len(observed)
            wave_report["raw_exact_to_r4_authority"] = observed == exact_scalar
            if not wave_report["raw_exact_to_r4_authority"]:
                raise RuntimeError(f"{label}/{wave['name']} differs from r4 exact")
        mode_reports[label] = {**child, "gpu_telemetry": telemetry}

        if {path: _sha256(Path(path)) for path in input_paths} != selected:
            raise RuntimeError("Selected inputs changed during steady gate")
        if base._snapshot_files(templates, "*.npy") != templates_before:
            raise RuntimeError("Original 33 templates changed during steady gate")
        if {
            str(path): _sha256(path) for path in base.PRODUCTION_DEPENDENCIES
        } != production_before:
            raise RuntimeError("Production source changed during steady gate")
        if base._snapshot_files(exact_root) != authority_before:
            raise RuntimeError("Frozen r4 exact authority changed during steady gate")

    summaries = {}
    for label, mode in mode_reports.items():
        walls = [
            float(wave["wall_seconds"])
            for wave in mode["waves"]
            if wave["included_in_statistics"]
        ]
        summaries[label] = _median_mad(walls)
    a_medians = [
        summaries["production_before"]["median_seconds"],
        summaries["production_after"]["median_seconds"],
    ]
    a_mean = statistics.fmean(a_medians)
    a_spread = (max(a_medians) - min(a_medians)) / a_mean
    owner_median = summaries["owner"]["median_seconds"]
    conservative_speedup = min(a_medians) / owner_median
    bracket_stable = a_spread <= 0.10
    all_exact = all(
        wave["raw_exact_to_r4_authority"]
        for mode in mode_reports.values()
        for wave in mode["waves"]
    )
    report = {
        "schema": "dexonomy-persistent-owner-steady-timing-v1",
        "passed": all_exact,
        "artifact_root": str(artifact),
        "steady_gate_source_sha256": _sha256(Path(__file__)),
        "exactness_authority": {
            "report": str(exact_report_path),
            "report_sha256": _sha256(exact_report_path),
            "gate_source_sha256": exact["gate_source_sha256"],
            "scientific_file_count": len(exact_scalar),
        },
        "scope": {
            "scene_key": list(scene_key),
            "input_count": len(input_paths),
            "nc": args.nc,
            "width": args.width,
            "admm_steps": base.ADMM_STEPS,
            "warm_waves_per_mode": 1,
            "measured_waves_per_mode": args.measured_waves,
            "mode_order": list(mode_order),
            "allocated_cpus": allocated_cpus,
            "allocated_gpus": 1,
            "gpu_uuid": args.expected_gpu_uuid,
        },
        "timing_contract": {
            "warm_included_in_statistics": False,
            "fresh_grasp_state_each_wave": True,
            "fresh_output_root_each_wave": True,
            "candidate_sequential_shadow": False,
            "candidate_per_step_trace": False,
            "production_baseline": (
                "current production worker body in width independent persistent "
                "processes; not a serial scalar baseline"
            ),
            "production_each_worker_warmed_by_barrier": True,
            "every_wave_raw_exact_to_r4": all_exact,
        },
        "production_process_model_audit": process_model,
        "modes": mode_reports,
        "statistics": summaries,
        "performance": {
            "production_bracket_medians_seconds": a_medians,
            "production_bracket_relative_spread": a_spread,
            "production_bracket_stable_at_10_percent": bracket_stable,
            "owner_median_seconds": owner_median,
            "owner_speedup_vs_faster_production_median": conservative_speedup,
        },
        "gates": {
            "all_warm_and_measured_outputs_raw_exact": all_exact,
            "original_33_templates_immutable": True,
            "selected_inputs_immutable": True,
            "production_dependencies_immutable": True,
            "r4_exact_authority_immutable": True,
            "production_pool_pid_set_stable": True,
            "production_measured_graph_capture_misses_zero": True,
            "owner_measured_graph_captures_zero": True,
            "all_waves_exactly_100_steps_no_early_stop": True,
        },
        "decision": (
            "steady_timing_profitable"
            if all_exact and bracket_stable and conservative_speedup > 1.0
            else "steady_timing_not_profitable"
            if all_exact and bracket_stable
            else "steady_timing_inconclusive_unstable_bracket"
            if all_exact
            else "steady_gate_failed"
        ),
    }
    _atomic_json(artifact / "report.json", report)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run")
    run.add_argument("input_root", type=Path)
    run.add_argument("profile_config", type=Path)
    run.add_argument("exact_artifact_root", type=Path)
    run.add_argument("artifact_root", type=Path)
    run.add_argument("--gpu", type=int, default=0)
    run.add_argument("--expected-gpu-uuid", required=True)
    run.add_argument("--nc", type=int, default=16)
    run.add_argument("--width", type=int, default=8)
    run.add_argument("--cpu-solver-workers", type=int, default=8)
    run.add_argument("--measured-waves", type=int, default=3)
    child = subparsers.add_parser("child", help=argparse.SUPPRESS)
    child.add_argument("spec", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.command == "run":
        report = _run(args)
    else:
        try:
            report = _child(args.spec.resolve())
        except BaseException as error:
            traceback.print_exc()
            raise SystemExit(2) from error
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.command == "run" and not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
