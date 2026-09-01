#!/usr/bin/env python3
"""Same-PID A/B/A confirmation for one metrics flush per canonical chunk.

This lab-only gate starts forty persistent workers on crane5 GPU1, performs one
ordinary cold warm pass, then releases those exact PIDs through three timed
passes in this fixed order:

* A1: the unmodified scalar/B=2 flush cadence;
* B: logical scalar/B=2 flush calls are deferred and the original bound flush
  is called once per canonical chunk, before the timed endpoint;
* A2: the unmodified scalar/B=2 flush cadence again.

All four passes use the same 330 Sharpa records, the same forty canonical 8/9
record chunks, Clarabel CPU QP, 100 ADMM steps and no early stopping.  A1, B
and A2 write to independent fresh roots and must be recursively raw-byte exact
against both frozen authority trees and each other.  Runtime counts,
histograms and dtype signatures are audited with their correct cumulative
semantics.  Promotion requires A1/A2 drift <=10% and min(A1,A2)/B >=1.5.

Static commands import no CUDA client libraries and never start Slurm, MPS or
a GPU.  ``run`` is fail-closed behind the dedicated launcher and allocation.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import re
import resource
import statistics
import sys
import time
import traceback
from typing import Any, Callable, Iterable, Mapping, Sequence


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from tools.accel_lab import (  # noqa: E402
    grasp_worker_hot_steady_deferred_metrics_p40_screen as screen,
)


authority_gate = screen.authority_gate
authority_lock = screen.authority_lock
base = screen.base
EXPECTED_JOB_ID = screen.EXPECTED_JOB_ID
EXPECTED_NODE = screen.EXPECTED_NODE
EXPECTED_CPUS = screen.EXPECTED_CPUS
EXPECTED_MEMORY_TRES = screen.EXPECTED_MEMORY_TRES
EXPECTED_GPU_UUID = screen.EXPECTED_GPU_UUID
EXPECTED_INPUTS = screen.EXPECTED_INPUTS
EXPECTED_OUTPUTS = screen.EXPECTED_OUTPUTS
EXPECTED_TEMPLATES = screen.EXPECTED_TEMPLATES
ADMM_STEPS = screen.ADMM_STEPS
EXPECTED_QP_CALLS = screen.EXPECTED_QP_CALLS
EXPECTED_BATCH2_PAIRS = screen.EXPECTED_BATCH2_PAIRS
EXPECTED_LOGICAL_FLUSH_CALLS = screen.EXPECTED_DEFERRED_FLUSH_CALLS
TOTAL_WORKERS = screen.TOTAL_WORKERS
TOTAL_CHUNKS = screen.TOTAL_CHUNKS
MESH_CACHE_SIZE = screen.MESH_CACHE_SIZE
PRELOAD_MODULE = screen.PRELOAD_MODULE
TIMED_ZERO_MISS_FIELDS = screen.TIMED_ZERO_MISS_FIELDS
MAXIMUM_A_DRIFT = 0.10
MINIMUM_CONFIRMED_SPEEDUP = 1.50
MAXIMUM_GPU_MEMORY_MIB = screen.MAXIMUM_GPU_MEMORY_MIB
AUTHORITY_ROOT = screen.AUTHORITY_ROOT
AUTHORITY_REPORT = screen.AUTHORITY_REPORT
AUTHORITY_A1_ROOT = screen.AUTHORITY_A1_ROOT
AUTHORITY_A2_ROOT = screen.AUTHORITY_A2_ROOT
AUTHORITY_A1_WARM_ROOT = screen.AUTHORITY_A1_WARM_ROOT
AUTHORITY_A2_WARM_ROOT = screen.AUTHORITY_A2_WARM_ROOT
SCREEN_ROOT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/"
    "grasp_worker_hot_steady_deferred_metrics_p40/job62495_r1"
)
SCREEN_REPORT = SCREEN_ROOT / "report.json"
EXPECTED_SCREEN_REPORT_SHA256 = (
    "a8266ea4307c3c3d7bc1a5500249596fc2cdaca4db9cf69fd3a43f90de5511ba"
)
EXPECTED_SCREEN_SECONDS = 8.975838912650943
EXPECTED_SCREEN_SPEEDUP = 2.534304747479426
SAFE_OUTPUT_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/"
    "grasp_worker_hot_steady_deferred_metrics_p40_aba"
)
RUNTIME_LAUNCHER = (
    REPOSITORY
    / "tools/accel_lab/"
    "run_grasp_worker_hot_steady_deferred_metrics_p40_aba_gate.sh"
)
SPEC = authority_gate.ModeSpec(
    "deferred_metrics_p40_same_pid_aba",
    (0,),
    (TOTAL_WORKERS,),
    (tuple(range(TOTAL_CHUNKS)),),
    (EXPECTED_CPUS,),
)
PHASE_ORDER = ("warm", "a1", "b", "a2")
TIMED_PHASES = ("a1", "b", "a2")
PHASE_FLUSH_MODES = {
    "warm": "ordinary",
    "a1": "ordinary",
    "b": "deferred",
    "a2": "ordinary",
}


class GateError(RuntimeError):
    """Authority, resource, science, timing, immutability or cleanup failed."""


@dataclass(frozen=True)
class ABATask:
    chunk_ordinal: int
    scene_key: tuple[str, ...]
    refs: tuple[Any, ...]
    expected_paths: tuple[str, ...]
    configs: dict[str, dict[str, Any]]
    sidecar_path: str
    release_timeout_seconds: float


_WORKER_GPU_ID: int | None = None
_WORKER_EXPECTED_UUID: str | None = None
_WORKER_INIT_ERROR: str | None = None
_WORKER_PHASE_QUEUES: dict[str, Any] = {}
_WORKER_RELEASE_EVENTS: dict[str, Any] = {}


def _sha256_file(path: Path) -> str:
    return authority_gate._sha256_file(path)


def validate_fresh_lab_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    allowed = SAFE_OUTPUT_PARENT.resolve()
    if resolved == allowed or allowed not in resolved.parents:
        raise GateError(f"artifact root must be a fresh child of {allowed}")
    if resolved.exists() or resolved.is_symlink():
        raise GateError(f"refusing to reuse artifact root: {resolved}")
    return resolved


def canonical_chunks(inventory: base.SceneInventory | None = None):
    return screen.canonical_chunks(inventory)


def screen_evidence_gate() -> dict[str, Any]:
    if SCREEN_REPORT.is_symlink() or not SCREEN_REPORT.is_file():
        raise GateError(f"completed deferred screen is absent: {SCREEN_REPORT}")
    report_sha = _sha256_file(SCREEN_REPORT)
    report = json.loads(SCREEN_REPORT.read_text(encoding="utf-8"))
    comparison = authority_gate._compact_comparison(
        __import__(
            "tools.accel_lab.grasp_worker_saturation_aba",
            fromlist=["_compare_scientific_outputs"],
        )._compare_scientific_outputs(AUTHORITY_A1_ROOT, SCREEN_ROOT / "timed")
    )
    checks = {
        "report_hash_frozen": report_sha == EXPECTED_SCREEN_REPORT_SHA256,
        "screen_passed": report.get("passed") is True,
        "screen_science_passed": report.get("scientific_passed") is True,
        "screen_speed_gate_passed": report.get("screen_speed_gate") is True,
        "screen_seconds_frozen": float(
            report.get("timed_wall_seconds_including_one_flush_per_worker", -1)
        )
        == EXPECTED_SCREEN_SECONDS,
        "screen_speedup_frozen": float(
            report.get("performance", {}).get("speedup_vs_faster_authority_a", -1)
        )
        == EXPECTED_SCREEN_SPEEDUP,
        "screen_281_to_40_frozen": (
            int(
                report.get("worker_aggregate", {})
                .get("deferred_metrics", {})
                .get("phases", {})
                .get("timed", {})
                .get("deferred_logical_flush_calls", -1)
            )
            == EXPECTED_LOGICAL_FLUSH_CALLS
            and int(
                report.get("worker_aggregate", {})
                .get("deferred_metrics", {})
                .get("phases", {})
                .get("timed", {})
                .get("physical_flush_successes", -1)
            )
            == TOTAL_WORKERS
        ),
        "screen_timed_tree_still_raw_exact": comparison["exact"] is True,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "report": str(SCREEN_REPORT),
        "report_sha256": report_sha,
        "timed_seconds": report.get(
            "timed_wall_seconds_including_one_flush_per_worker"
        ),
        "speedup_vs_frozen_a": report.get("performance", {}).get(
            "speedup_vs_faster_authority_a"
        ),
        "timed_scientific_comparison": comparison,
    }


def static_report() -> dict[str, Any]:
    authority = screen.authority_report_gate()
    authority_metrics = screen.authority_metrics_gate()
    prior_screen = screen_evidence_gate()
    plan = screen.chunk_plan_report()
    return {
        "schema": "dexonomy-real330-hot-steady-deferred-metrics-p40-same-pid-aba-static-v1",
        "authorized_now": False,
        "authority": authority,
        "authority_metrics": authority_metrics,
        "passed_screen": prior_screen,
        "chunk_plan": plan,
        "allocation": {
            "job_id": EXPECTED_JOB_ID,
            "node": EXPECTED_NODE,
            "gpu_uuid": EXPECTED_GPU_UUID,
            "logical_gpu": 0,
            "parent_allocation_gpu_ordinal": 1,
            "gpus": 1,
            "cpus": EXPECTED_CPUS,
            "memory": EXPECTED_MEMORY_TRES,
        },
        "candidate": {
            "persistent_workers": TOTAL_WORKERS,
            "canonical_chunks": TOTAL_CHUNKS,
            "records_per_phase": EXPECTED_INPUTS,
            "admm_steps": ADMM_STEPS,
            "early_stopping": False,
            "qp_backend": "clarabel_cpu",
            "phase_order": list(PHASE_ORDER),
            "same_pid_sequence": True,
            "ordinary_physical_flushes_per_a_phase": EXPECTED_LOGICAL_FLUSH_CALLS,
            "deferred_logical_flushes_in_b": EXPECTED_LOGICAL_FLUSH_CALLS,
            "deferred_physical_flushes_in_b": TOTAL_WORKERS,
            "b_final_flush_inside_wall": True,
            "independent_fresh_output_roots": True,
            "raw_exact_vs_both_authorities_and_each_other": True,
            "cumulative_metrics_counts_histograms_dtypes": True,
            "maximum_a_drift_fraction": MAXIMUM_A_DRIFT,
            "minimum_confirmed_speedup_vs_faster_a": MINIMUM_CONFIRMED_SPEEDUP,
        },
        "launcher": str(RUNTIME_LAUNCHER),
        "passed": bool(
            authority["passed"]
            and authority_metrics["passed"]
            and prior_screen["passed"]
            and plan["passed"]
        ),
    }


def _runtime_environment_gate() -> dict[str, Any]:
    return screen._runtime_environment_gate()


def _cuda_client_probe() -> dict[str, Any]:
    return screen._cuda_client_probe()


def _proc_io() -> dict[str, int]:
    return authority_gate._proc_io()


def _rusage_cpu_seconds(value: resource.struct_rusage) -> float:
    return float(value.ru_utime + value.ru_stime)


def _worker_initializer(
    startup_ready_queue,
    startup_release_event,
    phase_queues: Mapping[str, Any],
    release_events: Mapping[str, Any],
    expected_uuid: str,
    expected_namespace: Mapping[str, str | None],
    cpu_ids: Sequence[int],
    timeout_seconds: float,
) -> None:
    """Build one CUDA-clean, full-H100 worker and bind all phase IPC."""

    global _WORKER_GPU_ID, _WORKER_EXPECTED_UUID, _WORKER_INIT_ERROR
    global _WORKER_PHASE_QUEUES, _WORKER_RELEASE_EVENTS
    pid = os.getpid()
    started = time.perf_counter()
    io_before = _proc_io()
    report: dict[str, Any] = {
        "schema_version": 1,
        "pid": pid,
        "namespace_pre_context": dict(base._namespace_snapshot()),
        "cuda_mps_active_thread_percentage_pre_context": os.environ.get(
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"
        ),
    }
    try:
        cpu_ids = tuple(sorted(int(cpu) for cpu in cpu_ids))
        if len(cpu_ids) != EXPECTED_CPUS:
            raise GateError("worker did not receive all 60 allocated CPUs")
        os.sched_setaffinity(0, set(cpu_ids))
        if tuple(sorted(os.sched_getaffinity(0))) != cpu_ids:
            raise GateError("worker CPU affinity did not stick")
        if dict(base._namespace_snapshot()) != dict(expected_namespace):
            raise GateError("worker MPS/Slurm namespace changed")
        if os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE") is not None:
            raise GateError("worker inherited an MPS active-thread limit")

        preload = sys.modules.get(PRELOAD_MODULE)
        if preload is None:
            raise GateError("safe forkserver preload attestation is absent")
        attestation = dict(preload.ATTESTATION)
        report["forkserver_attestation"] = attestation
        if int(attestation.get("server_pid", -1)) == pid:
            raise GateError("worker PID equals forkserver PID")
        if attestation.get("thread_count") != 1:
            raise GateError("forkserver was not single-threaded")
        if any(
            attestation.get(name) is not False
            for name in (
                "torch_cuda_initialized",
                "warp_imported",
                "dexonomy_imported",
            )
        ):
            raise GateError("forkserver was not CUDA/Warp/Dexonomy clean")
        if attestation.get("namespace_environment") != dict(expected_namespace):
            raise GateError("forkserver namespace differs from parent")

        import torch

        if torch.cuda.is_initialized():
            raise GateError("worker inherited initialized Torch CUDA")
        import_started = time.perf_counter()
        from dexonomy.op import gen_grasp_admm as grasp

        import_seconds = time.perf_counter() - import_started
        if "warp" not in sys.modules:
            raise GateError("real worker did not import Warp")
        cuda_started = time.perf_counter()
        grasp.init_worker(0, True)
        cuda_seconds = time.perf_counter() - cuda_started
        if torch.cuda.device_count() != 1 or torch.cuda.current_device() != 0:
            raise GateError("worker is not pinned to the one logical H100")
        props = torch.cuda.get_device_properties(0)
        if authority_gate._normal_uuid(props.uuid) != authority_gate._normal_uuid(
            expected_uuid
        ):
            raise GateError(f"worker UUID mismatch: {props.uuid} != {expected_uuid}")
        if "H100" not in str(props.name).upper():
            raise GateError(f"worker did not receive an H100: {props.name}")
        if grasp._ISOLATED_WORKER_GPU_ID != 0:
            raise GateError("production isolated GPU pin did not persist")
        runtime = grasp.mesh_query_runtime()
        if (
            grasp._MUJOCO_MODEL_CACHE
            or runtime.cache
            or runtime.counts
            or runtime.timings
            or "flush" in runtime.__dict__
        ):
            raise GateError("worker process-local state was not empty")

        usage = resource.getrusage(resource.RUSAGE_SELF)
        io_after = _proc_io()
        report.update(
            {
                "passed": True,
                "ready_seconds": time.perf_counter() - started,
                "dexonomy_warp_import_seconds": import_seconds,
                "cuda_worker_init_seconds": cuda_seconds,
                "logical_device": int(torch.cuda.current_device()),
                "device_count": int(torch.cuda.device_count()),
                "gpu_name": props.name,
                "gpu_uuid": str(props.uuid),
                "torch_multi_processor_count": int(props.multi_processor_count),
                "total_memory_bytes": int(props.total_memory),
                "cpu_affinity": list(cpu_ids),
                "maximum_rss_kib": int(usage.ru_maxrss),
                "proc_io_delta": {
                    name: int(io_after.get(name, 0) - io_before.get(name, 0))
                    for name in sorted(set(io_before) | set(io_after))
                },
                "source_hashes": {
                    "dexonomy/op/gen_grasp_admm.py": _sha256_file(
                        REPOSITORY / "dexonomy/op/gen_grasp_admm.py"
                    ),
                    "dexonomy/util/admm_mesh_query.py": _sha256_file(
                        REPOSITORY / "dexonomy/util/admm_mesh_query.py"
                    ),
                    "driver": _sha256_file(Path(__file__).resolve()),
                    "launcher": _sha256_file(RUNTIME_LAUNCHER),
                    "screen": _sha256_file(Path(screen.__file__).resolve()),
                    "safe_preload": _sha256_file(
                        REPOSITORY / "tools/accel_lab/grasp_worker_safe_preload.py"
                    ),
                },
            }
        )
        _WORKER_GPU_ID = 0
        _WORKER_EXPECTED_UUID = str(expected_uuid)
        _WORKER_INIT_ERROR = None
        _WORKER_PHASE_QUEUES = dict(phase_queues)
        _WORKER_RELEASE_EVENTS = dict(release_events)
    except BaseException as error:
        _WORKER_GPU_ID = None
        _WORKER_EXPECTED_UUID = None
        _WORKER_INIT_ERROR = f"{type(error).__name__}: {error}"
        report.update(
            {
                "passed": False,
                "ready_seconds": time.perf_counter() - started,
                "error": _WORKER_INIT_ERROR,
                "traceback": traceback.format_exc(),
            }
        )
    startup_ready_queue.put(report)
    if not startup_release_event.wait(timeout=float(timeout_seconds)):
        _WORKER_INIT_ERROR = "parent did not release startup barrier"


def _runtime_snapshot(runtime: Any) -> dict[str, Any]:
    return authority_gate._runtime_snapshot(runtime)


def _runtime_delta(before: Mapping[str, Any], after: Mapping[str, Any]):
    return authority_gate._runtime_delta(before, after)


def _execute_chunk_with_flush_mode(
    runtime: Any,
    operation: Callable[[], Any],
    synchronize: Callable[[], None],
    expected_metrics_path: Path,
    flush_mode: str,
) -> tuple[Any, dict[str, Any]]:
    """Count the same logical calls; either execute each or defer to one."""

    if flush_mode not in {"ordinary", "deferred"}:
        raise GateError(f"unknown flush mode: {flush_mode}")
    expected_metrics_path = expected_metrics_path.resolve()
    if expected_metrics_path.exists() or expected_metrics_path.is_symlink():
        raise GateError(f"metrics output was not fresh: {expected_metrics_path}")
    if "flush" in runtime.__dict__:
        raise GateError("runtime already has an instance-level flush override")
    original_flush = runtime.flush
    logical_calls = 0
    physical_attempts = 0
    physical_successes = 0
    physical_seconds = 0.0
    first_physical_started = None
    last_physical_ended = None

    def counted_flush() -> None:
        nonlocal logical_calls, physical_attempts, physical_successes
        nonlocal physical_seconds, first_physical_started, last_physical_ended
        logical_calls += 1
        if flush_mode == "deferred":
            return
        physical_attempts += 1
        started = time.perf_counter()
        if first_physical_started is None:
            first_physical_started = started
        original_flush()
        ended = time.perf_counter()
        last_physical_ended = ended
        physical_seconds += ended - started
        physical_successes += 1

    runtime.flush = counted_flush
    try:
        result = operation()
        synchronize()
    finally:
        del runtime.__dict__["flush"]
        if flush_mode == "deferred":
            physical_attempts += 1
            started = time.perf_counter()
            first_physical_started = started
            original_flush()
            ended = time.perf_counter()
            last_physical_ended = ended
            physical_seconds += ended - started
            physical_successes += 1

    return result, {
        "flush_mode": flush_mode,
        "logical_flush_calls": logical_calls,
        "deferred_logical_flush_calls": (
            logical_calls if flush_mode == "deferred" else 0
        ),
        "physical_flush_attempts": physical_attempts,
        "physical_flush_successes": physical_successes,
        "physical_flush_seconds": physical_seconds,
        "first_physical_flush_started_perf_counter": first_physical_started,
        "last_physical_flush_ended_perf_counter": last_physical_ended,
        "metrics_path": str(expected_metrics_path),
        "metrics_file_preexisting": False,
        "runtime_instance_flush_restored": "flush" not in runtime.__dict__,
    }


def _runtime_materialization_report(runtime: Any, path: Path) -> dict[str, Any]:
    return screen._runtime_materialization_report(runtime, path)


def _phase_flush_report(
    delta: Mapping[str, Any],
    flush: Mapping[str, Any],
    materialization: Mapping[str, Any],
    endpoint_perf_counter: float,
) -> dict[str, Any]:
    counts = delta["counts"]
    logical_inputs = int(counts.get("input_wall_logical_count", 0))
    physical_pairs = int(counts.get("grasp_batch2_physical_pair_count", 0))
    batch2_inputs = int(counts.get("qp_batch2_logical_input_count", 0))
    expected_logical = logical_inputs - physical_pairs
    mode = str(flush["flush_mode"])
    expected_physical = expected_logical if mode == "ordinary" else 1
    last_physical = flush.get("last_physical_flush_ended_perf_counter")
    checks = {
        "batch2_pair_accounting": batch2_inputs == 2 * physical_pairs,
        "every_scalar_or_b2_flush_observed": int(flush["logical_flush_calls"])
        == expected_logical,
        "physical_flush_attempts_exact": int(flush["physical_flush_attempts"])
        == expected_physical,
        "physical_flush_successes_exact": int(flush["physical_flush_successes"])
        == expected_physical,
        "all_physical_flushes_inside_phase_wall": last_physical is not None
        and float(last_physical) <= float(endpoint_perf_counter),
        "instance_method_restored": flush["runtime_instance_flush_restored"] is True,
        "fresh_metrics_file": flush["metrics_file_preexisting"] is False,
        "materialized_cumulative_metrics_exact": materialization["passed"] is True,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "flush_mode": mode,
        "logical_inputs": logical_inputs,
        "batch2_physical_pairs": physical_pairs,
        "expected_logical_flush_calls": expected_logical,
        "logical_flush_calls": int(flush["logical_flush_calls"]),
        "deferred_logical_flush_calls": int(
            flush["deferred_logical_flush_calls"]
        ),
        "expected_physical_flushes": expected_physical,
        "physical_flush_attempts": int(flush["physical_flush_attempts"]),
        "physical_flush_successes": int(flush["physical_flush_successes"]),
        "physical_flush_seconds": float(flush["physical_flush_seconds"]),
        "last_physical_flush_ended_perf_counter": float(last_physical),
        "phase_endpoint_perf_counter": float(endpoint_perf_counter),
        "metrics_path": flush["metrics_path"],
        "materialization": dict(materialization),
    }


def _metrics_path(config: Mapping[str, Any]) -> Path:
    return Path(config["op"]["grasp"]["runtime_metrics_dir"]) / (
        f"worker-{os.getpid()}.json"
    )


def _run_worker_phase(task: ABATask, phase: str) -> dict[str, Any]:
    """Execute one phase; endpoint precedes metrics readback and sidecar I/O."""

    from dexonomy.op import gen_grasp_admm as grasp
    import torch

    if phase not in PHASE_ORDER:
        raise GateError(f"unknown phase: {phase}")
    pid = os.getpid()
    config = task.configs[phase]
    flush_mode = PHASE_FLUSH_MODES[phase]
    common = {
        "pid": pid,
        "phase": phase,
        "chunk_ordinal": task.chunk_ordinal,
        "flush_mode": flush_mode,
        "passed": False,
    }
    runtime_delta: dict[str, Any] = {}
    flush_report: dict[str, Any] = {}
    error_text = None
    results: list[str] = []
    before = _runtime_snapshot(grasp.mesh_query_runtime())
    usage_before = resource.getrusage(resource.RUSAGE_SELF)
    io_before = _proc_io()
    started_perf = time.perf_counter()
    started_monotonic = time.monotonic()
    endpoint_perf = started_perf
    endpoint_monotonic = started_monotonic
    try:
        if _WORKER_INIT_ERROR is not None or _WORKER_GPU_ID != 0:
            raise GateError(
                "worker was not initialized for logical GPU0: "
                f"{_WORKER_INIT_ERROR or _WORKER_GPU_ID}"
            )
        if grasp._ISOLATED_WORKER_GPU_ID != 0:
            raise GateError("worker lost the isolated logical GPU0 pin")
        props = torch.cuda.get_device_properties(0)
        if authority_gate._normal_uuid(props.uuid) != authority_gate._normal_uuid(
            _WORKER_EXPECTED_UUID
        ):
            raise GateError("worker physical GPU UUID changed")
        if len(task.refs) not in (8, 9):
            raise GateError("worker did not receive one canonical 8/9-record chunk")
        chunk = grasp.SceneTaskChunk(
            task.scene_key,
            task.chunk_ordinal,
            tuple((ref, config, 0) for ref in task.refs),
        )
        runtime = grasp.mesh_query_runtime()
        results, flush = _execute_chunk_with_flush_mode(
            runtime,
            lambda: grasp._isolated_scene_chunk_worker(chunk),
            lambda: torch.cuda.synchronize(0),
            _metrics_path(config),
            flush_mode,
        )
        endpoint_perf = time.perf_counter()
        endpoint_monotonic = time.monotonic()
        if tuple(results) != task.expected_paths:
            raise GateError("phase returned a different logical path sequence")
        after = _runtime_snapshot(runtime)
        runtime_delta = _runtime_delta(before, after)
        materialized = _runtime_materialization_report(
            runtime, _metrics_path(config)
        )
        flush_report = _phase_flush_report(
            runtime_delta, flush, materialized, endpoint_perf
        )
        if not flush_report["passed"]:
            raise GateError(f"{phase} flush gate failed: {flush_report}")
    except BaseException as error:
        if endpoint_perf == started_perf:
            endpoint_perf = time.perf_counter()
            endpoint_monotonic = time.monotonic()
        error_text = f"{type(error).__name__}: {error}"
        error_traceback = traceback.format_exc()
    usage_after = resource.getrusage(resource.RUSAGE_SELF)
    io_after = _proc_io()
    zero_misses = {
        field: int(runtime_delta.get("counts", {}).get(field, 0)) == 0
        for field in TIMED_ZERO_MISS_FIELDS
    }
    timed_cache_gate = phase == "warm" or all(zero_misses.values())
    return {
        **common,
        "passed": bool(
            error_text is None and flush_report.get("passed") and timed_cache_gate
        ),
        "error": error_text,
        "traceback": None if error_text is None else error_traceback,
        "record_count": len(results),
        "expected_record_count": len(task.refs),
        "chunk_paths_sha256": authority_gate._path_order_sha256(
            task.expected_paths
        ),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "runtime_delta": runtime_delta,
        "flush": flush_report,
        "timed_zero_miss_checks": zero_misses,
        "started_monotonic": started_monotonic,
        "ended_monotonic": endpoint_monotonic,
        "wall_seconds": endpoint_perf - started_perf,
        "cpu_seconds": _rusage_cpu_seconds(usage_after)
        - _rusage_cpu_seconds(usage_before),
        "proc_io_delta": {
            name: int(io_after.get(name, 0) - io_before.get(name, 0))
            for name in sorted(set(io_before) | set(io_after))
        },
        "maximum_rss_kib": int(usage_after.ru_maxrss),
        "endpoint_precedes_metrics_readback": True,
    }


def _hot_aba_worker(task: ABATask) -> dict[str, Any]:
    """Keep one canonical chunk in one PID through warm/A1/B/A2."""

    pid = os.getpid()
    final: dict[str, Any] = {
        "pid": pid,
        "chunk_ordinal": task.chunk_ordinal,
        "passed": False,
        "phases": {},
    }

    def finish() -> dict[str, Any]:
        final["passed"] = bool(
            len(final["phases"]) == len(PHASE_ORDER)
            and all(row.get("passed") is True for row in final["phases"].values())
        )
        base._write_json_fresh(Path(task.sidecar_path), final)
        return final

    for phase in PHASE_ORDER:
        if phase != "warm":
            event = _WORKER_RELEASE_EVENTS.get(phase)
            if event is None or not event.wait(
                timeout=float(task.release_timeout_seconds)
            ):
                row = {
                    "pid": pid,
                    "phase": phase,
                    "chunk_ordinal": task.chunk_ordinal,
                    "passed": False,
                    "error": f"parent did not release {phase} barrier",
                }
                final["phases"][phase] = row
                if phase in _WORKER_PHASE_QUEUES:
                    _WORKER_PHASE_QUEUES[phase].put(row)
                return finish()
        row = _run_worker_phase(task, phase)
        final["phases"][phase] = row
        phase_queue = _WORKER_PHASE_QUEUES.get(phase)
        if phase_queue is None:
            row["passed"] = False
            row["error"] = f"missing parent queue for {phase}"
            return finish()
        # Queueing follows materialization/audit, but the row carries the
        # earlier endpoint.  Thus the next phase cannot include prior audit.
        phase_queue.put(row)
        if row.get("passed") is not True:
            return finish()
    return finish()


def _sum_maps(rows: Iterable[Mapping[str, Any]], field: str) -> dict[str, float]:
    values: defaultdict[str, float] = defaultdict(float)
    for row in rows:
        for name, value in row.get("runtime_delta", {}).get(field, {}).items():
            values[str(name)] += float(value)
    return dict(sorted(values.items()))


def _aggregate_phase(
    rows: Sequence[Mapping[str, Any]], phase: str
) -> dict[str, Any]:
    counts = _sum_maps(rows, "counts")
    timings = _sum_maps(rows, "timings_seconds")
    pids = {int(row["pid"]) for row in rows}
    chunks = {int(row["chunk_ordinal"]) for row in rows}
    flushes = [row.get("flush", {}) for row in rows]
    logical_flushes = sum(int(row.get("logical_flush_calls", 0)) for row in flushes)
    deferred_calls = sum(
        int(row.get("deferred_logical_flush_calls", 0)) for row in flushes
    )
    physical_attempts = sum(
        int(row.get("physical_flush_attempts", 0)) for row in flushes
    )
    physical_successes = sum(
        int(row.get("physical_flush_successes", 0)) for row in flushes
    )
    expected_physical = (
        TOTAL_WORKERS if phase == "b" else EXPECTED_LOGICAL_FLUSH_CALLS
    )
    zero_miss_counts = {
        field: int(counts.get(field, 0)) for field in TIMED_ZERO_MISS_FIELDS
    }
    checks = {
        "forty_worker_rows": len(rows) == TOTAL_WORKERS,
        "forty_unique_pids": len(pids) == TOTAL_WORKERS,
        "same_forty_chunks_once": chunks == set(range(TOTAL_CHUNKS)),
        "all_rows_passed": all(row.get("passed") is True for row in rows),
        "input_count_330": int(counts.get("input_wall_logical_count", 0))
        == EXPECTED_INPUTS,
        "qp_calls_33000": int(counts.get("qp_call_count", 0))
        == EXPECTED_QP_CALLS,
        "successful_outputs_101": int(counts.get("successful_grasp_count", 0))
        == EXPECTED_OUTPUTS,
        "batch2_pairs_49": int(
            counts.get("grasp_batch2_physical_pair_count", 0)
        )
        == EXPECTED_BATCH2_PAIRS,
        "logical_flush_calls_281": logical_flushes
        == EXPECTED_LOGICAL_FLUSH_CALLS,
        "physical_flush_attempts_exact": physical_attempts == expected_physical,
        "physical_flush_successes_exact": physical_successes == expected_physical,
        "all_worker_flush_gates_passed": all(
            row.get("passed") is True for row in flushes
        ),
        "all_physical_flushes_inside_phase_wall": all(
            row.get("checks", {}).get("all_physical_flushes_inside_phase_wall")
            is True
            for row in flushes
        ),
        "all_materialized_metrics_exact": all(
            row.get("materialization", {}).get("passed") is True
            for row in flushes
        ),
        "timed_cache_misses_zero": phase == "warm"
        or all(value == 0 for value in zero_miss_counts.values()),
        "warm_cache_misses_and_builds_40": phase != "warm"
        or (
            int(counts.get("cache_miss", 0)) == TOTAL_WORKERS
            and int(counts.get("wp_mesh_build_count", 0)) == TOTAL_WORKERS
            and int(counts.get("mujoco_model_cache_miss_count", 0))
            == TOTAL_WORKERS
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "phase": phase,
        "flush_mode": PHASE_FLUSH_MODES[phase],
        "worker_count": len(rows),
        "unique_worker_pids": len(pids),
        "counts": {key: int(value) for key, value in counts.items()},
        "timings_seconds": timings,
        "zero_miss_counts": zero_miss_counts,
        "flush_evidence": {
            "logical_flush_calls": logical_flushes,
            "deferred_logical_flush_calls": deferred_calls,
            "physical_flush_attempts": physical_attempts,
            "physical_flush_successes": physical_successes,
            "physical_flush_seconds_sum": sum(
                float(row.get("physical_flush_seconds", 0.0)) for row in flushes
            ),
        },
        "worker_wall_seconds": {
            "min": min(float(row["wall_seconds"]) for row in rows),
            "mean": statistics.fmean(float(row["wall_seconds"]) for row in rows),
            "max": max(float(row["wall_seconds"]) for row in rows),
        },
        "worker_cpu_seconds_sum": sum(float(row["cpu_seconds"]) for row in rows),
        "maximum_worker_rss_kib": max(int(row["maximum_rss_kib"]) for row in rows),
    }


class _SamePidABAPool:
    def __init__(
        self,
        *,
        context: Any,
        expected_namespace: Mapping[str, str | None],
        cpu_ids: Sequence[int],
        startup_root: Path,
        timeout_seconds: float,
    ) -> None:
        self.timeout_seconds = float(timeout_seconds)
        self.phase_queues = {phase: context.Queue() for phase in PHASE_ORDER}
        self.release_events = {phase: context.Event() for phase in TIMED_PHASES}
        ready_queue = context.Queue()
        release_event = context.Event()
        self._startup_ipc = (ready_queue, release_event)
        self._closed = False
        self.cleanup_report: dict[str, Any] | None = None
        self.phase_rows: dict[str, list[dict[str, Any]]] = {}
        started = time.perf_counter()
        self.pool = context.Pool(
            processes=TOTAL_WORKERS,
            initializer=_worker_initializer,
            initargs=(
                ready_queue,
                release_event,
                self.phase_queues,
                self.release_events,
                EXPECTED_GPU_UUID,
                dict(expected_namespace),
                tuple(cpu_ids),
                self.timeout_seconds,
            ),
        )
        try:
            records = []
            for _ in range(TOTAL_WORKERS):
                try:
                    records.append(ready_queue.get(timeout=self.timeout_seconds))
                except queue.Empty as error:
                    raise TimeoutError(
                        f"only {len(records)}/{TOTAL_WORKERS} workers became ready"
                    ) from error
            pids = {int(row["pid"]) for row in records}
            server_pids = {
                int(row["forkserver_attestation"]["server_pid"])
                for row in records
                if isinstance(row.get("forkserver_attestation"), Mapping)
            }
            source_sets = {
                json.dumps(row.get("source_hashes"), sort_keys=True)
                for row in records
            }
            checks = {
                "forty_unique_workers": len(records) == TOTAL_WORKERS
                and len(pids) == TOTAL_WORKERS,
                "all_workers_passed": all(row.get("passed") is True for row in records),
                "one_cuda_clean_forkserver": len(server_pids) == 1
                and not server_pids.intersection(pids),
                "single_expected_h100_gpu1_uuid": all(
                    row.get("logical_device") == 0
                    and row.get("device_count") == 1
                    and "H100" in str(row.get("gpu_name", "")).upper()
                    and authority_gate._normal_uuid(row.get("gpu_uuid"))
                    == authority_gate._normal_uuid(EXPECTED_GPU_UUID)
                    for row in records
                ),
                "full_h100_no_active_thread_limit": all(
                    row.get("cuda_mps_active_thread_percentage_pre_context") is None
                    for row in records
                ),
                "all_60_cpu_affinities_exact": all(
                    row.get("cpu_affinity") == sorted(cpu_ids) for row in records
                ),
                "one_source_hash_set": len(source_sets) == 1,
            }
            self.startup_report = {
                "schema_version": 1,
                "workers": TOTAL_WORKERS,
                "all_ready_seconds": time.perf_counter() - started,
                "worker_pids": sorted(pids),
                "forkserver_pids": sorted(server_pids),
                "checks": checks,
                "passed": all(checks.values()),
                "records": sorted(records, key=lambda row: int(row["pid"])),
            }
            startup_root.mkdir(parents=True, exist_ok=False)
            worker_root = startup_root / "workers"
            worker_root.mkdir()
            for row in self.startup_report["records"]:
                base._write_json_fresh(worker_root / f"worker-{row['pid']}.json", row)
            summary = dict(self.startup_report)
            summary.pop("records")
            base._write_json_fresh(startup_root / "summary.json", summary)
            if not self.startup_report["passed"]:
                raise GateError(f"same-PID A/B/A startup failed: {checks}")
            release_event.set()
        except BaseException:
            release_event.set()
            self.terminate()
            raise
        finally:
            ready_queue.close()
            ready_queue.join_thread()

    def dispatch(self, tasks: Sequence[ABATask]):
        if len(tasks) != TOTAL_CHUNKS:
            raise GateError("A/B/A gate must dispatch exactly forty chunks")
        return self.pool.map_async(_hot_aba_worker, tasks, chunksize=1)

    def release(self, phase: str) -> None:
        if phase not in TIMED_PHASES:
            raise GateError(f"cannot release non-timed phase: {phase}")
        self.release_events[phase].set()

    def wait_phase(self, phase: str) -> list[dict[str, Any]]:
        rows = []
        for _ in range(TOTAL_WORKERS):
            try:
                rows.append(
                    self.phase_queues[phase].get(timeout=self.timeout_seconds)
                )
            except queue.Empty as error:
                raise TimeoutError(
                    f"only {len(rows)}/{TOTAL_WORKERS} workers finished {phase}"
                ) from error
        rows = sorted(rows, key=lambda row: int(row["chunk_ordinal"]))
        mapping = {
            int(row["chunk_ordinal"]): int(row["pid"])
            for row in rows
        }
        checks = {
            "same_startup_pids": {int(row["pid"]) for row in rows}
            == set(self.startup_report["worker_pids"]),
            "same_forty_chunks": set(mapping) == set(range(TOTAL_CHUNKS)),
            "one_chunk_per_pid": len(set(mapping.values())) == TOTAL_WORKERS,
            "same_pid_chunk_mapping_as_warm": phase == "warm"
            or mapping == self._warm_pid_chunk_mapping,
            "all_phase_rows_passed": all(row.get("passed") is True for row in rows),
        }
        if phase == "warm":
            self._warm_pid_chunk_mapping = mapping
        self.phase_rows[phase] = rows
        if not all(checks.values()):
            raise GateError(f"{phase} same-PID barrier failed: {checks}")
        return rows

    def _close_ipc(self) -> None:
        if self._closed:
            return
        self._closed = True
        for value in self.phase_queues.values():
            try:
                value.close()
                value.join_thread()
            except BaseException:
                pass

    def close(self) -> None:
        pids = tuple(int(pid) for pid in self.startup_report["worker_pids"])
        self.pool.close()
        self.pool.join()
        self._close_ipc()
        deadline = time.monotonic() + 10.0
        remaining = [pid for pid in pids if Path(f"/proc/{pid}").exists()]
        while remaining and time.monotonic() < deadline:
            time.sleep(0.05)
            remaining = [pid for pid in pids if Path(f"/proc/{pid}").exists()]
        self.cleanup_report = {
            "worker_pids": list(pids),
            "remaining_worker_pids": remaining,
            "all_worker_processes_reaped": not remaining,
            "passed": not remaining,
        }

    def terminate(self) -> None:
        for event in self.release_events.values():
            event.set()
        try:
            self.pool.terminate()
            self.pool.join()
        except BaseException:
            pass
        self._close_ipc()


def _make_configs(phase_roots: Mapping[str, Path]):
    if tuple(phase_roots) != PHASE_ORDER:
        raise GateError(f"phase roots must be ordered as {PHASE_ORDER}")
    configs = {
        phase: authority_gate._make_phase_config(SPEC, phase_roots[phase])
        for phase in PHASE_ORDER
    }
    hashes = {
        phase: authority_gate._normalize_config(configs[phase], phase_roots[phase])
        for phase in PHASE_ORDER
    }
    if len(set(hashes.values())) != 1:
        raise GateError("warm/A1/B/A2 scientific configs differ")
    resolved_roots = [root.resolve() for root in phase_roots.values()]
    if len(set(resolved_roots)) != len(PHASE_ORDER):
        raise GateError("phase output roots are not independent")
    for phase, config in configs.items():
        grasp = config["op"]["grasp"]
        expected_metrics = (phase_roots[phase] / "runtime_metrics").resolve()
        if (
            config["n_worker"] != TOTAL_WORKERS
            or grasp["gpus"] != [0]
            or grasp["process_per_gpu"] != TOTAL_WORKERS
            or grasp["step"] != ADMM_STEPS
            or grasp["qp_backend"] != "clarabel_cpu"
            or Path(grasp["runtime_metrics_dir"]).resolve() != expected_metrics
        ):
            raise GateError("phase config no longer matches strict p40 authority")
    return configs, hashes


def _make_tasks(
    configs: dict[str, dict[str, Any]],
    sidecar_root: Path,
    timeout_seconds: float,
) -> tuple[ABATask, ...]:
    inventory = base.load_real_inventory()
    chunks = canonical_chunks(inventory)
    tasks = []
    for ordinal, refs in enumerate(chunks):
        expected_paths = tuple(
            base.logical_input_path(str(base.LOGICAL_INPUT_ROOT), ref)
            for ref in refs
        )
        tasks.append(
            ABATask(
                chunk_ordinal=ordinal,
                scene_key=inventory.scene_key,
                refs=refs,
                expected_paths=expected_paths,
                configs=configs,
                sidecar_path=str(
                    sidecar_root / f"worker-chunk-{ordinal:02d}.json"
                ),
                release_timeout_seconds=float(timeout_seconds),
            )
        )
    return tuple(tasks)


def _linear_map(
    warm: Mapping[str, Any], timed: Mapping[str, Any], hot_passes: int
) -> dict[str, int]:
    keys = sorted(set(warm) | set(timed))
    return {
        str(key): int(warm.get(key, 0))
        + int(hot_passes) * (int(timed.get(key, 0)) - int(warm.get(key, 0)))
        for key in keys
    }


def _linear_histograms(
    warm: Mapping[str, Mapping[str, Any]],
    timed: Mapping[str, Mapping[str, Any]],
    hot_passes: int,
) -> dict[str, dict[str, int]]:
    result = {}
    for name in sorted(set(warm) | set(timed)):
        result[str(name)] = _linear_map(
            warm.get(name, {}), timed.get(name, {}), hot_passes
        )
    return result


def cumulative_metrics_gate(phase_roots: Mapping[str, Path]) -> dict[str, Any]:
    """Check W+k(T-W) cumulative counts/histograms and stable dtypes."""

    authority_warm = screen.aggregate_runtime_semantics(AUTHORITY_A1_WARM_ROOT)
    authority_timed = screen.aggregate_runtime_semantics(AUTHORITY_A1_ROOT)
    candidates = {
        phase: screen.aggregate_runtime_semantics(phase_roots[phase])
        for phase in PHASE_ORDER
    }
    phases = {}
    for hot_passes, phase in enumerate(PHASE_ORDER):
        candidate = candidates[phase]
        expected_counts = _linear_map(
            authority_warm["counts"], authority_timed["counts"], hot_passes
        )
        expected_histograms = _linear_histograms(
            authority_warm["histograms"],
            authority_timed["histograms"],
            hot_passes,
        )
        checks = {
            "forty_current_worker_files": candidate["worker_file_count"]
            == TOTAL_WORKERS,
            "forty_current_worker_pids": candidate["unique_pid_count"]
            == TOTAL_WORKERS,
            "warp_raw_cache32": candidate["backends"] == ["warp_raw"]
            and candidate["cache_limits"] == [MESH_CACHE_SIZE],
            "cumulative_counts_exact": candidate["counts"] == expected_counts,
            "cumulative_histograms_exact": candidate["histograms"]
            == expected_histograms,
            "dtype_signatures_not_lost": candidate["dtypes"]
            == authority_timed["dtypes"],
            "cumulative_input_count_exact": int(
                candidate["counts"].get("input_wall_logical_count", 0)
            )
            == (hot_passes + 1) * EXPECTED_INPUTS,
            "cumulative_qp_count_exact": int(
                candidate["counts"].get("qp_call_count", 0)
            )
            == (hot_passes + 1) * EXPECTED_QP_CALLS,
            "cumulative_success_count_exact": int(
                candidate["counts"].get("successful_grasp_count", 0)
            )
            == (hot_passes + 1) * EXPECTED_OUTPUTS,
        }
        if phase == "warm":
            checks["frozen_warm_semantic_hash"] = (
                candidate["semantic_sha256"]
                == screen.EXPECTED_AUTHORITY_WARM_METRICS_SHA256
            )
        if phase == "a1":
            checks["frozen_warm_plus_hot_semantic_hash"] = (
                candidate["semantic_sha256"]
                == screen.EXPECTED_AUTHORITY_TIMED_METRICS_SHA256
            )
        phases[phase] = {
            "passed": all(checks.values()),
            "checks": checks,
            "hot_passes_after_warm": hot_passes,
            "semantic_sha256": candidate["semantic_sha256"],
            "counts": candidate["counts"],
            "histogram_fields": sorted(candidate["histograms"]),
            "dtype_fields": sorted(candidate["dtypes"]),
        }
    return {
        "passed": all(row["passed"] for row in phases.values()),
        "formula": "warm + hot_passes * (frozen_timed - frozen_warm)",
        "phases": phases,
        "b_counts_histograms_dtypes_not_lost": phases["b"]["passed"],
        "a1_and_a2_corresponding_cumulative_semantics": bool(
            phases["a1"]["passed"] and phases["a2"]["passed"]
        ),
    }


def performance_audit(a1_seconds: float, b_seconds: float, a2_seconds: float):
    values = (float(a1_seconds), float(b_seconds), float(a2_seconds))
    if min(values) <= 0:
        raise GateError("all timed phase walls must be positive")
    faster_a = min(values[0], values[2])
    drift = abs(values[0] - values[2]) / faster_a
    speedup = faster_a / values[1]
    checks = {
        "a_bracket_drift_at_most_10_percent": drift <= MAXIMUM_A_DRIFT,
        "b_at_least_1_5x_faster_than_faster_a": speedup
        >= MINIMUM_CONFIRMED_SPEEDUP,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "a1_seconds": values[0],
        "b_seconds_including_final_flush": values[1],
        "a2_seconds": values[2],
        "faster_a_seconds": faster_a,
        "a_bracket_drift_fraction_vs_faster_a": drift,
        "maximum_a_drift_fraction": MAXIMUM_A_DRIFT,
        "confirmed_speedup_vs_faster_a": speedup,
        "minimum_confirmed_speedup": MINIMUM_CONFIRMED_SPEEDUP,
        "interpretation": (
            "Same persistent PIDs and min(A1,A2)/B prevent favorable cache or "
            "clock drift from manufacturing the candidate speedup."
        ),
    }


def _snapshot_state(
    inventory: base.SceneInventory,
    template_root: Path,
    source_root: Path,
    fixed_files: Sequence[Path],
) -> dict[str, Any]:
    return {
        "templates": authority_gate._snapshot_directory(template_root, "*.npy"),
        "production_sources": authority_gate._snapshot_directory(source_root, "*.py"),
        "authority_a1_npy": authority_gate._snapshot_directory(
            AUTHORITY_A1_ROOT, "*.npy"
        ),
        "authority_a2_npy": authority_gate._snapshot_directory(
            AUTHORITY_A2_ROOT, "*.npy"
        ),
        "authority_a1_metrics": authority_gate._snapshot_directory(
            AUTHORITY_A1_ROOT / "runtime_metrics", "*.json"
        ),
        "authority_a2_metrics": authority_gate._snapshot_directory(
            AUTHORITY_A2_ROOT / "runtime_metrics", "*.json"
        ),
        "authority_a1_warm_metrics": authority_gate._snapshot_directory(
            AUTHORITY_A1_WARM_ROOT / "runtime_metrics", "*.json"
        ),
        "authority_a2_warm_metrics": authority_gate._snapshot_directory(
            AUTHORITY_A2_WARM_ROOT / "runtime_metrics", "*.json"
        ),
        "screen_timed_npy": authority_gate._snapshot_directory(
            SCREEN_ROOT / "timed", "*.npy"
        ),
        "screen_timed_metrics": authority_gate._snapshot_directory(
            SCREEN_ROOT / "timed/runtime_metrics", "*.json"
        ),
        "fixed_files": authority_gate._snapshot_specific_files(fixed_files),
        "packed_raw_sha256": dict(inventory.raw_sha256),
    }


def run_runtime(args: argparse.Namespace) -> int:
    artifact_root = validate_fresh_lab_root(args.artifact_root)
    static = static_report()
    if not static["passed"]:
        raise GateError("static gate failed")
    environment = _runtime_environment_gate()
    cuda_probe = _cuda_client_probe()

    artifact_root.mkdir(parents=True, exist_ok=False)
    base._write_json_fresh(artifact_root / "static_gate.json", static)
    template_root = REPOSITORY / "assets/hand/sharpa/init_tmpl"
    source_root = REPOSITORY / "dexonomy"
    inventory = base.load_real_inventory()
    fixed_files = (
        base.PROFILE_CONFIG,
        base.PACKED_MANIFEST,
        Path(inventory.dataset_manifest),
        AUTHORITY_REPORT,
        SCREEN_REPORT,
        RUNTIME_LAUNCHER,
        Path(__file__).resolve(),
        Path(screen.__file__).resolve(),
        Path(authority_gate.__file__).resolve(),
        Path(authority_lock.__file__).resolve(),
        REPOSITORY / "tools/accel_lab/grasp_worker_saturation_aba.py",
        REPOSITORY / "tools/accel_lab/grasp_dual_h100_node_gate.py",
        REPOSITORY / "tools/accel_lab/grasp_worker_safe_preload.py",
    )
    immutable_before = _snapshot_state(
        inventory, template_root, source_root, fixed_files
    )

    phase_roots = {
        phase: artifact_root / phase for phase in PHASE_ORDER
    }
    configs, config_hashes = _make_configs(phase_roots)
    sidecar_root = artifact_root / "worker_phase_audits"
    sidecar_root.mkdir()
    tasks = _make_tasks(configs, sidecar_root, float(args.timeout))

    mp.set_forkserver_preload([PRELOAD_MODULE])
    context = mp.get_context("forkserver")
    group = _SamePidABAPool(
        context=context,
        expected_namespace=base._namespace_snapshot(),
        cpu_ids=tuple(environment["affinity_cpu_ids"]),
        startup_root=artifact_root / "startup",
        timeout_seconds=float(args.timeout),
    )
    from tools.accel_lab import grasp_worker_saturation_aba as metrics_authority

    sampler = metrics_authority._NvmlSampler(EXPECTED_GPU_UUID)
    sampler_started = False
    raw_gpu = None
    try:
        warm_started = time.perf_counter()
        async_result = group.dispatch(tasks)
        warm_rows = group.wait_phase("warm")
        warm_wall = time.perf_counter() - warm_started

        sampler.start()
        sampler_started = True
        timed_windows: dict[str, tuple[float, float]] = {}
        phase_rows: dict[str, list[dict[str, Any]]] = {"warm": warm_rows}
        phase_walls: dict[str, float] = {}
        for phase in TIMED_PHASES:
            started = time.monotonic()
            group.release(phase)
            rows = group.wait_phase(phase)
            ended = max(float(row["ended_monotonic"]) for row in rows)
            if ended <= started:
                raise GateError(f"{phase} endpoint predates parent release")
            timed_windows[phase] = (started, ended)
            phase_walls[phase] = ended - started
            phase_rows[phase] = rows
        raw_gpu = sampler.finish()
        sampler_started = False
        worker_results = async_result.get(timeout=float(args.timeout))
        group.close()
    except BaseException:
        if sampler_started:
            try:
                sampler.finish()
            except BaseException:
                pass
        group.terminate()
        raise

    phase_aggregates = {
        phase: _aggregate_phase(phase_rows[phase], phase)
        for phase in PHASE_ORDER
    }
    same_pid_worker_result_gate = {
        "forty_final_worker_results": len(worker_results) == TOTAL_WORKERS,
        "all_final_worker_results_passed": all(
            row.get("passed") is True for row in worker_results
        ),
        "same_startup_pids": {int(row["pid"]) for row in worker_results}
        == set(group.startup_report["worker_pids"]),
        "same_forty_chunks": {
            int(row["chunk_ordinal"]) for row in worker_results
        }
        == set(range(TOTAL_CHUNKS)),
        "all_four_phases_retained": all(
            tuple(row.get("phases", {})) == PHASE_ORDER for row in worker_results
        ),
    }

    gpu_reports = {
        phase: authority_gate._timed_nvml_window_report(
            sampler,
            raw_gpu,
            timed_windows[phase][0],
            timed_windows[phase][1],
        )
        for phase in TIMED_PHASES
    }
    gpu_gates = {
        phase: bool(
            not report["errors"]
            and int(report["sample_count"]) >= 10
            and report["gpu_util_percent"]["max"] is not None
            and float(report["memory_used_mib"]["max"])
            <= MAXIMUM_GPU_MEMORY_MIB
        )
        for phase, report in gpu_reports.items()
    }

    comparisons = {}
    for phase in TIMED_PHASES:
        for authority_name, authority_root in (
            ("authority_a1", AUTHORITY_A1_ROOT),
            ("authority_a2", AUTHORITY_A2_ROOT),
        ):
            comparisons[f"{phase}_vs_{authority_name}"] = (
                authority_gate._compact_comparison(
                    metrics_authority._compare_scientific_outputs(
                        authority_root, phase_roots[phase]
                    )
                )
            )
    for left, right in (("a1", "b"), ("a1", "a2"), ("b", "a2")):
        comparisons[f"{left}_vs_{right}"] = authority_gate._compact_comparison(
            metrics_authority._compare_scientific_outputs(
                phase_roots[left], phase_roots[right]
            )
        )
    comparisons["warm_vs_authority_a1"] = authority_gate._compact_comparison(
        metrics_authority._compare_scientific_outputs(
            AUTHORITY_A1_ROOT, phase_roots["warm"]
        )
    )
    raw_exact = all(row["exact"] for row in comparisons.values())
    metrics = cumulative_metrics_gate(phase_roots)
    performance = performance_audit(
        phase_walls["a1"], phase_walls["b"], phase_walls["a2"]
    )

    for phase in TIMED_PHASES:
        phase_aggregates[phase]["parent_barrier_wall_seconds"] = phase_walls[phase]
        phase_aggregates[phase]["records_per_second"] = (
            EXPECTED_INPUTS / phase_walls[phase]
        )
        phase_aggregates[phase]["effective_cpu_cores"] = (
            float(phase_aggregates[phase]["worker_cpu_seconds_sum"])
            / phase_walls[phase]
        )

    base._INVENTORY_CACHE = None
    immutable_after = _snapshot_state(
        base.load_real_inventory(), template_root, source_root, fixed_files
    )
    immutable = immutable_before == immutable_after
    roots_independent = bool(
        len({root.resolve() for root in phase_roots.values()}) == len(PHASE_ORDER)
        and all(root.is_dir() and not root.is_symlink() for root in phase_roots.values())
    )
    scientific_gates = {
        "startup_resource_mps_gpu1_uuid_attestation": group.startup_report["passed"]
        is True,
        "same_40_pids_and_chunk_mapping_all_four_phases": all(
            phase_aggregate["unique_worker_pids"] == TOTAL_WORKERS
            for phase_aggregate in phase_aggregates.values()
        )
        and all(same_pid_worker_result_gate.values()),
        "worker_processes_reaped_after_pool_close": group.cleanup_report["passed"]
        is True,
        "all_phases_100_steps_330_records_33000_qp_101_success": all(
            row["passed"] for row in phase_aggregates.values()
        ),
        "all_timed_cache_misses_zero": all(
            all(value == 0 for value in phase_aggregates[phase]["zero_miss_counts"].values())
            for phase in TIMED_PHASES
        ),
        "ordinary_a1_a2_281_and_deferred_b_281_to_40": bool(
            phase_aggregates["a1"]["flush_evidence"]["physical_flush_successes"]
            == EXPECTED_LOGICAL_FLUSH_CALLS
            and phase_aggregates["a2"]["flush_evidence"]["physical_flush_successes"]
            == EXPECTED_LOGICAL_FLUSH_CALLS
            and phase_aggregates["b"]["flush_evidence"]["logical_flush_calls"]
            == EXPECTED_LOGICAL_FLUSH_CALLS
            and phase_aggregates["b"]["flush_evidence"]["physical_flush_successes"]
            == TOTAL_WORKERS
        ),
        "b_final_flushes_inside_timed_wall": phase_aggregates["b"]["checks"][
            "all_physical_flushes_inside_phase_wall"
        ],
        "three_fresh_independent_output_roots": roots_independent,
        "all_scientific_outputs_raw_byte_exact_authority_and_each_other": raw_exact,
        "cumulative_metrics_counts_histograms_dtypes_exact": metrics["passed"],
        "all_timed_gpu_telemetry_and_memory_gates": all(gpu_gates.values()),
        "templates_sources_authorities_screen_immutable": immutable,
    }
    scientific_passed = all(scientific_gates.values())
    report = {
        "schema": "dexonomy-real330-hot-steady-deferred-metrics-p40-same-pid-aba-v1",
        "passed": bool(scientific_passed and performance["passed"]),
        "scientific_passed": scientific_passed,
        "artifact_root": str(artifact_root),
        "static_gate": static,
        "environment": environment,
        "cuda_probe": cuda_probe,
        "config_hashes": config_hashes,
        "phase_roots": {phase: str(root) for phase, root in phase_roots.items()},
        "startup": group.startup_report,
        "cleanup": group.cleanup_report,
        "cold_warm_wall_seconds": warm_wall,
        "phase_rows": phase_rows,
        "phase_aggregates": phase_aggregates,
        "same_pid_worker_result_gate": same_pid_worker_result_gate,
        "gpu": gpu_reports,
        "gpu_gates": gpu_gates,
        "scientific_output_comparisons": comparisons,
        "runtime_metrics_cumulative_semantics": metrics,
        "performance": performance,
        "immutability": {
            "before": immutable_before,
            "after": immutable_after,
            "passed": immutable,
        },
        "scientific_gates": scientific_gates,
    }
    base._write_json_fresh(artifact_root / "report.json", report)
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "scientific_passed": scientific_passed,
                "a1_seconds": performance["a1_seconds"],
                "b_seconds_including_final_flush": performance[
                    "b_seconds_including_final_flush"
                ],
                "a2_seconds": performance["a2_seconds"],
                "a_drift": performance["a_bracket_drift_fraction_vs_faster_a"],
                "confirmed_speedup": performance["confirmed_speedup_vs_faster_a"],
                "b_logical_flushes": phase_aggregates["b"]["flush_evidence"][
                    "logical_flush_calls"
                ],
                "b_physical_flushes": phase_aggregates["b"]["flush_evidence"][
                    "physical_flush_successes"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report["passed"] else 1


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("static-audit")
    commands.add_parser("runtime-plan")
    runtime = commands.add_parser("run")
    runtime.add_argument("artifact_root", type=Path)
    runtime.add_argument("--timeout", type=float, default=1200.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command in {"static-audit", "runtime-plan"}:
        report = static_report()
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["passed"] else 1
    if args.command == "run":
        return run_runtime(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
