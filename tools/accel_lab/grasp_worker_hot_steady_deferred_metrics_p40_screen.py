#!/usr/bin/env python3
"""Strict real330 p40 screen for one metrics flush per SceneTaskChunk.

This lab-only candidate changes no production source.  Inside each persistent
worker it temporarily shadows only that worker's ``mesh_query_runtime().flush``
method while one canonical 8/9-record ``SceneTaskChunk`` runs.  Calls made by
the ordinary scalar and B=2 wrappers are counted but deferred.  The original
bound method is restored in ``finally`` and called exactly once before the
candidate wall-clock endpoint.  JSON readback and audit sidecars remain
outside the measured endpoint.

The screen uses the frozen p40 A/B/A authority: one crane5 H100, forty
persistent PIDs, the same 330 Sharpa records in the same forty chunks, a warm
barrier followed by one timed pass, 100 ADMM steps, and no early stop.  Both
candidate trees must be recursively raw-byte exact against both A trees.  In
addition, cumulative counts, histograms, float statistics, timings and dtype
descriptions must survive materialization; aggregate counts/histograms/dtypes
must equal the frozen authority metrics semantics.

Static commands import no CUDA client libraries and never start Slurm, MPS or
a GPU.  The explicit ``run`` command requires a pre-existing job-62495 child
step pinned by the launcher to crane5 GPU
GPU-72c40760-0a8c-35d5-450a-de42413b0031.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import re
import resource
import sys
import time
import traceback
from typing import Any, Callable, Mapping, Sequence


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from tools.accel_lab import (  # noqa: E402
    grasp_worker_hot_steady_p40_dual_p20_aba_gate as authority_gate,
)
from tools.accel_lab import (  # noqa: E402
    grasp_worker_hot_steady_dual_p40_gate as authority_lock,
)


base = authority_gate.base
EXPECTED_JOB_ID = "62495"
EXPECTED_NODE = "crane5"
EXPECTED_CPUS = 60
EXPECTED_MEMORY_TRES = "500G"
EXPECTED_GPU_UUID = "GPU-72c40760-0a8c-35d5-450a-de42413b0031"
EXPECTED_INPUTS = 330
EXPECTED_OUTPUTS = 101
EXPECTED_TEMPLATES = 33
ADMM_STEPS = 100
EXPECTED_QP_CALLS = EXPECTED_INPUTS * ADMM_STEPS
EXPECTED_BATCH2_PAIRS = 49
EXPECTED_DEFERRED_FLUSH_CALLS = EXPECTED_INPUTS - EXPECTED_BATCH2_PAIRS
TOTAL_WORKERS = 40
TOTAL_CHUNKS = 40
MESH_CACHE_SIZE = authority_gate.MESH_CACHE_SIZE
PRELOAD_MODULE = authority_gate.PRELOAD_MODULE
TIMED_ZERO_MISS_FIELDS = authority_gate.TIMED_ZERO_MISS_FIELDS
MINIMUM_SCREEN_SPEEDUP = 1.05
MAXIMUM_GPU_MEMORY_MIB = 75 * 1024
AUTHORITY_ROOT = authority_lock.AUTHORITY_ROOT
AUTHORITY_REPORT = authority_lock.AUTHORITY_REPORT
AUTHORITY_A1_ROOT = authority_lock.AUTHORITY_A1_ROOT
AUTHORITY_A2_ROOT = authority_lock.AUTHORITY_A2_ROOT
AUTHORITY_A1_WARM_ROOT = AUTHORITY_ROOT / "single_before/warm"
AUTHORITY_A2_WARM_ROOT = AUTHORITY_ROOT / "single_after/warm"
EXPECTED_AUTHORITY_REPORT_SHA256 = authority_lock.EXPECTED_AUTHORITY_REPORT_SHA256
EXPECTED_AUTHORITY_A1_TREE_SHA256 = authority_lock.EXPECTED_AUTHORITY_A1_TREE_SHA256
EXPECTED_AUTHORITY_A2_TREE_SHA256 = authority_lock.EXPECTED_AUTHORITY_A2_TREE_SHA256
EXPECTED_AUTHORITY_WARM_METRICS_SHA256 = (
    "4410c52df95a649a4d13f108eeade6e0b3940845b2426e20120e18dc2331f330"
)
EXPECTED_AUTHORITY_TIMED_METRICS_SHA256 = (
    "98fb5bc480c90624ad9cff01169b5083d2d043319aceda13ad9368a184b99d7a"
)
SAFE_OUTPUT_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/"
    "grasp_worker_hot_steady_deferred_metrics_p40"
)
RUNTIME_LAUNCHER = (
    REPOSITORY
    / "tools/accel_lab/"
    "run_grasp_worker_hot_steady_deferred_metrics_p40_screen.sh"
)
SPEC = authority_gate.ModeSpec(
    "deferred_metrics_p40",
    (0,),
    (TOTAL_WORKERS,),
    (tuple(range(TOTAL_CHUNKS)),),
    (EXPECTED_CPUS,),
)


class GateError(RuntimeError):
    """The authority, resource, scientific, metrics or cleanup gate failed."""


_WORKER_GPU_ID: int | None = None
_WORKER_EXPECTED_UUID: str | None = None
_WORKER_INIT_ERROR: str | None = None
_WORKER_WARM_READY_QUEUE: Any = None
_WORKER_TIMED_RELEASE_EVENT: Any = None
_WORKER_TIMED_DONE_QUEUE: Any = None


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    return authority_gate._sha256_file(path)


def _canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return _sha256_bytes(payload)


def validate_fresh_lab_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    allowed = SAFE_OUTPUT_PARENT.resolve()
    if resolved == allowed or allowed not in resolved.parents:
        raise GateError(f"artifact root must be a fresh child of {allowed}")
    if resolved.exists() or resolved.is_symlink():
        raise GateError(f"refusing to reuse artifact root: {resolved}")
    return resolved


def canonical_chunks(inventory: base.SceneInventory | None = None):
    chunks = authority_gate._canonical_chunks(inventory)
    if len(chunks) != TOTAL_CHUNKS:
        raise GateError("authority no longer yields exactly forty chunks")
    return chunks


def authority_report_gate() -> dict[str, Any]:
    report = authority_lock.authority_report_gate()
    expected = {
        "report_sha256": EXPECTED_AUTHORITY_REPORT_SHA256,
        "a1_tree_sha256": EXPECTED_AUTHORITY_A1_TREE_SHA256,
        "a2_tree_sha256": EXPECTED_AUTHORITY_A2_TREE_SHA256,
    }
    if any(report.get(name) != digest for name, digest in expected.items()):
        raise GateError("completed p40 authority hash lock changed")
    return report


def chunk_plan_report(
    inventory: base.SceneInventory | None = None,
) -> dict[str, Any]:
    inventory = inventory or base.load_real_inventory()
    chunks = canonical_chunks(inventory)
    paths = tuple(ref.logical_path for chunk in chunks for ref in chunk)
    return {
        "records": len(paths),
        "templates": len(inventory.template_names),
        "chunks": len(chunks),
        "workers": TOTAL_WORKERS,
        "chunk_size_histogram": {
            str(size): sum(len(chunk) == size for chunk in chunks)
            for size in sorted(set(map(len, chunks)))
        },
        "canonical_input_order_sha256": authority_gate._path_order_sha256(paths),
        "canonical_chunk_path_sha256": [
            authority_gate._path_order_sha256(ref.logical_path for ref in chunk)
            for chunk in chunks
        ],
        "passed": bool(
            len(paths) == EXPECTED_INPUTS
            and len(set(paths)) == EXPECTED_INPUTS
            and len(inventory.template_names) == EXPECTED_TEMPLATES
            and tuple(ref for chunk in chunks for ref in chunk) == inventory.refs
            and [len(chunk) for chunk in chunks] == [9] * 10 + [8] * 30
        ),
    }


def _regular_metric_files(root: Path) -> tuple[Path, ...]:
    metrics_root = root / "runtime_metrics"
    if not metrics_root.is_dir() or metrics_root.is_symlink():
        raise GateError(f"runtime metrics root is not a regular directory: {metrics_root}")
    files = tuple(sorted(metrics_root.glob("worker-*.json")))
    if len(files) != TOTAL_WORKERS:
        raise GateError(
            f"runtime metrics require {TOTAL_WORKERS} worker files: "
            f"{metrics_root} has {len(files)}"
        )
    if any(path.is_symlink() or not path.is_file() for path in files):
        raise GateError(f"runtime metrics contain a non-regular file: {metrics_root}")
    return files


def aggregate_runtime_semantics(root: Path) -> dict[str, Any]:
    """Aggregate deterministic cumulative metrics while excluding wall timings."""

    counts: Counter[str] = Counter()
    histograms: dict[str, Counter[str]] = defaultdict(Counter)
    dtype_signatures: dict[str, set[str]] = defaultdict(set)
    pids: set[int] = set()
    backends: set[str] = set()
    cache_limits: set[int] = set()
    files = _regular_metric_files(root)
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or int(payload.get("schema_version", -1)) != 1:
            raise GateError(f"invalid worker metrics payload: {path}")
        pid = int(payload.get("pid", -1))
        if path.name != f"worker-{pid}.json":
            raise GateError(f"worker metrics filename/PID mismatch: {path}")
        pids.add(pid)
        backends.add(str(payload.get("backend")))
        cache_limits.add(int(payload.get("cache_limit", -1)))
        counts.update({str(k): int(v) for k, v in payload["counts"].items()})
        for name, values in payload["histograms"].items():
            histograms[str(name)].update(
                {str(value): int(count) for value, count in values.items()}
            )
        for name, samples in payload["dtypes"].items():
            for sample in samples:
                dtype_signatures[str(name)].add(
                    json.dumps(sample, sort_keys=True, separators=(",", ":"))
                )
    value = {
        "worker_file_count": len(files),
        "counts": dict(sorted(counts.items())),
        "histograms": {
            name: dict(sorted(values.items()))
            for name, values in sorted(histograms.items())
        },
        "dtypes": {
            name: [json.loads(sample) for sample in sorted(samples)]
            for name, samples in sorted(dtype_signatures.items())
        },
    }
    return {
        **value,
        "unique_pid_count": len(pids),
        "backends": sorted(backends),
        "cache_limits": sorted(cache_limits),
        "semantic_sha256": _canonical_json_sha256(value),
    }


def authority_metrics_gate() -> dict[str, Any]:
    roots = {
        "a1_warm": AUTHORITY_A1_WARM_ROOT,
        "a2_warm": AUTHORITY_A2_WARM_ROOT,
        "a1_timed": AUTHORITY_A1_ROOT,
        "a2_timed": AUTHORITY_A2_ROOT,
    }
    semantics = {name: aggregate_runtime_semantics(root) for name, root in roots.items()}
    warm = semantics["a1_warm"]
    timed = semantics["a1_timed"]
    checks = {
        "a1_a2_warm_semantics_equal": (
            warm["semantic_sha256"] == semantics["a2_warm"]["semantic_sha256"]
        ),
        "a1_a2_timed_semantics_equal": (
            timed["semantic_sha256"] == semantics["a2_timed"]["semantic_sha256"]
        ),
        "warm_hash_frozen": warm["semantic_sha256"]
        == EXPECTED_AUTHORITY_WARM_METRICS_SHA256,
        "timed_hash_frozen": timed["semantic_sha256"]
        == EXPECTED_AUTHORITY_TIMED_METRICS_SHA256,
        "warm_cumulative_counts": (
            int(warm["counts"].get("input_wall_logical_count", 0))
            == EXPECTED_INPUTS
            and int(warm["counts"].get("qp_call_count", 0)) == EXPECTED_QP_CALLS
            and int(warm["counts"].get("successful_grasp_count", 0))
            == EXPECTED_OUTPUTS
            and int(warm["counts"].get("grasp_batch2_physical_pair_count", 0))
            == EXPECTED_BATCH2_PAIRS
        ),
        "timed_file_is_warm_plus_timed_cumulative": (
            int(timed["counts"].get("input_wall_logical_count", 0))
            == 2 * EXPECTED_INPUTS
            and int(timed["counts"].get("qp_call_count", 0))
            == 2 * EXPECTED_QP_CALLS
            and int(timed["counts"].get("successful_grasp_count", 0))
            == 2 * EXPECTED_OUTPUTS
            and int(timed["counts"].get("grasp_batch2_physical_pair_count", 0))
            == 2 * EXPECTED_BATCH2_PAIRS
        ),
        "forty_workers_each_phase": all(
            row["worker_file_count"] == TOTAL_WORKERS
            and row["unique_pid_count"] == TOTAL_WORKERS
            for row in semantics.values()
        ),
        "warp_raw_cache32_semantics": all(
            row["backends"] == ["warp_raw"]
            and row["cache_limits"] == [MESH_CACHE_SIZE]
            for row in semantics.values()
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "roots": {name: str(root) for name, root in roots.items()},
        "semantic_sha256": {
            name: row["semantic_sha256"] for name, row in semantics.items()
        },
        "warm_counts": warm["counts"],
        "timed_counts": timed["counts"],
        "histogram_fields": sorted(warm["histograms"]),
        "dtype_fields": sorted(warm["dtypes"]),
    }


def static_report() -> dict[str, Any]:
    authority = authority_report_gate()
    metrics = authority_metrics_gate()
    plan = chunk_plan_report()
    return {
        "schema": "dexonomy-real330-hot-steady-deferred-metrics-p40-static-v1",
        "authorized_now": False,
        "authority": authority,
        "authority_metrics": metrics,
        "chunk_plan": plan,
        "allocation": {
            "job_id": EXPECTED_JOB_ID,
            "node": EXPECTED_NODE,
            "gpu_uuid": EXPECTED_GPU_UUID,
            "gpus": 1,
            "cpus": EXPECTED_CPUS,
            "memory": EXPECTED_MEMORY_TRES,
        },
        "candidate": {
            "workers": TOTAL_WORKERS,
            "canonical_chunks": TOTAL_CHUNKS,
            "records": EXPECTED_INPUTS,
            "admm_steps": ADMM_STEPS,
            "early_stopping": False,
            "qp_backend": "clarabel_cpu",
            "temporary_worker_instance_flush_shadow": True,
            "deferred_scalar_or_b2_flush_calls_per_phase": (
                EXPECTED_DEFERRED_FLUSH_CALLS
            ),
            "physical_runtime_flushes_per_phase": TOTAL_WORKERS,
            "maximum_physical_runtime_flushes_per_worker_per_phase": 1,
            "physical_flush_inside_candidate_wall": True,
            "recursive_raw_exact_vs_authority_a1_and_a2": True,
            "cumulative_metrics_semantics_exact_vs_authority": True,
            "minimum_screen_speedup": MINIMUM_SCREEN_SPEEDUP,
            "screen_only": True,
        },
        "launcher": str(RUNTIME_LAUNCHER),
        "passed": bool(authority["passed"] and metrics["passed"] and plan["passed"]),
    }


def _runtime_environment_gate() -> dict[str, Any]:
    from tools.accel_lab import grasp_worker_saturation_aba as runtime_authority

    try:
        environment = dict(
            runtime_authority._slurm_and_mps_gate(EXPECTED_JOB_ID, EXPECTED_CPUS)
        )
    except RuntimeError as error:
        raise GateError(str(error)) from error
    if os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE") is not None:
        raise GateError("full-H100 screen requires CUDA_MPS_ACTIVE_THREAD_PERCENTAGE unset")
    scontrol = str(environment["scontrol_step"])
    if not re.search(r"(?:^|\s)NodeList=crane5(?:\s|$)", scontrol):
        raise GateError(f"screen is crane5-only: {scontrol}")
    match = re.search(r"(?:^|\s)TRES=([^\s]+)", scontrol)
    tres = () if match is None else tuple(match.group(1).split(","))
    required = {"cpu=60", "mem=500G", "gres/gpu=1"}
    if not required.issubset(set(tres)):
        raise GateError(f"child step TRES is not cpu60/mem500G/gpu1: {tres}")
    environment["cuda_mps_active_thread_percentage"] = None
    environment["exact_tres_gate"] = {
        "required": sorted(required),
        "observed": list(tres),
        "passed": True,
    }
    return environment


def _cuda_client_probe() -> dict[str, Any]:
    from tools.accel_lab import grasp_worker_saturation_aba as runtime_authority

    try:
        report = dict(runtime_authority._cuda_client_probe(EXPECTED_GPU_UUID))
    except RuntimeError as error:
        raise GateError(str(error)) from error
    if "H100" not in str(report.get("name", "")).upper():
        raise GateError(f"crane5 screen requires an H100: {report}")
    report["passed"] = True
    return report


def _proc_io() -> dict[str, int]:
    return authority_gate._proc_io()


def _rusage_cpu_seconds(value: resource.struct_rusage) -> float:
    return float(value.ru_utime + value.ru_stime)


def _worker_initializer(
    startup_ready_queue,
    startup_release_event,
    warm_ready_queue,
    timed_release_event,
    timed_done_queue,
    expected_uuid: str,
    expected_namespace: Mapping[str, str | None],
    cpu_ids: Sequence[int],
    timeout_seconds: float,
) -> None:
    """Build one full-H100 worker after CUDA-clean forkserver attestation."""

    global _WORKER_GPU_ID, _WORKER_EXPECTED_UUID, _WORKER_INIT_ERROR
    global _WORKER_WARM_READY_QUEUE, _WORKER_TIMED_RELEASE_EVENT
    global _WORKER_TIMED_DONE_QUEUE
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
                    "screen": _sha256_file(Path(__file__).resolve()),
                    "launcher": _sha256_file(RUNTIME_LAUNCHER),
                    "safe_preload": _sha256_file(
                        REPOSITORY / "tools/accel_lab/grasp_worker_safe_preload.py"
                    ),
                },
            }
        )
        _WORKER_GPU_ID = 0
        _WORKER_EXPECTED_UUID = str(expected_uuid)
        _WORKER_INIT_ERROR = None
        _WORKER_WARM_READY_QUEUE = warm_ready_queue
        _WORKER_TIMED_RELEASE_EVENT = timed_release_event
        _WORKER_TIMED_DONE_QUEUE = timed_done_queue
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


def _execute_chunk_with_deferred_metrics(
    runtime: Any,
    operation: Callable[[], Any],
    synchronize: Callable[[], None],
    expected_metrics_path: Path,
) -> tuple[Any, dict[str, Any]]:
    """Run one chunk and call the original physical flush once in ``finally``.

    The helper is deliberately independent of Torch so CPU unit tests can
    prove restoration, exception behavior, call counts and timer ordering.
    """

    expected_metrics_path = expected_metrics_path.resolve()
    if expected_metrics_path.exists() or expected_metrics_path.is_symlink():
        raise GateError(f"metrics output was not fresh: {expected_metrics_path}")
    if "flush" in runtime.__dict__:
        raise GateError("runtime already has an instance-level flush override")
    original_flush = runtime.flush
    deferred_calls = 0
    physical_attempts = 0
    physical_successes = 0
    physical_started = None
    physical_ended = None

    def deferred_flush() -> None:
        nonlocal deferred_calls
        deferred_calls += 1

    runtime.flush = deferred_flush
    try:
        result = operation()
        synchronize()
    finally:
        # Restore exact class dispatch before invoking the original bound
        # method.  There is never an instance override outside this chunk.
        del runtime.__dict__["flush"]
        physical_attempts += 1
        physical_started = time.perf_counter()
        original_flush()
        physical_ended = time.perf_counter()
        physical_successes += 1

    return result, {
        "deferred_logical_flush_calls": deferred_calls,
        "physical_flush_attempts": physical_attempts,
        "physical_flush_successes": physical_successes,
        "physical_flush_started_perf_counter": physical_started,
        "physical_flush_ended_perf_counter": physical_ended,
        "physical_flush_seconds": float(physical_ended - physical_started),
        "metrics_path": str(expected_metrics_path),
        "metrics_file_preexisting": False,
        "runtime_instance_flush_restored": "flush" not in runtime.__dict__,
    }


def _runtime_materialization_report(runtime: Any, path: Path) -> dict[str, Any]:
    path = path.resolve()
    if path.is_symlink() or not path.is_file():
        raise GateError(f"physical runtime metrics file is absent: {path}")
    temporary = path.with_suffix(".tmp")
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected_histograms = {
        str(name): {
            str(value): int(count) for value, count in sorted(values.items())
        }
        for name, values in runtime.histograms.items()
    }
    checks = {
        "pid_matches": int(payload.get("pid", -1)) == os.getpid(),
        "backend_matches": payload.get("backend") == runtime.backend,
        "cache_limit_matches": int(payload.get("cache_limit", -1))
        == int(runtime.cache_size),
        "counts_exact": payload.get("counts") == runtime.counts,
        "timings_exact": payload.get("timings_seconds") == runtime.timings,
        "histograms_exact": payload.get("histograms") == expected_histograms,
        "float_stats_exact": payload.get("float_stats") == runtime.float_stats,
        "dtypes_exact": payload.get("dtypes") == runtime.dtypes,
        "temporary_absent": not temporary.exists() and not temporary.is_symlink(),
        "runtime_flush_restored": "flush" not in runtime.__dict__,
    }
    semantics = {
        "counts": payload.get("counts"),
        "histograms": payload.get("histograms"),
        "float_stats": payload.get("float_stats"),
        "dtypes": payload.get("dtypes"),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "path": str(path),
        "bytes": int(path.stat().st_size),
        "sha256": _sha256_file(path),
        "cumulative_semantics_sha256": _canonical_json_sha256(semantics),
    }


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
    expected_deferred = logical_inputs - physical_pairs
    checks = {
        "batch2_pair_accounting": batch2_inputs == 2 * physical_pairs,
        "deferred_every_scalar_or_b2_flush": int(
            flush["deferred_logical_flush_calls"]
        )
        == expected_deferred,
        "one_physical_flush_attempt": int(flush["physical_flush_attempts"]) == 1,
        "one_physical_flush_success": int(flush["physical_flush_successes"]) == 1,
        "physical_flush_inside_candidate_wall": float(
            flush["physical_flush_ended_perf_counter"]
        )
        <= float(endpoint_perf_counter),
        "instance_method_restored": flush["runtime_instance_flush_restored"] is True,
        "fresh_metrics_file": flush["metrics_file_preexisting"] is False,
        "materialized_cumulative_metrics_exact": materialization["passed"] is True,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "logical_inputs": logical_inputs,
        "batch2_physical_pairs": physical_pairs,
        "expected_deferred_calls": expected_deferred,
        "deferred_logical_flush_calls": int(
            flush["deferred_logical_flush_calls"]
        ),
        "physical_flush_attempts": int(flush["physical_flush_attempts"]),
        "physical_flush_successes": int(flush["physical_flush_successes"]),
        "physical_flush_seconds": float(flush["physical_flush_seconds"]),
        "physical_flush_ended_perf_counter": float(
            flush["physical_flush_ended_perf_counter"]
        ),
        "candidate_endpoint_perf_counter": float(endpoint_perf_counter),
        "metrics_path": flush["metrics_path"],
        "materialization": dict(materialization),
    }


def _metrics_path(config: Mapping[str, Any]) -> Path:
    return Path(config["op"]["grasp"]["runtime_metrics_dir"]) / (
        f"worker-{os.getpid()}.json"
    )


def _hot_chunk_worker(task: authority_gate.HotChunkTask) -> dict[str, Any]:
    """Warm, barrier, time and audit one unchanged canonical chunk."""

    global _WORKER_GPU_ID, _WORKER_EXPECTED_UUID, _WORKER_INIT_ERROR
    from dexonomy.op import gen_grasp_admm as grasp
    import torch

    pid = os.getpid()
    common: dict[str, Any] = {
        "pid": pid,
        "mode": task.mode,
        "gpu_id": task.gpu_id,
        "chunk_ordinal": task.chunk_ordinal,
        "passed": False,
    }
    final = dict(common)
    warm_error = None
    warm_delta: dict[str, Any] = {}
    warm_flush_report: dict[str, Any] = {}
    try:
        if _WORKER_INIT_ERROR is not None or _WORKER_GPU_ID != 0:
            raise GateError(
                "worker was not initialized for task GPU: "
                f"{_WORKER_INIT_ERROR or _WORKER_GPU_ID}"
            )
        if task.gpu_id != 0 or grasp._ISOLATED_WORKER_GPU_ID != 0:
            raise GateError("worker/task lost the isolated logical GPU 0 pin")
        props = torch.cuda.get_device_properties(0)
        if authority_gate._normal_uuid(props.uuid) != authority_gate._normal_uuid(
            _WORKER_EXPECTED_UUID
        ):
            raise GateError("worker physical GPU UUID changed")
        if len(task.refs) not in (8, 9):
            raise GateError("worker did not receive one canonical 8/9-record chunk")

        def make_chunk(config: dict[str, Any]):
            return grasp.SceneTaskChunk(
                task.scene_key,
                task.chunk_ordinal,
                tuple((ref, config, 0) for ref in task.refs),
            )

        runtime = grasp.mesh_query_runtime()
        warm_before = _runtime_snapshot(runtime)
        usage_before = resource.getrusage(resource.RUSAGE_SELF)
        warm_started = time.perf_counter()
        warm_results, warm_flush = _execute_chunk_with_deferred_metrics(
            runtime,
            lambda: grasp._isolated_scene_chunk_worker(
                make_chunk(task.warm_config)
            ),
            lambda: torch.cuda.synchronize(0),
            _metrics_path(task.warm_config),
        )
        warm_endpoint = time.perf_counter()
        warm_wall = warm_endpoint - warm_started
        usage_after = resource.getrusage(resource.RUSAGE_SELF)
        warm_after = _runtime_snapshot(runtime)
        warm_delta = _runtime_delta(warm_before, warm_after)
        warm_materialized = _runtime_materialization_report(
            runtime, _metrics_path(task.warm_config)
        )
        warm_flush_report = _phase_flush_report(
            warm_delta, warm_flush, warm_materialized, warm_endpoint
        )
        if tuple(warm_results) != task.expected_paths:
            raise GateError("warm pass returned a different logical path sequence")
        if not warm_flush_report["passed"]:
            raise GateError(f"warm deferred-flush gate failed: {warm_flush_report}")
        warm_barrier = {
            **common,
            "passed": True,
            "record_count": len(warm_results),
            "chunk_paths_sha256": authority_gate._path_order_sha256(
                task.expected_paths
            ),
            "warm_wall_seconds": warm_wall,
            "warm_cpu_seconds": _rusage_cpu_seconds(usage_after)
            - _rusage_cpu_seconds(usage_before),
            "warm_runtime_delta": warm_delta,
            "warm_deferred_flush": warm_flush_report,
        }
    except BaseException as error:
        warm_error = f"{type(error).__name__}: {error}"
        warm_barrier = {
            **common,
            "error": warm_error,
            "traceback": traceback.format_exc(),
            "warm_runtime_delta": warm_delta,
            "warm_deferred_flush": warm_flush_report,
        }
    _WORKER_WARM_READY_QUEUE.put(warm_barrier)

    if warm_error is not None:
        final.update(warm_barrier)
        base._write_json_fresh(Path(task.sidecar_path), final)
        return final
    if not _WORKER_TIMED_RELEASE_EVENT.wait(
        timeout=float(task.release_timeout_seconds)
    ):
        final.update(
            {
                "phase": "timed_barrier",
                "error": "parent did not release timed barrier",
                "warm_runtime_delta": warm_delta,
                "warm_deferred_flush": warm_flush_report,
            }
        )
        base._write_json_fresh(Path(task.sidecar_path), final)
        return final

    timed_results: list[str] = []
    timed_error = None
    runtime = grasp.mesh_query_runtime()
    timed_before = _runtime_snapshot(runtime)
    usage_before = resource.getrusage(resource.RUSAGE_SELF)
    io_before = _proc_io()
    started = time.perf_counter()
    timed_flush: dict[str, Any] = {}
    try:
        timed_chunk = grasp.SceneTaskChunk(
            task.scene_key,
            task.chunk_ordinal,
            tuple((ref, task.timed_config, 0) for ref in task.refs),
        )
        timed_results, timed_flush = _execute_chunk_with_deferred_metrics(
            runtime,
            lambda: grasp._isolated_scene_chunk_worker(timed_chunk),
            lambda: torch.cuda.synchronize(0),
            _metrics_path(task.timed_config),
        )
        if tuple(timed_results) != task.expected_paths:
            raise GateError("timed pass returned a different logical path sequence")
    except BaseException as error:
        timed_error = f"{type(error).__name__}: {error}"
    endpoint_perf_counter = time.perf_counter()
    ended_monotonic = time.monotonic()
    wall = endpoint_perf_counter - started
    # The endpoint follows the one physical metrics flush but precedes JSON
    # readback, delta construction, sidecar I/O and Pool result serialization.
    _WORKER_TIMED_DONE_QUEUE.put(
        {
            "pid": pid,
            "mode": task.mode,
            "gpu_id": task.gpu_id,
            "chunk_ordinal": task.chunk_ordinal,
            "passed": timed_error is None,
            "error": timed_error,
            "ended_monotonic": ended_monotonic,
            "timed_candidate_wall_seconds": wall,
            "physical_metrics_flush_completed_before_endpoint": bool(
                timed_flush
                and float(timed_flush["physical_flush_ended_perf_counter"])
                <= endpoint_perf_counter
            ),
        }
    )

    usage_after = resource.getrusage(resource.RUSAGE_SELF)
    io_after = _proc_io()
    timed_after = _runtime_snapshot(runtime)
    timed_delta = _runtime_delta(timed_before, timed_after)
    timed_flush_report: dict[str, Any] = {}
    try:
        if timed_error is None:
            timed_materialized = _runtime_materialization_report(
                runtime, _metrics_path(task.timed_config)
            )
            timed_flush_report = _phase_flush_report(
                timed_delta,
                timed_flush,
                timed_materialized,
                endpoint_perf_counter,
            )
            if not timed_flush_report["passed"]:
                raise GateError(
                    f"timed deferred-flush gate failed: {timed_flush_report}"
                )
    except BaseException as error:
        timed_error = f"{type(error).__name__}: {error}"
    zero_misses = {
        field: int(timed_delta["counts"].get(field, 0)) == 0
        for field in TIMED_ZERO_MISS_FIELDS
    }
    final.update(
        {
            "passed": bool(
                timed_error is None
                and all(zero_misses.values())
                and warm_flush_report.get("passed") is True
                and timed_flush_report.get("passed") is True
            ),
            "phase": "timed",
            "error": timed_error,
            "record_count": len(timed_results),
            "expected_record_count": len(task.refs),
            "chunk_paths_sha256": authority_gate._path_order_sha256(
                task.expected_paths
            ),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "warm_runtime_delta": warm_delta,
            "timed_runtime_delta": timed_delta,
            "warm_deferred_flush": warm_flush_report,
            "timed_deferred_flush": timed_flush_report,
            "timed_zero_miss_checks": zero_misses,
            "timed_wall_seconds": wall,
            "timed_cpu_seconds": _rusage_cpu_seconds(usage_after)
            - _rusage_cpu_seconds(usage_before),
            "timed_proc_io_delta": {
                name: int(io_after.get(name, 0) - io_before.get(name, 0))
                for name in sorted(set(io_before) | set(io_after))
            },
            "maximum_rss_kib": int(usage_after.ru_maxrss),
        }
    )
    base._write_json_fresh(Path(task.sidecar_path), final)
    return final


def _aggregate_worker_reports(
    reports: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    aggregate = authority_gate._aggregate_worker_reports(reports, SPEC)
    flush_checks: dict[str, bool] = {}
    phase_summaries = {}
    for phase in ("warm", "timed"):
        rows = [row.get(f"{phase}_deferred_flush", {}) for row in reports]
        deferred = sum(int(row.get("deferred_logical_flush_calls", 0)) for row in rows)
        attempts = sum(int(row.get("physical_flush_attempts", 0)) for row in rows)
        successes = sum(int(row.get("physical_flush_successes", 0)) for row in rows)
        paths = [str(row.get("metrics_path", "")) for row in rows]
        flush_checks.update(
            {
                f"{phase}_all_worker_flush_gates_passed": all(
                    row.get("passed") is True for row in rows
                ),
                f"{phase}_deferred_calls_281": deferred
                == EXPECTED_DEFERRED_FLUSH_CALLS,
                f"{phase}_exactly_40_physical_flush_attempts": attempts
                == TOTAL_WORKERS,
                f"{phase}_exactly_40_physical_flush_successes": successes
                == TOTAL_WORKERS,
                f"{phase}_at_most_one_physical_flush_per_worker": all(
                    int(row.get("physical_flush_attempts", 0)) <= 1
                    and int(row.get("physical_flush_successes", 0)) <= 1
                    for row in rows
                ),
                f"{phase}_forty_unique_metrics_files": len(set(paths))
                == TOTAL_WORKERS
                and all(paths),
                f"{phase}_all_physical_flushes_inside_candidate_wall": all(
                    row.get("checks", {}).get(
                        "physical_flush_inside_candidate_wall"
                    )
                    is True
                    for row in rows
                ),
                f"{phase}_all_cumulative_json_semantics_exact": all(
                    row.get("materialization", {}).get("passed") is True
                    for row in rows
                ),
            }
        )
        phase_summaries[phase] = {
            "deferred_logical_flush_calls": deferred,
            "physical_flush_attempts": attempts,
            "physical_flush_successes": successes,
            "physical_flush_seconds_sum": sum(
                float(row.get("physical_flush_seconds", 0.0)) for row in rows
            ),
            "unique_metrics_files": len(set(paths)),
        }
    aggregate["deferred_metrics"] = {
        "passed": all(flush_checks.values()),
        "checks": flush_checks,
        "phases": phase_summaries,
    }
    aggregate["passed"] = bool(
        aggregate["passed"] and aggregate["deferred_metrics"]["passed"]
    )
    return aggregate


class _SingleP40Pool:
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
        self.warm_ready_queue = context.Queue()
        self.timed_done_queue = context.Queue()
        self.timed_release_event = context.Event()
        ready_queue = context.Queue()
        release_event = context.Event()
        self._ipc = (ready_queue, release_event)
        self._closed = False
        self.cleanup_report: dict[str, Any] | None = None
        started = time.perf_counter()
        self.pool = context.Pool(
            processes=TOTAL_WORKERS,
            initializer=_worker_initializer,
            initargs=(
                ready_queue,
                release_event,
                self.warm_ready_queue,
                self.timed_release_event,
                self.timed_done_queue,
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
                "single_expected_h100": all(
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
                raise GateError(f"single-p40 startup failed: {checks}")
            release_event.set()
        except BaseException:
            release_event.set()
            self.terminate()
            raise
        finally:
            ready_queue.close()
            ready_queue.join_thread()

    def dispatch(self, tasks: Sequence[Any]):
        if len(tasks) != TOTAL_CHUNKS:
            raise GateError("screen must dispatch exactly forty chunks")
        return self.pool.map_async(_hot_chunk_worker, tasks, chunksize=1)

    def wait_warm_barrier(self) -> list[dict[str, Any]]:
        rows = []
        for _ in range(TOTAL_WORKERS):
            try:
                rows.append(self.warm_ready_queue.get(timeout=self.timeout_seconds))
            except queue.Empty as error:
                raise TimeoutError(
                    f"only {len(rows)}/{TOTAL_WORKERS} workers reached warm barrier"
                ) from error
        checks = {
            "same_forty_pids": {int(row["pid"]) for row in rows}
            == set(self.startup_report["worker_pids"]),
            "same_forty_chunks": {int(row["chunk_ordinal"]) for row in rows}
            == set(range(TOTAL_CHUNKS)),
            "all_warm_passed": all(row.get("passed") is True for row in rows),
            "all_warm_flushes_inside_warm_wall": all(
                row.get("warm_deferred_flush", {}).get("checks", {}).get(
                    "physical_flush_inside_candidate_wall"
                )
                is True
                for row in rows
            ),
        }
        if not all(checks.values()):
            raise GateError(f"warm barrier failed: {checks}")
        return sorted(rows, key=lambda row: int(row["chunk_ordinal"]))

    def wait_timed_done(self) -> list[dict[str, Any]]:
        rows = []
        for _ in range(TOTAL_WORKERS):
            try:
                rows.append(self.timed_done_queue.get(timeout=self.timeout_seconds))
            except queue.Empty as error:
                raise TimeoutError(
                    f"only {len(rows)}/{TOTAL_WORKERS} workers reached timed endpoint"
                ) from error
        checks = {
            "same_forty_pids": {int(row["pid"]) for row in rows}
            == set(self.startup_report["worker_pids"]),
            "same_forty_chunks": {int(row["chunk_ordinal"]) for row in rows}
            == set(range(TOTAL_CHUNKS)),
            "all_timed_endpoints_passed": all(row.get("passed") is True for row in rows),
            "all_physical_flushes_completed_before_endpoint": all(
                row.get("physical_metrics_flush_completed_before_endpoint") is True
                for row in rows
            ),
        }
        if not all(checks.values()):
            raise GateError(f"timed endpoint failed: {checks}")
        return sorted(rows, key=lambda row: int(row["chunk_ordinal"]))

    def _close_ipc(self) -> None:
        if self._closed:
            return
        self._closed = True
        for value in (self.warm_ready_queue, self.timed_done_queue):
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
        self.timed_release_event.set()
        try:
            self.pool.terminate()
            self.pool.join()
        except BaseException:
            pass
        self._close_ipc()


def _make_configs(warm_root: Path, timed_root: Path):
    warm = authority_gate._make_phase_config(SPEC, warm_root)
    timed = authority_gate._make_phase_config(SPEC, timed_root)
    hashes = {
        "warm": authority_gate._normalize_config(warm, warm_root),
        "timed": authority_gate._normalize_config(timed, timed_root),
    }
    if len(set(hashes.values())) != 1:
        raise GateError("warm/timed scientific configs differ")
    for config in (warm, timed):
        grasp = config["op"]["grasp"]
        if (
            config["n_worker"] != TOTAL_WORKERS
            or grasp["gpus"] != [0]
            or grasp["process_per_gpu"] != TOTAL_WORKERS
            or grasp["step"] != ADMM_STEPS
            or grasp["qp_backend"] != "clarabel_cpu"
        ):
            raise GateError("candidate config no longer matches strict p40 authority")
    return warm, timed, hashes


def _metrics_semantic_comparison(
    candidate_root: Path, authority_root: Path
) -> dict[str, Any]:
    candidate = aggregate_runtime_semantics(candidate_root)
    authority = aggregate_runtime_semantics(authority_root)
    checks = {
        "worker_file_count_equal": candidate["worker_file_count"]
        == authority["worker_file_count"]
        == TOTAL_WORKERS,
        "counts_exact": candidate["counts"] == authority["counts"],
        "histograms_exact": candidate["histograms"] == authority["histograms"],
        "dtypes_exact": candidate["dtypes"] == authority["dtypes"],
        "semantic_sha256_equal": candidate["semantic_sha256"]
        == authority["semantic_sha256"],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "candidate_sha256": candidate["semantic_sha256"],
        "authority_sha256": authority["semantic_sha256"],
        "candidate_counts": candidate["counts"],
        "authority_counts": authority["counts"],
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
        RUNTIME_LAUNCHER,
        Path(__file__).resolve(),
        Path(authority_gate.__file__).resolve(),
        Path(authority_lock.__file__).resolve(),
        REPOSITORY / "tools/accel_lab/grasp_worker_saturation_aba.py",
        REPOSITORY / "tools/accel_lab/grasp_dual_h100_node_gate.py",
        REPOSITORY / "tools/accel_lab/grasp_worker_safe_preload.py",
    )
    immutable_before = {
        "templates": authority_gate._snapshot_directory(template_root, "*.npy"),
        "sources": authority_gate._snapshot_directory(source_root, "*.py"),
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
        "fixed_files": authority_gate._snapshot_specific_files(fixed_files),
        "packed_raw_sha256": dict(inventory.raw_sha256),
    }

    warm_root = artifact_root / "warm"
    timed_root = artifact_root / "timed"
    sidecar_root = artifact_root / "timed_worker_deltas"
    sidecar_root.mkdir()
    warm_config, timed_config, config_hashes = _make_configs(warm_root, timed_root)
    tasks = authority_gate._make_tasks(
        SPEC, warm_config, timed_config, sidecar_root, float(args.timeout)
    )[0]

    mp.set_forkserver_preload([PRELOAD_MODULE])
    context = mp.get_context("forkserver")
    cpu_ids = tuple(environment["affinity_cpu_ids"])
    group = _SingleP40Pool(
        context=context,
        expected_namespace=base._namespace_snapshot(),
        cpu_ids=cpu_ids,
        startup_root=artifact_root / "startup",
        timeout_seconds=float(args.timeout),
    )
    from tools.accel_lab import grasp_worker_saturation_aba as metrics_authority

    sampler = metrics_authority._NvmlSampler(EXPECTED_GPU_UUID)
    gpu_report = None
    try:
        warm_started = time.perf_counter()
        async_result = group.dispatch(tasks)
        warm_rows = group.wait_warm_barrier()
        warm_wall = time.perf_counter() - warm_started
        sampler.start()
        timed_start = time.monotonic()
        group.timed_release_event.set()
        timed_done = group.wait_timed_done()
        timed_end = max(float(row["ended_monotonic"]) for row in timed_done)
        timed_wall = timed_end - timed_start
        if timed_wall <= 0:
            raise GateError("timed worker endpoint predates parent release")
        raw_gpu = sampler.finish()
        gpu_report = authority_gate._timed_nvml_window_report(
            sampler, raw_gpu, timed_start, timed_end
        )
        worker_reports = async_result.get(timeout=float(args.timeout))
        group.close()
    except BaseException:
        if gpu_report is None:
            try:
                sampler.finish()
            except BaseException:
                pass
        group.terminate()
        raise

    aggregate = _aggregate_worker_reports(worker_reports)
    cpu_seconds = float(aggregate["timed_worker_cpu_seconds_sum"])
    aggregate["effective_cpu_cores"] = cpu_seconds / timed_wall
    aggregate["cpu_fraction_of_60_allocated"] = cpu_seconds / (
        timed_wall * EXPECTED_CPUS
    )
    gpu_sampling = bool(
        not gpu_report["errors"]
        and int(gpu_report["sample_count"]) >= 10
        and gpu_report["gpu_util_percent"]["max"] is not None
    )
    memory_gate = bool(
        float(gpu_report["memory_used_mib"]["max"]) <= MAXIMUM_GPU_MEMORY_MIB
    )

    comparisons = {}
    for authority_name, authority_root in (
        ("authority_a1", AUTHORITY_A1_ROOT),
        ("authority_a2", AUTHORITY_A2_ROOT),
    ):
        for phase, candidate_root in (("warm", warm_root), ("timed", timed_root)):
            comparisons[f"{authority_name}_vs_candidate_{phase}"] = (
                authority_gate._compact_comparison(
                    metrics_authority._compare_scientific_outputs(
                        authority_root, candidate_root
                    )
                )
            )
    comparisons["candidate_warm_vs_timed"] = authority_gate._compact_comparison(
        metrics_authority._compare_scientific_outputs(warm_root, timed_root)
    )
    raw_exact = all(row["exact"] for row in comparisons.values())

    metrics_comparisons = {
        "a1_warm": _metrics_semantic_comparison(
            warm_root, AUTHORITY_A1_WARM_ROOT
        ),
        "a2_warm": _metrics_semantic_comparison(
            warm_root, AUTHORITY_A2_WARM_ROOT
        ),
        "a1_timed": _metrics_semantic_comparison(timed_root, AUTHORITY_A1_ROOT),
        "a2_timed": _metrics_semantic_comparison(timed_root, AUTHORITY_A2_ROOT),
    }
    metrics_exact = all(row["passed"] for row in metrics_comparisons.values())

    authority = static["authority"]
    faster_a = float(authority["faster_a_wall_seconds"])
    speedup = faster_a / timed_wall
    performance = {
        "authority_a1_seconds": authority["a1_wall_seconds"],
        "authority_a2_seconds": authority["a2_wall_seconds"],
        "faster_authority_a_seconds": faster_a,
        "candidate_deferred_metrics_seconds_including_final_flush": timed_wall,
        "candidate_records_per_second": EXPECTED_INPUTS / timed_wall,
        "speedup_vs_faster_authority_a": speedup,
        "minimum_screen_speedup": MINIMUM_SCREEN_SPEEDUP,
        "worth_separate_aba_confirmation": speedup >= MINIMUM_SCREEN_SPEEDUP,
        "physical_flush_seconds_sum_across_workers": aggregate[
            "deferred_metrics"
        ]["phases"]["timed"]["physical_flush_seconds_sum"],
    }

    base._INVENTORY_CACHE = None
    immutable_after = {
        "templates": authority_gate._snapshot_directory(template_root, "*.npy"),
        "sources": authority_gate._snapshot_directory(source_root, "*.py"),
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
        "fixed_files": authority_gate._snapshot_specific_files(fixed_files),
        "packed_raw_sha256": dict(base.load_real_inventory().raw_sha256),
    }
    immutable = immutable_before == immutable_after
    scientific_gates = {
        "startup_resource_mps_uuid_attestation": group.startup_report["passed"]
        is True,
        "same_40_pids_warm_and_timed": {
            int(row["pid"]) for row in warm_rows
        }
        == {int(row["pid"]) for row in timed_done}
        == set(group.startup_report["worker_pids"]),
        "worker_processes_reaped_after_pool_close": group.cleanup_report["passed"]
        is True,
        "100_steps_330_records_33000_qp_101_success_zero_timed_misses": aggregate[
            "passed"
        ],
        "one_physical_flush_per_chunk_inside_each_phase_wall": aggregate[
            "deferred_metrics"
        ]["passed"],
        "recursive_raw_exact_vs_a1_a2_warm_timed": raw_exact,
        "cumulative_counts_histograms_dtypes_exact_vs_a1_a2": metrics_exact,
        "timed_gpu_telemetry_valid": gpu_sampling,
        "gpu_memory_below_75_gib": memory_gate,
        "inputs_templates_sources_authorities_immutable": immutable,
    }
    scientific_passed = all(scientific_gates.values())
    screen_gate = performance["worth_separate_aba_confirmation"]
    report = {
        "schema": "dexonomy-real330-hot-steady-deferred-metrics-p40-screen-v1",
        "passed": bool(scientific_passed and screen_gate),
        "scientific_passed": scientific_passed,
        "screen_outcome": (
            "recommend_separate_aba_confirmation"
            if scientific_passed and screen_gate
            else "do_not_promote_from_screen"
        ),
        "artifact_root": str(artifact_root),
        "static_gate": static,
        "environment": environment,
        "cuda_probe": cuda_probe,
        "config_hashes": config_hashes,
        "startup": group.startup_report,
        "cleanup": group.cleanup_report,
        "warm_cache_fill_wall_seconds_including_one_flush_per_worker": warm_wall,
        "warm_barrier_rows": warm_rows,
        "timed_endpoint_rows": timed_done,
        "timed_wall_seconds_including_one_flush_per_worker": timed_wall,
        "worker_aggregate": aggregate,
        "gpu": gpu_report,
        "scientific_output_comparisons": comparisons,
        "runtime_metrics_semantic_comparisons": metrics_comparisons,
        "performance": performance,
        "immutability": {
            "before": immutable_before,
            "after": immutable_after,
            "passed": immutable,
        },
        "scientific_gates": scientific_gates,
        "screen_speed_gate": screen_gate,
    }
    base._write_json_fresh(artifact_root / "report.json", report)
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "scientific_passed": scientific_passed,
                "screen_outcome": report["screen_outcome"],
                "timed_seconds_including_final_flush": timed_wall,
                "records_per_second": EXPECTED_INPUTS / timed_wall,
                "speedup_vs_faster_a": speedup,
                "deferred_flush_calls": aggregate["deferred_metrics"]["phases"][
                    "timed"
                ]["deferred_logical_flush_calls"],
                "physical_flush_calls": aggregate["deferred_metrics"]["phases"][
                    "timed"
                ]["physical_flush_successes"],
                "gpu_util_mean": gpu_report["gpu_util_percent"]["mean"],
                "gpu_memory_max_mib": gpu_report["memory_used_mib"]["max"],
                "gpu_power_mean_watts": gpu_report["power_watts"]["mean"],
                "effective_cpu_cores": aggregate["effective_cpu_cores"],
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
    runtime.add_argument("--timeout", type=float, default=900.0)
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
