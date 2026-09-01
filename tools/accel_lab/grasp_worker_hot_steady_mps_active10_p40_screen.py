#!/usr/bin/env python3
"""Strict single-H100 p40 screen with a 10% MPS active-thread limit.

This is an independent, lab-only screen.  It reuses the frozen 330-record
Sharpa inventory and the exact forty canonical 8/9-record chunks from the
completed p40/p20/p40 authority.  Forty persistent processes warm their own
chunk, wait at one parent barrier, then run the identical chunk once in the
timed window.  No production source or template is edited.

The launcher exports ``CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=10`` before starting
the private MPS daemon and keeps it set for every client.  Before real work,
every worker independently proves that both ``cudaDeviceGetAttribute`` and
Torch report the same SM count as an independent preflight probe.  NVIDIA MPS
rounds active-thread limits to a hardware-supported thread-count granularity;
the real crane5 H100 preflight reports the resulting 10% partition as exactly
10 visible SMs, versus the unrestricted baseline of 114.  The candidate must
also be recursively raw-byte exact
against both frozen A1 and A2 authority trees, use all 100 ADMM steps, have no
timed graph/mesh/MuJoCo misses, and leave all inputs/sources/templates intact.

This is only a screen: a measured speedup of at least 1.05x versus the faster
authority A recommends a separate A/B/A confirmation; it is not itself a
production-promotion gate.  Static commands import no CUDA client libraries
and never start Slurm or a GPU.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import re
import resource
import statistics
import subprocess
import sys
import time
import traceback
from typing import Any, Mapping, Sequence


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
# A one-GPU child step of parent 62495 is assigned GRES IDX2, exposed to the
# client as logical device 0.  Bind the physical identity, not a node ordinal.
EXPECTED_GPU_UUID = "GPU-72c40760-0a8c-35d5-450a-de42413b0031"
EXPECTED_INPUTS = 330
EXPECTED_OUTPUTS = 101
EXPECTED_TEMPLATES = 33
ADMM_STEPS = 100
EXPECTED_QP_CALLS = EXPECTED_INPUTS * ADMM_STEPS
TOTAL_WORKERS = 40
TOTAL_CHUNKS = 40
MPS_ACTIVE_THREAD_PERCENTAGE = 10
BASELINE_H100_SM_COUNT = 114
# Observed through both cudaDevAttrMultiProcessorCount and Torch on crane5.
# MPS active-thread percentages are rounded to a hardware-supported thread
# count, so the executed partition is deliberately attested instead of being
# inferred by arithmetically rounding 114 * 10%.
EXPECTED_ACTIVE_SM_COUNT = 10
MAXIMUM_ACTIVE_SM_COUNT = EXPECTED_ACTIVE_SM_COUNT
CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT = 16
MINIMUM_SCREEN_SPEEDUP = 1.05
MAXIMUM_GPU_MEMORY_MIB = 75 * 1024
PRELOAD_MODULE = authority_gate.PRELOAD_MODULE
TIMED_ZERO_MISS_FIELDS = authority_gate.TIMED_ZERO_MISS_FIELDS
AUTHORITY_ROOT = authority_lock.AUTHORITY_ROOT
AUTHORITY_REPORT = authority_lock.AUTHORITY_REPORT
AUTHORITY_A1_ROOT = authority_lock.AUTHORITY_A1_ROOT
AUTHORITY_A2_ROOT = authority_lock.AUTHORITY_A2_ROOT
EXPECTED_AUTHORITY_REPORT_SHA256 = authority_lock.EXPECTED_AUTHORITY_REPORT_SHA256
EXPECTED_AUTHORITY_A1_TREE_SHA256 = authority_lock.EXPECTED_AUTHORITY_A1_TREE_SHA256
EXPECTED_AUTHORITY_A2_TREE_SHA256 = authority_lock.EXPECTED_AUTHORITY_A2_TREE_SHA256
SAFE_OUTPUT_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/"
    "grasp_worker_hot_steady_mps_active10_p40"
)
RUNTIME_LAUNCHER = (
    REPOSITORY
    / "tools/accel_lab/run_grasp_worker_hot_steady_mps_active10_p40_screen.sh"
)
SPEC = authority_gate.ModeSpec(
    "mps_active10_p40",
    (0,),
    (TOTAL_WORKERS,),
    (tuple(range(TOTAL_CHUNKS)),),
    (EXPECTED_CPUS,),
)


class GateError(RuntimeError):
    """The authority, resource, MPS, scientific, or freshness gate failed."""


def validate_fresh_lab_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    allowed = SAFE_OUTPUT_PARENT.resolve()
    if resolved == allowed or allowed not in resolved.parents:
        raise GateError(f"artifact root must be a fresh child of {allowed}")
    if resolved.exists() or resolved.is_symlink():
        raise GateError(f"refusing to reuse artifact root: {resolved}")
    return resolved


def _active_namespace_snapshot() -> dict[str, str | None]:
    value = dict(base._namespace_snapshot())
    value["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = os.environ.get(
        "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"
    )
    return value


def canonical_chunks(inventory: base.SceneInventory | None = None):
    chunks = authority_gate._canonical_chunks(inventory)
    if len(chunks) != TOTAL_CHUNKS:
        raise GateError("authority no longer yields exactly forty chunks")
    return chunks


def authority_report_gate() -> dict[str, Any]:
    value = authority_lock.authority_report_gate()
    expected = {
        "report_sha256": EXPECTED_AUTHORITY_REPORT_SHA256,
        "a1_tree_sha256": EXPECTED_AUTHORITY_A1_TREE_SHA256,
        "a2_tree_sha256": EXPECTED_AUTHORITY_A2_TREE_SHA256,
    }
    if any(value.get(name) != digest for name, digest in expected.items()):
        raise GateError("completed A1/A2 authority hash lock changed")
    return value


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


def static_report() -> dict[str, Any]:
    authority = authority_report_gate()
    plan = chunk_plan_report()
    return {
        "schema": "dexonomy-real330-hot-steady-mps-active10-p40-static-v1",
        "authorized_now": False,
        "authority": authority,
        "authority_hash_lock": {
            "report": EXPECTED_AUTHORITY_REPORT_SHA256,
            "a1_npy_tree": EXPECTED_AUTHORITY_A1_TREE_SHA256,
            "a2_npy_tree": EXPECTED_AUTHORITY_A2_TREE_SHA256,
        },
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
            "mps_active_thread_percentage": MPS_ACTIVE_THREAD_PERCENTAGE,
            "baseline_h100_sm_count": BASELINE_H100_SM_COUNT,
            "expected_active_sm_range_inclusive": [
                EXPECTED_ACTIVE_SM_COUNT,
                EXPECTED_ACTIVE_SM_COUNT,
            ],
            "worker_sm_gate": (
                "cudaDevAttrMultiProcessorCount == torch.multi_processor_count "
                "== independent_probe == 10 across all 40 PIDs; 10 < 114"
            ),
            "admm_steps": ADMM_STEPS,
            "early_stopping": False,
            "timed_zero_miss_fields": list(TIMED_ZERO_MISS_FIELDS),
            "recursive_raw_exact_vs_authority_a1_and_a2": True,
            "minimum_screen_speedup": MINIMUM_SCREEN_SPEEDUP,
            "screen_only": True,
        },
        "launcher": str(RUNTIME_LAUNCHER),
        "passed": bool(authority["passed"] and plan["passed"]),
    }


def _cudart_candidates() -> tuple[str, ...]:
    patterns = (
        str(Path(sys.prefix) / "lib/libcudart.so*"),
        str(
            Path(sys.prefix)
            / "lib/python*/site-packages/nvidia/cuda_runtime/lib/libcudart.so*"
        ),
    )
    found = []
    for pattern in patterns:
        found.extend(sorted(glob.glob(pattern), reverse=True))
    found.extend(("libcudart.so.12", "libcudart.so"))
    return tuple(dict.fromkeys(found))


def _cuda_multiprocessor_count(device: int) -> tuple[int, str]:
    errors = []
    library = None
    selected = None
    for candidate in _cudart_candidates():
        try:
            library = ctypes.CDLL(candidate)
            selected = candidate
            break
        except OSError as error:
            errors.append(f"{candidate}: {error}")
    if library is None or selected is None:
        raise GateError(f"cannot load CUDA runtime: {errors}")
    function = library.cudaDeviceGetAttribute
    function.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    function.restype = ctypes.c_int
    result = ctypes.c_int()
    status = int(
        function(
            ctypes.byref(result),
            CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT,
            int(device),
        )
    )
    if status != 0:
        raise GateError(f"cudaDeviceGetAttribute returned status {status}")
    return int(result.value), selected


def _runtime_environment_gate() -> dict[str, Any]:
    from tools.accel_lab import grasp_worker_saturation_aba as runtime_authority

    try:
        environment = dict(
            runtime_authority._slurm_and_mps_gate(EXPECTED_JOB_ID, EXPECTED_CPUS)
        )
    except RuntimeError as error:
        raise GateError(str(error)) from error
    if os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE") != str(
        MPS_ACTIVE_THREAD_PERCENTAGE
    ):
        raise GateError("parent MPS active-thread percentage is not exactly 10")
    scontrol = str(environment["scontrol_step"])
    if not re.search(r"(?:^|\s)NodeList=crane5(?:\s|$)", scontrol):
        raise GateError(f"screen is crane5-only: {scontrol}")
    match = re.search(r"(?:^|\s)TRES=([^\s]+)", scontrol)
    tres = () if match is None else tuple(match.group(1).split(","))
    required = {"cpu=60", "mem=500G", "gres/gpu=1"}
    if not required.issubset(set(tres)):
        raise GateError(f"child step TRES is not cpu60/mem500G/gpu1: {tres}")
    environment["active_thread_percentage"] = MPS_ACTIVE_THREAD_PERCENTAGE
    environment["exact_tres_gate"] = {
        "required": sorted(required),
        "observed": list(tres),
        "passed": True,
    }
    return environment


def _cuda_client_probe() -> dict[str, Any]:
    source = f'''\
import json
import os
import torch
from tools.accel_lab.grasp_worker_hot_steady_mps_active10_p40_screen import _cuda_multiprocessor_count
if os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE") != "10":
    raise SystemExit("active-thread environment is not 10")
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit("single CUDA device unavailable")
props = torch.cuda.get_device_properties(0)
runtime_sm, library = _cuda_multiprocessor_count(0)
print("MPS10_PROBE=" + json.dumps({{
    "device_count": int(torch.cuda.device_count()),
    "current_device": int(torch.cuda.current_device()),
    "name": props.name,
    "uuid": str(props.uuid),
    "torch_multi_processor_count": int(props.multi_processor_count),
    "cuda_dev_attr_multi_processor_count": int(runtime_sm),
    "cudart_library": library,
}}, sort_keys=True))
'''
    completed = subprocess.run(
        [sys.executable, "-c", source],
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if completed.returncode:
        raise GateError(
            "MPS10 CUDA probe failed: "
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )
    prefix = "MPS10_PROBE="
    rows = [
        line[len(prefix) :]
        for line in completed.stdout.splitlines()
        if line.startswith(prefix)
    ]
    if len(rows) != 1:
        raise GateError(f"unexpected CUDA probe output: {completed.stdout!r}")
    report = json.loads(rows[0])
    torch_sm = int(report["torch_multi_processor_count"])
    runtime_sm = int(report["cuda_dev_attr_multi_processor_count"])
    checks = {
        "one_logical_gpu": report["device_count"] == 1
        and report["current_device"] == 0,
        "expected_h100_uuid": authority_gate._normal_uuid(report["uuid"])
        == authority_gate._normal_uuid(EXPECTED_GPU_UUID),
        "torch_and_runtime_sm_equal": torch_sm == runtime_sm,
        "sm_count_matches_hardware_rounded_active10": torch_sm
        == EXPECTED_ACTIVE_SM_COUNT,
        "sm_count_reduced_from_unrestricted_h100": 0
        < torch_sm
        < BASELINE_H100_SM_COUNT,
    }
    report["checks"] = checks
    report["passed"] = all(checks.values())
    if not report["passed"]:
        raise GateError(f"MPS active-thread limit did not reduce SMs: {report}")
    return report


def _worker_initializer(
    startup_ready_queue,
    startup_release_event,
    warm_ready_queue,
    timed_release_event,
    timed_done_queue,
    expected_uuid: str,
    expected_namespace: Mapping[str, str | None],
    cpu_ids: Sequence[int],
    expected_active_sm_count: int,
    timeout_seconds: float,
) -> None:
    """Create CUDA only after checking the active-thread environment."""

    pid = os.getpid()
    started = time.perf_counter()
    io_before = authority_gate._proc_io()
    report: dict[str, Any] = {
        "schema_version": 1,
        "pid": pid,
        "namespace_pre_context": _active_namespace_snapshot(),
    }
    try:
        cpu_ids = tuple(sorted(int(cpu) for cpu in cpu_ids))
        if len(cpu_ids) != EXPECTED_CPUS:
            raise GateError("worker did not receive all 60 allocated CPUs")
        os.sched_setaffinity(0, set(cpu_ids))
        if tuple(sorted(os.sched_getaffinity(0))) != cpu_ids:
            raise GateError("worker CPU affinity did not stick")
        if _active_namespace_snapshot() != dict(expected_namespace):
            raise GateError("worker MPS/Slurm/active-thread namespace changed")
        if os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE") != "10":
            raise GateError("worker active-thread percentage was not 10 pre-context")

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
        base_namespace = dict(expected_namespace)
        base_namespace.pop("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")
        if attestation.get("namespace_environment") != base_namespace:
            raise GateError("forkserver base namespace differs from parent")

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
        runtime_sm, cudart_library = _cuda_multiprocessor_count(0)
        torch_sm = int(props.multi_processor_count)
        if not (0 < runtime_sm == torch_sm == int(expected_active_sm_count)):
            raise GateError(
                f"MPS SM attestation failed: runtime={runtime_sm}, "
                f"torch={torch_sm}, probe={expected_active_sm_count}"
            )
        if runtime_sm != EXPECTED_ACTIVE_SM_COUNT:
            raise GateError(
                f"observed {runtime_sm} SMs differs from the hardware-rounded "
                f"active10 attestation {EXPECTED_ACTIVE_SM_COUNT}"
            )
        if grasp._ISOLATED_WORKER_GPU_ID != 0:
            raise GateError("production isolated GPU pin did not persist")
        runtime = grasp.mesh_query_runtime()
        if grasp._MUJOCO_MODEL_CACHE or runtime.cache or runtime.counts or runtime.timings:
            raise GateError("worker process-local scientific caches were not empty")

        usage = resource.getrusage(resource.RUSAGE_SELF)
        io_after = authority_gate._proc_io()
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
                "cuda_mps_active_thread_percentage": 10,
                "torch_multi_processor_count": torch_sm,
                "cuda_dev_attr_multi_processor_count": runtime_sm,
                "baseline_h100_sm_count": BASELINE_H100_SM_COUNT,
                "hardware_rounded_active_sm_count": EXPECTED_ACTIVE_SM_COUNT,
                "independent_probe_sm_count": int(expected_active_sm_count),
                "cudart_library": cudart_library,
                "cpu_affinity": list(cpu_ids),
                "maximum_rss_kib": int(usage.ru_maxrss),
                "proc_io_delta": {
                    name: int(io_after.get(name, 0) - io_before.get(name, 0))
                    for name in sorted(set(io_before) | set(io_after))
                },
                "source_hashes": {
                    "dexonomy/op/gen_grasp_admm.py": authority_gate._sha256_file(
                        REPOSITORY / "dexonomy/op/gen_grasp_admm.py"
                    ),
                    "screen": authority_gate._sha256_file(Path(__file__).resolve()),
                    "safe_preload": authority_gate._sha256_file(
                        REPOSITORY / "tools/accel_lab/grasp_worker_safe_preload.py"
                    ),
                },
            }
        )
        authority_gate._WORKER_GPU_ID = 0
        authority_gate._WORKER_EXPECTED_UUID = str(expected_uuid)
        authority_gate._WORKER_INIT_ERROR = None
        authority_gate._WORKER_WARM_READY_QUEUE = warm_ready_queue
        authority_gate._WORKER_TIMED_RELEASE_EVENT = timed_release_event
        authority_gate._WORKER_TIMED_DONE_QUEUE = timed_done_queue
    except BaseException as error:
        authority_gate._WORKER_GPU_ID = None
        authority_gate._WORKER_EXPECTED_UUID = None
        authority_gate._WORKER_INIT_ERROR = f"{type(error).__name__}: {error}"
        report.update(
            {
                "passed": False,
                "ready_seconds": time.perf_counter() - started,
                "error": authority_gate._WORKER_INIT_ERROR,
                "traceback": traceback.format_exc(),
            }
        )
    startup_ready_queue.put(report)
    if not startup_release_event.wait(timeout=float(timeout_seconds)):
        authority_gate._WORKER_INIT_ERROR = "parent did not release startup barrier"


class _Mps10Pool:
    def __init__(
        self,
        *,
        context: Any,
        expected_namespace: Mapping[str, str | None],
        cpu_ids: Sequence[int],
        expected_active_sm_count: int,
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
                int(expected_active_sm_count),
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
            sm_pairs = {
                (
                    int(row.get("cuda_dev_attr_multi_processor_count", -1)),
                    int(row.get("torch_multi_processor_count", -2)),
                )
                for row in records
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
                "single_expected_gpu": all(
                    row.get("logical_device") == 0
                    and row.get("device_count") == 1
                    and authority_gate._normal_uuid(row.get("gpu_uuid"))
                    == authority_gate._normal_uuid(EXPECTED_GPU_UUID)
                    for row in records
                ),
                "active_thread_10_in_all_workers": all(
                    row.get("cuda_mps_active_thread_percentage") == 10
                    and row.get("namespace_pre_context", {}).get(
                        "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"
                    )
                    == "10"
                    for row in records
                ),
                "runtime_and_torch_sm_identical_reduced": len(sm_pairs) == 1
                and all(runtime == torch == int(expected_active_sm_count)
                        == EXPECTED_ACTIVE_SM_COUNT
                        < BASELINE_H100_SM_COUNT
                        for runtime, torch in sm_pairs),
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
                "observed_sm_pairs": [list(pair) for pair in sorted(sm_pairs)],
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
                raise GateError(f"MPS10 startup failed: {checks}")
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
        return self.pool.map_async(authority_gate._hot_chunk_worker, tasks, chunksize=1)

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
        self.pool.close()
        self.pool.join()
        self._close_ipc()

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
    return warm, timed, hashes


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
        "authority_a1": authority_gate._snapshot_directory(AUTHORITY_A1_ROOT, "*.npy"),
        "authority_a2": authority_gate._snapshot_directory(AUTHORITY_A2_ROOT, "*.npy"),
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
    group = _Mps10Pool(
        context=context,
        expected_namespace=_active_namespace_snapshot(),
        cpu_ids=cpu_ids,
        expected_active_sm_count=int(
            cuda_probe["cuda_dev_attr_multi_processor_count"]
        ),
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

    aggregate = authority_gate._aggregate_worker_reports(worker_reports, SPEC)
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
    authority = static["authority"]
    faster_a = float(authority["faster_a_wall_seconds"])
    speedup = faster_a / timed_wall
    performance = {
        "authority_a1_seconds": authority["a1_wall_seconds"],
        "authority_a2_seconds": authority["a2_wall_seconds"],
        "faster_authority_a_seconds": faster_a,
        "candidate_mps_active10_seconds": timed_wall,
        "candidate_records_per_second": EXPECTED_INPUTS / timed_wall,
        "speedup_vs_faster_authority_a": speedup,
        "minimum_screen_speedup": MINIMUM_SCREEN_SPEEDUP,
        "worth_aba_confirmation": speedup >= MINIMUM_SCREEN_SPEEDUP,
    }

    base._INVENTORY_CACHE = None
    immutable_after = {
        "templates": authority_gate._snapshot_directory(template_root, "*.npy"),
        "sources": authority_gate._snapshot_directory(source_root, "*.py"),
        "authority_a1": authority_gate._snapshot_directory(AUTHORITY_A1_ROOT, "*.npy"),
        "authority_a2": authority_gate._snapshot_directory(AUTHORITY_A2_ROOT, "*.npy"),
        "fixed_files": authority_gate._snapshot_specific_files(fixed_files),
        "packed_raw_sha256": dict(base.load_real_inventory().raw_sha256),
    }
    immutable = immutable_before == immutable_after
    scientific_gates = {
        "startup_and_reduced_sm_attestation": group.startup_report["passed"] is True,
        "same_40_pids_warm_and_timed": {
            int(row["pid"]) for row in warm_rows
        }
        == {int(row["pid"]) for row in timed_done}
        == set(group.startup_report["worker_pids"]),
        "100_steps_zero_timed_cache_misses": aggregate["passed"],
        "recursive_raw_exact_vs_a1_a2_warm_timed": raw_exact,
        "timed_gpu_telemetry_valid": gpu_sampling,
        "gpu_memory_below_75_gib": memory_gate,
        "inputs_templates_sources_authorities_immutable": immutable,
    }
    scientific_passed = all(scientific_gates.values())
    screen_gate = performance["worth_aba_confirmation"]
    report = {
        "schema": "dexonomy-real330-hot-steady-mps-active10-p40-screen-v1",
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
        "warm_cache_fill_wall_seconds": warm_wall,
        "warm_barrier_rows": warm_rows,
        "timed_endpoint_rows": timed_done,
        "timed_wall_seconds": timed_wall,
        "worker_aggregate": aggregate,
        "gpu": gpu_report,
        "scientific_output_comparisons": comparisons,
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
                "timed_seconds": timed_wall,
                "records_per_second": EXPECTED_INPUTS / timed_wall,
                "speedup_vs_faster_a": speedup,
                "observed_sm_pairs": group.startup_report["observed_sm_pairs"],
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
