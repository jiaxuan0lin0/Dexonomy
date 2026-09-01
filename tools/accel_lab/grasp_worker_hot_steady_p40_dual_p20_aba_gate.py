#!/usr/bin/env python3
"""Strict hot-steady 1xH100-p40 / 2xH100-p20 A/B/A grasp gate.

This is a lab-only diagnostic for the worker-count scaling question.  It does
not change the production scheduler.  Every mode owns exactly forty persistent
outer processes and exactly the same forty canonical chunks from one frozen
330-record Sharpa scene.  Each process first executes its chunk once to fill
its process-local mesh, MuJoCo, constraint and CUDA-Graph caches, waits at a
parent-controlled barrier, and then executes the identical chunk a second
time.  Only that second pass is timed and sampled:

* A1: 40 processes and 40 chunks on logical H100 0;
* B: 20 processes/chunks on each of logical H100s 0 and 1;
* A2: the same layout as A1 with fresh processes and a fresh warm-up.

The runtime command is hard-locked to the existing crane5 job 62495 child
step, two fixed H100 UUIDs, 60 CPUs and 500 GiB.  The companion launcher owns
one private MPS namespace and cleans it from a shell trap.  Static commands do
not import Torch, Warp, MuJoCo or Clarabel and cannot start Slurm or CUDA.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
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
from typing import Any, Iterable, Mapping, Sequence


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from tools.accel_lab import grasp_dual_h100_node_gate as base  # noqa: E402


EXPECTED_JOB_ID = "62495"
EXPECTED_NODE = "crane5"
EXPECTED_CPUS = 60
EXPECTED_MEMORY_TRES = "500G"
EXPECTED_GPU_UUIDS = (
    "GPU-b9daad50-667a-1c57-34cf-c9fe27091507",
    "GPU-72c40760-0a8c-35d5-450a-de42413b0031",
)
EXPECTED_INPUTS = 330
EXPECTED_OUTPUTS = 101
EXPECTED_TEMPLATES = 33
ADMM_STEPS = 100
EXPECTED_QP_CALLS = EXPECTED_INPUTS * ADMM_STEPS
TOTAL_WORKERS = 40
TOTAL_CHUNKS = 40
MESH_CACHE_SIZE = 32
MODE_ORDER = ("single_before", "dual", "single_after")
PRELOAD_MODULE = base.PRELOAD_MODULE
THREAD_ENVIRONMENT = base.THREAD_ENVIRONMENT
STRICT_REFERENCE_ROOT = base.STRICT_REFERENCE_ROOT
SAFE_OUTPUT_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_worker_hot_steady_p40_dual_p20_aba"
)
RUNTIME_LAUNCHER = (
    REPOSITORY
    / "tools/accel_lab/run_grasp_worker_hot_steady_p40_dual_p20_aba_gate.sh"
)
TIMED_ZERO_MISS_FIELDS = (
    "cache_miss",
    "wp_mesh_build_count",
    "mujoco_model_cache_miss_count",
    "qp_cuda_graph_cache_miss_count",
    "qp_batch2_graph_cache_miss_count",
)


class GateError(RuntimeError):
    """A scientific, scheduling, allocation or freshness invariant failed."""


@dataclass(frozen=True)
class ModeSpec:
    label: str
    gpu_ids: tuple[int, ...]
    workers_per_lane: tuple[int, ...]
    chunk_ordinals_by_lane: tuple[tuple[int, ...], ...]
    cpu_widths: tuple[int, ...]

    @property
    def total_workers(self) -> int:
        return sum(self.workers_per_lane)


@dataclass(frozen=True)
class HotChunkTask:
    mode: str
    gpu_id: int
    chunk_ordinal: int
    scene_key: tuple[str, ...]
    refs: tuple[Any, ...]
    expected_paths: tuple[str, ...]
    warm_config: dict[str, Any]
    timed_config: dict[str, Any]
    sidecar_path: str
    release_timeout_seconds: float


_WORKER_GPU_ID: int | None = None
_WORKER_EXPECTED_UUID: str | None = None
_WORKER_INIT_ERROR: str | None = None
_WORKER_WARM_READY_QUEUE: Any = None
_WORKER_TIMED_RELEASE_EVENT: Any = None
_WORKER_TIMED_DONE_QUEUE: Any = None


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _path_order_sha256(paths: Iterable[str]) -> str:
    return _sha256_bytes("".join(f"{path}\n" for path in paths).encode())


def _normal_uuid(value: object) -> str:
    return str(value).strip().lower().removeprefix("gpu-")


def validate_fresh_lab_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    allowed = SAFE_OUTPUT_PARENT.resolve()
    if resolved == allowed or allowed not in resolved.parents:
        raise GateError(f"artifact root must be a fresh child of {allowed}")
    if resolved.exists() or resolved.is_symlink():
        raise GateError(f"refusing to reuse artifact root: {resolved}")
    return resolved


def mode_specs() -> tuple[ModeSpec, ...]:
    all_chunks = tuple(range(TOTAL_CHUNKS))
    even_chunks = all_chunks[0::2]
    odd_chunks = all_chunks[1::2]
    modes = (
        ModeSpec("single_before", (0,), (40,), (all_chunks,), (60,)),
        ModeSpec("dual", (0, 1), (20, 20), (even_chunks, odd_chunks), (30, 30)),
        ModeSpec("single_after", (0,), (40,), (all_chunks,), (60,)),
    )
    for mode in modes:
        flattened = tuple(
            ordinal for lane in mode.chunk_ordinals_by_lane for ordinal in lane
        )
        if mode.total_workers != TOTAL_WORKERS:
            raise GateError(f"{mode.label} does not own exactly 40 processes")
        if len(flattened) != TOTAL_CHUNKS or set(flattened) != set(all_chunks):
            raise GateError(f"{mode.label} is not an exact 40-chunk cover")
        if tuple(map(len, mode.chunk_ordinals_by_lane)) != mode.workers_per_lane:
            raise GateError(f"{mode.label} tasks/processes differ by lane")
        if sum(mode.cpu_widths) != EXPECTED_CPUS:
            raise GateError(f"{mode.label} does not retain all 60 allocated CPUs")
    return modes


def _canonical_chunks(inventory: base.SceneInventory | None = None):
    inventory = inventory or base.load_real_inventory()
    chunks = base.balanced_chunks(inventory.refs, TOTAL_CHUNKS)
    if tuple(ref for chunk in chunks for ref in chunk) != inventory.refs:
        raise GateError("canonical chunking changed record order")
    return chunks


def chunk_plan_report(
    inventory: base.SceneInventory | None = None,
) -> dict[str, Any]:
    inventory = inventory or base.load_real_inventory()
    chunks = _canonical_chunks(inventory)
    chunk_rows = []
    for ordinal, refs in enumerate(chunks):
        paths = tuple(ref.logical_path for ref in refs)
        chunk_rows.append(
            {
                "chunk_ordinal": ordinal,
                "record_count": len(refs),
                "relative_paths_sha256": _path_order_sha256(paths),
                "relative_paths": list(paths),
                "nc_mix": {
                    str(nc): count
                    for nc, count in sorted(
                        Counter(inventory.nc_by_path[path] for path in paths).items()
                    )
                },
            }
        )
    modes = []
    for spec in mode_specs():
        lanes = []
        for gpu_id, ordinals in zip(spec.gpu_ids, spec.chunk_ordinals_by_lane):
            lane_paths = tuple(
                ref.logical_path for ordinal in ordinals for ref in chunks[ordinal]
            )
            lanes.append(
                {
                    "gpu_id": gpu_id,
                    "worker_count": len(ordinals),
                    "task_count": len(ordinals),
                    "chunk_ordinals": list(ordinals),
                    "record_count": len(lane_paths),
                    "relative_paths_sha256": _path_order_sha256(lane_paths),
                    "nc_mix": {
                        str(nc): count
                        for nc, count in sorted(
                            Counter(
                                inventory.nc_by_path[path] for path in lane_paths
                            ).items()
                        )
                    },
                }
            )
        modes.append(
            {
                "label": spec.label,
                "gpu_ids": list(spec.gpu_ids),
                "total_workers": spec.total_workers,
                "total_tasks": sum(len(lane) for lane in spec.chunk_ordinals_by_lane),
                "allocated_cpus": sum(spec.cpu_widths),
                "lanes": lanes,
            }
        )
    canonical_digests = [row["relative_paths_sha256"] for row in chunk_rows]
    return {
        "record_count": len(inventory.refs),
        "template_count": len(inventory.template_names),
        "chunk_count": len(chunks),
        "chunk_size_histogram": {
            str(size): count
            for size, count in sorted(Counter(map(len, chunks)).items())
        },
        "canonical_record_order_sha256": _path_order_sha256(
            ref.logical_path for ref in inventory.refs
        ),
        "canonical_chunk_digests_sha256": _sha256_bytes(
            json.dumps(canonical_digests, separators=(",", ":")).encode()
        ),
        "chunks": chunk_rows,
        "modes": modes,
        "passed": bool(
            len(inventory.refs) == EXPECTED_INPUTS
            and len(inventory.template_names) == EXPECTED_TEMPLATES
            and len(chunks) == TOTAL_CHUNKS
            and Counter(map(len, chunks)) == Counter({9: 10, 8: 30})
            and all(
                mode["total_workers"] == TOTAL_WORKERS
                and mode["total_tasks"] == TOTAL_CHUNKS
                and mode["allocated_cpus"] == EXPECTED_CPUS
                for mode in modes
            )
        ),
    }


def static_report() -> dict[str, Any]:
    inventory = base.load_real_inventory()
    plan = chunk_plan_report(inventory)
    reference_files = tuple(sorted(STRICT_REFERENCE_ROOT.rglob("*.npy")))
    source_paths = (
        REPOSITORY / "dexonomy/op/gen_grasp_admm.py",
        REPOSITORY / "dexonomy/util/admm_mesh_query.py",
        REPOSITORY / "dexonomy/qp/qp_single.py",
        REPOSITORY / "dexonomy/qp/qp_batch2_exact.py",
        Path(__file__).resolve(),
    )
    source_hashes = {
        str(path.relative_to(REPOSITORY)): _sha256_file(path) for path in source_paths
    }
    return {
        "schema": "dexonomy-real330-hot-steady-p40-dual-p20-static-v1",
        "authorized_now": False,
        "allocation": {
            "job_id": EXPECTED_JOB_ID,
            "node": EXPECTED_NODE,
            "gpus": 2,
            "gpu_uuids_in_logical_order": list(EXPECTED_GPU_UUIDS),
            "cpus": EXPECTED_CPUS,
            "memory": EXPECTED_MEMORY_TRES,
        },
        "scientific_contract": {
            "real_records": EXPECTED_INPUTS,
            "templates": EXPECTED_TEMPLATES,
            "admm_steps_per_record": ADMM_STEPS,
            "early_stopping": False,
            "same_canonical_chunks_every_mode": TOTAL_CHUNKS,
            "same_processes_and_tasks_every_mode": TOTAL_WORKERS,
            "warm_passes_per_mode": 1,
            "timed_passes_per_mode": 1,
            "timed_zero_miss_fields": list(TIMED_ZERO_MISS_FIELDS),
            "recursive_raw_exact": True,
            "single_bracket_max_drift_fraction": 0.10,
        },
        "chunk_plan": plan,
        "strict_reference": {
            "root": str(STRICT_REFERENCE_ROOT),
            "npy_count": len(reference_files),
            "expected_npy_count": EXPECTED_OUTPUTS,
        },
        "source_hashes": source_hashes,
        "launcher": str(RUNTIME_LAUNCHER),
        "passed": bool(plan["passed"] and len(reference_files) == EXPECTED_OUTPUTS),
    }


def _runtime_environment_gate(expected_gpu_uuids: Sequence[str]) -> dict[str, Any]:
    if tuple(expected_gpu_uuids) != EXPECTED_GPU_UUIDS:
        raise GateError(
            f"GPU UUID order is frozen to {EXPECTED_GPU_UUIDS}, got {expected_gpu_uuids}"
        )
    environment = base._runtime_environment_gate(EXPECTED_JOB_ID, expected_gpu_uuids)
    scontrol = str(environment["scontrol"])
    tres_match = re.search(r"(?:^|\s)TRES=([^\s]+)", scontrol)
    tres = () if tres_match is None else tuple(tres_match.group(1).split(","))
    required = {
        f"cpu={EXPECTED_CPUS}",
        f"mem={EXPECTED_MEMORY_TRES}",
        "gres/gpu=2",
    }
    if not required.issubset(set(tres)):
        raise GateError(
            f"child step must be exactly cpu=60,mem=500G,gres/gpu=2: {tres}"
        )
    environment["exact_tres_gate"] = {
        "required": sorted(required),
        "observed": list(tres),
        "passed": True,
    }
    return environment


def _proc_io() -> dict[str, int]:
    values: dict[str, int] = {}
    try:
        for line in Path("/proc/self/io").read_text(encoding="utf-8").splitlines():
            name, value = line.split(":", 1)
            values[name.strip()] = int(value.strip())
    except (OSError, ValueError):
        pass
    return values


def _rusage_cpu_seconds(value: resource.struct_rusage) -> float:
    return float(value.ru_utime + value.ru_stime)


def _worker_initializer(
    startup_ready_queue,
    startup_release_event,
    warm_ready_queue,
    timed_release_event,
    timed_done_queue,
    gpu_id: int,
    expected_uuid: str,
    expected_namespace: Mapping[str, str | None],
    cpu_ids: Sequence[int],
    expected_cpu_width: int,
    timeout_seconds: float,
) -> None:
    """Initialize CUDA only in a CUDA-clean forkserver child and attest it."""

    global _WORKER_GPU_ID, _WORKER_EXPECTED_UUID, _WORKER_INIT_ERROR
    global _WORKER_WARM_READY_QUEUE, _WORKER_TIMED_RELEASE_EVENT
    global _WORKER_TIMED_DONE_QUEUE
    pid = os.getpid()
    started = time.perf_counter()
    io_before = _proc_io()
    report: dict[str, Any] = {
        "schema_version": 1,
        "pid": pid,
        "gpu_id": int(gpu_id),
        "namespace": base._namespace_snapshot(),
    }
    try:
        cpu_ids = tuple(sorted(int(cpu) for cpu in cpu_ids))
        if len(cpu_ids) != int(expected_cpu_width):
            raise GateError(
                f"initializer CPU width {len(cpu_ids)} != {expected_cpu_width}"
            )
        os.sched_setaffinity(0, set(cpu_ids))
        if tuple(sorted(os.sched_getaffinity(0))) != cpu_ids:
            raise GateError("worker CPU affinity did not stick")
        if base._namespace_snapshot() != dict(expected_namespace):
            raise GateError("worker MPS/Slurm namespace changed")

        preload = sys.modules.get(PRELOAD_MODULE)
        if preload is None:
            raise GateError("safe preload attestation is absent in worker")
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
        grasp.init_worker(int(gpu_id), True)
        cuda_seconds = time.perf_counter() - cuda_started
        if torch.cuda.device_count() != 2:
            raise GateError("dual-MPS client must see two logical GPUs")
        if torch.cuda.current_device() != int(gpu_id):
            raise GateError(f"worker did not pin logical GPU {gpu_id}")
        props = torch.cuda.get_device_properties(int(gpu_id))
        if _normal_uuid(props.uuid) != _normal_uuid(expected_uuid):
            raise GateError(f"worker UUID mismatch: {props.uuid} != {expected_uuid}")
        if grasp._ISOLATED_WORKER_GPU_ID != int(gpu_id):
            raise GateError("production isolated GPU pin did not persist")
        runtime = grasp.mesh_query_runtime()
        if grasp._MUJOCO_MODEL_CACHE or runtime.cache or runtime.counts or runtime.timings:
            raise GateError("worker process-local scientific caches were not empty")

        after = resource.getrusage(resource.RUSAGE_SELF)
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
                "cpu_affinity": list(cpu_ids),
                "maximum_rss_kib": int(after.ru_maxrss),
                "proc_io_delta": {
                    name: int(io_after.get(name, 0) - io_before.get(name, 0))
                    for name in sorted(set(io_before) | set(io_after))
                },
                "source_hashes": {
                    "dexonomy/op/gen_grasp_admm.py": _sha256_file(
                        REPOSITORY / "dexonomy/op/gen_grasp_admm.py"
                    ),
                    "gate": _sha256_file(Path(__file__).resolve()),
                    "safe_preload": _sha256_file(
                        REPOSITORY / "tools/accel_lab/grasp_worker_safe_preload.py"
                    ),
                },
            }
        )
        _WORKER_GPU_ID = int(gpu_id)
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


class _ModePoolGroup:
    """Construct all lanes concurrently and keep one timed barrier per mode."""

    def __init__(
        self,
        *,
        context: Any,
        spec: ModeSpec,
        expected_uuids: Sequence[str],
        cpu_sets: Sequence[Sequence[int]],
        expected_namespace: Mapping[str, str | None],
        startup_root: Path,
        timeout_seconds: float,
    ) -> None:
        self.context = context
        self.spec = spec
        self.expected_uuids = tuple(str(value) for value in expected_uuids)
        self.cpu_sets = tuple(tuple(int(cpu) for cpu in lane) for lane in cpu_sets)
        self.expected_namespace = dict(expected_namespace)
        self.startup_root = startup_root
        self.timeout_seconds = float(timeout_seconds)
        self.warm_ready_queue = context.Queue()
        self.timed_done_queue = context.Queue()
        self.timed_release_event = context.Event()
        self.pools: list[Any] = []
        self.startup_report: dict[str, Any] | None = None
        self._ipc_closed = False
        if len(self.cpu_sets) != len(spec.gpu_ids):
            raise GateError("CPU lane count differs from GPU lane count")
        if tuple(map(len, self.cpu_sets)) != spec.cpu_widths:
            raise GateError("CPU lane widths differ from frozen mode contract")
        self._build()

    def _build(self) -> None:
        queues = []
        events = []
        lane_records: list[list[dict[str, Any]]] = []
        constructors = []
        started = time.perf_counter()
        try:
            for lane, (gpu_id, process_count, cpu_set) in enumerate(
                zip(self.spec.gpu_ids, self.spec.workers_per_lane, self.cpu_sets)
            ):
                ready_queue = self.context.Queue()
                release_event = self.context.Event()
                lane_started = time.perf_counter()
                pool = self.context.Pool(
                    processes=process_count,
                    initializer=_worker_initializer,
                    initargs=(
                        ready_queue,
                        release_event,
                        self.warm_ready_queue,
                        self.timed_release_event,
                        self.timed_done_queue,
                        gpu_id,
                        self.expected_uuids[gpu_id],
                        self.expected_namespace,
                        cpu_set,
                        self.spec.cpu_widths[lane],
                        self.timeout_seconds,
                    ),
                )
                constructors.append(time.perf_counter() - lane_started)
                queues.append(ready_queue)
                events.append(release_event)
                self.pools.append(pool)

            for process_count, ready_queue in zip(
                self.spec.workers_per_lane, queues
            ):
                records = []
                for _ in range(process_count):
                    try:
                        records.append(
                            ready_queue.get(timeout=self.timeout_seconds)
                        )
                    except queue.Empty as error:
                        raise TimeoutError(
                            f"only {len(records)}/{process_count} workers became ready"
                        ) from error
                lane_records.append(records)

            all_records = [row for lane in lane_records for row in lane]
            worker_pids = {int(row["pid"]) for row in all_records}
            server_pids = {
                int(row["forkserver_attestation"]["server_pid"])
                for row in all_records
                if isinstance(row.get("forkserver_attestation"), Mapping)
            }
            lane_reports = []
            for lane, (gpu_id, count, cpu_set, records) in enumerate(
                zip(
                    self.spec.gpu_ids,
                    self.spec.workers_per_lane,
                    self.cpu_sets,
                    lane_records,
                )
            ):
                checks = {
                    "record_count": len(records) == count,
                    "unique_pids": len({int(row["pid"]) for row in records}) == count,
                    "all_passed": all(row.get("passed") is True for row in records),
                    "gpu_exact": all(
                        row.get("logical_device") == gpu_id
                        and row.get("device_count") == 2
                        and _normal_uuid(row.get("gpu_uuid"))
                        == _normal_uuid(self.expected_uuids[gpu_id])
                        for row in records
                    ),
                    "cpu_affinity_exact": all(
                        row.get("cpu_affinity") == sorted(cpu_set) for row in records
                    ),
                }
                lane_reports.append(
                    {
                        "lane": lane,
                        "gpu_id": gpu_id,
                        "worker_count": count,
                        "constructor_seconds": constructors[lane],
                        "checks": checks,
                        "passed": all(checks.values()),
                        "records": sorted(records, key=lambda row: int(row["pid"])),
                    }
                )
            source_sets = {
                json.dumps(row.get("source_hashes"), sort_keys=True)
                for row in all_records
            }
            checks = {
                "forty_unique_workers": len(all_records) == TOTAL_WORKERS
                and len(worker_pids) == TOTAL_WORKERS,
                "all_lanes_passed": all(lane["passed"] for lane in lane_reports),
                "one_cuda_clean_forkserver": len(server_pids) == 1
                and not server_pids.intersection(worker_pids),
                "one_source_hash_set": len(source_sets) == 1,
                "dual_cpu_sets_disjoint": len(self.cpu_sets) == 1
                or set(self.cpu_sets[0]).isdisjoint(self.cpu_sets[1]),
            }
            self.startup_report = {
                "schema_version": 1,
                "mode": self.spec.label,
                "start_method": "forkserver",
                "preload_module": PRELOAD_MODULE,
                "all_lanes_ready_seconds": time.perf_counter() - started,
                "total_workers": len(all_records),
                "worker_pids": sorted(worker_pids),
                "forkserver_pids": sorted(server_pids),
                "lanes": lane_reports,
                "checks": checks,
                "passed": all(checks.values()),
            }
            self.startup_root.mkdir(parents=True, exist_ok=False)
            for lane in lane_reports:
                lane_root = self.startup_root / f"gpu{lane['gpu_id']}"
                lane_root.mkdir()
                for row in lane["records"]:
                    base._write_json_fresh(
                        lane_root / f"worker-{row['pid']}.json", row
                    )
            base._write_json_fresh(
                self.startup_root / "summary.json", self.startup_report
            )
            if not self.startup_report["passed"]:
                raise GateError(f"startup gate failed: {checks}")
            for event in events:
                event.set()
        except BaseException:
            for event in events:
                event.set()
            self.terminate()
            raise
        finally:
            for ready_queue in queues:
                ready_queue.close()
                ready_queue.join_thread()

    def dispatch(self, tasks_by_lane: Sequence[Sequence[HotChunkTask]]):
        if len(tasks_by_lane) != len(self.pools):
            raise GateError("task lane count differs from pool lane count")
        results = []
        for pool, tasks, expected in zip(
            self.pools, tasks_by_lane, self.spec.workers_per_lane
        ):
            if len(tasks) != expected:
                raise GateError("each lane must dispatch exactly one task per process")
            results.append(pool.map_async(_hot_chunk_worker, tasks, chunksize=1))
        return results

    def wait_warm_barrier(self) -> list[dict[str, Any]]:
        rows = []
        for _ in range(TOTAL_WORKERS):
            try:
                rows.append(
                    self.warm_ready_queue.get(timeout=self.timeout_seconds)
                )
            except queue.Empty as error:
                raise TimeoutError(
                    f"only {len(rows)}/{TOTAL_WORKERS} workers reached warm barrier"
                ) from error
        startup_pids = set(self.startup_report["worker_pids"])
        checks = {
            "forty_rows": len(rows) == TOTAL_WORKERS,
            "one_row_per_process": {int(row["pid"]) for row in rows} == startup_pids,
            "one_row_per_chunk": {int(row["chunk_ordinal"]) for row in rows}
            == set(range(TOTAL_CHUNKS)),
            "all_warm_passed": all(row.get("passed") is True for row in rows),
        }
        if not all(checks.values()):
            raise GateError(f"warm barrier gate failed: {checks}")
        return sorted(rows, key=lambda row: int(row["chunk_ordinal"]))

    def wait_timed_done(self) -> list[dict[str, Any]]:
        """Collect the audit-free scientific endpoints from all 40 workers."""

        rows = []
        for _ in range(TOTAL_WORKERS):
            try:
                rows.append(
                    self.timed_done_queue.get(timeout=self.timeout_seconds)
                )
            except queue.Empty as error:
                raise TimeoutError(
                    f"only {len(rows)}/{TOTAL_WORKERS} workers reached timed endpoint"
                ) from error
        startup_pids = set(self.startup_report["worker_pids"])
        checks = {
            "forty_rows": len(rows) == TOTAL_WORKERS,
            "one_row_per_process": {int(row["pid"]) for row in rows} == startup_pids,
            "one_row_per_chunk": {int(row["chunk_ordinal"]) for row in rows}
            == set(range(TOTAL_CHUNKS)),
        }
        if not all(checks.values()):
            raise GateError(f"timed endpoint identity gate failed: {checks}")
        return sorted(rows, key=lambda row: int(row["chunk_ordinal"]))

    def _close_ipc(self) -> None:
        if self._ipc_closed:
            return
        self._ipc_closed = True
        for ipc_queue in (self.warm_ready_queue, self.timed_done_queue):
            try:
                ipc_queue.close()
                ipc_queue.join_thread()
            except BaseException:
                pass

    def close(self) -> None:
        for pool in self.pools:
            pool.close()
        for pool in self.pools:
            pool.join()
        self._close_ipc()

    def terminate(self) -> None:
        self.timed_release_event.set()
        for pool in self.pools:
            try:
                pool.terminate()
            except BaseException:
                pass
        self._close_ipc()
        for pool in self.pools:
            try:
                pool.join()
            except BaseException:
                pass


def _runtime_snapshot(runtime: Any) -> dict[str, Any]:
    return {
        "counts": {str(key): int(value) for key, value in runtime.counts.items()},
        "timings_seconds": {
            str(key): float(value) for key, value in runtime.timings.items()
        },
        "histograms": {
            str(name): {
                str(value): int(count) for value, count in values.items()
            }
            for name, values in runtime.histograms.items()
        },
        "float_stats": {
            str(name): {
                "count": int(stats["count"]),
                "sum": float(stats["sum"]),
                "min": float(stats["min"]),
                "max": float(stats["max"]),
            }
            for name, stats in runtime.float_stats.items()
        },
        "mesh_cache_entries": len(runtime.cache),
    }


def _numeric_delta(
    before: Mapping[str, Any], after: Mapping[str, Any], cast
) -> dict[str, Any]:
    values = {}
    for name in sorted(set(before) | set(after)):
        delta = cast(after.get(name, 0)) - cast(before.get(name, 0))
        if delta:
            values[str(name)] = delta
    return values


def _runtime_delta(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> dict[str, Any]:
    histograms = {}
    for name in sorted(set(before["histograms"]) | set(after["histograms"])):
        delta = _numeric_delta(
            before["histograms"].get(name, {}),
            after["histograms"].get(name, {}),
            int,
        )
        if delta:
            histograms[name] = delta
    float_stats = {}
    for name in sorted(set(before["float_stats"]) | set(after["float_stats"])):
        left = before["float_stats"].get(name, {})
        right = after["float_stats"].get(name, {})
        count_delta = int(right.get("count", 0)) - int(left.get("count", 0))
        sum_delta = float(right.get("sum", 0.0)) - float(left.get("sum", 0.0))
        if count_delta or sum_delta:
            float_stats[name] = {
                "count": count_delta,
                "sum": sum_delta,
                "cumulative_min_after": right.get("min"),
                "cumulative_max_after": right.get("max"),
            }
    return {
        "counts": _numeric_delta(before["counts"], after["counts"], int),
        "timings_seconds": _numeric_delta(
            before["timings_seconds"], after["timings_seconds"], float
        ),
        "histograms": histograms,
        "float_stats": float_stats,
        "mesh_cache_entries_before": int(before["mesh_cache_entries"]),
        "mesh_cache_entries_after": int(after["mesh_cache_entries"]),
    }


def _hot_chunk_worker(task: HotChunkTask) -> dict[str, Any]:
    """Warm one exact chunk, block, then time the identical chunk once."""

    global _WORKER_GPU_ID, _WORKER_EXPECTED_UUID, _WORKER_INIT_ERROR
    global _WORKER_TIMED_DONE_QUEUE
    from dexonomy.op import gen_grasp_admm as grasp
    import torch

    pid = os.getpid()
    warm_barrier: dict[str, Any] = {
        "pid": pid,
        "mode": task.mode,
        "gpu_id": task.gpu_id,
        "chunk_ordinal": task.chunk_ordinal,
        "passed": False,
    }
    final: dict[str, Any] = dict(warm_barrier)
    warm_error = None
    warm_results: list[str] = []
    warm_delta: dict[str, Any] = {}
    try:
        if _WORKER_INIT_ERROR is not None or _WORKER_GPU_ID != task.gpu_id:
            raise GateError(
                "worker was not initialized for task GPU: "
                f"{_WORKER_INIT_ERROR or _WORKER_GPU_ID}"
            )
        if grasp._ISOLATED_WORKER_GPU_ID != task.gpu_id:
            raise GateError("production worker lost its isolated GPU pin")
        actual_uuid = str(torch.cuda.get_device_properties(task.gpu_id).uuid)
        if _normal_uuid(actual_uuid) != _normal_uuid(_WORKER_EXPECTED_UUID):
            raise GateError("worker physical GPU UUID changed")
        if len(task.refs) not in (8, 9):
            raise GateError("worker did not receive one canonical 8/9-record chunk")

        def make_chunk(config: dict[str, Any]):
            return grasp.SceneTaskChunk(
                task.scene_key,
                task.chunk_ordinal,
                tuple((ref, config, task.gpu_id) for ref in task.refs),
            )

        runtime = grasp.mesh_query_runtime()
        warm_before = _runtime_snapshot(runtime)
        warm_usage_before = resource.getrusage(resource.RUSAGE_SELF)
        warm_started = time.perf_counter()
        warm_results = grasp._isolated_scene_chunk_worker(
            make_chunk(task.warm_config)
        )
        torch.cuda.synchronize(task.gpu_id)
        warm_wall = time.perf_counter() - warm_started
        warm_usage_after = resource.getrusage(resource.RUSAGE_SELF)
        warm_after = _runtime_snapshot(runtime)
        warm_delta = _runtime_delta(warm_before, warm_after)
        if tuple(warm_results) != task.expected_paths:
            raise GateError("warm pass returned a different logical path sequence")
        warm_barrier.update(
            {
                "passed": True,
                "record_count": len(warm_results),
                "chunk_paths_sha256": _path_order_sha256(task.expected_paths),
                "warm_wall_seconds": warm_wall,
                "warm_cpu_seconds": _rusage_cpu_seconds(warm_usage_after)
                - _rusage_cpu_seconds(warm_usage_before),
                "warm_runtime_delta": warm_delta,
            }
        )
    except BaseException as error:
        warm_error = f"{type(error).__name__}: {error}"
        warm_barrier.update(
            {"error": warm_error, "traceback": traceback.format_exc()}
        )
    _WORKER_WARM_READY_QUEUE.put(warm_barrier)

    if warm_error is not None:
        final.update(
            {
                "passed": False,
                "phase": "warm",
                "error": warm_error,
                "warm_runtime_delta": warm_delta,
            }
        )
        base._write_json_fresh(Path(task.sidecar_path), final)
        return final
    if not _WORKER_TIMED_RELEASE_EVENT.wait(
        timeout=float(task.release_timeout_seconds)
    ):
        final.update(
            {
                "passed": False,
                "phase": "timed_barrier",
                "error": "parent did not release timed barrier",
            }
        )
        base._write_json_fresh(Path(task.sidecar_path), final)
        return final

    timed_results: list[str] = []
    timed_error = None
    timed_before = _runtime_snapshot(grasp.mesh_query_runtime())
    usage_before = resource.getrusage(resource.RUSAGE_SELF)
    io_before = _proc_io()
    started = time.perf_counter()
    try:
        timed_chunk = grasp.SceneTaskChunk(
            task.scene_key,
            task.chunk_ordinal,
            tuple((ref, task.timed_config, task.gpu_id) for ref in task.refs),
        )
        timed_results = grasp._isolated_scene_chunk_worker(timed_chunk)
        torch.cuda.synchronize(task.gpu_id)
        if tuple(timed_results) != task.expected_paths:
            raise GateError("timed pass returned a different logical path sequence")
    except BaseException as error:
        timed_error = f"{type(error).__name__}: {error}"
    ended_perf_counter = time.perf_counter()
    ended_monotonic = time.monotonic()
    wall = ended_perf_counter - started
    usage_after = resource.getrusage(resource.RUSAGE_SELF)
    io_after = _proc_io()
    # This deliberately precedes runtime-delta materialization, JSON sidecars
    # and Pool result serialization.  Parent throughput ends at the maximum
    # worker monotonic endpoint, not when these audit operations finish.
    _WORKER_TIMED_DONE_QUEUE.put(
        {
            "pid": pid,
            "mode": task.mode,
            "gpu_id": task.gpu_id,
            "chunk_ordinal": task.chunk_ordinal,
            "passed": timed_error is None,
            "error": timed_error,
            "ended_monotonic": ended_monotonic,
            "timed_scientific_wall_seconds": wall,
        }
    )
    timed_after = _runtime_snapshot(grasp.mesh_query_runtime())
    timed_delta = _runtime_delta(timed_before, timed_after)
    zero_misses = {
        field: int(timed_delta["counts"].get(field, 0)) == 0
        for field in TIMED_ZERO_MISS_FIELDS
    }
    final.update(
        {
            "passed": timed_error is None and all(zero_misses.values()),
            "phase": "timed",
            "error": timed_error,
            "record_count": len(timed_results),
            "expected_record_count": len(task.refs),
            "chunk_paths_sha256": _path_order_sha256(task.expected_paths),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "warm_runtime_delta": warm_delta,
            "timed_runtime_delta": timed_delta,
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


def _sum_maps(rows: Iterable[Mapping[str, Any]], field: str) -> dict[str, float]:
    values: defaultdict[str, float] = defaultdict(float)
    for row in rows:
        for name, value in row.get(field, {}).items():
            values[str(name)] += float(value)
    return dict(sorted(values.items()))


def _aggregate_worker_reports(
    reports: Sequence[Mapping[str, Any]], spec: ModeSpec
) -> dict[str, Any]:
    timed_deltas = [row.get("timed_runtime_delta", {}) for row in reports]
    warm_deltas = [row.get("warm_runtime_delta", {}) for row in reports]
    timed_counts = _sum_maps(timed_deltas, "counts")
    timed_timings = _sum_maps(timed_deltas, "timings_seconds")
    warm_counts = _sum_maps(warm_deltas, "counts")
    zero_miss_counts = {
        field: int(timed_counts.get(field, 0)) for field in TIMED_ZERO_MISS_FIELDS
    }
    pids = {int(row["pid"]) for row in reports}
    chunks = {int(row["chunk_ordinal"]) for row in reports}
    gpu_counts = Counter(int(row["gpu_id"]) for row in reports)
    expected_gpu_counts = Counter(
        {
            gpu_id: count
            for gpu_id, count in zip(spec.gpu_ids, spec.workers_per_lane)
        }
    )
    checks = {
        "forty_worker_reports": len(reports) == TOTAL_WORKERS,
        "forty_unique_pids": len(pids) == TOTAL_WORKERS,
        "same_forty_chunks_once": chunks == set(range(TOTAL_CHUNKS)),
        "gpu_worker_counts_exact": gpu_counts == expected_gpu_counts,
        "all_workers_passed": all(row.get("passed") is True for row in reports),
        "timed_input_count_330": int(timed_counts.get("input_wall_logical_count", 0))
        == EXPECTED_INPUTS,
        "timed_qp_calls_33000": int(timed_counts.get("qp_call_count", 0))
        == EXPECTED_QP_CALLS,
        "timed_success_outputs_101": int(
            timed_counts.get("successful_grasp_count", 0)
        )
        == EXPECTED_OUTPUTS,
        "warm_input_count_330": int(warm_counts.get("input_wall_logical_count", 0))
        == EXPECTED_INPUTS,
        "warm_qp_calls_33000": int(warm_counts.get("qp_call_count", 0))
        == EXPECTED_QP_CALLS,
        "warm_mesh_misses_and_builds_exactly_40": int(
            warm_counts.get("cache_miss", 0)
        )
        == TOTAL_WORKERS
        and int(warm_counts.get("wp_mesh_build_count", 0)) == TOTAL_WORKERS,
        "warm_mujoco_misses_exactly_40": int(
            warm_counts.get("mujoco_model_cache_miss_count", 0)
        )
        == TOTAL_WORKERS,
        "warm_single_and_batch2_graphs_were_captured": int(
            warm_counts.get("qp_cuda_graph_cache_miss_count", 0)
        )
        > 0
        and int(warm_counts.get("qp_batch2_graph_cache_miss_count", 0)) > 0,
        "timed_mesh_and_mujoco_hits_330": int(
            timed_counts.get("cache_hit", 0)
        )
        == EXPECTED_INPUTS
        and int(timed_counts.get("mujoco_model_cache_hit_count", 0))
        == EXPECTED_INPUTS,
        "timed_single_and_batch2_graphs_replayed": int(
            timed_counts.get("qp_cuda_graph_cache_hit_count", 0)
        )
        > 0
        and int(timed_counts.get("qp_batch2_graph_cache_hit_count", 0)) > 0,
        "timed_graph_mesh_mujoco_misses_zero": all(
            count == 0 for count in zero_miss_counts.values()
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "worker_report_count": len(reports),
        "unique_worker_pids": len(pids),
        "gpu_worker_counts": {str(key): value for key, value in sorted(gpu_counts.items())},
        "timed_counts": {key: int(value) for key, value in timed_counts.items()},
        "timed_timings_seconds": timed_timings,
        "warm_counts": {key: int(value) for key, value in warm_counts.items()},
        "timed_zero_miss_counts": zero_miss_counts,
        "timed_worker_wall_seconds": {
            "min": min(float(row["timed_wall_seconds"]) for row in reports),
            "mean": statistics.fmean(
                float(row["timed_wall_seconds"]) for row in reports
            ),
            "max": max(float(row["timed_wall_seconds"]) for row in reports),
        },
        "timed_worker_cpu_seconds_sum": sum(
            float(row["timed_cpu_seconds"]) for row in reports
        ),
        "maximum_worker_rss_kib": max(
            int(row["maximum_rss_kib"]) for row in reports
        ),
    }


def _timed_nvml_window_report(
    sampler: Any,
    raw_summary: Mapping[str, Any],
    started_monotonic: float,
    ended_monotonic: float,
) -> dict[str, Any]:
    """Summarize only samples whose timestamps are inside the timed barrier."""

    samples = [
        row
        for row in sampler.samples
        if float(started_monotonic)
        <= float(row["monotonic_seconds"])
        <= float(ended_monotonic)
    ]
    report: dict[str, Any] = {
        "expected_uuid": sampler.expected_uuid,
        "sample_interval_seconds": sampler.interval,
        "timed_window_start_monotonic": float(started_monotonic),
        "timed_window_end_monotonic": float(ended_monotonic),
        "timed_window_seconds": float(ended_monotonic - started_monotonic),
        "sample_count": len(samples),
        "errors": list(raw_summary.get("errors", [])),
        "raw_sampler_sample_count_including_barrier_edges": int(
            raw_summary.get("sample_count", 0)
        ),
    }
    for field in (
        "gpu_util_percent",
        "memory_util_percent",
        "memory_used_mib",
        "power_watts",
    ):
        values = [float(row[field]) for row in samples]
        report[field] = {
            "mean": statistics.fmean(values) if values else None,
            "median": statistics.median(values) if values else None,
            "min": min(values) if values else None,
            "max": max(values) if values else None,
        }
    return report


def _normalize_config(config: Mapping[str, Any], phase_root: Path) -> str:
    output_prefix = str(phase_root.resolve())

    def normalize(value: Any, key: str | None = None) -> Any:
        if key in {"gpus", "process_per_gpu"}:
            return "<GPU_TOPOLOGY>"
        if isinstance(value, Mapping):
            return {name: normalize(item, name) for name, item in sorted(value.items())}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, str) and value.startswith(output_prefix):
            return "<PHASE_OUTPUT_ROOT>" + value[len(output_prefix) :]
        return value

    return _sha256_bytes(
        json.dumps(normalize(config), sort_keys=True, separators=(",", ":")).encode()
    )


def _make_phase_config(spec: ModeSpec, phase_root: Path) -> dict[str, Any]:
    from tools.accel_lab import grasp_worker_saturation_aba as authority

    _cfg, config = authority._mode_config(
        base.PROFILE_CONFIG,
        base.LOGICAL_INPUT_ROOT,
        base.PACKED_MANIFEST,
        phase_root,
        base.load_real_inventory().scene_key,
        TOTAL_WORKERS,
        MESH_CACHE_SIZE,
    )
    config["n_worker"] = TOTAL_WORKERS
    grasp = config["op"]["grasp"]
    grasp["gpus"] = list(spec.gpu_ids)
    grasp["process_per_gpu"] = spec.workers_per_lane[0]
    grasp["step"] = ADMM_STEPS
    grasp["runtime_metrics_dir"] = str((phase_root / "runtime_metrics").resolve())
    audit = json.loads(json.dumps(config))
    audit["op"]["grasp"]["gpus"] = [0]
    authority._production_profile_gate(audit, base.PACKED_MANIFEST, MESH_CACHE_SIZE)
    return config


def _mode_cpu_sets(
    spec: ModeSpec, allocated_cpus: Sequence[int]
) -> tuple[tuple[int, ...], ...]:
    allocated = tuple(sorted(int(cpu) for cpu in allocated_cpus))
    if len(allocated) != EXPECTED_CPUS:
        raise GateError("mode CPU planner requires exactly 60 allocated CPUs")
    if len(spec.gpu_ids) == 1:
        return (allocated,)
    return base.partition_cpu_sibling_groups(
        allocated, base._system_cpu_topology(allocated)
    )


def _make_tasks(
    spec: ModeSpec,
    warm_config: dict[str, Any],
    timed_config: dict[str, Any],
    sidecar_root: Path,
    timeout_seconds: float,
) -> tuple[tuple[HotChunkTask, ...], ...]:
    inventory = base.load_real_inventory()
    chunks = _canonical_chunks(inventory)
    lanes = []
    for gpu_id, ordinals in zip(spec.gpu_ids, spec.chunk_ordinals_by_lane):
        tasks = []
        for ordinal in ordinals:
            refs = chunks[ordinal]
            expected_paths = tuple(
                base.logical_input_path(str(base.LOGICAL_INPUT_ROOT), ref)
                for ref in refs
            )
            tasks.append(
                HotChunkTask(
                    mode=spec.label,
                    gpu_id=gpu_id,
                    chunk_ordinal=ordinal,
                    scene_key=inventory.scene_key,
                    refs=refs,
                    expected_paths=expected_paths,
                    warm_config=warm_config,
                    timed_config=timed_config,
                    sidecar_path=str(
                        sidecar_root / f"worker-chunk-{ordinal:02d}.json"
                    ),
                    release_timeout_seconds=float(timeout_seconds),
                )
            )
        lanes.append(tuple(tasks))
    return tuple(lanes)


def _run_mode(
    *,
    spec: ModeSpec,
    artifact_root: Path,
    expected_uuids: Sequence[str],
    allocated_cpus: Sequence[int],
    context: Any,
    expected_namespace: Mapping[str, str | None],
    timeout_seconds: float,
) -> dict[str, Any]:
    from tools.accel_lab import grasp_worker_saturation_aba as authority

    mode_root = artifact_root / spec.label
    warm_root = mode_root / "warm"
    timed_root = mode_root / "timed"
    sidecar_root = mode_root / "timed_worker_deltas"
    sidecar_root.mkdir(parents=True, exist_ok=False)
    warm_config = _make_phase_config(spec, warm_root)
    timed_config = _make_phase_config(spec, timed_root)
    config_hashes = {
        "warm": _normalize_config(warm_config, warm_root),
        "timed": _normalize_config(timed_config, timed_root),
    }
    if len(set(config_hashes.values())) != 1:
        raise GateError("warm/timed configs differ beyond their fresh output roots")

    cpu_sets = _mode_cpu_sets(spec, allocated_cpus)
    group = _ModePoolGroup(
        context=context,
        spec=spec,
        expected_uuids=expected_uuids,
        cpu_sets=cpu_sets,
        expected_namespace=expected_namespace,
        startup_root=mode_root / "startup",
        timeout_seconds=timeout_seconds,
    )
    tasks = _make_tasks(
        spec, warm_config, timed_config, sidecar_root, timeout_seconds
    )
    samplers = [authority._NvmlSampler(expected_uuids[gpu]) for gpu in spec.gpu_ids]
    sampler_reports = []
    try:
        warm_started = time.perf_counter()
        async_results = group.dispatch(tasks)
        warm_rows = group.wait_warm_barrier()
        warm_wall = time.perf_counter() - warm_started
        for sampler in samplers:
            sampler.start()
        timed_start_monotonic = time.monotonic()
        group.timed_release_event.set()
        timed_done_rows = group.wait_timed_done()
        timed_end_monotonic = max(
            float(row["ended_monotonic"]) for row in timed_done_rows
        )
        timed_wall = timed_end_monotonic - timed_start_monotonic
        if timed_wall <= 0:
            raise GateError("worker timed endpoints precede parent release")
        # Stop/summarize telemetry at the worker scientific endpoint before
        # waiting for runtime-delta JSON and Pool result IPC.
        for sampler in samplers:
            raw_summary = sampler.finish()
            sampler_reports.append(
                _timed_nvml_window_report(
                    sampler,
                    raw_summary,
                    timed_start_monotonic,
                    timed_end_monotonic,
                )
            )
        worker_reports = []
        for result in async_results:
            worker_reports.extend(result.get(timeout=timeout_seconds))
        group.close()
    except BaseException:
        for sampler in samplers[len(sampler_reports) :]:
            try:
                sampler_reports.append(sampler.finish())
            except BaseException:
                pass
        group.terminate()
        raise

    aggregate = _aggregate_worker_reports(worker_reports, spec)
    aggregate["timed_worker_cpu_utilization_fraction_of_60_allocated"] = (
        float(aggregate["timed_worker_cpu_seconds_sum"])
        / (timed_wall * EXPECTED_CPUS)
    )
    aggregate["timed_worker_cpu_utilization_fraction_of_40_workers"] = (
        float(aggregate["timed_worker_cpu_seconds_sum"])
        / (timed_wall * TOTAL_WORKERS)
    )
    gpu_sampling = all(
        not row["errors"]
        and int(row["sample_count"]) >= 10
        and row["gpu_util_percent"]["max"] is not None
        for row in sampler_reports
    )
    report = {
        "mode": spec.label,
        "gpu_ids": list(spec.gpu_ids),
        "workers_per_lane": list(spec.workers_per_lane),
        "total_workers": spec.total_workers,
        "total_tasks": TOTAL_CHUNKS,
        "cpu_sets": [list(lane) for lane in cpu_sets],
        "config_hashes": config_hashes,
        "warm_barrier_rows": warm_rows,
        "timed_scientific_endpoint_rows": timed_done_rows,
        "warm_cache_fill_wall_seconds": warm_wall,
        "warm_cache_fill_records_per_second": EXPECTED_INPUTS / warm_wall,
        "startup": group.startup_report,
        "timed_wall_seconds": timed_wall,
        "timed_records_per_second": EXPECTED_INPUTS / timed_wall,
        "steady_speedup_vs_own_warm_cache_fill": warm_wall / timed_wall,
        "timed_worker_aggregate": aggregate,
        "gpus": {
            str(gpu): row for gpu, row in zip(spec.gpu_ids, sampler_reports)
        },
        "gpu_sampling_gate": gpu_sampling,
        "passed": bool(aggregate["passed"] and gpu_sampling),
    }
    base._write_json_fresh(mode_root / "mode_report.json", report)
    return report


def _snapshot_directory(root: Path, pattern: str) -> dict[str, Any]:
    entries = {}
    if not root.is_dir():
        return {"entries": {}, "sha256": _sha256_bytes(b"{}")}
    for path in sorted(root.rglob(pattern)):
        if path.is_symlink() or not path.is_file():
            raise GateError(f"immutable audit encountered non-regular file: {path}")
        entries[path.relative_to(root).as_posix()] = _sha256_file(path)
    return {
        "entries": entries,
        "sha256": _sha256_bytes(
            json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
        ),
    }


def _snapshot_specific_files(paths: Sequence[Path]) -> dict[str, Any]:
    entries = {}
    for path in sorted(path.resolve() for path in paths):
        if path.is_symlink() or not path.is_file():
            raise GateError(f"fixed authority is not a regular file: {path}")
        entries[str(path)] = _sha256_file(path)
    return {
        "entries": entries,
        "sha256": _sha256_bytes(
            json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
        ),
    }


def _compact_comparison(value: Mapping[str, Any]) -> dict[str, Any]:
    return base._compact_scientific_comparison(value)


def performance_summary(mode_reports: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    a1 = float(mode_reports["single_before"]["timed_wall_seconds"])
    b = float(mode_reports["dual"]["timed_wall_seconds"])
    a2 = float(mode_reports["single_after"]["timed_wall_seconds"])
    if min(a1, a2, b) <= 0:
        raise GateError("timed mode wall must be positive")
    a_drift = abs(a1 - a2) / min(a1, a2)
    conservative_a = min(a1, a2)
    return {
        "single_before_seconds": a1,
        "dual_seconds": b,
        "single_after_seconds": a2,
        "single_bracket_drift_fraction_vs_faster_a": a_drift,
        "single_bracket_drift_at_most_10_percent": a_drift <= 0.10,
        "single_before_records_per_second": EXPECTED_INPUTS / a1,
        "dual_records_per_second": EXPECTED_INPUTS / b,
        "single_after_records_per_second": EXPECTED_INPUTS / a2,
        "conservative_dual_speedup_vs_faster_single": conservative_a / b,
        "two_gpu_scaling_efficiency": (conservative_a / b) / 2.0,
        "interpretation": (
            "The conservative speedup uses the faster A bracket, so clock/cache drift "
            "cannot manufacture a favorable two-GPU result."
        ),
    }


def run_runtime(args: argparse.Namespace) -> int:
    artifact_root = validate_fresh_lab_root(args.artifact_root)
    expected_uuids = tuple(part.strip() for part in args.expected_gpu_uuids.split(","))
    environment = _runtime_environment_gate(expected_uuids)
    cuda_probe = base._cuda_client_probe(expected_uuids)
    static = static_report()
    if not static["passed"]:
        raise GateError("static gate did not pass")
    artifact_root.mkdir(parents=True, exist_ok=False)
    base._write_json_fresh(artifact_root / "static_gate.json", static)

    template_root = REPOSITORY / "assets/hand/sharpa/init_tmpl"
    source_root = REPOSITORY / "dexonomy"
    inventory = base.load_real_inventory()
    fixed_authorities = (
        base.PROFILE_CONFIG,
        base.PACKED_MANIFEST,
        Path(inventory.dataset_manifest),
        REPOSITORY / "tools/accel_lab/grasp_worker_safe_preload.py",
        Path(__file__).resolve(),
        RUNTIME_LAUNCHER,
    )
    immutable_before = {
        "templates": _snapshot_directory(template_root, "*.npy"),
        "sources": _snapshot_directory(source_root, "*.py"),
        "strict_reference": _snapshot_directory(STRICT_REFERENCE_ROOT, "*.npy"),
        "fixed_authorities": _snapshot_specific_files(fixed_authorities),
        "packed_raw_sha256": dict(inventory.raw_sha256),
    }

    mp.set_forkserver_preload([PRELOAD_MODULE])
    context = mp.get_context("forkserver")
    expected_namespace = base._namespace_snapshot()
    modes = {}
    for spec in mode_specs():
        modes[spec.label] = _run_mode(
            spec=spec,
            artifact_root=artifact_root,
            expected_uuids=expected_uuids,
            allocated_cpus=environment["allocated_cpu_ids"],
            context=context,
            expected_namespace=expected_namespace,
            timeout_seconds=float(args.timeout),
        )

    from tools.accel_lab import grasp_worker_saturation_aba as authority

    comparisons = {}
    for label in MODE_ORDER:
        for phase in ("warm", "timed"):
            name = f"strict_reference_vs_{label}_{phase}"
            comparisons[name] = _compact_comparison(
                authority._compare_scientific_outputs(
                    STRICT_REFERENCE_ROOT, artifact_root / label / phase
                )
            )
    comparisons["single_before_timed_vs_dual_timed"] = _compact_comparison(
        authority._compare_scientific_outputs(
            artifact_root / "single_before/timed", artifact_root / "dual/timed"
        )
    )
    comparisons["single_before_timed_vs_single_after_timed"] = _compact_comparison(
        authority._compare_scientific_outputs(
            artifact_root / "single_before/timed",
            artifact_root / "single_after/timed",
        )
    )
    exact = all(row["exact"] for row in comparisons.values())
    performance = performance_summary(modes)
    mode_config_hashes = {
        label: mode["config_hashes"]["timed"] for label, mode in modes.items()
    }
    same_mode_config = len(set(mode_config_hashes.values())) == 1

    base._INVENTORY_CACHE = None
    immutable_after = {
        "templates": _snapshot_directory(template_root, "*.npy"),
        "sources": _snapshot_directory(source_root, "*.py"),
        "strict_reference": _snapshot_directory(STRICT_REFERENCE_ROOT, "*.npy"),
        "fixed_authorities": _snapshot_specific_files(fixed_authorities),
        "packed_raw_sha256": dict(base.load_real_inventory().raw_sha256),
    }
    immutable = immutable_before == immutable_after
    forkserver_pids = {
        int(pid)
        for mode in modes.values()
        for pid in mode["startup"]["forkserver_pids"]
    }
    one_forkserver = len(forkserver_pids) == 1
    gates = {
        "all_modes_passed": all(mode["passed"] for mode in modes.values()),
        "all_warm_and_timed_outputs_recursive_raw_exact": exact,
        "a_bracket_drift_at_most_10_percent": performance[
            "single_bracket_drift_at_most_10_percent"
        ],
        "one_cuda_clean_forkserver": one_forkserver,
        "same_scientific_config_across_all_aba_modes": same_mode_config,
        "inputs_templates_sources_reference_immutable": immutable,
    }
    report = {
        "schema": "dexonomy-real330-hot-steady-p40-dual-p20-aba-v1",
        "passed": all(gates.values()),
        "artifact_root": str(artifact_root),
        "environment": environment,
        "cuda_probe": cuda_probe,
        "static_gate": static,
        "modes": modes,
        "mode_scientific_config_hashes": mode_config_hashes,
        "performance": performance,
        "scientific_output_comparisons": comparisons,
        "immutability": {
            "before": immutable_before,
            "after": immutable_after,
            "passed": immutable,
        },
        "forkserver_pids": sorted(forkserver_pids),
        "gates": gates,
    }
    base._write_json_fresh(artifact_root / "report.json", report)
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "artifact_root": str(artifact_root),
                "a_drift": performance[
                    "single_bracket_drift_fraction_vs_faster_a"
                ],
                "dual_speedup": performance[
                    "conservative_dual_speedup_vs_faster_single"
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
    runtime.add_argument("--expected-gpu-uuids", required=True)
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
