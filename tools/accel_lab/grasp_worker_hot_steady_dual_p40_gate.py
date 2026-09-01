#!/usr/bin/env python3
"""Fresh dual-H100 p40/card hot-steady Sharpa sidecar gate.

This independent lab gate follows the completed real330 p40/p20/p40 A/B/A
authority.  It does not edit or monkeypatch production code and it never
submits Slurm work.  One explicitly selected ``run`` invocation requires an
already-created crane5 job-62495 child step with two fixed H100s, 60 CPUs and
500 GiB.  It runs only one candidate:

* the same frozen 330 real Sharpa records are split into 80 canonical chunks
  (10x5 + 70x4);
* logical GPU 0 owns the even 40 chunks and logical GPU 1 the odd 40 chunks,
  so each card receives exactly 165 records and 40 persistent workers;
* every worker warms its exact chunk once, waits at a parent barrier, and then
  executes the identical chunk once in the measured window.

The scientific timer ends at the last worker's post-CUDA-synchronize endpoint,
before runtime-delta construction, sidecar writes and Pool result IPC.  The
gate requires real warm cache fills, zero timed graph/mesh/MuJoCo misses,
100 ADMM steps, recursive raw exactness against both frozen authority A runs,
and measured CPU use below the 60-CPU allocation despite 80 outer processes.

Static commands do not import Torch, Warp, MuJoCo or Clarabel and cannot start
CUDA or Slurm.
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
import resource
import statistics
import sys
import time
import traceback
from typing import Any, Iterable, Mapping, Sequence


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from tools.accel_lab import (  # noqa: E402
    grasp_worker_hot_steady_p40_dual_p20_aba_gate as authority_gate,
)


base = authority_gate.base
EXPECTED_JOB_ID = authority_gate.EXPECTED_JOB_ID
EXPECTED_NODE = authority_gate.EXPECTED_NODE
EXPECTED_CPUS = authority_gate.EXPECTED_CPUS
EXPECTED_MEMORY_TRES = authority_gate.EXPECTED_MEMORY_TRES
EXPECTED_GPU_UUIDS = authority_gate.EXPECTED_GPU_UUIDS
EXPECTED_INPUTS = authority_gate.EXPECTED_INPUTS
EXPECTED_OUTPUTS = authority_gate.EXPECTED_OUTPUTS
EXPECTED_TEMPLATES = authority_gate.EXPECTED_TEMPLATES
ADMM_STEPS = authority_gate.ADMM_STEPS
EXPECTED_QP_CALLS = authority_gate.EXPECTED_QP_CALLS
MESH_CACHE_SIZE = authority_gate.MESH_CACHE_SIZE
PRELOAD_MODULE = authority_gate.PRELOAD_MODULE
TOTAL_WORKERS = 80
WORKERS_PER_GPU = 40
TOTAL_CHUNKS = 80
MINIMUM_SPEEDUP_VS_FASTER_AUTHORITY_A = 1.50
MAXIMUM_TOTAL_CPU_FRACTION_OF_60 = 0.90
MAXIMUM_LANE_CPU_FRACTION_OF_30 = 0.95
MAXIMUM_GPU_MEMORY_MIB = 75 * 1024
TIMED_ZERO_MISS_FIELDS = authority_gate.TIMED_ZERO_MISS_FIELDS
AUTHORITY_ROOT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/"
    "grasp_worker_hot_steady_p40_dual_p20_aba/job62495_r1"
)
AUTHORITY_REPORT = AUTHORITY_ROOT / "report.json"
# Filled only after the A/B/A authority has atomically published report.json.
EXPECTED_AUTHORITY_REPORT_SHA256 = (
    "45a6191fcf9abb45640e4a136d1192373e03eda518a3ccf9a0c1127049d23304"
)
EXPECTED_AUTHORITY_A1_TREE_SHA256 = (
    "8805d6ac037b4d87bd4abbdabcf87c32a6075beb26e9676580d5b307dc7cd7b8"
)
EXPECTED_AUTHORITY_A2_TREE_SHA256 = (
    "8805d6ac037b4d87bd4abbdabcf87c32a6075beb26e9676580d5b307dc7cd7b8"
)
AUTHORITY_A1_ROOT = AUTHORITY_ROOT / "single_before/timed"
AUTHORITY_A2_ROOT = AUTHORITY_ROOT / "single_after/timed"
SAFE_OUTPUT_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_worker_hot_steady_dual_p40"
)
RUNTIME_LAUNCHER = (
    REPOSITORY / "tools/accel_lab/run_grasp_worker_hot_steady_dual_p40_gate.sh"
)


class GateError(RuntimeError):
    """The authority, allocation, scientific or freshness contract failed."""


@dataclass(frozen=True)
class DualP40Task:
    gpu_id: int
    chunk_ordinal: int
    scene_key: tuple[str, ...]
    refs: tuple[Any, ...]
    expected_paths: tuple[str, ...]
    warm_config: dict[str, Any]
    timed_config: dict[str, Any]
    sidecar_path: str
    release_timeout_seconds: float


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


def _npy_tree_sha256(root: Path) -> tuple[str, int]:
    entries = {}
    if not root.is_dir():
        return _sha256_bytes(b"{}"), 0
    for path in sorted(root.rglob("*.npy")):
        if path.is_symlink() or not path.is_file():
            raise GateError(f"authority output is not a regular NPY: {path}")
        relative = path.relative_to(root).as_posix()
        entries[relative] = {
            "bytes": int(path.stat().st_size),
            "sha256": _sha256_file(path),
        }
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return _sha256_bytes(payload), len(entries)


def validate_fresh_lab_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    allowed = SAFE_OUTPUT_PARENT.resolve()
    if resolved == allowed or allowed not in resolved.parents:
        raise GateError(f"artifact root must be a fresh child of {allowed}")
    if resolved.exists() or resolved.is_symlink():
        raise GateError(f"refusing to reuse artifact root: {resolved}")
    return resolved


def canonical_chunks(inventory: base.SceneInventory | None = None):
    inventory = inventory or base.load_real_inventory()
    chunks = base.balanced_chunks(inventory.refs, TOTAL_CHUNKS)
    if tuple(ref for chunk in chunks for ref in chunk) != inventory.refs:
        raise GateError("80-way chunking changed canonical record order")
    if Counter(map(len, chunks)) != Counter({5: 10, 4: 70}):
        raise GateError("330/80 chunk sizes are not 10x5 + 70x4")
    return chunks


def chunk_plan_report(
    inventory: base.SceneInventory | None = None,
) -> dict[str, Any]:
    inventory = inventory or base.load_real_inventory()
    chunks = canonical_chunks(inventory)
    lane_ordinals = (tuple(range(0, 80, 2)), tuple(range(1, 80, 2)))
    lanes = []
    for gpu_id, ordinals in enumerate(lane_ordinals):
        refs = tuple(ref for ordinal in ordinals for ref in chunks[ordinal])
        paths = tuple(ref.logical_path for ref in refs)
        lanes.append(
            {
                "gpu_id": gpu_id,
                "workers": len(ordinals),
                "tasks": len(ordinals),
                "chunk_ordinals": list(ordinals),
                "records": len(refs),
                "path_order_sha256": _path_order_sha256(paths),
                "nc_mix": {
                    str(nc): count
                    for nc, count in sorted(
                        Counter(inventory.nc_by_path[path] for path in paths).items()
                    )
                },
            }
        )
    flattened = tuple(
        ordinal for ordinals in lane_ordinals for ordinal in ordinals
    )
    return {
        "records": len(inventory.refs),
        "templates": len(inventory.template_names),
        "chunks": len(chunks),
        "chunk_size_histogram": {
            str(size): count
            for size, count in sorted(Counter(map(len, chunks)).items())
        },
        "workers": TOTAL_WORKERS,
        "workers_per_gpu": WORKERS_PER_GPU,
        "lanes": lanes,
        "canonical_input_order_sha256": _path_order_sha256(
            ref.logical_path for ref in inventory.refs
        ),
        "passed": bool(
            len(inventory.refs) == EXPECTED_INPUTS
            and len(inventory.template_names) == EXPECTED_TEMPLATES
            and len(chunks) == TOTAL_CHUNKS
            and len(flattened) == TOTAL_CHUNKS
            and set(flattened) == set(range(TOTAL_CHUNKS))
            and [lane["records"] for lane in lanes] == [165, 165]
            and [lane["workers"] for lane in lanes] == [40, 40]
        ),
    }


def authority_report_gate() -> dict[str, Any]:
    if "PENDING_" in EXPECTED_AUTHORITY_REPORT_SHA256:
        raise GateError("authority SHA lock has not been finalized")
    if not AUTHORITY_REPORT.is_file() or AUTHORITY_REPORT.is_symlink():
        raise GateError(f"completed authority report is absent: {AUTHORITY_REPORT}")
    report_sha = _sha256_file(AUTHORITY_REPORT)
    if report_sha != EXPECTED_AUTHORITY_REPORT_SHA256:
        raise GateError(
            f"authority report SHA changed: {report_sha} != "
            f"{EXPECTED_AUTHORITY_REPORT_SHA256}"
        )
    value = json.loads(AUTHORITY_REPORT.read_text(encoding="utf-8"))
    if value.get("passed") is not True:
        raise GateError("p40/p20/p40 authority report did not pass")
    a1_tree, a1_count = _npy_tree_sha256(AUTHORITY_A1_ROOT)
    a2_tree, a2_count = _npy_tree_sha256(AUTHORITY_A2_ROOT)
    if a1_tree != EXPECTED_AUTHORITY_A1_TREE_SHA256:
        raise GateError("authority A1 output tree SHA changed")
    if a2_tree != EXPECTED_AUTHORITY_A2_TREE_SHA256:
        raise GateError("authority A2 output tree SHA changed")
    if a1_count != EXPECTED_OUTPUTS or a2_count != EXPECTED_OUTPUTS:
        raise GateError("authority A1/A2 do not each contain 101 NPY outputs")
    comparisons = value.get("scientific_output_comparisons", {})
    if not comparisons.get(
        "single_before_timed_vs_single_after_timed", {}
    ).get("exact"):
        raise GateError("authority A1/A2 timed trees are not recursively exact")
    a1_wall = float(value["modes"]["single_before"]["timed_wall_seconds"])
    a2_wall = float(value["modes"]["single_after"]["timed_wall_seconds"])
    a_drift = abs(a1_wall - a2_wall) / min(a1_wall, a2_wall)
    if a_drift > 0.10:
        raise GateError(f"authority A bracket drift exceeds 10%: {a_drift}")
    return {
        "passed": True,
        "report": str(AUTHORITY_REPORT),
        "report_sha256": report_sha,
        "a1_tree_sha256": a1_tree,
        "a2_tree_sha256": a2_tree,
        "a1_npy_count": a1_count,
        "a2_npy_count": a2_count,
        "a1_wall_seconds": a1_wall,
        "a2_wall_seconds": a2_wall,
        "a_drift_fraction": a_drift,
        "faster_a_wall_seconds": min(a1_wall, a2_wall),
    }


def static_report() -> dict[str, Any]:
    authority = authority_report_gate()
    plan = chunk_plan_report()
    return {
        "schema": "dexonomy-real330-hot-steady-dual-p40-static-v1",
        "authorized_now": False,
        "authority": authority,
        "chunk_plan": plan,
        "allocation": {
            "job_id": EXPECTED_JOB_ID,
            "node": EXPECTED_NODE,
            "gpu_uuids": list(EXPECTED_GPU_UUIDS),
            "gpus": 2,
            "cpus": EXPECTED_CPUS,
            "memory": EXPECTED_MEMORY_TRES,
        },
        "candidate": {
            "workers": TOTAL_WORKERS,
            "workers_per_gpu": WORKERS_PER_GPU,
            "same_real_records": EXPECTED_INPUTS,
            "canonical_chunks": TOTAL_CHUNKS,
            "admm_steps": ADMM_STEPS,
            "early_stopping": False,
            "minimum_speedup_vs_faster_authority_a": (
                MINIMUM_SPEEDUP_VS_FASTER_AUTHORITY_A
            ),
            "maximum_total_cpu_fraction_of_60": MAXIMUM_TOTAL_CPU_FRACTION_OF_60,
            "maximum_lane_cpu_fraction_of_30": MAXIMUM_LANE_CPU_FRACTION_OF_30,
            "maximum_gpu_memory_mib": MAXIMUM_GPU_MEMORY_MIB,
            "timed_zero_miss_fields": list(TIMED_ZERO_MISS_FIELDS),
            "recursive_raw_exact_vs_both_authority_a_runs": True,
        },
        "resource_projection": {
            "historical_p40_gpu_peak_mib_per_card": 53421.3125,
            "projected_host_worker_rss_gib": 80 * 1.60,
            "allocated_host_memory_gib": 500,
            "interpretation": (
                "Each card retains the already-observed p40 footprint; 80 outer "
                "workers project to about 128 GiB host RSS, below 500 GiB."
            ),
        },
        "launcher": str(RUNTIME_LAUNCHER),
        "passed": bool(authority["passed"] and plan["passed"]),
    }


def _worker_initializer(*args) -> None:
    """Delegate the already-audited CUDA-clean initializer unchanged."""

    authority_gate._worker_initializer(*args)


class _DualP40PoolGroup:
    def __init__(
        self,
        *,
        context: Any,
        expected_uuids: Sequence[str],
        cpu_sets: Sequence[Sequence[int]],
        expected_namespace: Mapping[str, str | None],
        startup_root: Path,
        timeout_seconds: float,
    ) -> None:
        self.context = context
        self.expected_uuids = tuple(expected_uuids)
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
        if len(self.cpu_sets) != 2 or any(len(lane) != 30 for lane in self.cpu_sets):
            raise GateError("dual p40 requires two disjoint 30-CPU lanes")
        if set(self.cpu_sets[0]).intersection(self.cpu_sets[1]):
            raise GateError("dual p40 CPU lanes overlap")
        self._build()

    def _build(self) -> None:
        queues = []
        events = []
        lanes = []
        constructors = []
        started = time.perf_counter()
        try:
            for gpu_id in (0, 1):
                ready_queue = self.context.Queue()
                release_event = self.context.Event()
                lane_started = time.perf_counter()
                pool = self.context.Pool(
                    processes=WORKERS_PER_GPU,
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
                        self.cpu_sets[gpu_id],
                        30,
                        self.timeout_seconds,
                    ),
                )
                constructors.append(time.perf_counter() - lane_started)
                queues.append(ready_queue)
                events.append(release_event)
                self.pools.append(pool)
            for ready_queue in queues:
                records = []
                for _ in range(WORKERS_PER_GPU):
                    try:
                        records.append(ready_queue.get(timeout=self.timeout_seconds))
                    except queue.Empty as error:
                        raise TimeoutError(
                            f"only {len(records)}/40 lane workers became ready"
                        ) from error
                lanes.append(records)
            all_records = [row for lane in lanes for row in lane]
            pids = {int(row["pid"]) for row in all_records}
            server_pids = {
                int(row["forkserver_attestation"]["server_pid"])
                for row in all_records
                if isinstance(row.get("forkserver_attestation"), Mapping)
            }
            lane_reports = []
            for gpu_id, records in enumerate(lanes):
                checks = {
                    "forty_records": len(records) == WORKERS_PER_GPU,
                    "forty_unique_pids": len({int(row["pid"]) for row in records})
                    == WORKERS_PER_GPU,
                    "all_passed": all(row.get("passed") is True for row in records),
                    "gpu_uuid_exact": all(
                        row.get("logical_device") == gpu_id
                        and authority_gate._normal_uuid(row.get("gpu_uuid"))
                        == authority_gate._normal_uuid(self.expected_uuids[gpu_id])
                        for row in records
                    ),
                    "cpu_affinity_exact": all(
                        row.get("cpu_affinity") == sorted(self.cpu_sets[gpu_id])
                        for row in records
                    ),
                }
                lane_reports.append(
                    {
                        "gpu_id": gpu_id,
                        "constructor_seconds": constructors[gpu_id],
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
                "eighty_unique_workers": len(all_records) == TOTAL_WORKERS
                and len(pids) == TOTAL_WORKERS,
                "both_lanes_passed": all(lane["passed"] for lane in lane_reports),
                "one_cuda_clean_forkserver": len(server_pids) == 1
                and not server_pids.intersection(pids),
                "one_source_hash_set": len(source_sets) == 1,
            }
            self.startup_report = {
                "schema_version": 1,
                "workers": TOTAL_WORKERS,
                "workers_per_gpu": WORKERS_PER_GPU,
                "all_ready_seconds": time.perf_counter() - started,
                "worker_pids": sorted(pids),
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
                raise GateError(f"dual-p40 startup failed: {checks}")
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

    def dispatch(self, tasks_by_lane: Sequence[Sequence[DualP40Task]]):
        if len(tasks_by_lane) != 2 or any(
            len(tasks) != WORKERS_PER_GPU for tasks in tasks_by_lane
        ):
            raise GateError("each GPU lane must dispatch exactly 40 tasks")
        return [
            pool.map_async(_hot_worker, tasks, chunksize=1)
            for pool, tasks in zip(self.pools, tasks_by_lane)
        ]

    def _wait_rows(self, ipc_queue: Any, phase: str) -> list[dict[str, Any]]:
        rows = []
        for _ in range(TOTAL_WORKERS):
            try:
                rows.append(ipc_queue.get(timeout=self.timeout_seconds))
            except queue.Empty as error:
                raise TimeoutError(
                    f"only {len(rows)}/80 workers reached {phase} barrier"
                ) from error
        startup_pids = set(self.startup_report["worker_pids"])
        checks = {
            "eighty_rows": len(rows) == TOTAL_WORKERS,
            "same_eighty_pids": {int(row["pid"]) for row in rows} == startup_pids,
            "all_eighty_chunks": {int(row["chunk_ordinal"]) for row in rows}
            == set(range(TOTAL_CHUNKS)),
        }
        if phase == "warm":
            checks["all_warm_passed"] = all(
                row.get("passed") is True for row in rows
            )
        if not all(checks.values()):
            raise GateError(f"{phase} barrier identity failed: {checks}")
        return sorted(rows, key=lambda row: int(row["chunk_ordinal"]))

    def wait_warm(self) -> list[dict[str, Any]]:
        return self._wait_rows(self.warm_ready_queue, "warm")

    def wait_timed_done(self) -> list[dict[str, Any]]:
        return self._wait_rows(self.timed_done_queue, "timed")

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
        for pool in self.pools:
            try:
                pool.join()
            except BaseException:
                pass
        self._close_ipc()


def _hot_worker(task: DualP40Task) -> dict[str, Any]:
    """Warm and time one 4/5-record chunk in the same persistent process."""

    from dexonomy.op import gen_grasp_admm as grasp
    import torch

    pid = os.getpid()
    warm_row = {
        "pid": pid,
        "gpu_id": task.gpu_id,
        "chunk_ordinal": task.chunk_ordinal,
        "passed": False,
    }
    final = dict(warm_row)
    warm_delta: dict[str, Any] = {}
    warm_error = None
    try:
        if (
            authority_gate._WORKER_INIT_ERROR is not None
            or authority_gate._WORKER_GPU_ID != task.gpu_id
        ):
            raise GateError(
                "worker initialization mismatch: "
                f"{authority_gate._WORKER_INIT_ERROR or authority_gate._WORKER_GPU_ID}"
            )
        if grasp._ISOLATED_WORKER_GPU_ID != task.gpu_id:
            raise GateError("production worker lost its isolated GPU pin")
        actual_uuid = str(torch.cuda.get_device_properties(task.gpu_id).uuid)
        if authority_gate._normal_uuid(actual_uuid) != authority_gate._normal_uuid(
            authority_gate._WORKER_EXPECTED_UUID
        ):
            raise GateError("worker physical GPU UUID changed")
        if len(task.refs) not in (4, 5):
            raise GateError("worker did not receive one canonical 4/5-record chunk")

        def make_chunk(config: dict[str, Any]):
            return grasp.SceneTaskChunk(
                task.scene_key,
                task.chunk_ordinal,
                tuple((ref, config, task.gpu_id) for ref in task.refs),
            )

        runtime = grasp.mesh_query_runtime()
        before = authority_gate._runtime_snapshot(runtime)
        usage_before = resource.getrusage(resource.RUSAGE_SELF)
        started = time.perf_counter()
        warm_results = grasp._isolated_scene_chunk_worker(
            make_chunk(task.warm_config)
        )
        torch.cuda.synchronize(task.gpu_id)
        warm_wall = time.perf_counter() - started
        usage_after = resource.getrusage(resource.RUSAGE_SELF)
        warm_delta = authority_gate._runtime_delta(
            before, authority_gate._runtime_snapshot(runtime)
        )
        if tuple(warm_results) != task.expected_paths:
            raise GateError("warm pass changed logical path order")
        counts = warm_delta["counts"]
        local_fill = bool(
            int(counts.get("cache_miss", 0)) == 1
            and int(counts.get("wp_mesh_build_count", 0)) == 1
            and int(counts.get("mujoco_model_cache_miss_count", 0)) == 1
            and int(counts.get("qp_cuda_graph_cache_miss_count", 0)) > 0
        )
        if not local_fill:
            raise GateError(f"worker did not prove real warm cache fills: {counts}")
        warm_row.update(
            {
                "passed": True,
                "record_count": len(warm_results),
                "path_order_sha256": _path_order_sha256(task.expected_paths),
                "warm_wall_seconds": warm_wall,
                "warm_cpu_seconds": authority_gate._rusage_cpu_seconds(usage_after)
                - authority_gate._rusage_cpu_seconds(usage_before),
                "warm_runtime_delta": warm_delta,
            }
        )
    except BaseException as error:
        warm_error = f"{type(error).__name__}: {error}"
        warm_row.update({"error": warm_error, "traceback": traceback.format_exc()})
    authority_gate._WORKER_WARM_READY_QUEUE.put(warm_row)
    if warm_error is not None:
        final.update(
            {"phase": "warm", "error": warm_error, "warm_runtime_delta": warm_delta}
        )
        base._write_json_fresh(Path(task.sidecar_path), final)
        return final
    if not authority_gate._WORKER_TIMED_RELEASE_EVENT.wait(
        timeout=float(task.release_timeout_seconds)
    ):
        final.update(
            {
                "phase": "timed_barrier",
                "error": "parent did not release timed barrier",
            }
        )
        base._write_json_fresh(Path(task.sidecar_path), final)
        return final

    runtime = grasp.mesh_query_runtime()
    before = authority_gate._runtime_snapshot(runtime)
    usage_before = resource.getrusage(resource.RUSAGE_SELF)
    io_before = authority_gate._proc_io()
    started = time.perf_counter()
    timed_error = None
    timed_results: list[str] = []
    try:
        timed_results = grasp._isolated_scene_chunk_worker(
            grasp.SceneTaskChunk(
                task.scene_key,
                task.chunk_ordinal,
                tuple((ref, task.timed_config, task.gpu_id) for ref in task.refs),
            )
        )
        torch.cuda.synchronize(task.gpu_id)
        if tuple(timed_results) != task.expected_paths:
            raise GateError("timed pass changed logical path order")
    except BaseException as error:
        timed_error = f"{type(error).__name__}: {error}"
    ended_counter = time.perf_counter()
    ended_monotonic = time.monotonic()
    timed_wall = ended_counter - started
    usage_after = resource.getrusage(resource.RUSAGE_SELF)
    io_after = authority_gate._proc_io()
    authority_gate._WORKER_TIMED_DONE_QUEUE.put(
        {
            "pid": pid,
            "gpu_id": task.gpu_id,
            "chunk_ordinal": task.chunk_ordinal,
            "passed": timed_error is None,
            "error": timed_error,
            "ended_monotonic": ended_monotonic,
            "timed_scientific_wall_seconds": timed_wall,
        }
    )
    timed_delta = authority_gate._runtime_delta(
        before, authority_gate._runtime_snapshot(runtime)
    )
    counts = timed_delta["counts"]
    zero_misses = {
        field: int(counts.get(field, 0)) == 0 for field in TIMED_ZERO_MISS_FIELDS
    }
    local_hits = bool(
        int(counts.get("cache_hit", 0)) == len(task.refs)
        and int(counts.get("mujoco_model_cache_hit_count", 0)) == len(task.refs)
        and int(counts.get("qp_cuda_graph_cache_hit_count", 0)) > 0
    )
    final.update(
        {
            "passed": timed_error is None and all(zero_misses.values()) and local_hits,
            "phase": "timed",
            "error": timed_error,
            "record_count": len(timed_results),
            "gpu_id": task.gpu_id,
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "warm_runtime_delta": warm_delta,
            "timed_runtime_delta": timed_delta,
            "timed_zero_miss_checks": zero_misses,
            "timed_local_hit_gate": local_hits,
            "timed_wall_seconds": timed_wall,
            "timed_cpu_seconds": authority_gate._rusage_cpu_seconds(usage_after)
            - authority_gate._rusage_cpu_seconds(usage_before),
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


def aggregate_worker_reports(
    reports: Sequence[Mapping[str, Any]], timed_wall: float
) -> dict[str, Any]:
    warm_deltas = [row.get("warm_runtime_delta", {}) for row in reports]
    timed_deltas = [row.get("timed_runtime_delta", {}) for row in reports]
    warm_counts = _sum_maps(warm_deltas, "counts")
    timed_counts = _sum_maps(timed_deltas, "counts")
    zero_misses = {
        field: int(timed_counts.get(field, 0)) for field in TIMED_ZERO_MISS_FIELDS
    }
    by_gpu: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in reports:
        by_gpu[int(row["gpu_id"])].append(row)
    per_gpu = {}
    for gpu_id in (0, 1):
        rows = by_gpu[gpu_id]
        cpu_seconds = sum(float(row["timed_cpu_seconds"]) for row in rows)
        per_gpu[str(gpu_id)] = {
            "workers": len(rows),
            "records": sum(int(row["record_count"]) for row in rows),
            "timed_cpu_seconds": cpu_seconds,
            "cpu_fraction_of_30_cpu_lane": cpu_seconds / (timed_wall * 30),
        }
    total_cpu = sum(float(row["timed_cpu_seconds"]) for row in reports)
    total_cpu_fraction = total_cpu / (timed_wall * EXPECTED_CPUS)
    checks = {
        "eighty_reports_and_pids": len(reports) == TOTAL_WORKERS
        and len({int(row["pid"]) for row in reports}) == TOTAL_WORKERS,
        "all_chunks_once": {int(row["chunk_ordinal"]) for row in reports}
        == set(range(TOTAL_CHUNKS)),
        "forty_workers_per_gpu": [len(by_gpu[gpu]) for gpu in (0, 1)] == [40, 40],
        "exactly_165_records_per_gpu": [
            per_gpu[str(gpu)]["records"] for gpu in (0, 1)
        ]
        == [165, 165],
        "all_workers_passed": all(row.get("passed") is True for row in reports),
        "warm_330_inputs_33000_qp": int(
            warm_counts.get("input_wall_logical_count", 0)
        )
        == EXPECTED_INPUTS
        and int(warm_counts.get("qp_call_count", 0)) == EXPECTED_QP_CALLS,
        "warm_80_mesh_mujoco_fills": int(warm_counts.get("cache_miss", 0))
        == TOTAL_WORKERS
        and int(warm_counts.get("wp_mesh_build_count", 0)) == TOTAL_WORKERS
        and int(warm_counts.get("mujoco_model_cache_miss_count", 0))
        == TOTAL_WORKERS,
        "warm_single_and_batch2_graph_capture": int(
            warm_counts.get("qp_cuda_graph_cache_miss_count", 0)
        )
        > 0
        and int(warm_counts.get("qp_batch2_graph_cache_miss_count", 0)) > 0,
        "timed_330_inputs_33000_qp_101_outputs": int(
            timed_counts.get("input_wall_logical_count", 0)
        )
        == EXPECTED_INPUTS
        and int(timed_counts.get("qp_call_count", 0)) == EXPECTED_QP_CALLS
        and int(timed_counts.get("successful_grasp_count", 0)) == EXPECTED_OUTPUTS,
        "timed_330_mesh_mujoco_hits": int(timed_counts.get("cache_hit", 0))
        == EXPECTED_INPUTS
        and int(timed_counts.get("mujoco_model_cache_hit_count", 0))
        == EXPECTED_INPUTS,
        "timed_single_and_batch2_graph_replay": int(
            timed_counts.get("qp_cuda_graph_cache_hit_count", 0)
        )
        > 0
        and int(timed_counts.get("qp_batch2_graph_cache_hit_count", 0)) > 0,
        "timed_graph_mesh_mujoco_misses_zero": all(
            value == 0 for value in zero_misses.values()
        ),
        "total_cpu_below_90pct_of_60": total_cpu_fraction
        <= MAXIMUM_TOTAL_CPU_FRACTION_OF_60,
        "each_lane_cpu_below_95pct_of_30": all(
            per_gpu[str(gpu)]["cpu_fraction_of_30_cpu_lane"]
            <= MAXIMUM_LANE_CPU_FRACTION_OF_30
            for gpu in (0, 1)
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "warm_counts": {name: int(value) for name, value in warm_counts.items()},
        "timed_counts": {name: int(value) for name, value in timed_counts.items()},
        "timed_zero_miss_counts": zero_misses,
        "timed_cpu_seconds": total_cpu,
        "timed_cpu_fraction_of_60": total_cpu_fraction,
        "effective_cpu_cores": total_cpu / timed_wall,
        "per_gpu": per_gpu,
        "maximum_worker_rss_kib": max(int(row["maximum_rss_kib"]) for row in reports),
    }


def _normalize_config(config: Mapping[str, Any], output_root: Path) -> str:
    prefix = str(output_root.resolve())

    def normalize(value: Any, key: str | None = None) -> Any:
        if key in {"n_worker", "gpus", "process_per_gpu"}:
            return "<NODE_TOPOLOGY>"
        if isinstance(value, Mapping):
            return {name: normalize(item, name) for name, item in sorted(value.items())}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, str) and value.startswith(prefix):
            return "<OUTPUT_ROOT>" + value[len(prefix) :]
        return value

    payload = json.dumps(normalize(config), sort_keys=True, separators=(",", ":")).encode()
    return _sha256_bytes(payload)


def _make_config(output_root: Path) -> dict[str, Any]:
    from tools.accel_lab import grasp_worker_saturation_aba as config_authority

    _cfg, config = config_authority._mode_config(
        base.PROFILE_CONFIG,
        base.LOGICAL_INPUT_ROOT,
        base.PACKED_MANIFEST,
        output_root,
        base.load_real_inventory().scene_key,
        TOTAL_WORKERS,
        MESH_CACHE_SIZE,
    )
    config["n_worker"] = TOTAL_WORKERS
    grasp = config["op"]["grasp"]
    grasp["gpus"] = [0, 1]
    grasp["process_per_gpu"] = WORKERS_PER_GPU
    grasp["step"] = ADMM_STEPS
    grasp["runtime_metrics_dir"] = str((output_root / "runtime_metrics").resolve())
    audit = json.loads(json.dumps(config))
    audit["op"]["grasp"]["gpus"] = [0]
    config_authority._production_profile_gate(
        audit, base.PACKED_MANIFEST, MESH_CACHE_SIZE
    )
    return config


def _make_tasks(
    warm_config: dict[str, Any],
    timed_config: dict[str, Any],
    sidecar_root: Path,
    timeout_seconds: float,
) -> tuple[tuple[DualP40Task, ...], tuple[DualP40Task, ...]]:
    inventory = base.load_real_inventory()
    chunks = canonical_chunks(inventory)
    lanes = []
    for gpu_id, ordinals in (
        (0, tuple(range(0, 80, 2))),
        (1, tuple(range(1, 80, 2))),
    ):
        tasks = []
        for ordinal in ordinals:
            refs = chunks[ordinal]
            tasks.append(
                DualP40Task(
                    gpu_id=gpu_id,
                    chunk_ordinal=ordinal,
                    scene_key=inventory.scene_key,
                    refs=refs,
                    expected_paths=tuple(
                        base.logical_input_path(str(base.LOGICAL_INPUT_ROOT), ref)
                        for ref in refs
                    ),
                    warm_config=warm_config,
                    timed_config=timed_config,
                    sidecar_path=str(
                        sidecar_root / f"worker-chunk-{ordinal:02d}.json"
                    ),
                    release_timeout_seconds=float(timeout_seconds),
                )
            )
        lanes.append(tuple(tasks))
    return lanes[0], lanes[1]


def _runtime_environment_gate() -> dict[str, Any]:
    return authority_gate._runtime_environment_gate(EXPECTED_GPU_UUIDS)


def run_runtime(args: argparse.Namespace) -> int:
    artifact_root = validate_fresh_lab_root(args.artifact_root)
    static = static_report()
    environment = _runtime_environment_gate()
    cuda_probe = base._cuda_client_probe(EXPECTED_GPU_UUIDS)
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
    warm_config = _make_config(warm_root)
    timed_config = _make_config(timed_root)
    config_hashes = {
        "warm": _normalize_config(warm_config, warm_root),
        "timed": _normalize_config(timed_config, timed_root),
    }
    if len(set(config_hashes.values())) != 1:
        raise GateError("warm/timed scientific configs differ")

    allocated = tuple(environment["allocated_cpu_ids"])
    cpu_sets = base.partition_cpu_sibling_groups(
        allocated, base._system_cpu_topology(allocated)
    )
    mp.set_forkserver_preload([PRELOAD_MODULE])
    context = mp.get_context("forkserver")
    group = _DualP40PoolGroup(
        context=context,
        expected_uuids=EXPECTED_GPU_UUIDS,
        cpu_sets=cpu_sets,
        expected_namespace=base._namespace_snapshot(),
        startup_root=artifact_root / "startup",
        timeout_seconds=float(args.timeout),
    )
    tasks = _make_tasks(warm_config, timed_config, sidecar_root, args.timeout)

    from tools.accel_lab import grasp_worker_saturation_aba as metrics_authority

    samplers = [metrics_authority._NvmlSampler(uuid) for uuid in EXPECTED_GPU_UUIDS]
    gpu_reports = []
    try:
        warm_started = time.perf_counter()
        async_results = group.dispatch(tasks)
        warm_rows = group.wait_warm()
        warm_wall = time.perf_counter() - warm_started
        for sampler in samplers:
            sampler.start()
        timed_start = time.monotonic()
        group.timed_release_event.set()
        timed_done = group.wait_timed_done()
        timed_end = max(float(row["ended_monotonic"]) for row in timed_done)
        timed_wall = timed_end - timed_start
        if timed_wall <= 0:
            raise GateError("timed worker endpoint predates parent release")
        for sampler in samplers:
            raw = sampler.finish()
            gpu_reports.append(
                authority_gate._timed_nvml_window_report(
                    sampler, raw, timed_start, timed_end
                )
            )
        worker_reports = []
        for result in async_results:
            worker_reports.extend(result.get(timeout=float(args.timeout)))
        group.close()
    except BaseException:
        for sampler in samplers[len(gpu_reports) :]:
            try:
                sampler.finish()
            except BaseException:
                pass
        group.terminate()
        raise

    aggregate = aggregate_worker_reports(worker_reports, timed_wall)
    gpu_sampling = all(
        not row["errors"]
        and int(row["sample_count"]) >= 10
        and row["gpu_util_percent"]["max"] is not None
        for row in gpu_reports
    )
    memory_gate = all(
        float(row["memory_used_mib"]["max"]) <= MAXIMUM_GPU_MEMORY_MIB
        for row in gpu_reports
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
    raw_exact = all(value["exact"] for value in comparisons.values())
    authority = static["authority"]
    speedup = float(authority["faster_a_wall_seconds"]) / timed_wall
    performance = {
        "authority_a1_seconds": authority["a1_wall_seconds"],
        "authority_a2_seconds": authority["a2_wall_seconds"],
        "authority_a_drift_fraction": authority["a_drift_fraction"],
        "candidate_dual_p40_seconds": timed_wall,
        "candidate_records_per_second": EXPECTED_INPUTS / timed_wall,
        "conservative_speedup_vs_faster_authority_a": speedup,
        "two_gpu_scaling_efficiency": speedup / 2.0,
        "minimum_speedup": MINIMUM_SPEEDUP_VS_FASTER_AUTHORITY_A,
        "speedup_gate": speedup >= MINIMUM_SPEEDUP_VS_FASTER_AUTHORITY_A,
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
    gates = {
        "startup_valid": group.startup_report["passed"] is True,
        "worker_runtime_and_cpu_valid": aggregate["passed"],
        "gpu_sampling_timed_only": gpu_sampling,
        "gpu_memory_below_75_gib_each": memory_gate,
        "recursive_raw_exact_vs_a1_and_a2": raw_exact,
        "speedup_at_least_1_50x": performance["speedup_gate"],
        "inputs_templates_sources_authorities_immutable": immutable,
    }
    report = {
        "schema": "dexonomy-real330-hot-steady-dual-p40-v1",
        "passed": all(gates.values()),
        "artifact_root": str(artifact_root),
        "static_gate": static,
        "environment": environment,
        "cuda_probe": cuda_probe,
        "config_hashes": config_hashes,
        "cpu_sets": [list(lane) for lane in cpu_sets],
        "startup": group.startup_report,
        "warm_cache_fill_wall_seconds": warm_wall,
        "warm_rows": warm_rows,
        "timed_endpoint_rows": timed_done,
        "timed_wall_seconds": timed_wall,
        "worker_aggregate": aggregate,
        "gpus": {str(gpu): value for gpu, value in enumerate(gpu_reports)},
        "scientific_output_comparisons": comparisons,
        "performance": performance,
        "immutability": {
            "before": immutable_before,
            "after": immutable_after,
            "passed": immutable,
        },
        "gates": gates,
    }
    base._write_json_fresh(artifact_root / "report.json", report)
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "artifact_root": str(artifact_root),
                "timed_seconds": timed_wall,
                "records_per_second": EXPECTED_INPUTS / timed_wall,
                "speedup": speedup,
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
