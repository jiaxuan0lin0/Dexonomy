#!/usr/bin/env python3
"""B-only real Sharpa p40 gate for the CUDA-clean forkserver bootstrap.

The scientific workload is the unchanged optimized 330-record packed scene:
33 templates, the official NC mix, 100 ADMM steps per input, and therefore
33,000 QP calls.  The only candidate change is process bootstrap:

* a fresh forkserver preloads the already-audited CPU dependency set;
* the server is single-threaded and has imported neither Dexonomy nor Warp and
  has not initialized Torch CUDA;
* each of 40 children independently imports Dexonomy/Warp, joins the private
  CUDA-MPS namespace, pins logical GPU 0, validates the physical H100 UUID,
  and resets its own mutable MuJoCo/mesh/CUDA-graph state;
* the parent waits for all 40 readiness records before releasing any real task.

The candidate output is compared byte-for-byte and recursively at zero
tolerance against the completed spawn-p40 artifact from job 62495.178.  That
reference used the same production source/config/input bytes and completed all
330 inputs/33,000 QPs, although late spawn startup let only 37 of 40 workers
claim a chunk.  Its measured endpoint and maximum real chunk time provide the
baseline/startup decomposition without spending another five-minute spawn run.

This file is lab-only.  It does not edit production, templates, inputs, the
reference tree, or an existing report, and it never falls back after a real
task has begun.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import queue
import resource
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

PRELOAD_MODULE = "tools.accel_lab.grasp_worker_safe_preload"
WORKERS = 40
INPUTS = 330
ADMM_STEPS = 100
EXPECTED_QP_CALLS = INPUTS * ADMM_STEPS
GPU_ID = 0
ALLOWED_OUTPUT_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_forkserver_real_p40"
)
DEFAULT_REFERENCE_ROOT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_worker_saturation/"
    "job62495_p24_p40_p24_packed_r1"
)
DEFAULT_R2_ROOT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_forkserver_real_p40/"
    "job62495_real330_p40_r2"
)
EXPECTED_REFERENCE_SOURCE_SHA256 = (
    "5b10689e7e69921e0348c718f0be864808408003c2d7000f19cbb3a4bb040433"
)
EXPECTED_TEMPLATE_SHA256 = (
    "b97430e020c81c57c1d5e95bc24329575eef845b9092f9c999a7857dfb1ceeeb"
)
EXPECTED_CONFIG_SHA256 = (
    "7cfbbeeaad5c1d665f41c4683a1093bb90cdbddb86779e4303218d4ad096ae67"
)

_WORKER_INITIALIZED = False
_WORKER_INIT_ERROR: str | None = None
_WORKER_EXPECTED_UUID: str | None = None
_LAB_SCENE_TASK_CHUNK_TYPE = None


def _normal_uuid(value: object) -> str:
    return str(value).strip().lower().removeprefix("gpu-")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _proc_io() -> dict[str, int]:
    result: dict[str, int] = {}
    try:
        for line in Path("/proc/self/io").read_text().splitlines():
            name, value = line.split(":", 1)
            result[name.strip()] = int(value.strip())
    except (OSError, ValueError):
        pass
    return result


def _write_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _namespace_snapshot() -> dict[str, str | None]:
    return {
        name: os.environ.get(name)
        for name in (
            "CUDA_VISIBLE_DEVICES",
            "GPU_DEVICE_ORDINAL",
            "CUDA_MPS_PIPE_DIRECTORY",
            "CUDA_MPS_LOG_DIRECTORY",
            "SLURM_JOB_ID",
            "SLURM_STEP_ID",
        )
    }


def _exact_quotient_remainder_scene_chunks(
    scene_units,
    *,
    cfg_dict: dict,
    gpu_ids: tuple[int, ...],
    process_per_gpu: int,
    gpu_loads: list[int],
    test_target_tasks_per_worker: int = 0,
):
    """Split the bounded real scene into exactly 40 canonical nonempty chunks.

    Production intentionally uses one global ceil-derived ``split_size``.  For
    330 records and a target of 40 that gives size 9 and therefore 37 chunks.
    This lab-only assignment instead uses quotient/remainder sizes: ten leading
    chunks of 9 followed by thirty chunks of 8.  Concatenating the chunks is
    exactly the original canonical scene sequence.
    """

    scenes = tuple(scene_units)
    gpu_ids = tuple(int(value) for value in gpu_ids)
    if len(scenes) != 1 or len(gpu_ids) != 1 or len(gpu_loads) != 1:
        raise ValueError("bounded r3 gate requires one scene on one GPU")
    if int(process_per_gpu) != WORKERS or int(test_target_tasks_per_worker) != 1:
        raise ValueError("bounded r3 gate requires p40 and one task per worker")
    if _LAB_SCENE_TASK_CHUNK_TYPE is None:
        raise RuntimeError("lab SceneTaskChunk type was not installed")
    scene = scenes[0]
    sources = tuple(scene.input_sources)
    if len(sources) != INPUTS:
        raise ValueError(f"bounded r3 gate requires exactly {INPUTS} records")
    quotient, remainder = divmod(len(sources), WORKERS)
    if quotient < 1:
        raise ValueError("exact chunk target would create empty chunks")
    sizes = tuple(
        quotient + (1 if index < remainder else 0)
        for index in range(WORKERS)
    )
    if sizes != (9,) * 10 + (8,) * 30 or sum(sizes) != len(sources):
        raise RuntimeError(f"unexpected quotient/remainder layout: {sizes}")

    gpu_id = gpu_ids[0]
    chunks = []
    offset = 0
    for ordinal, size in enumerate(sizes):
        selected = sources[offset : offset + size]
        if len(selected) != size:
            raise RuntimeError("quotient/remainder slice was truncated")
        params = tuple((source, cfg_dict, gpu_id) for source in selected)
        chunks.append(
            _LAB_SCENE_TASK_CHUNK_TYPE(scene.scene_key, ordinal, params)
        )
        offset += size
    flattened = tuple(param[0] for chunk in chunks for param in chunk.params)
    if offset != len(sources) or flattened != sources:
        raise RuntimeError("exact chunks changed canonical source order")
    if any(not chunk.params for chunk in chunks):
        raise RuntimeError("exact chunker produced an empty chunk")
    gpu_loads[0] += len(sources)
    return (tuple(chunks),)


def _real_worker_initializer(
    ready_queue,
    release_event,
    expected_uuid: str,
    expected_namespace: dict[str, str | None],
    release_timeout_seconds: float,
) -> None:
    """Initialize one real CUDA worker without triggering Pool respawn loops."""

    global _WORKER_INITIALIZED, _WORKER_INIT_ERROR, _WORKER_EXPECTED_UUID
    pid = os.getpid()
    started = time.perf_counter()
    io_before = _proc_io()
    report: dict[str, Any] = {
        "schema_version": 1,
        "pid": pid,
        "namespace": _namespace_snapshot(),
        "namespace_exact": _namespace_snapshot() == expected_namespace,
    }
    try:
        preload = sys.modules.get(PRELOAD_MODULE)
        if preload is None:
            raise RuntimeError("worker did not inherit the safe preload attestation")
        attestation = dict(preload.ATTESTATION)
        report["forkserver_attestation"] = attestation
        if int(attestation.get("server_pid", -1)) == pid:
            raise RuntimeError("worker PID unexpectedly equals forkserver PID")
        if attestation.get("thread_count") != 1:
            raise RuntimeError("forkserver was not single-threaded")
        if attestation.get("torch_cuda_initialized") is not False:
            raise RuntimeError("forkserver initialized Torch CUDA")
        if attestation.get("warp_imported") is not False:
            raise RuntimeError("forkserver imported Warp")
        if attestation.get("dexonomy_imported") is not False:
            raise RuntimeError("forkserver imported Dexonomy")
        if attestation.get("namespace_environment") != expected_namespace:
            raise RuntimeError("forkserver MPS/Slurm namespace changed")

        import torch

        report["torch_cuda_initialized_before_dexonomy"] = (
            torch.cuda.is_initialized()
        )
        if torch.cuda.is_initialized():
            raise RuntimeError("worker inherited initialized Torch CUDA")

        import_started = time.perf_counter()
        from dexonomy.op import gen_grasp_admm as grasp

        report["dexonomy_warp_import_seconds"] = time.perf_counter() - import_started
        report["warp_imported_in_worker"] = "warp" in sys.modules
        if not report["warp_imported_in_worker"]:
            raise RuntimeError("real grasp worker did not import Warp")

        cuda_started = time.perf_counter()
        grasp.init_worker(GPU_ID, True)
        report["cuda_worker_init_seconds"] = time.perf_counter() - cuda_started
        if not torch.cuda.is_initialized():
            raise RuntimeError("real worker did not initialize Torch CUDA")
        if torch.cuda.device_count() != 1 or torch.cuda.current_device() != GPU_ID:
            raise RuntimeError(
                "real worker does not see exactly allocation-local logical GPU 0"
            )
        props = torch.cuda.get_device_properties(GPU_ID)
        actual_uuid = str(props.uuid)
        if _normal_uuid(actual_uuid) != _normal_uuid(expected_uuid):
            raise RuntimeError(f"worker UUID mismatch: {actual_uuid} != {expected_uuid}")
        if grasp._ISOLATED_WORKER_GPU_ID != GPU_ID:
            raise RuntimeError("production worker GPU pin did not persist")
        if grasp._MUJOCO_MODEL_CACHE:
            raise RuntimeError("worker MuJoCo cache was not empty after reset")
        mesh_runtime = grasp.mesh_query_runtime()
        if mesh_runtime.cache or mesh_runtime.counts or mesh_runtime.timings:
            raise RuntimeError("worker mesh runtime was not empty after reset")

        usage = resource.getrusage(resource.RUSAGE_SELF)
        io_after = _proc_io()
        report.update(
            {
                "passed": True,
                "ready_seconds": time.perf_counter() - started,
                "logical_device": int(torch.cuda.current_device()),
                "device_count": int(torch.cuda.device_count()),
                "gpu_name": props.name,
                "gpu_uuid": actual_uuid,
                "torch_cuda_initialized_after_worker_init": (
                    torch.cuda.is_initialized()
                ),
                "isolated_worker_gpu_id": grasp._ISOLATED_WORKER_GPU_ID,
                "mujoco_cache_empty": not bool(grasp._MUJOCO_MODEL_CACHE),
                "mesh_cache_empty": not bool(mesh_runtime.cache),
                "max_rss_kib": int(usage.ru_maxrss),
                "major_page_faults": int(usage.ru_majflt),
                "minor_page_faults": int(usage.ru_minflt),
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
                    "dexonomy/util/warp_util.py": _sha256_file(
                        REPOSITORY / "dexonomy/util/warp_util.py"
                    ),
                    "tools/accel_lab/grasp_worker_safe_preload.py": _sha256_file(
                        REPOSITORY
                        / "tools/accel_lab/grasp_worker_safe_preload.py"
                    ),
                    "tools/accel_lab/grasp_forkserver_real_p40_gate.py": (
                        _sha256_file(Path(__file__).resolve())
                    ),
                },
            }
        )
        _WORKER_INITIALIZED = True
        _WORKER_INIT_ERROR = None
        _WORKER_EXPECTED_UUID = expected_uuid
    except BaseException as error:
        _WORKER_INITIALIZED = False
        _WORKER_INIT_ERROR = f"{type(error).__name__}: {error}"
        report.update(
            {
                "passed": False,
                "ready_seconds": time.perf_counter() - started,
                "error": _WORKER_INIT_ERROR,
                "traceback": traceback.format_exc(),
            }
        )
    # Never raise from a Pool initializer: multiprocessing would continuously
    # replace it and recreate the import storm.  The parent validates all 40
    # records and terminates the pool before dispatch on any failure.
    ready_queue.put(report)
    if not release_event.wait(timeout=float(release_timeout_seconds)):
        _WORKER_INITIALIZED = False
        _WORKER_INIT_ERROR = "parent did not release the startup barrier"


def _real_instrumented_scene_worker(chunk):
    """Execute the unchanged production worker after the readiness barrier."""

    if not _WORKER_INITIALIZED or _WORKER_INIT_ERROR is not None:
        raise RuntimeError(
            "forkserver worker was not safely initialized: "
            f"{_WORKER_INIT_ERROR or 'unknown state'}"
        )
    import torch
    from dexonomy.op import gen_grasp_admm as grasp

    if grasp._ISOLATED_WORKER_GPU_ID != GPU_ID:
        raise RuntimeError("worker lost its isolated GPU pin")
    actual_uuid = str(torch.cuda.get_device_properties(GPU_ID).uuid)
    if _normal_uuid(actual_uuid) != _normal_uuid(_WORKER_EXPECTED_UUID):
        raise RuntimeError("worker UUID changed after startup barrier")

    cfg_dict = chunk.params[0][1]
    cpu_root = Path(str(cfg_dict["save_dir"])) / "cpu_metrics"
    before = resource.getrusage(resource.RUSAGE_SELF)
    started = time.perf_counter()
    error_text = None
    returned_count = None
    try:
        returned = grasp._isolated_scene_chunk_worker(chunk)
        returned_count = len(returned)
        return returned
    except BaseException as error:
        error_text = f"{type(error).__name__}: {error}"
        raise
    finally:
        wall = time.perf_counter() - started
        after = resource.getrusage(resource.RUSAGE_SELF)
        _write_json_atomic(
            cpu_root / f"worker-{os.getpid()}.json",
            {
                "schema_version": 1,
                "pid": os.getpid(),
                "scene_key": list(chunk.scene_key),
                "chunk_ordinal": int(chunk.chunk_ordinal),
                "chunk_input_count": len(chunk.params),
                "returned_count": returned_count,
                "error": error_text,
                "task_wall_seconds": wall,
                "task_cpu_seconds": float(
                    after.ru_utime
                    + after.ru_stime
                    - before.ru_utime
                    - before.ru_stime
                ),
                "process_cpu_seconds_at_entry": float(
                    before.ru_utime + before.ru_stime
                ),
                "process_cpu_seconds_at_sidecar": float(
                    after.ru_utime + after.ru_stime
                ),
                "maximum_rss_kib": int(after.ru_maxrss),
            },
        )


class _ReadyForkserverPoolFactory:
    """Return a Pool only after all real CUDA workers pass startup audit."""

    def __init__(
        self,
        *,
        context,
        expected_uuid: str,
        expected_namespace: dict[str, str | None],
        startup_root: Path,
        timeout_seconds: float,
    ) -> None:
        self.context = context
        self.expected_uuid = expected_uuid
        self.expected_namespace = expected_namespace
        self.startup_root = startup_root
        self.timeout_seconds = float(timeout_seconds)
        self.report: dict[str, Any] | None = None
        self.call_count = 0

    def __call__(self, *, processes: int):
        self.call_count += 1
        if self.call_count != 1:
            raise RuntimeError("B-only one-GPU gate expects exactly one pool")
        if int(processes) != WORKERS:
            raise RuntimeError(f"forkserver gate requires {WORKERS} workers")
        ready_queue = self.context.Queue()
        release_event = self.context.Event()
        pool = None
        started = time.perf_counter()
        records = []
        try:
            pool = self.context.Pool(
                processes=processes,
                initializer=_real_worker_initializer,
                initargs=(
                    ready_queue,
                    release_event,
                    self.expected_uuid,
                    self.expected_namespace,
                    self.timeout_seconds,
                ),
            )
            constructor_seconds = time.perf_counter() - started
            for _ in range(processes):
                try:
                    records.append(ready_queue.get(timeout=self.timeout_seconds))
                except queue.Empty as error:
                    raise TimeoutError(
                        f"only {len(records)}/{processes} workers became ready"
                    ) from error
            all_ready_seconds = time.perf_counter() - started
            pids = {int(record["pid"]) for record in records}
            server_pids = {
                int(record["forkserver_attestation"]["server_pid"])
                for record in records
                if isinstance(record.get("forkserver_attestation"), dict)
            }
            source_sets = {
                json.dumps(record.get("source_hashes"), sort_keys=True)
                for record in records
            }
            checks = {
                "all_40_records": len(records) == WORKERS,
                "all_40_unique_worker_pids": len(pids) == WORKERS,
                "all_workers_passed": all(
                    record.get("passed") is True for record in records
                ),
                "one_distinct_forkserver": len(server_pids) == 1
                and not bool(server_pids.intersection(pids)),
                "one_source_hash_set": len(source_sets) == 1,
                "namespace_exact": all(
                    record.get("namespace_exact") is True for record in records
                ),
                "all_same_uuid": all(
                    _normal_uuid(record.get("gpu_uuid"))
                    == _normal_uuid(self.expected_uuid)
                    for record in records
                ),
                "all_logical_gpu_zero": all(
                    record.get("device_count") == 1
                    and record.get("logical_device") == 0
                    for record in records
                ),
                "server_cuda_warp_dexonomy_clean": all(
                    record.get("forkserver_attestation", {}).get(
                        "torch_cuda_initialized"
                    )
                    is False
                    and record.get("forkserver_attestation", {}).get(
                        "warp_imported"
                    )
                    is False
                    and record.get("forkserver_attestation", {}).get(
                        "dexonomy_imported"
                    )
                    is False
                    for record in records
                ),
            }
            self.report = {
                "schema_version": 1,
                "pool_constructor_seconds": constructor_seconds,
                "all_workers_ready_seconds": all_ready_seconds,
                "checks": checks,
                "passed": all(checks.values()),
                "worker_pid_count": len(pids),
                "worker_pids": sorted(pids),
                "forkserver_pids": sorted(server_pids),
                "worker_ready_seconds": {
                    "min": min(float(r["ready_seconds"]) for r in records),
                    "mean": statistics.fmean(
                        float(r["ready_seconds"]) for r in records
                    ),
                    "max": max(float(r["ready_seconds"]) for r in records),
                },
                "records": sorted(records, key=lambda item: int(item["pid"])),
            }
            self.startup_root.mkdir(parents=True, exist_ok=False)
            for record in records:
                _write_json_atomic(
                    self.startup_root / f"worker-{record['pid']}.json", record
                )
            _write_json_atomic(self.startup_root / "summary.json", self.report)
            if not self.report["passed"]:
                failures = [
                    record.get("error")
                    for record in records
                    if record.get("passed") is not True
                ]
                raise RuntimeError(
                    f"forkserver readiness gate failed: {checks}; {failures[:3]}"
                )
            release_event.set()
            return pool
        except BaseException:
            release_event.set()
            if pool is not None:
                pool.terminate()
                pool.join()
            raise
        finally:
            ready_queue.close()
            ready_queue.join_thread()


def _fresh_root(path: Path) -> Path:
    root = path.expanduser().resolve()
    allowed = ALLOWED_OUTPUT_PARENT.resolve()
    if root == allowed or allowed not in root.parents:
        raise ValueError(f"artifact root must be a fresh child of {allowed}")
    if root.exists() or root.is_symlink():
        raise FileExistsError(f"refusing to overwrite artifact root: {root}")
    allowed.mkdir(parents=True, exist_ok=True)
    root.mkdir()
    return root


def _reference_gate(reference_root: Path, baseline) -> dict[str, Any]:
    report_path = reference_root / "report.json"
    run_path = reference_root / "b40_run.json"
    output_root = reference_root / "b40"
    if not report_path.is_file() or not run_path.is_file() or not output_root.is_dir():
        raise FileNotFoundError("completed spawn-p40 reference is incomplete")
    report = json.loads(report_path.read_text())
    run = json.loads(run_path.read_text())
    source = baseline._directory_snapshot(REPOSITORY / "dexonomy", "*.py")
    templates = baseline._directory_snapshot(
        REPOSITORY / "assets/hand/sharpa/init_tmpl", "*.npy"
    )
    reference_npy = baseline._directory_snapshot(output_root, "*.npy")
    counts = run.get("runtime_metrics", {}).get("counts", {})
    checks = {
        "reference_job_and_step": report.get("environment", {}).get("job_id")
        == "62495"
        and report.get("environment", {}).get("step_id") == "178",
        "reference_workers_40": run.get("workers") == WORKERS,
        "reference_inputs_330": run.get("result_count") == INPUTS
        and run.get("path_log", {}).get("passed") is True
        and counts.get("input_wall_logical_count") == INPUTS,
        "reference_qp_calls_33000": counts.get("qp_call_count")
        == EXPECTED_QP_CALLS,
        "reference_success_count_101": counts.get("successful_grasp_count")
        == 101,
        "reference_npy_count_101": reference_npy.get("file_count") == 101,
        "reference_scientific_exact_vs_spawn_bracket": report.get("gates", {}).get(
            "all_npy_and_values_exact"
        )
        is True,
        "current_production_source_matches_reference": source.get("sha256")
        == EXPECTED_REFERENCE_SOURCE_SHA256,
        "current_templates_match_reference": templates.get("sha256")
        == EXPECTED_TEMPLATE_SHA256
        and templates.get("file_count") == 33,
        "reference_config_hash": report.get("normalized_config_sha256")
        == EXPECTED_CONFIG_SHA256,
    }
    compute_max = float(run["cpu_worker_sidecars"]["task_wall_seconds"]["max"])
    endpoint = float(run["wall_seconds"])
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "report_path": str(report_path.resolve()),
        "run_path": str(run_path.resolve()),
        "output_root": str(output_root.resolve()),
        "report_sha256": _sha256_file(report_path),
        "run_sha256": _sha256_file(run_path),
        "npy_snapshot": reference_npy,
        "production_source_snapshot": source,
        "template_snapshot": templates,
        "endpoint_wall_seconds": endpoint,
        "maximum_real_chunk_seconds": compute_max,
        "startup_and_noncritical_residual_seconds": endpoint - compute_max,
        "worker_pid_count_that_claimed_chunks": run.get(
            "cpu_worker_sidecars", {}
        ).get("unique_worker_pid_count"),
        "run": run,
        "report_performance": report.get("performance"),
    }


def _assignment_audit(inventory, cfg_dict: dict, grasp, baseline) -> dict[str, Any]:
    """Prove both the r2 ceil contract and the r3 exact-40 contract."""

    global _LAB_SCENE_TASK_CHUNK_TYPE
    _LAB_SCENE_TASK_CHUNK_TYPE = grasp.SceneTaskChunk
    scene = grasp.SceneInputUnit(inventory.scene_key, inventory.refs)

    old_loads = [0]
    old_assignments = grasp._assign_scene_units_to_gpus(
        (scene,),
        cfg_dict=cfg_dict,
        gpu_ids=(GPU_ID,),
        process_per_gpu=WORKERS,
        gpu_loads=old_loads,
        test_target_tasks_per_worker=1,
    )
    old_chunks = old_assignments[0]
    old_sizes = tuple(len(chunk.params) for chunk in old_chunks)
    old_flat = tuple(param[0] for chunk in old_chunks for param in chunk.params)

    new_loads = [0]
    new_assignments = _exact_quotient_remainder_scene_chunks(
        (scene,),
        cfg_dict=cfg_dict,
        gpu_ids=(GPU_ID,),
        process_per_gpu=WORKERS,
        gpu_loads=new_loads,
        test_target_tasks_per_worker=1,
    )
    new_chunks = new_assignments[0]
    new_sizes = tuple(len(chunk.params) for chunk in new_chunks)
    new_flat = tuple(param[0] for chunk in new_chunks for param in chunk.params)
    relative_paths = tuple(ref.logical_path for ref in new_flat)
    logical_paths = tuple(
        baseline.logical_input_path(str(Path(cfg_dict["init_dir"])), ref)
        for ref in new_flat
    )
    raw_sha, nc_mix = baseline._read_selected_raw(new_flat)
    checks = {
        "r2_ceil_contract_is_37_chunks": len(old_chunks) == 37,
        "r2_size_histogram_is_36x9_plus_1x6": old_sizes == (9,) * 36 + (6,),
        "r2_union_and_order_exact": old_flat == inventory.refs,
        "r2_gpu_load_exact": old_loads == [INPUTS],
        "r3_exactly_40_nonempty_chunks": len(new_chunks) == WORKERS
        and all(new_sizes),
        "r3_sizes_are_10x9_plus_30x8": new_sizes == (9,) * 10 + (8,) * 30,
        "r3_chunk_ordinals_exact": tuple(
            int(chunk.chunk_ordinal) for chunk in new_chunks
        )
        == tuple(range(WORKERS)),
        "r3_scene_keys_exact": all(
            tuple(chunk.scene_key) == inventory.scene_key for chunk in new_chunks
        ),
        "r3_union_and_canonical_order_exact": new_flat == inventory.refs,
        "r3_relative_path_order_exact": relative_paths == inventory.relative_paths,
        "r3_logical_path_order_exact": logical_paths == inventory.logical_paths,
        "r3_path_set_exact": set(relative_paths) == set(inventory.relative_paths)
        and len(set(relative_paths)) == INPUTS,
        "r3_raw_input_hashes_exact": dict(sorted(raw_sha.items()))
        == inventory.raw_sha256,
        "r3_nc_distribution_exact": dict(sorted(nc_mix.items()))
        == inventory.nc_mix,
        "r3_gpu_load_exact": new_loads == [INPUTS],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "r2": {
            "chunk_count": len(old_chunks),
            "chunk_sizes": list(old_sizes),
            "size_histogram": {
                str(size): old_sizes.count(size) for size in sorted(set(old_sizes))
            },
            "canonical_relative_order_sha256": baseline._order_sha256(
                tuple(ref.logical_path for ref in old_flat)
            ),
        },
        "r3": {
            "chunk_count": len(new_chunks),
            "chunk_sizes": list(new_sizes),
            "size_histogram": {
                str(size): new_sizes.count(size) for size in sorted(set(new_sizes))
            },
            "canonical_relative_order_sha256": baseline._order_sha256(
                relative_paths
            ),
            "official_nc_mix": {
                str(key): value for key, value in sorted(nc_mix.items())
            },
        },
    }


def _r2_scientific_rejudgment(
    r2_root: Path, assignment_audit: dict[str, Any]
) -> dict[str, Any]:
    report_path = r2_root / "report.json"
    run_path = r2_root / "b40_forkserver_run.json"
    if not report_path.is_file() or not run_path.is_file():
        return {"available": False, "passed": False, "root": str(r2_root)}
    report = json.loads(report_path.read_text())
    run = json.loads(run_path.read_text())
    counts = run.get("runtime_metrics", {}).get("counts", {})
    checks = {
        "raw_and_recursive_outputs_exact": report.get(
            "scientific_output_comparison", {}
        ).get("exact")
        is True,
        "all_330_inputs": run.get("result_count") == INPUTS
        and run.get("path_log", {}).get("passed") is True
        and counts.get("input_wall_logical_count") == INPUTS,
        "all_33000_qp_calls": counts.get("qp_call_count") == EXPECTED_QP_CALLS,
        "successful_outputs_101": counts.get("successful_grasp_count") == 101,
        "forkserver_40_ready": report.get("forkserver_startup", {}).get(
            "worker_pid_count"
        )
        == WORKERS
        and report.get("forkserver_startup", {}).get("passed") is True,
        "observed_sidecars_match_deterministic_chunk_count": run.get(
            "cpu_worker_sidecars", {}
        ).get("unique_worker_pid_count")
        == 37
        and run.get("cpu_worker_sidecars", {}).get("worker_file_count") == 37,
        "production_chunker_contract_proves_37": assignment_audit.get(
            "checks", {}
        ).get("r2_ceil_contract_is_37_chunks")
        is True
        and assignment_audit.get("checks", {}).get(
            "r2_size_histogram_is_36x9_plus_1x6"
        )
        is True,
        "inputs_templates_sources_immutable": all(
            report.get("scientific_checks", {}).get(key) is True
            for key in (
                "packed_inputs_immutable",
                "packed_manifest_immutable",
                "templates_33_immutable",
                "production_sources_immutable",
                "reference_artifacts_immutable",
            )
        ),
    }
    return {
        "available": True,
        "passed": all(checks.values()),
        "scientific_rejudgment": (
            "pass_exact; 37 sidecars are the deterministic ceil-split chunker "
            "contract (ceil(330/40)=9, ceil(330/9)=37), not a worker startup "
            "or runtime completeness failure"
        ),
        "checks": checks,
        "old_report_decision": report.get("decision"),
        "corrected_scientific_decision": "pass_exact_deterministic_37_chunks",
        "real_endpoint_speedup_vs_spawn_p40": report.get("performance", {}).get(
            "real_endpoint_speedup_vs_spawn_p40"
        ),
        "report_path": str(report_path.resolve()),
        "report_sha256": _sha256_file(report_path),
        "run_path": str(run_path.resolve()),
        "run_sha256": _sha256_file(run_path),
    }


def _static_gate() -> dict[str, object]:
    production = (REPOSITORY / "dexonomy/op/gen_grasp_admm.py").read_text()
    preload = (REPOSITORY / "tools/accel_lab/grasp_worker_safe_preload.py").read_text()
    checks = {
        "scene_pool_has_factory_seam": "pool_factory=mp.Pool" in production,
        "production_worker_entry_retained": (
            "def _isolated_scene_chunk_worker" in production
        ),
        "production_ceil_chunker_contract_retained": (
            "split_size = max(1, (total_records + target_tasks - 1) // target_tasks)"
            in production
        ),
        "lab_exact40_uses_stable_quotient_remainder": (
            "quotient, remainder = divmod(len(sources), WORKERS)"
            in Path(__file__).read_text()
        ),
        "safe_preload_forbids_dexonomy_warp": (
            'if "warp" in sys.modules' in preload
            and 'name.startswith("dexonomy")' in preload
        ),
        "fixed_real_scope": WORKERS == 40
        and INPUTS == 330
        and EXPECTED_QP_CALLS == 33000,
    }
    return {"passed": all(checks.values()), "checks": checks}


def run(args: argparse.Namespace) -> dict[str, object]:
    if args.workers != WORKERS:
        raise ValueError("this bounded gate fixes workers=40")
    artifact_root = _fresh_root(args.artifact_root)

    # Parent-only imports.  Forkserver itself is a fresh interpreter and
    # receives only PRELOAD_MODULE; worker import of this main stays stdlib-only.
    from omegaconf import OmegaConf
    from tools.accel_lab import grasp_worker_saturation_aba as baseline
    from dexonomy.op import gen_grasp_admm as grasp

    static = _static_gate()
    if not static["passed"]:
        raise RuntimeError(f"static forkserver gate failed: {static}")
    environment = baseline._slurm_and_mps_gate(
        str(args.expected_job_id), int(args.expected_cpus)
    )
    cuda_probe = baseline._cuda_client_probe(args.expected_gpu_uuid)
    expected_namespace = _namespace_snapshot()

    reference_root = args.reference_root.expanduser().resolve()
    reference = _reference_gate(reference_root, baseline)
    if not reference["passed"]:
        raise RuntimeError(f"spawn-p40 reference gate failed: {reference['checks']}")
    reference_npy_before = reference["npy_snapshot"]

    logical_input_root = args.logical_input_root.expanduser().resolve()
    packed_manifest = args.packed_input_manifest.expanduser().resolve()
    profile = args.profile_config.expanduser().resolve()
    inventory, packed_identity = baseline._packed_inventory(
        packed_manifest, logical_input_root
    )
    input_before = baseline._selected_input_snapshot(inventory)
    manifest_before = baseline._manifest_snapshot(packed_manifest)
    if not input_before["matches_selection"]:
        raise RuntimeError("selected packed input bytes changed during inventory")
    # ``packed_identity`` describes the complete packed dataset (21,120
    # records here), not the one canonical scene selected above.  Prove the
    # bounded 330-record workload from both independent views of that selected
    # scene instead.
    if (
        input_before.get("record_count") != INPUTS
        or len(inventory.refs) != INPUTS
    ):
        raise RuntimeError("packed inventory is not the complete 330-input scene")

    label = "b40_forkserver"
    output_root = artifact_root / label
    cfg, cfg_dict = baseline._mode_config(
        profile,
        logical_input_root,
        packed_manifest,
        output_root,
        inventory.scene_key,
        WORKERS,
        args.mesh_cache_size,
    )
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    config_hash = baseline._normalized_config_sha256(cfg_dict, output_root)
    profile_gate = baseline._production_profile_gate(
        cfg_dict, packed_manifest, args.mesh_cache_size
    )
    if config_hash != EXPECTED_CONFIG_SHA256:
        raise RuntimeError(
            f"candidate config differs from reference: {config_hash}"
        )
    assignment_audit = _assignment_audit(inventory, cfg_dict, grasp, baseline)
    if not assignment_audit["passed"]:
        raise RuntimeError(
            f"exact-40 assignment audit failed: {assignment_audit['checks']}"
        )
    r2_rejudgment = _r2_scientific_rejudgment(
        args.r2_root.expanduser().resolve(), assignment_audit
    )
    if not r2_rejudgment["passed"]:
        raise RuntimeError(f"r2 scientific rejudgment failed: {r2_rejudgment}")

    template_before = baseline._directory_snapshot(
        REPOSITORY / "assets/hand/sharpa/init_tmpl", "*.npy"
    )
    source_before = baseline._directory_snapshot(REPOSITORY / "dexonomy", "*.py")
    if template_before["sha256"] != EXPECTED_TEMPLATE_SHA256:
        raise RuntimeError("template snapshot changed before candidate")
    if source_before["sha256"] != EXPECTED_REFERENCE_SOURCE_SHA256:
        raise RuntimeError("production source snapshot changed before candidate")

    mp.set_forkserver_preload([PRELOAD_MODULE])
    context = mp.get_context("forkserver")
    factory = _ReadyForkserverPoolFactory(
        context=context,
        expected_uuid=args.expected_gpu_uuid,
        expected_namespace=expected_namespace,
        startup_root=artifact_root / "startup_metrics",
        timeout_seconds=args.startup_timeout,
    )
    actual_scene_pools = grasp._run_scene_local_gpu_pools
    actual_assignment = grasp._assign_scene_units_to_gpus

    def candidate_scene_pools(*pool_args, **pool_kwargs):
        # baseline._run_mode injects its spawn-sidecar worker; replace only that
        # lab callback and the pool factory.  The production task body remains
        # _isolated_scene_chunk_worker inside our audited wrapper.
        pool_kwargs["worker_fn"] = _real_instrumented_scene_worker
        pool_kwargs["pool_factory"] = factory
        return actual_scene_pools(*pool_args, **pool_kwargs)

    grasp._run_scene_local_gpu_pools = candidate_scene_pools
    grasp._assign_scene_units_to_gpus = _exact_quotient_remainder_scene_chunks
    try:
        candidate_run = baseline._run_mode(
            label,
            WORKERS,
            grasp,
            cfg,
            cfg_dict,
            output_root,
            inventory.logical_paths,
            args.expected_gpu_uuid,
            int(args.expected_cpus),
        )
    finally:
        grasp._run_scene_local_gpu_pools = actual_scene_pools
        grasp._assign_scene_units_to_gpus = actual_assignment
    if factory.report is None or factory.call_count != 1:
        raise RuntimeError("forkserver startup report was not produced exactly once")

    comparison = baseline._compare_scientific_outputs(
        reference_root / "b40", output_root
    )
    input_after = baseline._selected_input_snapshot(inventory)
    manifest_after = baseline._manifest_snapshot(packed_manifest)
    template_after = baseline._directory_snapshot(
        REPOSITORY / "assets/hand/sharpa/init_tmpl", "*.npy"
    )
    source_after = baseline._directory_snapshot(REPOSITORY / "dexonomy", "*.py")
    reference_npy_after = baseline._directory_snapshot(
        reference_root / "b40", "*.npy"
    )

    counts = candidate_run.get("runtime_metrics", {}).get("counts", {})
    sidecars = candidate_run.get("cpu_worker_sidecars", {})
    candidate_compute_max = float(sidecars["task_wall_seconds"]["max"])
    candidate_wall = float(candidate_run["wall_seconds"])
    reference_wall = float(reference["endpoint_wall_seconds"])
    reference_compute_max = float(reference["maximum_real_chunk_seconds"])
    reference_performance = reference["report_performance"]
    old_a_walls = [float(value) for value in reference_performance["a_wall_seconds"]]
    performance = {
        "reference_spawn_p40_wall_seconds": reference_wall,
        "reference_spawn_p40_maximum_real_chunk_seconds": reference_compute_max,
        "reference_spawn_p40_startup_and_noncritical_residual_seconds": float(
            reference["startup_and_noncritical_residual_seconds"]
        ),
        "candidate_forkserver_all_40_ready_seconds": float(
            factory.report["all_workers_ready_seconds"]
        ),
        "candidate_forkserver_wall_seconds": candidate_wall,
        "candidate_maximum_real_chunk_seconds": candidate_compute_max,
        "candidate_startup_and_noncritical_residual_seconds": (
            candidate_wall - candidate_compute_max
        ),
        "real_endpoint_speedup_vs_spawn_p40": reference_wall / candidate_wall,
        "startup_residual_speedup_vs_spawn_p40": (
            float(reference["startup_and_noncritical_residual_seconds"])
            / (candidate_wall - candidate_compute_max)
        ),
        "candidate_speedup_vs_old_p24_a_before": old_a_walls[0] / candidate_wall,
        "candidate_speedup_vs_old_p24_a_after": old_a_walls[1] / candidate_wall,
        "candidate_speedup_vs_faster_old_p24_bracket": min(old_a_walls)
        / candidate_wall,
        "candidate_compute_ratio_vs_spawn_p40": reference_compute_max
        / candidate_compute_max,
        "old_p24_bracket_seconds": old_a_walls,
        "interpretation": (
            "actual endpoint includes forkserver preload, all-40 CUDA readiness, "
            "330 real inputs, output writes, pool close/join, and teardown; max "
            "chunk is used only to separate startup/noncritical residual"
        ),
    }
    scientific_checks = {
        "exact_40_assignment_audit": assignment_audit["passed"] is True,
        "r2_scientifically_rejudged_exact": r2_rejudgment["passed"] is True,
        "forkserver_startup_gate": factory.report["passed"] is True,
        "all_40_workers_claimed_real_chunks": sidecars.get(
            "unique_worker_pid_count"
        )
        == WORKERS
        and sidecars.get("worker_file_count") == WORKERS,
        "all_330_inputs_accounted": candidate_run.get("result_count") == INPUTS
        and candidate_run.get("path_log", {}).get("passed") is True
        and counts.get("input_wall_logical_count") == INPUTS,
        "all_33000_qp_calls": counts.get("qp_call_count") == EXPECTED_QP_CALLS,
        "successful_grasp_count_matches_reference": counts.get(
            "successful_grasp_count"
        )
        == 101,
        "candidate_runtime_gate": candidate_run.get("runtime_worker_gate") is True
        and candidate_run.get("input_accounting_gate") is True,
        "raw_and_recursive_outputs_exact": comparison.get("exact") is True,
        "packed_inputs_immutable": input_before == input_after,
        "packed_manifest_immutable": manifest_before == manifest_after,
        "templates_33_immutable": template_before == template_after
        and template_after.get("file_count") == 33,
        "production_sources_immutable": source_before == source_after,
        "reference_artifacts_immutable": reference_npy_before
        == reference_npy_after,
        "candidate_config_matches_reference": config_hash
        == EXPECTED_CONFIG_SHA256,
        "gpu_and_mps_parent_gate": cuda_probe.get("device_count") == 1
        and cuda_probe.get("current_device") == 0,
    }
    performance_checks = {
        "candidate_faster_than_spawn_p40_by_2_percent": performance[
            "real_endpoint_speedup_vs_spawn_p40"
        ]
        >= 1.02,
        "candidate_faster_than_both_old_p24_brackets": performance[
            "candidate_speedup_vs_faster_old_p24_bracket"
        ]
        >= 1.02,
        "candidate_compute_not_regressed_20_percent": performance[
            "candidate_compute_ratio_vs_spawn_p40"
        ]
        >= (1.0 / 1.2),
    }
    exact_passed = all(scientific_checks.values())
    performance_passed = all(performance_checks.values())
    if exact_passed and performance_passed:
        decision = "go_worth_replacing_spawn_bootstrap_exact40_lab_chunks"
    elif exact_passed:
        decision = "retain_spawn_no_real_endpoint_gain"
    else:
        decision = "stop_scientific_or_runtime_failure"
    report = {
        "schema_version": 1,
        "kind": "dexonomy_grasp_forkserver_real_p40_exact40_r3_gate",
        "decision": decision,
        "passed": exact_passed,
        "performance_passed": performance_passed,
        "static_gate": static,
        "environment": environment,
        "cuda_client_probe": cuda_probe,
        "forkserver_startup": factory.report,
        "assignment_audit": assignment_audit,
        "r2_scientific_rejudgment": r2_rejudgment,
        "reference": reference,
        "packed_input": packed_identity,
        "profile_gate": profile_gate,
        "normalized_config_sha256": config_hash,
        "candidate_run": candidate_run,
        "scientific_output_comparison": comparison,
        "scientific_checks": scientific_checks,
        "performance": performance,
        "performance_checks": performance_checks,
        "snapshots": {
            "input_before": input_before,
            "input_after": input_after,
            "manifest_before": manifest_before,
            "manifest_after": manifest_after,
            "template_before": template_before,
            "template_after": template_after,
            "source_before": source_before,
            "source_after": source_after,
            "reference_npy_before": reference_npy_before,
            "reference_npy_after": reference_npy_after,
        },
        "scope": {
            "real_inputs": INPUTS,
            "templates": 33,
            "admm_steps_per_input": ADMM_STEPS,
            "expected_qp_calls": EXPECTED_QP_CALLS,
            "outer_workers": WORKERS,
            "lab_chunk_count": WORKERS,
            "lab_chunk_sizes": [9] * 10 + [8] * 30,
            "production_chunker_modified": False,
            "lab_parent_assignment_injection_only": True,
            "production_modified": False,
            "templates_modified": False,
            "reference_modified": False,
            "existing_reports_overwritten": False,
        },
    }
    _write_json_atomic(artifact_root / "report.json", report)
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logical_input_root", type=Path)
    parser.add_argument("packed_input_manifest", type=Path)
    parser.add_argument("profile_config", type=Path)
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument(
        "--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT
    )
    parser.add_argument("--r2-root", type=Path, default=DEFAULT_R2_ROOT)
    parser.add_argument("--expected-gpu-uuid", required=True)
    parser.add_argument("--expected-job-id", default="62495")
    parser.add_argument("--expected-cpus", type=int, default=60)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--mesh-cache-size", type=int, default=32)
    parser.add_argument("--startup-timeout", type=float, default=600.0)
    parser.add_argument("--static-only", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.static_only:
        print(json.dumps(_static_gate(), indent=2, sort_keys=True))
        return
    report = run(args)
    print(
        json.dumps(
            {
                "decision": report["decision"],
                "passed": report["passed"],
                "performance_passed": report["performance_passed"],
                "performance": report["performance"],
                "report": str(args.artifact_root.expanduser().resolve() / "report.json"),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
