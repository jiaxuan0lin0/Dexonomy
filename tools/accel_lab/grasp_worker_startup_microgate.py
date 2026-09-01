#!/usr/bin/env python3
"""CPU-only gate for safe, faster Sharpa grasp-worker startup.

The production CUDA path must use fresh worker processes because Torch, Warp,
MuJoCo models, mesh caches, and CUDA graphs are process-local.  The current
``spawn`` path also makes every worker repeat thousands of imports from the
shared filesystem.  This lab compares four cumulative bootstrap strategies:

``spawn_full_entry``
    Emulate the current ``dexonomy.main`` import, including every operation.
``spawn_lazy_grasp``
    Keep spawn, but import only the grasp operation in the child.
``forkserver_full_entry``
    Safely preload large CPU dependencies once, then retain the full entry.
``forkserver_lazy_grasp``
    Combine the safe preload with the lazy grasp entry.

No mode initializes Torch CUDA.  In forkserver modes the server imports
``grasp_worker_safe_preload`` only; Dexonomy and Warp are forbidden there.
Each actual worker subsequently imports Warp, resets its own mutable runtime,
and proves that its MuJoCo/mesh sentinels are process-local.  Deterministic fake
tasks validate configuration bytes, source hashes, task sequence, and result
bytes without running an ADMM sample.

This is a lab executable only.  It does not edit production files, templates,
or an existing report.  A future GPU gate must run in a dedicated Slurm/MPS
step and keep the same server attestation before allowing workers to initialize
CUDA independently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import queue
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))
PRELOAD_MODULE = "tools.accel_lab.grasp_worker_safe_preload"
THREAD_ENVIRONMENT = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
NAMESPACE_ENVIRONMENT = (
    "CUDA_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
    "CUDA_MPS_PIPE_DIRECTORY",
    "CUDA_MPS_LOG_DIRECTORY",
    "SLURM_JOB_ID",
    "SLURM_STEP_ID",
)
MODE_SPECS = {
    "spawn_full_entry": ("spawn", "full_entry"),
    "spawn_lazy_grasp": ("spawn", "lazy_grasp"),
    "forkserver_full_entry": ("forkserver", "full_entry"),
    "forkserver_lazy_grasp": ("forkserver", "lazy_grasp"),
    "spawn_safe_dependencies": ("spawn", "safe_dependencies"),
    "forkserver_safe_dependencies": ("forkserver", "safe_dependencies"),
}
DEFAULT_MODES = (
    "spawn_full_entry",
    "spawn_lazy_grasp",
    "forkserver_full_entry",
    "forkserver_lazy_grasp",
)
REPORT_MARKER = "DEXONOMY_STARTUP_MICROGATE="

_WORKER_STATE: dict[str, Any] = {}


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()


def _namespace_snapshot() -> dict[str, str | None]:
    return {name: os.environ.get(name) for name in NAMESPACE_ENVIRONMENT}


def _proc_io() -> dict[str, int]:
    result: dict[str, int] = {}
    try:
        for line in Path("/proc/self/io").read_text().splitlines():
            name, value = line.split(":", 1)
            result[name.strip()] = int(value.strip())
    except (OSError, ValueError):
        pass
    return result


def _worker_initializer(
    ready_queue,
    task_barrier,
    profile: str,
    config_payload: bytes,
    expected_namespace: dict[str, str | None],
) -> None:
    """Import the real stack and publish readiness without respawn loops."""

    pid = os.getpid()
    started = time.perf_counter()
    io_before = _proc_io()
    report: dict[str, Any] = {
        "pid": pid,
        "profile": profile,
        "started_monotonic": time.monotonic(),
        "namespace_environment": _namespace_snapshot(),
        "namespace_exact": _namespace_snapshot() == expected_namespace,
        "config_sha256": _sha256_bytes(config_payload),
    }
    try:
        preload = sys.modules.get(PRELOAD_MODULE)
        if preload is None:
            report["preload_attestation"] = None
            report["torch_loaded_before_worker_import"] = "torch" in sys.modules
        else:
            report["preload_attestation"] = dict(preload.ATTESTATION)
            import torch

            report["torch_loaded_before_worker_import"] = True
            report["torch_cuda_initialized_before_worker_import"] = (
                torch.cuda.is_initialized()
            )

        import_started = time.perf_counter()
        if profile == "safe_dependencies":
            # Spawn imports the CUDA-clean dependency module here.  Forkserver
            # workers inherit the same already-loaded module from their server.
            # Neither branch imports Dexonomy or Warp.
            import importlib

            safe_dependencies = importlib.import_module(PRELOAD_MODULE)
            report["worker_safe_dependency_attestation"] = dict(
                safe_dependencies.ATTESTATION
            )
            import torch

            report["heavy_import_seconds"] = time.perf_counter() - import_started
            report["torch_cuda_initialized_after_worker_import"] = (
                torch.cuda.is_initialized()
            )
            report["warp_imported_after_worker_import"] = "warp" in sys.modules
            report["dexonomy_imported_after_worker_import"] = any(
                name.startswith("dexonomy") for name in sys.modules
            )
            if report["warp_imported_after_worker_import"]:
                raise RuntimeError("safe dependency worker imported Warp")
            if report["dexonomy_imported_after_worker_import"]:
                raise RuntimeError("safe dependency worker imported Dexonomy")
            if torch.cuda.is_initialized():
                raise RuntimeError("safe dependency worker initialized Torch CUDA")

            sentinel = f"startup-lab-pid-{pid}"
            local_cache = {sentinel: object()}
            source_hashes = {
                "tools/accel_lab/grasp_worker_safe_preload.py": _sha256_file(
                    REPOSITORY
                    / "tools/accel_lab/grasp_worker_safe_preload.py"
                ),
                "tools/accel_lab/grasp_worker_startup_microgate.py": _sha256_file(
                    Path(__file__).resolve()
                ),
                # Hash the planned production boundary without importing it.
                "dexonomy/op/gen_grasp_admm.py": _sha256_file(
                    REPOSITORY / "dexonomy/op/gen_grasp_admm.py"
                ),
                "dexonomy/util/admm_mesh_query.py": _sha256_file(
                    REPOSITORY / "dexonomy/util/admm_mesh_query.py"
                ),
                "dexonomy/util/warp_util.py": _sha256_file(
                    REPOSITORY / "dexonomy/util/warp_util.py"
                ),
            }
            usage = resource.getrusage(resource.RUSAGE_SELF)
            io_after = _proc_io()
            report.update(
                {
                    "passed": True,
                    "ready_seconds": time.perf_counter() - started,
                    "source_hashes": source_hashes,
                    "mujoco_cache_keys": [sentinel],
                    "mesh_owner_pid": pid,
                    "torch_cuda_initialized_after_reset": (
                        torch.cuda.is_initialized()
                    ),
                    "max_rss_kib": int(usage.ru_maxrss),
                    "major_page_faults": int(usage.ru_majflt),
                    "minor_page_faults": int(usage.ru_minflt),
                    "proc_io_delta": {
                        name: int(
                            io_after.get(name, 0) - io_before.get(name, 0)
                        )
                        for name in sorted(set(io_before) | set(io_after))
                    },
                }
            )
            _WORKER_STATE.clear()
            _WORKER_STATE.update(
                {
                    "init_error": None,
                    "pid": pid,
                    "counter": 0,
                    "config_payload": config_payload,
                    "config_sha256": _sha256_bytes(config_payload),
                    "source_hashes": source_hashes,
                    "sentinel": sentinel,
                    "state_kind": "safe_dependencies",
                    "local_cache": local_cache,
                    "task_barrier": task_barrier,
                }
            )
            ready_queue.put(report)
            return
        if profile == "full_entry":
            import dexonomy.main as dexonomy_main

            report["entry_source"] = str(Path(dexonomy_main.__file__).resolve())
        elif profile != "lazy_grasp":
            raise ValueError(f"unknown worker import profile: {profile}")

        from dexonomy.op import gen_grasp_admm as grasp
        import torch

        report["heavy_import_seconds"] = time.perf_counter() - import_started
        report["torch_cuda_initialized_after_worker_import"] = (
            torch.cuda.is_initialized()
        )
        report["warp_imported_after_worker_import"] = "warp" in sys.modules

        reset_started = time.perf_counter()
        grasp.init_worker(None, False)
        report["worker_reset_seconds"] = time.perf_counter() - reset_started
        if grasp._ISOLATED_WORKER_GPU_ID is not None:
            raise RuntimeError("CPU startup probe unexpectedly pinned a GPU")
        if torch.cuda.is_initialized():
            raise RuntimeError("CPU startup probe initialized Torch CUDA")

        # Mutate only process-local caches.  Every worker must subsequently see
        # exactly its own sentinel, never one inherited from another worker.
        sentinel = f"startup-lab-pid-{pid}"
        if grasp._MUJOCO_MODEL_CACHE:
            raise RuntimeError("MuJoCo cache was non-empty after worker reset")
        grasp._MUJOCO_MODEL_CACHE[sentinel] = object()
        mesh_runtime = grasp.mesh_query_runtime()
        if mesh_runtime.cache or mesh_runtime.counts:
            raise RuntimeError("mesh runtime was non-empty after worker reset")
        mesh_runtime.counts["startup_lab_owner_pid"] = pid

        grasp_path = Path(grasp.__file__).resolve()
        source_hashes = {
            "dexonomy/op/gen_grasp_admm.py": _sha256_file(grasp_path),
            "dexonomy/util/admm_mesh_query.py": _sha256_file(
                REPOSITORY / "dexonomy/util/admm_mesh_query.py"
            ),
            "dexonomy/util/warp_util.py": _sha256_file(
                REPOSITORY / "dexonomy/util/warp_util.py"
            ),
        }
        if profile == "full_entry":
            source_hashes["dexonomy/main.py"] = _sha256_file(
                REPOSITORY / "dexonomy/main.py"
            )

        usage = resource.getrusage(resource.RUSAGE_SELF)
        io_after = _proc_io()
        report.update(
            {
                "passed": True,
                "ready_seconds": time.perf_counter() - started,
                "source_hashes": source_hashes,
                "mujoco_cache_keys": list(grasp._MUJOCO_MODEL_CACHE),
                "mesh_owner_pid": mesh_runtime.counts.get(
                    "startup_lab_owner_pid"
                ),
                "torch_cuda_initialized_after_reset": (
                    torch.cuda.is_initialized()
                ),
                "max_rss_kib": int(usage.ru_maxrss),
                "major_page_faults": int(usage.ru_majflt),
                "minor_page_faults": int(usage.ru_minflt),
                "proc_io_delta": {
                    name: int(io_after.get(name, 0) - io_before.get(name, 0))
                    for name in sorted(set(io_before) | set(io_after))
                },
            }
        )
        _WORKER_STATE.clear()
        _WORKER_STATE.update(
            {
                "init_error": None,
                "pid": pid,
                "counter": 0,
                "config_payload": config_payload,
                "config_sha256": _sha256_bytes(config_payload),
                "source_hashes": source_hashes,
                "sentinel": sentinel,
                "state_kind": "production_import",
                "grasp": grasp,
                "task_barrier": task_barrier,
            }
        )
    except BaseException as error:
        report.update(
            {
                "passed": False,
                "ready_seconds": time.perf_counter() - started,
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
        )
        _WORKER_STATE.clear()
        _WORKER_STATE.update({"init_error": report["error"], "pid": pid})
    # Initializer errors are reported instead of raised.  Pool initializers that
    # raise are silently respawned by multiprocessing and can form an unbounded
    # import storm, exactly the failure mode this gate must avoid.
    ready_queue.put(report)


def _fake_worker(task: tuple[int, bytes]) -> dict[str, object]:
    ordinal, task_payload = task
    error = _WORKER_STATE.get("init_error")
    if error:
        raise RuntimeError(f"worker startup failed before task execution: {error}")
    pid = os.getpid()
    if pid != _WORKER_STATE["pid"]:
        raise RuntimeError("worker state crossed a process boundary")
    if _WORKER_STATE["counter"] == 0:
        _WORKER_STATE["task_barrier"].wait()
    expected_sentinel = _WORKER_STATE["sentinel"]
    if _WORKER_STATE["state_kind"] == "safe_dependencies":
        cache_keys = list(_WORKER_STATE["local_cache"])
        mesh_owner = pid
    else:
        grasp = _WORKER_STATE["grasp"]
        cache_keys = list(grasp._MUJOCO_MODEL_CACHE)
        mesh_owner = grasp.mesh_query_runtime().counts.get(
            "startup_lab_owner_pid"
        )
    if cache_keys != [expected_sentinel] or mesh_owner != pid:
        raise RuntimeError(
            "process-local MuJoCo/mesh state was not isolated: "
            f"cache={cache_keys}, mesh_owner={mesh_owner}, pid={pid}"
        )
    _WORKER_STATE["counter"] += 1
    core = {
        "ordinal": int(ordinal),
        "task_sha256": _sha256_bytes(task_payload),
        "config_sha256": _WORKER_STATE["config_sha256"],
        "source_hashes": _WORKER_STATE["source_hashes"],
    }
    return {
        "core": core,
        "core_sha256": _sha256_bytes(_canonical_json(core)),
        "pid": pid,
        "process_local_counter": int(_WORKER_STATE["counter"]),
        "mujoco_cache_keys": cache_keys,
        "mesh_owner_pid": mesh_owner,
    }


def _forkserver_attestation_gate(
    method: str, readiness: list[dict[str, Any]], expected_namespace: dict[str, str | None]
) -> dict[str, object]:
    if method != "forkserver":
        return {
            "required": False,
            "passed": all(item.get("preload_attestation") is None for item in readiness),
        }
    attestations = [item.get("preload_attestation") for item in readiness]
    valid = [item for item in attestations if isinstance(item, dict)]
    server_pids = {item.get("server_pid") for item in valid}
    worker_pids = {item.get("pid") for item in readiness}
    namespace_hash = _sha256_bytes(_canonical_json(expected_namespace))
    checks = {
        "all_workers_inherited_attestation": len(valid) == len(readiness),
        "one_server_pid": len(server_pids) == 1,
        "server_not_a_worker": not bool(server_pids.intersection(worker_pids)),
        "server_single_threaded": all(item.get("thread_count") == 1 for item in valid),
        "server_torch_cuda_clean": all(
            item.get("torch_cuda_initialized") is False for item in valid
        ),
        "server_did_not_import_warp": all(
            item.get("warp_imported") is False for item in valid
        ),
        "server_did_not_import_dexonomy": all(
            item.get("dexonomy_imported") is False for item in valid
        ),
        "namespace_exact": all(
            item.get("namespace_sha256") == namespace_hash for item in valid
        ),
        "worker_cuda_clean_before_import": all(
            item.get("torch_cuda_initialized_before_worker_import") is False
            for item in readiness
        ),
    }
    return {
        "required": True,
        "passed": all(checks.values()),
        "checks": checks,
        "server_pids": sorted(pid for pid in server_pids if isinstance(pid, int)),
    }


def _run_pool_round(
    context,
    *,
    method: str,
    profile: str,
    workers: int,
    tasks: int,
    readiness_timeout: float,
    config_payload: bytes,
    expected_namespace: dict[str, str | None],
    round_index: int,
) -> dict[str, object]:
    ready_queue = context.Queue()
    task_barrier = context.Barrier(workers, timeout=readiness_timeout)
    pool = None
    started = time.perf_counter()
    try:
        pool = context.Pool(
            processes=workers,
            initializer=_worker_initializer,
            initargs=(
                ready_queue,
                task_barrier,
                profile,
                config_payload,
                expected_namespace,
            ),
        )
        constructor_seconds = time.perf_counter() - started
        readiness = []
        for _ in range(workers):
            try:
                readiness.append(ready_queue.get(timeout=readiness_timeout))
            except queue.Empty as error:
                raise TimeoutError(
                    f"only {len(readiness)}/{workers} workers became ready"
                ) from error
        all_ready_seconds = time.perf_counter() - started
        failed = [item for item in readiness if item.get("passed") is not True]
        if failed:
            raise RuntimeError(
                "worker readiness failed without entering a respawn loop: "
                + "; ".join(str(item.get("error")) for item in failed[:3])
            )
        ready_pids = {int(item["pid"]) for item in readiness}
        if len(ready_pids) != workers:
            raise RuntimeError(
                f"readiness covered {len(ready_pids)} unique PIDs, expected {workers}"
            )

        task_inputs = [
            (
                ordinal,
                _canonical_json(
                    {
                        "ordinal": ordinal,
                        "payload": f"sharpa-startup-{ordinal:05d}",
                    }
                ),
            )
            for ordinal in range(tasks)
        ]
        task_started = time.perf_counter()
        results = pool.map(_fake_worker, task_inputs, chunksize=1)
        task_seconds = time.perf_counter() - task_started
        pool.close()
        pool.join()
        pool = None
        total_seconds = time.perf_counter() - started

        result_ordinals = [int(item["core"]["ordinal"]) for item in results]
        task_order_exact = result_ordinals == list(range(tasks))
        expected_task_hashes = [
            _sha256_bytes(payload) for _ordinal, payload in task_inputs
        ]
        task_payload_exact = [
            item["core"]["task_sha256"] for item in results
        ] == expected_task_hashes
        config_hash = _sha256_bytes(config_payload)
        config_exact = all(
            item["core"]["config_sha256"] == config_hash for item in results
        ) and all(item["config_sha256"] == config_hash for item in readiness)
        source_sets = {
            _sha256_bytes(_canonical_json(item["source_hashes"]))
            for item in readiness
        }
        task_source_sets = {
            _sha256_bytes(_canonical_json(item["core"]["source_hashes"]))
            for item in results
        }
        state_isolation = all(
            item["mujoco_cache_keys"] == [f"startup-lab-pid-{item['pid']}"]
            and item["mesh_owner_pid"] == item["pid"]
            for item in readiness
        ) and all(
            item["mujoco_cache_keys"] == [f"startup-lab-pid-{item['pid']}"]
            and item["mesh_owner_pid"] == item["pid"]
            for item in results
        )
        namespace_exact = all(item["namespace_exact"] for item in readiness)
        cuda_clean = all(
            item.get("torch_cuda_initialized_after_worker_import") is False
            and item.get("torch_cuda_initialized_after_reset") is False
            for item in readiness
        )
        forkserver_gate = _forkserver_attestation_gate(
            method, readiness, expected_namespace
        )
        core_results = [item["core"] for item in results]
        exact_checks = {
            "task_order_exact": task_order_exact,
            "task_payload_exact": task_payload_exact,
            "config_exact": config_exact,
            "one_source_hash_set": len(source_sets) == 1,
            "task_source_hashes_exact": task_source_sets == source_sets,
            "process_local_mutable_state": state_isolation,
            "namespace_environment_exact": namespace_exact,
            "torch_cuda_never_initialized": cuda_clean,
            "forkserver_attestation": forkserver_gate["passed"],
            "every_ready_worker_executed_a_task": len(
                {int(item["pid"]) for item in results}
            )
            == workers,
        }
        return {
            "round_index": round_index,
            "temperature": "cold" if round_index == 0 else "warm_new_pool",
            "method": method,
            "profile": profile,
            "workers": workers,
            "tasks": tasks,
            "pool_constructor_seconds": constructor_seconds,
            "all_workers_ready_seconds": all_ready_seconds,
            "fake_task_seconds": task_seconds,
            "total_seconds": total_seconds,
            "ready_pid_count": len(ready_pids),
            "task_pid_count": len({int(item["pid"]) for item in results}),
            "readiness": sorted(readiness, key=lambda item: int(item["pid"])),
            "forkserver_gate": forkserver_gate,
            "exact_checks": exact_checks,
            "passed": all(exact_checks.values()),
            "canonical_result_sha256": _sha256_bytes(
                _canonical_json(core_results)
            ),
            "source_set_sha256": next(iter(source_sets)),
            "config_sha256": config_hash,
        }
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
        ready_queue.close()
        ready_queue.join_thread()


def _internal_run(args: argparse.Namespace) -> dict[str, object]:
    method, profile = MODE_SPECS[args.mode]
    if args.workers < 1:
        raise ValueError("workers must be positive")
    if args.tasks < args.workers:
        raise ValueError("tasks must be at least workers")
    if args.rounds < 1 or args.rounds > 3:
        raise ValueError("rounds must stay in 1..3")
    if method not in mp.get_all_start_methods():
        raise RuntimeError(f"multiprocessing method unavailable: {method}")
    if method == "forkserver":
        mp.set_forkserver_preload([PRELOAD_MODULE])
    context = mp.get_context(method)
    expected_namespace = _namespace_snapshot()
    config = {
        "kind": "dexonomy_grasp_worker_startup_fake_config",
        "schema_version": 1,
        "hand": "sharpa",
        "admm_iterations": 100,
        "epoch_count": 10,
        "strict_worker_errors": True,
        "mesh_query_backend": "warp_raw",
        "mujoco_model_backend": "scene_cache",
        "worker_pool_mode": "isolated_per_gpu",
        "task_count": args.tasks,
    }
    config_payload = pickle.dumps(config, protocol=pickle.HIGHEST_PROTOCOL)
    rounds = []
    for round_index in range(args.rounds):
        rounds.append(
            _run_pool_round(
                context,
                method=method,
                profile=profile,
                workers=args.workers,
                tasks=args.tasks,
                readiness_timeout=args.readiness_timeout,
                config_payload=config_payload,
                expected_namespace=expected_namespace,
                round_index=round_index,
            )
        )
    return {
        "schema_version": 1,
        "mode": args.mode,
        "method": method,
        "profile": profile,
        "workers": args.workers,
        "tasks": args.tasks,
        "rounds": rounds,
        "passed": all(item["passed"] for item in rounds),
        "namespace_environment": expected_namespace,
    }


def _extract_marked_json(stdout: str) -> dict[str, Any]:
    rows = [line[len(REPORT_MARKER) :] for line in stdout.splitlines() if line.startswith(REPORT_MARKER)]
    if len(rows) != 1:
        raise RuntimeError(
            f"internal mode emitted {len(rows)} marked reports, expected one"
        )
    return json.loads(rows[0])


def _candidate_selection(
    spawn_lazy: dict[str, Any], forkserver_lazy: dict[str, Any], minimum_speedup: float
) -> dict[str, object]:
    """Fail closed to spawn/lazy when any candidate contract is absent."""

    spawn_rounds = spawn_lazy.get("rounds", [])
    candidate_rounds = forkserver_lazy.get("rounds", [])
    checks = {
        "spawn_lazy_passed": spawn_lazy.get("passed") is True,
        "candidate_passed": forkserver_lazy.get("passed") is True,
        "same_round_count": len(spawn_rounds) == len(candidate_rounds) > 0,
        "canonical_results_exact": [
            item.get("canonical_result_sha256") for item in spawn_rounds
        ]
        == [item.get("canonical_result_sha256") for item in candidate_rounds],
        "source_hashes_exact": [item.get("source_set_sha256") for item in spawn_rounds]
        == [item.get("source_set_sha256") for item in candidate_rounds],
        "config_exact": [item.get("config_sha256") for item in spawn_rounds]
        == [item.get("config_sha256") for item in candidate_rounds],
        "all_candidate_servers_cuda_clean": all(
            item.get("forkserver_gate", {}).get("passed") is True
            for item in candidate_rounds
        ),
    }
    speedups = []
    if checks["same_round_count"]:
        speedups = [
            float(reference["all_workers_ready_seconds"])
            / float(candidate["all_workers_ready_seconds"])
            for reference, candidate in zip(spawn_rounds, candidate_rounds)
        ]
    checks["minimum_startup_speedup"] = bool(speedups) and min(speedups) >= minimum_speedup
    selected = "forkserver_lazy_grasp" if all(checks.values()) else "spawn_lazy_grasp"
    return {
        "selected": selected,
        "fallback": "spawn_lazy_grasp",
        "minimum_speedup": minimum_speedup,
        "startup_speedups_by_round": speedups,
        "checks": checks,
        "passed_candidate": selected == "forkserver_lazy_grasp",
        "failure_policy": (
            "run a bounded CUDA-clean startup preflight before the real pool; "
            "on timeout, initializer error, source/config mismatch, namespace "
            "mismatch, or insufficient speedup, terminate/join the candidate "
            "pool and recreate the same tasks with spawn_lazy_grasp. Never raise "
            "from a Pool initializer because multiprocessing will respawn it."
        ),
    }


def _static_audit() -> dict[str, object]:
    grasp_source = (REPOSITORY / "dexonomy/op/gen_grasp_admm.py").read_text()
    warp_source = (REPOSITORY / "dexonomy/util/warp_util.py").read_text()
    main_source = (REPOSITORY / "dexonomy/main.py").read_text()
    checks = {
        "production_forces_spawn_for_cuda": "mp.set_start_method('spawn', force=True)" in grasp_source,
        "production_uses_multiprocessing_pool": "pool_factory=mp.Pool" in grasp_source,
        "full_entry_imports_all_operations": "from dexonomy.op import *" in main_source,
        "warp_initializes_at_module_import": "init_warp()" in warp_source and "wp.init()" in warp_source,
        "safe_preload_has_no_dexonomy_import": "import dexonomy" not in (
            REPOSITORY / "tools/accel_lab/grasp_worker_safe_preload.py"
        ).read_text(),
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "observed_import_amplification": (
            "spawn re-executes the Python entry in every worker; dexonomy.main "
            "eagerly imports every operation, and importing grasp imports Warp, "
            "whose module body calls wp.init()"
        ),
        "node_local_candidate": {
            "status": "requires_separate_gate",
            "reason": (
                "the exact conda environment is about 7.6 GiB and conda-pack is "
                "not installed; copying only .py files is not an exact runtime "
                "because Torch/Warp/MuJoCo/Clarabel also load native libraries"
            ),
            "safe_plan": [
                "build one immutable environment image/archive outside the timed run",
                "stage/extract it once per node below SLURM_TMPDIR using an atomic sentinel",
                "run the staged bin/python and a fresh-process import/library/hash audit",
                "retain data/assets on their existing immutable paths",
                "fall back to the original interpreter on any version, module-path, shared-library, or CUDA/MPS mismatch",
            ],
            "do_not_do": (
                "do not concurrently rsync one environment per worker and do not "
                "preload dexonomy/warp in the forkserver"
            ),
        },
    }


def _orchestrate(args: argparse.Namespace) -> dict[str, object]:
    modes = tuple(item.strip() for item in args.modes.split(",") if item.strip())
    unknown = sorted(set(modes).difference(MODE_SPECS))
    if unknown:
        raise ValueError(f"unknown modes: {unknown}")
    if len(set(modes)) != len(modes):
        raise ValueError("modes must be unique")
    required = {"spawn_lazy_grasp", "forkserver_lazy_grasp"}
    if not required.issubset(modes):
        raise ValueError(f"modes must include {sorted(required)}")
    if args.workers < 1 or args.workers > 64:
        raise ValueError("workers must stay in 1..64")
    if args.tasks < args.workers:
        raise ValueError("tasks must be at least workers")

    output_root = args.output_root.expanduser().resolve()
    if output_root.exists() or output_root.is_symlink():
        raise FileExistsError(f"refusing to overwrite output root: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    output_root.mkdir()

    environment = os.environ.copy()
    environment["PYTHONNOUSERSITE"] = "1"
    environment["CUDA_VISIBLE_DEVICES"] = ""
    environment.pop("GPU_DEVICE_ORDINAL", None)
    environment.pop("CUDA_MPS_PIPE_DIRECTORY", None)
    environment.pop("CUDA_MPS_LOG_DIRECTORY", None)
    for name in THREAD_ENVIRONMENT:
        environment[name] = "1"
    python = Path(args.python).expanduser().resolve()
    if not python.is_file():
        raise FileNotFoundError(f"Python interpreter not found: {python}")

    mode_reports: dict[str, Any] = {}
    commands = {}
    for mode in modes:
        command = [
            str(python),
            str(Path(__file__).resolve()),
            "--internal-run",
            "--mode",
            mode,
            "--workers",
            str(args.workers),
            "--tasks",
            str(args.tasks),
            "--rounds",
            str(args.rounds),
            "--readiness-timeout",
            str(args.readiness_timeout),
        ]
        commands[mode] = command
        started = time.perf_counter()
        completed = subprocess.run(
            command,
            cwd=REPOSITORY,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=args.subprocess_timeout,
        )
        wall = time.perf_counter() - started
        if completed.returncode:
            failure = {
                "mode": mode,
                "returncode": completed.returncode,
                "wall_seconds": wall,
                "stdout_tail": completed.stdout[-8000:],
                "stderr_tail": completed.stderr[-8000:],
            }
            (output_root / f"{mode}_failure.json").write_text(
                json.dumps(failure, indent=2, sort_keys=True) + "\n"
            )
            raise RuntimeError(f"startup mode failed: {mode}: {failure}")
        mode_report = _extract_marked_json(completed.stdout)
        mode_report["subprocess_wall_seconds"] = wall
        mode_report["stderr_tail"] = completed.stderr[-4000:]
        mode_reports[mode] = mode_report
        (output_root / f"{mode}.json").write_text(
            json.dumps(mode_report, indent=2, sort_keys=True) + "\n"
        )

    reference = mode_reports["spawn_lazy_grasp"]
    candidate = mode_reports["forkserver_lazy_grasp"]
    selection = _candidate_selection(reference, candidate, args.minimum_speedup)
    full_entry_speedups = None
    if "spawn_full_entry" in mode_reports and "forkserver_full_entry" in mode_reports:
        full_entry_speedups = [
            float(a["all_workers_ready_seconds"]) / float(b["all_workers_ready_seconds"])
            for a, b in zip(
                mode_reports["spawn_full_entry"]["rounds"],
                mode_reports["forkserver_full_entry"]["rounds"],
            )
        ]
    lazy_entry_speedups = None
    if "spawn_full_entry" in mode_reports:
        lazy_entry_speedups = [
            float(a["all_workers_ready_seconds"]) / float(b["all_workers_ready_seconds"])
            for a, b in zip(
                mode_reports["spawn_full_entry"]["rounds"],
                mode_reports["spawn_lazy_grasp"]["rounds"],
            )
        ]

    report = {
        "schema_version": 1,
        "kind": "dexonomy_grasp_worker_startup_microgate",
        "cpu_only": True,
        "python": str(python),
        "workers": args.workers,
        "tasks": args.tasks,
        "rounds": args.rounds,
        "mode_reports": mode_reports,
        "static_audit": _static_audit(),
        "candidate_selection": selection,
        "speedups": {
            "safe_forkserver_vs_spawn_same_lazy_entry": selection[
                "startup_speedups_by_round"
            ],
            "safe_forkserver_vs_spawn_full_entry": full_entry_speedups,
            "lazy_entry_vs_full_entry_under_spawn": lazy_entry_speedups,
        },
        "commands": commands,
        "scope": {
            "scientific_admm_samples": 0,
            "gpu_or_slurm_launched": False,
            "production_modified": False,
            "templates_modified": False,
            "existing_reports_overwritten": False,
        },
        "passed": _static_audit()["passed"] and selection["checks"][
            "canonical_results_exact"
        ] and selection["checks"]["all_candidate_servers_cuda_clean"],
    }
    (output_root / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--python",
        default="~/miniconda3/envs/dexonomy-gpu/bin/python",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--modes", default=",".join(DEFAULT_MODES))
    parser.add_argument("--readiness-timeout", type=float, default=120.0)
    parser.add_argument("--subprocess-timeout", type=float, default=600.0)
    parser.add_argument("--minimum-speedup", type=float, default=1.05)
    parser.add_argument("--internal-run", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=tuple(MODE_SPECS), help=argparse.SUPPRESS)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.internal_run:
        if args.mode is None:
            raise ValueError("--internal-run requires --mode")
        for name in THREAD_ENVIRONMENT:
            if os.environ.get(name) != "1":
                raise RuntimeError(f"internal run requires {name}=1")
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise RuntimeError("CPU-only internal run requires hidden CUDA devices")
        result = _internal_run(args)
        print(REPORT_MARKER + json.dumps(result, sort_keys=True, separators=(",", ":")))
        return
    if args.output_root is None:
        raise ValueError("--output-root is required")
    report = _orchestrate(args)
    print(json.dumps({
        "passed": report["passed"],
        "selected": report["candidate_selection"]["selected"],
        "speedups": report["speedups"],
        "report": str(args.output_root.expanduser().resolve() / "report.json"),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
