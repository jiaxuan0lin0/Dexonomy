#!/usr/bin/env python3
"""Native-default, cold-start gate for SceneTaskChunk metrics coalescing.

The gate is lab-only: it changes no production source and runs the current
production ``_isolated_scene_chunk_worker`` directly.  Two spawned workers
process three real scenes (six NC=16 records each) on one MPS-backed H100.
The frozen cold authority supplies exact NPY and metrics semantics.  Small
class-level observers delegate immediately to production ``flush``,
``_flush_now`` and reset implementations; they select no alternate behavior.

``static-audit`` is CPU-only.  ``run`` must be entered through the companion
launcher from a fresh Slurm child step; this file never submits Slurm work.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Mapping, Sequence


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from tools.accel_lab import (  # noqa: E402
    grasp_multiscene_deferred_metrics_ab_gate as authority,
)
from tools.accel_lab.grasp_worker_saturation_aba import (  # noqa: E402
    _compare_scientific_outputs,
)


class GateError(RuntimeError):
    """The immutable, environment, execution, scientific or cleanup gate failed."""


SCHEMA = "dexonomy-native-default-multiscene-h100-gate-v1"
EXPECTED_NODE = "crane5"
EXPECTED_GPU_UUID = "GPU-72c40760-0a8c-35d5-450a-de42413b0031"
EXPECTED_SCENES = 3
RECORDS_PER_SCENE = 6
EXPECTED_RECORDS = EXPECTED_SCENES * RECORDS_PER_SCENE
EXPECTED_QP_CALLS = EXPECTED_RECORDS * authority.ADMM_STEPS
EXPECTED_LOGICAL_FLUSHES = EXPECTED_SCENES * 3
EXPECTED_PHYSICAL_FLUSHES = EXPECTED_SCENES
WORKER_ASSIGNMENT = ((0, 2), (1,))

SAFE_OUTPUT_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/"
    "grasp_native_default_multiscene_h100"
)
AUTHORITY_ROOT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/"
    "grasp_multiscene_deferred_metrics_ab/job62495_r1"
)
AUTHORITY_NORMAL = AUTHORITY_ROOT / "normal"
AUTHORITY_REPORT = AUTHORITY_ROOT / "report.json"
LAUNCHER = (
    REPOSITORY
    / "tools/accel_lab/run_grasp_native_default_multiscene_h100_gate.sh"
)
UNIT_TEST = (
    REPOSITORY
    / "tools/accel_lab/test_grasp_native_default_multiscene_h100_gate.py"
)

EXPECTED_AUTHORITY_REPORT_SHA256 = (
    "f16bbfb0a10a80b10c4b81aee841b3df241faee6180752e4c3bea2015e07c742"
)
EXPECTED_AUTHORITY_NPY_TREE_SHA256 = (
    "cded59e3453cf98231bfb5281a69f5f90b48813fb26d77949523f794efacb95a"
)
EXPECTED_AUTHORITY_METRICS_TREE_SHA256 = (
    "0c0f3f1c05858b964689f8f5d19e361cba61019ee0ac8bfd7109307464cb7758"
)
EXPECTED_CONFIG_SHA256 = (
    "cdf9d32700ca6637c6220a052b128acde885e0f5bca3175da46617e0d7671215"
)
EXPECTED_SOURCE_SHA256 = {
    "dexonomy/op/gen_grasp_admm.py": (
        "1d88b3559471f13b4d038e6f2134d756a0c32bb218ffc142e1d40547a2b6bd7c"
    ),
    "dexonomy/util/admm_mesh_query.py": (
        "1d77efb9e8026323204c1cf204a780aab649cb9ab831e0d7522b74c402f7c120"
    ),
    "dexonomy/util/packed_dataset.py": (
        "88526ae228996cf1d47ab9726ab52af710da57ce9cf38d9bfb80ca6d9a1b5cfd"
    ),
    "dexonomy/util/template_catalog.py": (
        "83606920b09fc50d248476d68a3b74ac2632768c0137b14149bce37afc9230d4"
    ),
    "tools/exact_npy_pack.py": (
        "94a6b34b85806063b756e55faf4843440f4c8cd5b3782d24f707ee8cfd350654"
    ),
    "tools/template_catalog.py": (
        "b6480193c6d6ae388a3c72715c2e7b21c1ecd96e99bc5ed3d15a4a7b5598a0e0"
    ),
    "tools/accel_lab/grasp_multiscene_deferred_metrics_ab_gate.py": (
        "d4bcd63436083f8a622077943b07086a46b904dc960f5c0d7387ecb7e94a3f17"
    ),
    "tools/accel_lab/grasp_worker_saturation_aba.py": (
        "ecd5208b3c2d5c97f0787f9b1835b696cf261fc2d24d7a32594db10d6a0d2aba"
    ),
    "tools/run_with_cuda_mps_v4.sh": (
        "27ef945a5ce53a6411a486e2633100521829406b50aa8eb37de14231ef79c64e"
    ),
}
# Filled only after the two new companion files are complete.  Keeping these
# outside EXPECTED_SOURCE_SHA256 avoids a self-hash cycle for this driver.
EXPECTED_LAUNCHER_SHA256 = (
    "7d92d6a1ddb43be102c035610962e19931e1115c1193b065ef95ba949140b9b3"
)
EXPECTED_UNIT_TEST_SHA256 = (
    "15568720a4bed2559c98eb8de8a3b6ae383ac448350eb0c7a28d3ed4d0910571"
)

METRIC_SEMANTIC_FIELDS = (
    "schema_version",
    "backend",
    "cache_limit",
    "cache_entries",
    "cache_tensor_bytes",
    "counts",
    "histograms",
    "float_stats",
    "query_per_grasp",
    "cache_hit_rate",
    "dtypes",
)
VOLATILE_METRIC_FIELDS = (
    "pid",
    "timings_seconds",
    "torch_cuda_memory_allocated",
    "torch_cuda_memory_reserved",
    "torch_cuda_max_memory_allocated",
)


@dataclass(frozen=True)
class WorkerTask:
    worker_ordinal: int
    scene_indices: tuple[int, ...]
    candidate_root: str
    sidecar: str
    expected_uuid: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _tree_snapshot(root: Path, pattern: str) -> dict[str, Any]:
    if root.is_symlink() or not root.is_dir():
        raise GateError(f"tree root is not a regular directory: {root}")
    entries = {}
    for path in sorted(root.rglob(pattern)):
        if path.is_symlink() or not path.is_file():
            raise GateError(f"tree contains a non-regular path: {path}")
        entries[path.relative_to(root).as_posix()] = _sha256_file(path)
    return {"entries": entries, "sha256": _canonical_sha(entries)}


def _write_json_fresh(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def _read_json_regular(path: Path) -> Any:
    if path.is_symlink() or not path.is_file():
        raise GateError(f"expected regular JSON file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _source_gate() -> dict[str, Any]:
    actual = {}
    checks = {}
    driver_path = Path(__file__).resolve()
    actual[str(driver_path.relative_to(REPOSITORY))] = _sha256_file(driver_path)
    checks["driver_regular"] = driver_path.is_file() and not driver_path.is_symlink()
    for relative, expected in EXPECTED_SOURCE_SHA256.items():
        path = REPOSITORY / relative
        regular = path.is_file() and not path.is_symlink()
        digest = _sha256_file(path) if regular else None
        actual[relative] = digest
        checks[relative] = regular and digest == expected
    companions = {
        "launcher": (LAUNCHER, EXPECTED_LAUNCHER_SHA256),
        "unit_test": (UNIT_TEST, EXPECTED_UNIT_TEST_SHA256),
    }
    for name, (path, expected) in companions.items():
        digest = _sha256_file(path) if path.is_file() and not path.is_symlink() else None
        actual[str(path.relative_to(REPOSITORY))] = digest
        checks[name] = expected != "PENDING" and digest == expected
    return {"hashes": actual, "checks": checks, "passed": all(checks.values())}


def _authority_gate() -> dict[str, Any]:
    report = _read_json_regular(AUTHORITY_REPORT)
    npy = _tree_snapshot(AUTHORITY_NORMAL, "*.npy")
    metrics = _tree_snapshot(AUTHORITY_NORMAL, "*.json")
    assignments = sorted(
        tuple(int(index) for index in row["scene_indices"])
        for row in report.get("worker_reports", [])
    )
    normal_rows = [row.get("normal", {}) for row in report.get("worker_reports", [])]
    checks = {
        "report_hash": _sha256_file(AUTHORITY_REPORT)
        == EXPECTED_AUTHORITY_REPORT_SHA256,
        "normal_npy_tree_hash": npy["sha256"]
        == EXPECTED_AUTHORITY_NPY_TREE_SHA256,
        "normal_metrics_tree_hash": metrics["sha256"]
        == EXPECTED_AUTHORITY_METRICS_TREE_SHA256,
        "nine_scientific_outputs": len(npy["entries"]) == 9,
        "two_metrics_payloads": len(metrics["entries"]) == 2,
        "assignment_exact": assignments == sorted(WORKER_ASSIGNMENT),
        "all_cold_normal_modes_passed": len(normal_rows) == 2
        and all(row.get("passed") is True for row in normal_rows),
        "config_exact": set(report.get("config_hashes", {}).values())
        == {EXPECTED_CONFIG_SHA256},
        "three_scene_chunks": sum(
            int(row.get("scene_count", 0)) for row in normal_rows
        )
        == EXPECTED_SCENES,
        "eighteen_records": sum(
            int(row.get("record_count", 0)) for row in normal_rows
        )
        == EXPECTED_RECORDS,
    }
    return {
        "root": str(AUTHORITY_ROOT),
        "report_sha256": _sha256_file(AUTHORITY_REPORT),
        "npy_tree": npy,
        "metrics_tree": metrics,
        "checks": checks,
        # The old A/B report's overall result is intentionally not inherited:
        # this gate uses only its independently passing cold-normal authority.
        "old_ab_overall_passed": report.get("passed"),
        "passed": all(checks.values()),
    }


def static_report() -> dict[str, Any]:
    inventory = authority.load_small_inventory()
    sources = _source_gate()
    frozen = _authority_gate()
    flattened = tuple(index for group in WORKER_ASSIGNMENT for index in group)
    checks = {
        "source_pins": sources["passed"],
        "cold_authority": frozen["passed"],
        "three_real_scenes": len(inventory.scenes) == EXPECTED_SCENES,
        "eighteen_real_records": len(inventory.relative_paths) == EXPECTED_RECORDS,
        "input_order_hash": inventory.path_order_sha256
        == authority.EXPECTED_INPUT_PATH_ORDER_SHA256,
        "input_raw_hash": inventory.raw_input_tree_sha256
        == authority.EXPECTED_RAW_INPUT_TREE_SHA256,
        "worker_assignment": sorted(flattened) == list(range(EXPECTED_SCENES)),
    }
    return {
        "schema": SCHEMA + "-static",
        "authorized_now": False,
        "scope": "CPU/hash only; no CUDA, MPS, Slurm mutation, or artifact writes",
        "input": {
            "scene_keys": [list(scene.scene_key) for scene in inventory.scenes],
            "scene_count": len(inventory.scenes),
            "records": len(inventory.relative_paths),
            "records_per_scene": RECORDS_PER_SCENE,
            "contact_count": authority.EXPECTED_NC,
            "admm_steps": authority.ADMM_STEPS,
            "path_order_sha256": inventory.path_order_sha256,
            "raw_input_tree_sha256": inventory.raw_input_tree_sha256,
        },
        "assignment": [list(group) for group in WORKER_ASSIGNMENT],
        "authority": frozen,
        "sources": sources,
        "checks": checks,
        "passed": all(checks.values()),
    }


def validate_fresh_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    allowed = SAFE_OUTPUT_PARENT.resolve()
    if resolved == allowed or allowed not in resolved.parents:
        raise GateError(f"artifact root must be a fresh child of {allowed}")
    if resolved.exists() or resolved.is_symlink():
        raise GateError(f"refusing to reuse artifact root: {resolved}")
    return resolved


def _runtime_environment_gate() -> dict[str, Any]:
    thread_names = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    checks = {
        "inside_slurm": bool(os.environ.get("SLURM_JOB_ID")),
        "inside_child_step": bool(os.environ.get("SLURM_STEP_ID"))
        and os.environ.get("SLURM_STEP_ID") not in {"batch", "extern"},
        "one_mps_logical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
        and os.environ.get("GPU_DEVICE_ORDINAL") == "0",
        "private_mps_pipe": bool(os.environ.get("CUDA_MPS_PIPE_DIRECTORY")),
        "private_mps_log": bool(os.environ.get("CUDA_MPS_LOG_DIRECTORY")),
        "full_h100_thread_share": os.environ.get(
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"
        )
        is None,
        "single_threaded_cpu_libraries": all(
            os.environ.get(name) == "1" for name in thread_names
        ),
    }
    report = {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_mps_pipe_directory": os.environ.get("CUDA_MPS_PIPE_DIRECTORY"),
        "checks": checks,
        "passed": all(checks.values()),
    }
    if not report["passed"]:
        raise GateError(f"runtime environment gate failed: {checks}")
    return report


def _state_view(runtime: Any) -> dict[str, Any]:
    state = runtime._deferred_flush
    metrics_dir = state.metrics_dir
    if isinstance(metrics_dir, Path) or metrics_dir is None:
        metrics_value = None if metrics_dir is None else str(metrics_dir)
    else:
        metrics_value = "<UNSET>"
    return {
        "runtime_id": id(runtime),
        "state_id": id(state),
        "depth": int(state.depth),
        "requested": bool(state.requested),
        "requested_metrics_dir": metrics_value,
        "state_runtime_id": None if state.runtime is None else id(state.runtime),
    }


def _runtime_snapshot(runtime: Any) -> dict[str, Any]:
    return authority._runtime_snapshot(runtime)


def _metrics_materialization(runtime: Any, path: Path) -> dict[str, Any]:
    payload = _read_json_regular(path)
    snapshot = _runtime_snapshot(runtime)
    checks = {
        "pid_filename": path.name == f"worker-{os.getpid()}.json"
        and int(payload.get("pid", -1)) == os.getpid(),
        "backend": payload.get("backend") == runtime.backend,
        "cache_limit": int(payload.get("cache_limit", -1)) == runtime.cache_size,
        "cache_entries": int(payload.get("cache_entries", -1))
        == len(runtime.cache),
        "counts": payload.get("counts") == snapshot["counts"],
        "histograms": payload.get("histograms") == snapshot["histograms"],
        "float_stats": payload.get("float_stats") == snapshot["float_stats"],
        "dtypes": payload.get("dtypes") == snapshot["dtypes"],
        "temporary_absent": not path.with_suffix(".tmp").exists()
        and not path.with_suffix(".tmp").is_symlink(),
    }
    return {
        "path": str(path),
        "sha256": _sha256_file(path),
        "payload": payload,
        "checks": checks,
        "passed": all(checks.values()),
    }


def audit_scene_transition(scene: Mapping[str, Any], first_scene: bool) -> dict[str, Any]:
    """Pure reducer for the observer trace; also exercised by CPU unit tests."""

    logical = list(scene.get("logical_flush_events", []))
    physical = list(scene.get("physical_flush_events", []))
    resets = list(scene.get("reset_events", []))
    before = scene.get("state_before", {})
    after = scene.get("state_after", {})
    checks = {
        "three_logical_flushes": len(logical) == 3,
        "one_physical_flush": len(physical) == 1,
        "physical_before_return": len(physical) == 1
        and float(physical[0].get("ended", math.inf))
        <= float(scene.get("returned", -math.inf)),
        "state_restored": int(after.get("depth", -1)) == 0
        and after.get("requested") is False
        and after.get("requested_metrics_dir") == "<UNSET>"
        and after.get("state_runtime_id") is None,
        "metrics_materialized": scene.get("metrics", {}).get("passed") is True,
    }
    if first_scene:
        reset = resets[0] if len(resets) == 1 else {}
        checks.update(
            {
                "one_lazy_reset": len(resets) == 1,
                "isolated_gpu_none_to_zero": scene.get("isolated_gpu_before")
                is None
                and scene.get("isolated_gpu_after") == 0,
                "runtime_replaced": before.get("runtime_id")
                != after.get("runtime_id"),
                "same_state_transferred": before.get("state_id")
                == reset.get("before", {}).get("state_id")
                == reset.get("after", {}).get("state_id")
                == after.get("state_id"),
                "reset_inside_open_scope": reset.get("before", {}).get("depth")
                == 1
                and reset.get("before", {}).get("requested") is False,
                "reset_targets_replacement": reset.get("after", {}).get(
                    "state_runtime_id"
                )
                == reset.get("after", {}).get("runtime_id"),
                "physical_uses_replacement": len(physical) == 1
                and physical[0].get("runtime_id") == after.get("runtime_id"),
            }
        )
    else:
        checks.update(
            {
                "no_later_reset": not resets,
                "runtime_stable": before.get("runtime_id")
                == after.get("runtime_id"),
                "isolated_gpu_stays_zero": scene.get("isolated_gpu_before") == 0
                and scene.get("isolated_gpu_after") == 0,
            }
        )
    return {"checks": checks, "passed": all(checks.values())}


def _worker(task: WorkerTask) -> None:
    report: dict[str, Any] = {
        "schema": SCHEMA + "-worker",
        "worker_ordinal": task.worker_ordinal,
        "scene_indices": list(task.scene_indices),
        "pid": os.getpid(),
        "passed": False,
    }
    try:
        # Importing production inside this spawned child keeps the parent CUDA-clean.
        import torch

        torch_cuda_before_import = torch.cuda.is_initialized()
        from dexonomy.op import gen_grasp_admm as grasp
        from dexonomy.util import admm_mesh_query as mesh_module

        inventory = authority.load_small_inventory()
        candidate_root = Path(task.candidate_root)
        config = authority._make_mode_config(candidate_root)
        runtime = grasp.mesh_query_runtime()
        preflight = {
            "torch_cuda_initialized_before_grasp_import": torch_cuda_before_import,
            "isolated_gpu_id": grasp._ISOLATED_WORKER_GPU_ID,
            "runtime": _state_view(runtime),
            "runtime_counts": dict(runtime.counts),
            "runtime_cache_entries": len(runtime.cache),
            "mujoco_cache_entries": len(grasp._MUJOCO_MODEL_CACHE),
        }
        preflight_checks = {
            "torch_cuda_clean": torch_cuda_before_import is False,
            "lazy_isolated_gpu": grasp._ISOLATED_WORKER_GPU_ID is None,
            "empty_runtime": not runtime.counts and not runtime.cache,
            "idle_deferred_state": preflight["runtime"]["depth"] == 0
            and preflight["runtime"]["requested"] is False
            and preflight["runtime"]["state_runtime_id"] is None,
            "empty_mujoco_cache": not grasp._MUJOCO_MODEL_CACHE,
        }
        if not all(preflight_checks.values()):
            raise GateError(f"cold child preflight failed: {preflight_checks}")

        events: list[dict[str, Any]] = []
        current_scene = {"index": None}
        runtime_class = mesh_module.WorkerMeshQueryRuntime
        original_flush = runtime_class.flush
        original_flush_now = runtime_class._flush_now
        original_reset = grasp.reset_worker_mesh_query_runtime

        def observed_flush(instance) -> None:
            event = {
                "kind": "logical_flush",
                "scene_index": current_scene["index"],
                "before": _state_view(instance),
                "started": time.perf_counter(),
            }
            try:
                return original_flush(instance)
            finally:
                event["ended"] = time.perf_counter()
                event["after"] = _state_view(instance)
                events.append(event)

        def observed_flush_now(instance) -> None:
            event = {
                "kind": "physical_flush",
                "scene_index": current_scene["index"],
                "runtime_id": id(instance),
                "state": _state_view(instance),
                "started": time.perf_counter(),
            }
            try:
                return original_flush_now(instance)
            finally:
                event["ended"] = time.perf_counter()
                events.append(event)

        def observed_reset() -> None:
            before_runtime = grasp.mesh_query_runtime()
            event = {
                "kind": "reset",
                "scene_index": current_scene["index"],
                "before": _state_view(before_runtime),
                "started": time.perf_counter(),
            }
            try:
                return original_reset()
            finally:
                event["ended"] = time.perf_counter()
                event["after"] = _state_view(grasp.mesh_query_runtime())
                events.append(event)

        runtime_class.flush = observed_flush
        runtime_class._flush_now = observed_flush_now
        grasp.reset_worker_mesh_query_runtime = observed_reset
        scene_reports = []
        try:
            for ordinal, scene_index in enumerate(task.scene_indices):
                scene = inventory.scenes[scene_index]
                current_scene["index"] = scene_index
                runtime_before = grasp.mesh_query_runtime()
                state_before = _state_view(runtime_before)
                isolated_before = grasp._ISOLATED_WORKER_GPU_ID
                metrics_path = Path(config["op"]["grasp"]["runtime_metrics_dir"]) / (
                    f"worker-{os.getpid()}.json"
                )
                metrics_sha_before = (
                    _sha256_file(metrics_path) if metrics_path.is_file() else None
                )
                event_start = len(events)
                chunk = authority._build_chunk(grasp, scene, config)
                started = time.perf_counter()
                # This exact call is the gate subject: no outer flush helper.
                returned_paths = grasp._isolated_scene_chunk_worker(chunk)
                returned = time.perf_counter()
                torch.cuda.synchronize(0)
                ended = time.perf_counter()
                scene_events = events[event_start:]
                runtime_after = grasp.mesh_query_runtime()
                metrics = _metrics_materialization(runtime_after, metrics_path)
                row = {
                    "scene_ordinal_in_worker": ordinal,
                    "scene_index": scene_index,
                    "scene_key": list(scene.scene_key),
                    "record_count": len(scene.refs),
                    "returned_paths": list(returned_paths),
                    "expected_paths": list(scene.logical_paths),
                    "started": started,
                    "returned": returned,
                    "ended_after_cuda_sync": ended,
                    "wall_seconds": ended - started,
                    "isolated_gpu_before": isolated_before,
                    "isolated_gpu_after": grasp._ISOLATED_WORKER_GPU_ID,
                    "state_before": state_before,
                    "state_after": _state_view(runtime_after),
                    "logical_flush_events": [
                        event for event in scene_events if event["kind"] == "logical_flush"
                    ],
                    "physical_flush_events": [
                        event for event in scene_events if event["kind"] == "physical_flush"
                    ],
                    "reset_events": [
                        event for event in scene_events if event["kind"] == "reset"
                    ],
                    "metrics_sha256_before": metrics_sha_before,
                    "metrics": metrics,
                    "runtime_snapshot": _runtime_snapshot(runtime_after),
                }
                transition = audit_scene_transition(row, ordinal == 0)
                row["checks"] = {
                    **transition["checks"],
                    "six_records": row["record_count"] == RECORDS_PER_SCENE,
                    "returned_paths_exact": tuple(returned_paths)
                    == scene.logical_paths,
                    "metrics_created_or_replaced": metrics["sha256"]
                    != metrics_sha_before,
                }
                row["passed"] = all(row["checks"].values())
                scene_reports.append(row)
                if not row["passed"]:
                    raise GateError(
                        f"scene {scene_index} transition failed: {row['checks']}"
                    )
        finally:
            current_scene["index"] = None
            grasp.reset_worker_mesh_query_runtime = original_reset
            runtime_class._flush_now = original_flush_now
            runtime_class.flush = original_flush

        props = torch.cuda.get_device_properties(0)
        observed_uuid = str(props.uuid)
        uuid_equal = authority.deferred_authority.authority_gate._normal_uuid(
            observed_uuid
        ) == authority.deferred_authority.authority_gate._normal_uuid(
            task.expected_uuid
        )
        final_runtime = grasp.mesh_query_runtime()
        final_metrics = _metrics_materialization(
            final_runtime,
            Path(config["op"]["grasp"]["runtime_metrics_dir"])
            / f"worker-{os.getpid()}.json",
        )
        report.update(
            {
                "passed": bool(
                    all(row["passed"] for row in scene_reports)
                    and all(preflight_checks.values())
                    and uuid_equal
                    and "H100" in str(props.name).upper()
                    and final_metrics["passed"]
                ),
                "preflight": preflight,
                "preflight_checks": preflight_checks,
                "gpu": {
                    "logical_device": torch.cuda.current_device(),
                    "name": props.name,
                    "uuid": observed_uuid,
                    "expected_uuid": task.expected_uuid,
                    "uuid_exact": uuid_equal,
                },
                "scenes": scene_reports,
                "final_runtime_snapshot": _runtime_snapshot(final_runtime),
                "final_metrics": final_metrics,
                "config_sha256": authority._normalize_config(
                    config, candidate_root
                ),
                "source_hashes": {
                    relative: _sha256_file(REPOSITORY / relative)
                    for relative in EXPECTED_SOURCE_SHA256
                },
            }
        )
        if not report["passed"]:
            raise GateError("worker final H100/metrics gate failed")
    except BaseException as error:
        report.update(
            {
                "passed": False,
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
        )
    _write_json_fresh(Path(task.sidecar), report)
    if not report["passed"]:
        raise SystemExit(1)


def _metric_semantics(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {name: payload.get(name) for name in METRIC_SEMANTIC_FIELDS}


def _valid_volatile_metrics(payload: Mapping[str, Any]) -> bool:
    timings = payload.get("timings_seconds", {})
    memory = [payload.get(name) for name in VOLATILE_METRIC_FIELDS[2:]]
    return (
        isinstance(payload.get("pid"), int)
        and isinstance(timings, Mapping)
        and all(math.isfinite(float(value)) and float(value) >= 0 for value in timings.values())
        and all(isinstance(value, int) and value >= 0 for value in memory)
    )


def compare_metrics_to_authority(
    authority_report: Mapping[str, Any], worker_reports: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    frozen_rows = {
        tuple(int(index) for index in row["scene_indices"]): row
        for row in authority_report["worker_reports"]
    }
    candidate_rows = {
        tuple(int(index) for index in row["scene_indices"]): row
        for row in worker_reports
    }
    rows = []
    for assignment in sorted(set(frozen_rows) | set(candidate_rows)):
        frozen = frozen_rows.get(assignment, {})
        candidate = candidate_rows.get(assignment, {})
        path_value = frozen.get("normal", {}).get("final_metrics", {}).get("path")
        frozen_payload = _read_json_regular(Path(path_value)) if path_value else {}
        candidate_payload = candidate.get("final_metrics", {}).get("payload", {})
        frozen_snapshot = frozen.get("normal", {}).get("final_runtime_snapshot")
        candidate_snapshot = candidate.get("final_runtime_snapshot")
        checks = {
            "assignment_present_both": bool(frozen) and bool(candidate),
            "metrics_schema_keys_exact": set(frozen_payload) == set(candidate_payload),
            "deterministic_payload_exact": _metric_semantics(frozen_payload)
            == _metric_semantics(candidate_payload),
            "runtime_snapshot_exact_without_timings": {
                name: frozen_snapshot.get(name)
                for name in ("counts", "histograms", "float_stats", "dtypes", "mesh_cache_entries")
            }
            == {
                name: candidate_snapshot.get(name)
                for name in ("counts", "histograms", "float_stats", "dtypes", "mesh_cache_entries")
            }
            if isinstance(frozen_snapshot, Mapping)
            and isinstance(candidate_snapshot, Mapping)
            else False,
            "timing_key_set_exact": set(frozen_payload.get("timings_seconds", {}))
            == set(candidate_payload.get("timings_seconds", {})),
            "volatile_values_valid": _valid_volatile_metrics(frozen_payload)
            and _valid_volatile_metrics(candidate_payload),
        }
        rows.append(
            {
                "scene_indices": list(assignment),
                "checks": checks,
                "passed": all(checks.values()),
            }
        )
    aggregate = Counter()
    for report in worker_reports:
        aggregate.update(
            {
                str(name): int(value)
                for name, value in report.get("final_runtime_snapshot", {})
                .get("counts", {})
                .items()
            }
        )
    checks = {
        "assignments_exact": set(frozen_rows) == set(candidate_rows)
        == set(WORKER_ASSIGNMENT),
        "all_workers_exact": len(rows) == 2 and all(row["passed"] for row in rows),
        "eighteen_inputs": aggregate.get("input_wall_logical_count", 0)
        == EXPECTED_RECORDS,
        "eighteen_b2_inputs": aggregate.get("qp_batch2_logical_input_count", 0)
        == EXPECTED_RECORDS,
        "eighteen_hundred_qp": aggregate.get("qp_call_count", 0)
        == EXPECTED_QP_CALLS,
    }
    return {
        "checks": checks,
        "workers": rows,
        "aggregate_counts": dict(sorted(aggregate.items())),
        "volatile_policy": {
            "not_value_compared": list(VOLATILE_METRIC_FIELDS),
            "schema_types_finiteness_still_gated": True,
        },
        "passed": all(checks.values()),
    }


def _immutable_snapshot(inventory: Any) -> dict[str, Any]:
    paths = {
        relative: _sha256_file(REPOSITORY / relative)
        for relative in EXPECTED_SOURCE_SHA256
    }
    paths["authority_report"] = _sha256_file(AUTHORITY_REPORT)
    return {
        "fixed_files": paths,
        "authority_npy": _tree_snapshot(AUTHORITY_NORMAL, "*.npy"),
        "authority_metrics": _tree_snapshot(AUTHORITY_NORMAL, "*.json"),
        "selected_input_raw": dict(inventory.raw_sha256),
    }


def run_runtime(artifact_arg: Path, timeout: float, expected_uuid: str) -> int:
    artifact_root = validate_fresh_root(artifact_arg)
    static = static_report()
    if not static["passed"]:
        raise GateError("static gate failed")
    environment = _runtime_environment_gate()
    if authority.deferred_authority.authority_gate._normal_uuid(
        expected_uuid
    ) != authority.deferred_authority.authority_gate._normal_uuid(
        EXPECTED_GPU_UUID
    ):
        raise GateError(f"launcher UUID changed: {expected_uuid}")

    inventory = authority.load_small_inventory()
    immutable_before = _immutable_snapshot(inventory)
    artifact_root.mkdir(parents=True, exist_ok=False)
    _write_json_fresh(artifact_root / "static_gate.json", static)
    sidecar_root = artifact_root / "worker_sidecars"
    sidecar_root.mkdir()
    candidate_root = artifact_root / "candidate"
    tasks = tuple(
        WorkerTask(
            worker_ordinal=ordinal,
            scene_indices=tuple(indices),
            candidate_root=str(candidate_root),
            sidecar=str(sidecar_root / f"worker-{ordinal}.json"),
            expected_uuid=expected_uuid,
        )
        for ordinal, indices in enumerate(WORKER_ASSIGNMENT)
    )

    context = mp.get_context("spawn")
    processes = [context.Process(target=_worker, args=(task,)) for task in tasks]
    started = time.monotonic()
    for process in processes:
        process.start()
    deadline = started + float(timeout)
    for process in processes:
        process.join(max(0.0, deadline - time.monotonic()))
    timed_out = [process for process in processes if process.is_alive()]
    for process in timed_out:
        process.terminate()
    for process in timed_out:
        process.join(15.0)
    cleanup_checks = {
        "no_timeout": not timed_out,
        "all_workers_exited_zero": all(process.exitcode == 0 for process in processes),
        "all_workers_reaped": all(not process.is_alive() for process in processes),
    }
    worker_reports = []
    for task in tasks:
        path = Path(task.sidecar)
        if path.is_file() and not path.is_symlink():
            worker_reports.append(_read_json_regular(path))

    frozen_report = _read_json_regular(AUTHORITY_REPORT)
    scientific = _compare_scientific_outputs(AUTHORITY_NORMAL, candidate_root)
    metrics = compare_metrics_to_authority(frozen_report, worker_reports)
    logical = sum(
        len(scene.get("logical_flush_events", []))
        for row in worker_reports
        for scene in row.get("scenes", [])
    )
    physical = sum(
        len(scene.get("physical_flush_events", []))
        for row in worker_reports
        for scene in row.get("scenes", [])
    )
    resets = sum(
        len(scene.get("reset_events", []))
        for row in worker_reports
        for scene in row.get("scenes", [])
    )
    immutable_after = _immutable_snapshot(authority.load_small_inventory())
    execution_checks = {
        "two_worker_reports": len(worker_reports) == 2,
        "workers_passed": len(worker_reports) == 2
        and all(row.get("passed") is True for row in worker_reports),
        "config_exact": len(worker_reports) == 2
        and {row.get("config_sha256") for row in worker_reports}
        == {EXPECTED_CONFIG_SHA256},
        "three_scenes": sum(len(row.get("scenes", [])) for row in worker_reports)
        == EXPECTED_SCENES,
        "nine_logical_flushes": logical == EXPECTED_LOGICAL_FLUSHES,
        "three_physical_flushes": physical == EXPECTED_PHYSICAL_FLUSHES,
        "two_first_scene_lazy_resets": resets == len(WORKER_ASSIGNMENT),
        "scientific_raw_recursive_exact": scientific.get("exact") is True,
        "metrics_exact": metrics["passed"],
        "immutable_inputs_authority_sources": immutable_before == immutable_after,
        **cleanup_checks,
    }
    report = {
        "schema": SCHEMA,
        "artifact_root": str(artifact_root),
        "passed": all(execution_checks.values()),
        "wall_seconds": time.monotonic() - started,
        "environment": environment,
        "static_gate": static,
        "worker_reports": worker_reports,
        "flush_totals": {
            "logical_flush_calls": logical,
            "physical_flush_now_calls": physical,
            "lazy_runtime_resets": resets,
        },
        "scientific_output_comparison": scientific,
        "metrics_comparison": metrics,
        "cleanup": cleanup_checks,
        "immutability": {"passed": immutable_before == immutable_after},
        "execution_checks": execution_checks,
    }
    _write_json_fresh(artifact_root / "report.json", report)
    return 0 if report["passed"] else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("static-audit")
    run = commands.add_parser("run")
    run.add_argument("artifact_root", type=Path)
    run.add_argument("--timeout", type=float, default=900.0)
    run.add_argument("--expected-uuid", default=EXPECTED_GPU_UUID)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "static-audit":
            report = static_report()
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0 if report["passed"] else 1
        return run_runtime(args.artifact_root, args.timeout, args.expected_uuid)
    except BaseException as error:
        print(
            json.dumps(
                {
                    "schema": SCHEMA + "-error",
                    "passed": False,
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(),
                },
                indent=2,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
