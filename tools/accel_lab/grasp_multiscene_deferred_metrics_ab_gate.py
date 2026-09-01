#!/usr/bin/env python3
"""Small strict multi-scene A/B gate for per-SceneTaskChunk metrics flush.

This is a new lab-only gate.  It never edits production code, the completed
deferred-metrics p40 screen, frozen authorities, packed inputs, or the 33
original Sharpa templates.  It selects only eighteen real records: the first
six ``15_Fixed_Hook`` NC=16 records from each of the first three canonical
packed scenes.  Two persistent workers execute three genuine production
``SceneTaskChunk`` objects (worker 0 owns scenes 0 and 2; worker 1 owns scene
1) on one fixed crane5 H100.

Each PID first runs A with the ordinary scalar/B=2 physical ``flush``.  Before
both A and B, every PID performs the same reset, including the process-global
QP constraint cache that production ``init_worker`` intentionally preserves.
After all workers reach a parent barrier, each PID runs the identical scene
chunks as B.  B inherits the
proven deferred design: only the worker runtime instance is shadowed, logical
scalar/B=2 flush calls are counted, and the original bound method is restored
and physically called exactly once in each scene-chunk ``finally`` block.

The gate requires three distinct scene keys and chunks, 18 records, 1,800 QP
calls, identical discovered successes, exact per-scene deterministic metric
deltas, exact final cumulative counts/histograms/float statistics/dtypes,
identical metric schemas, and recursive raw-byte/value-exact NPY output.  Each
worker also runs a separate expected-exception probe proving that deferred
logical calls still lead to one final physical metrics write and restoration.

Static commands decode only the selected eighteen packed records and never
start CUDA, MPS or Slurm.  ``run`` is accepted only from the companion
launcher inside a fresh job-62495 crane5 one-H100/60-CPU/500-GiB child step.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path, PurePosixPath
import resource
import sys
import time
import traceback
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from dexonomy.util.packed_dataset import (  # noqa: E402
    PackedBundleReader,
    PackedDatasetManifest,
    PackedRecordRef,
    logical_input_path,
)
from tools.accel_lab import (  # noqa: E402
    grasp_dual_h100_homogeneous_nc16_aba_gate as inventory_authority,
)
from tools.accel_lab import (  # noqa: E402
    grasp_worker_hot_steady_deferred_metrics_p40_screen as deferred_authority,
)
from tools.accel_lab import grasp_worker_saturation_aba as grasp_authority  # noqa: E402


base = inventory_authority.base
EXPECTED_JOB_ID = "62495"
EXPECTED_NODE = "crane5"
EXPECTED_CPUS = 60
EXPECTED_MEMORY_TRES = "500G"
EXPECTED_GPU_UUID = "GPU-72c40760-0a8c-35d5-450a-de42413b0031"
TEMPLATE_NAME = inventory_authority.TEMPLATE_NAME
EXPECTED_SCENES = 3
RECORDS_PER_SCENE = 6
EXPECTED_INPUTS = EXPECTED_SCENES * RECORDS_PER_SCENE
EXPECTED_NC = 16
ADMM_STEPS = 100
EXPECTED_QP_CALLS = EXPECTED_INPUTS * ADMM_STEPS
EXPECTED_BATCH2_PAIRS_PER_SCENE = RECORDS_PER_SCENE // 2
EXPECTED_NORMAL_PHYSICAL_FLUSHES = (
    EXPECTED_SCENES * EXPECTED_BATCH2_PAIRS_PER_SCENE
)
EXPECTED_CANDIDATE_PHYSICAL_FLUSHES = EXPECTED_SCENES
EXPECTED_CANDIDATE_DEFERRED_CALLS = EXPECTED_NORMAL_PHYSICAL_FLUSHES
TOTAL_WORKERS = 2
MESH_CACHE_SIZE = 32
PRELOAD_MODULE = deferred_authority.PRELOAD_MODULE
EXPECTED_DEFERRED_AUTHORITY_SHA256 = (
    "3f9b4487a871f5f14d38addb2ebc1cff738269aaf07a528d396cb323dc12d0eb"
)
SAFE_OUTPUT_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/"
    "grasp_multiscene_deferred_metrics_ab"
)
RUNTIME_LAUNCHER = (
    REPOSITORY
    / "tools/accel_lab/run_grasp_multiscene_deferred_metrics_ab_gate.sh"
)
TEMPLATE_ROOT = REPOSITORY / "assets/hand/sharpa/init_tmpl"
PRODUCTION_ROOT = REPOSITORY / "dexonomy"
EXPECTED_SCENE_KEYS = (
    ("core_bottle_5cbf1e8f31bae4cd67d1cb27b1ca00d7", "floating", "scale017"),
    ("core_bottle_6da7fa9722b2a12d195232a03d04563a", "floating", "scale014"),
    ("core_bottle_b742bd7f675191c24ad6a0c67b7f7a5b", "floating", "scale008"),
)
# Finalized by the CPU/static inventory test after independently decoding only
# these eighteen records.  Both locks are rechecked before any runtime setup.
EXPECTED_INPUT_PATH_ORDER_SHA256 = (
    "eeca35b4c3e260234146e2a50f1f160d8e63b8f60cda64a94fa726e74e60f5ce"
)
EXPECTED_RAW_INPUT_TREE_SHA256 = (
    "e829add9c29607b1619eb8989109f85280d9db1a9a6c80654010077597f1e61a"
)
WORKER_SCENE_ASSIGNMENT = ((0, 2), (1,))
VOLATILE_METRIC_FIELDS = (
    "timings_seconds",
    "torch_cuda_memory_allocated",
    "torch_cuda_memory_reserved",
    "torch_cuda_max_memory_allocated",
)
DETERMINISTIC_METRIC_FIELDS = (
    "schema_version",
    "pid",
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


class GateError(RuntimeError):
    """A static, resource, scientific, metrics, cleanup or immutable gate failed."""


class ExpectedDeferredProbeError(RuntimeError):
    """Private expected exception used only to audit the candidate finally path."""


@dataclass(frozen=True)
class SmallScene:
    canonical_index: int
    scene_key: tuple[str, ...]
    refs: tuple[PackedRecordRef, ...]
    relative_paths: tuple[str, ...]
    logical_paths: tuple[str, ...]


@dataclass(frozen=True)
class SmallInventory:
    scenes: tuple[SmallScene, ...]
    relative_paths: tuple[str, ...]
    logical_paths: tuple[str, ...]
    raw_sha256: Mapping[str, str]
    raw_input_tree_sha256: str
    path_order_sha256: str
    dataset_id: str
    dataset_manifest: str
    dataset_manifest_sha256: str
    requested_manifest_sha256: str
    template_sha256: str


@dataclass(frozen=True)
class WorkerABTask:
    worker_ordinal: int
    scene_indices: tuple[int, ...]
    normal_config: dict[str, Any]
    candidate_config: dict[str, Any]
    exception_metrics_root: str
    sidecar_path: str
    release_timeout_seconds: float


_INVENTORY_CACHE: SmallInventory | None = None
_BASELINE_READY_QUEUE: Any = None
_CANDIDATE_RELEASE_EVENT: Any = None
_CANDIDATE_DONE_QUEUE: Any = None


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    return base._sha256_file(path)


def _canonical_json_sha256(value: Any) -> str:
    return _sha256_bytes(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    )


def _path_order_sha256(paths: Iterable[str]) -> str:
    return _sha256_bytes("".join(f"{path}\n" for path in paths).encode())


def validate_fresh_lab_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    allowed = SAFE_OUTPUT_PARENT.resolve()
    if resolved == allowed or allowed not in resolved.parents:
        raise GateError(f"artifact root must be a fresh child of {allowed}")
    if resolved.exists() or resolved.is_symlink():
        raise GateError(f"refusing to reuse artifact root: {resolved}")
    return resolved


def load_small_inventory() -> SmallInventory:
    """Decode only the selected 3x6 real records and prove NC/template/order."""

    global _INVENTORY_CACHE
    if _INVENTORY_CACHE is not None:
        return _INVENTORY_CACHE
    manifest = base.PACKED_MANIFEST
    if manifest.is_symlink() or not manifest.is_file():
        raise GateError(f"packed manifest is not a regular file: {manifest}")
    template_path = TEMPLATE_ROOT / f"{TEMPLATE_NAME}.npy"
    if template_path.is_symlink() or not template_path.is_file():
        raise GateError(f"selected Sharpa template is absent: {template_path}")

    packed = PackedDatasetManifest(manifest)
    layout = packed.scene_layout(max_templates=128)
    if len(layout.template_names) != 33 or TEMPLATE_NAME not in layout.template_names:
        raise GateError("packed layout is not the immutable 33-template Sharpa set")
    selected: list[tuple[tuple[str, ...], tuple[PackedRecordRef, ...]]] = []
    for unit in packed.iter_scene_units(
        max_templates=128, max_records_per_scene=4096
    ):
        template_refs = tuple(
            ref
            for ref in unit.input_sources
            if PurePosixPath(ref.logical_path).parts[0] == TEMPLATE_NAME
        )
        if len(template_refs) != 10:
            raise GateError(
                f"scene {unit.scene_key} has {len(template_refs)} fixed-hook records"
            )
        selected.append((tuple(unit.scene_key), template_refs[:RECORDS_PER_SCENE]))
        if len(selected) == EXPECTED_SCENES:
            break
    if len(selected) != EXPECTED_SCENES:
        raise GateError("packed dataset does not expose the first three scenes")
    if tuple(key for key, _refs in selected) != EXPECTED_SCENE_KEYS:
        raise GateError("canonical first-three scene keys changed")

    grouped: dict[str, list[PackedRecordRef]] = defaultdict(list)
    for _key, refs in selected:
        for ref in refs:
            grouped[ref.bundle_path].append(ref)
    raw_sha: dict[str, str] = {}
    nc_mix: Counter[int] = Counter()
    for bundle_name, refs in sorted(grouped.items()):
        with PackedBundleReader(Path(bundle_name)) as reader:
            for ref in refs:
                raw = reader.read_raw(ref.logical_path)
                if ref.logical_path in raw_sha:
                    raise GateError(f"duplicate selected record: {ref.logical_path}")
                raw_sha[ref.logical_path] = _sha256_bytes(raw)
                value = np.load(io.BytesIO(raw), allow_pickle=True).item()
                nc_mix[inventory_authority._contact_count(value)] += 1
    if nc_mix != Counter({EXPECTED_NC: EXPECTED_INPUTS}):
        raise GateError(f"small inventory is not all NC16: {dict(nc_mix)}")

    scenes = []
    relative_paths = []
    logical_paths = []
    for index, (scene_key, refs) in enumerate(selected):
        relative = tuple(ref.logical_path for ref in refs)
        logical = tuple(
            logical_input_path(str(base.LOGICAL_INPUT_ROOT), ref) for ref in refs
        )
        scenes.append(SmallScene(index, scene_key, refs, relative, logical))
        relative_paths.extend(relative)
        logical_paths.extend(logical)
    if len(relative_paths) != EXPECTED_INPUTS or len(set(relative_paths)) != EXPECTED_INPUTS:
        raise GateError("selected 18-record inventory is not a unique ordered cover")
    ordered_raw = {path: raw_sha[path] for path in relative_paths}
    path_sha = _path_order_sha256(relative_paths)
    raw_tree_sha = _canonical_json_sha256(ordered_raw)
    dataset_manifest = packed.dataset_manifest_path.resolve()
    _INVENTORY_CACHE = SmallInventory(
        scenes=tuple(scenes),
        relative_paths=tuple(relative_paths),
        logical_paths=tuple(logical_paths),
        raw_sha256=ordered_raw,
        raw_input_tree_sha256=raw_tree_sha,
        path_order_sha256=path_sha,
        dataset_id=str(packed.dataset["dataset_id"]),
        dataset_manifest=str(dataset_manifest),
        dataset_manifest_sha256=_sha256_file(dataset_manifest),
        requested_manifest_sha256=_sha256_file(manifest),
        template_sha256=_sha256_file(template_path),
    )
    return _INVENTORY_CACHE


def assignment_report() -> dict[str, Any]:
    flattened = tuple(index for group in WORKER_SCENE_ASSIGNMENT for index in group)
    checks = {
        "two_persistent_worker_tasks": len(WORKER_SCENE_ASSIGNMENT) == TOTAL_WORKERS,
        "three_scene_chunks": len(flattened) == EXPECTED_SCENES,
        "canonical_disjoint_cover": sorted(flattened) == list(range(EXPECTED_SCENES)),
        "one_worker_reuses_process_across_two_scenes": tuple(
            map(len, WORKER_SCENE_ASSIGNMENT)
        )
        == (2, 1),
    }
    return {
        "worker_scene_indices": [list(group) for group in WORKER_SCENE_ASSIGNMENT],
        "checks": checks,
        "passed": all(checks.values()),
    }


def _normalize_config(config: Mapping[str, Any], output_root: Path) -> str:
    prefix = str(output_root.resolve())

    def normalize(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {name: normalize(item) for name, item in sorted(value.items())}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, str) and value.startswith(prefix):
            return "<MODE_OUTPUT_ROOT>" + value[len(prefix) :]
        return value

    return _canonical_json_sha256(normalize(config))


def _make_mode_config(output_root: Path) -> dict[str, Any]:
    inventory = load_small_inventory()
    _cfg, config = grasp_authority._mode_config(
        base.PROFILE_CONFIG,
        base.LOGICAL_INPUT_ROOT,
        base.PACKED_MANIFEST,
        output_root,
        inventory.scenes[0].scene_key,
        TOTAL_WORKERS,
        MESH_CACHE_SIZE,
    )
    config["n_worker"] = TOTAL_WORKERS
    grasp = config["op"]["grasp"]
    grasp["gpus"] = [0]
    grasp["process_per_gpu"] = TOTAL_WORKERS
    grasp["step"] = ADMM_STEPS
    grasp["runtime_metrics_dir"] = str(
        (output_root / "runtime_metrics").resolve()
    )
    grasp_authority._production_profile_gate(
        config, base.PACKED_MANIFEST, MESH_CACHE_SIZE
    )
    return config


def make_configs(normal_root: Path, candidate_root: Path):
    normal = _make_mode_config(normal_root)
    candidate = _make_mode_config(candidate_root)
    hashes = {
        "normal": _normalize_config(normal, normal_root),
        "candidate": _normalize_config(candidate, candidate_root),
    }
    if len(set(hashes.values())) != 1:
        raise GateError("normal/candidate configs differ beyond output roots")
    return normal, candidate, hashes


def static_report() -> dict[str, Any]:
    inventory = load_small_inventory()
    assignment = assignment_report()
    inherited_authority = deferred_authority.static_report()
    with_placeholder = (
        "PENDING_" in EXPECTED_INPUT_PATH_ORDER_SHA256
        or "PENDING_" in EXPECTED_RAW_INPUT_TREE_SHA256
    )
    source_paths = (
        REPOSITORY / "dexonomy/op/gen_grasp_admm.py",
        REPOSITORY / "dexonomy/util/admm_mesh_query.py",
        Path(deferred_authority.__file__).resolve(),
        Path(inventory_authority.__file__).resolve(),
        Path(__file__).resolve(),
        RUNTIME_LAUNCHER,
    )
    checks = {
        "no_pending_inventory_hashes": not with_placeholder,
        "three_canonical_real_scenes": tuple(
            scene.scene_key for scene in inventory.scenes
        )
        == EXPECTED_SCENE_KEYS,
        "six_records_per_scene": Counter(
            len(scene.refs) for scene in inventory.scenes
        )
        == Counter({RECORDS_PER_SCENE: EXPECTED_SCENES}),
        "unique_18_records": len(inventory.relative_paths) == EXPECTED_INPUTS
        and len(set(inventory.relative_paths)) == EXPECTED_INPUTS,
        "only_fixed_hook": all(
            PurePosixPath(path).parts[0] == TEMPLATE_NAME
            for path in inventory.relative_paths
        ),
        "path_order_hash_frozen": inventory.path_order_sha256
        == EXPECTED_INPUT_PATH_ORDER_SHA256,
        "raw_input_hash_frozen": inventory.raw_input_tree_sha256
        == EXPECTED_RAW_INPUT_TREE_SHA256,
        "assignment_exact": assignment["passed"],
        "inherited_deferred_authority_passed": inherited_authority["passed"]
        is True,
        "inherited_deferred_driver_hash_frozen": _sha256_file(
            Path(deferred_authority.__file__).resolve()
        )
        == EXPECTED_DEFERRED_AUTHORITY_SHA256,
        "launcher_present": RUNTIME_LAUNCHER.is_file()
        and not RUNTIME_LAUNCHER.is_symlink(),
        "sources_regular": all(path.is_file() and not path.is_symlink() for path in source_paths),
    }
    return {
        "schema": "dexonomy-small-multiscene-deferred-metrics-ab-static-v1",
        "authorized_now": False,
        "scope": "CPU/static only; no CUDA, MPS, Slurm or existing-file writes",
        "allocation": {
            "job_id": EXPECTED_JOB_ID,
            "node": EXPECTED_NODE,
            "gpu_uuid": EXPECTED_GPU_UUID,
            "gpus": 1,
            "cpus": EXPECTED_CPUS,
            "memory": EXPECTED_MEMORY_TRES,
        },
        "input": {
            "dataset_id": inventory.dataset_id,
            "requested_manifest": str(base.PACKED_MANIFEST),
            "requested_manifest_sha256": inventory.requested_manifest_sha256,
            "dataset_manifest": inventory.dataset_manifest,
            "dataset_manifest_sha256": inventory.dataset_manifest_sha256,
            "template": TEMPLATE_NAME,
            "template_sha256": inventory.template_sha256,
            "scene_keys": [list(scene.scene_key) for scene in inventory.scenes],
            "scene_count": len(inventory.scenes),
            "records_per_scene": RECORDS_PER_SCENE,
            "record_count": len(inventory.relative_paths),
            "contact_count": EXPECTED_NC,
            "path_order_sha256": inventory.path_order_sha256,
            "raw_input_tree_sha256": inventory.raw_input_tree_sha256,
        },
        "assignment": assignment,
        "inherited_deferred_authority": {
            "path": str(Path(deferred_authority.__file__).resolve()),
            "expected_sha256": EXPECTED_DEFERRED_AUTHORITY_SHA256,
            "actual_sha256": _sha256_file(
                Path(deferred_authority.__file__).resolve()
            ),
            "static_passed": inherited_authority["passed"],
            "authority_report_sha256": inherited_authority["authority"][
                "report_sha256"
            ],
        },
        "candidate": {
            "inherits_deferred_authority": str(Path(deferred_authority.__file__).resolve()),
            "production_scene_task_chunk": True,
            "persistent_workers": TOTAL_WORKERS,
            "scene_chunks": EXPECTED_SCENES,
            "normal_physical_flushes_expected": EXPECTED_NORMAL_PHYSICAL_FLUSHES,
            "candidate_deferred_logical_calls_expected": EXPECTED_CANDIDATE_DEFERRED_CALLS,
            "candidate_physical_flushes_expected": EXPECTED_CANDIDATE_PHYSICAL_FLUSHES,
            "candidate_physical_flushes_per_scene_chunk": 1,
            "exception_finally_probe_per_worker": True,
            "admm_steps": ADMM_STEPS,
            "early_stopping": False,
            "raw_and_recursive_array_exact": True,
            "cumulative_deterministic_metrics_exact": True,
            "matched_reset_explicitly_clears_process_constraint_cache": True,
        },
        "source_hashes": {
            str(path.relative_to(REPOSITORY)): _sha256_file(path)
            for path in source_paths
        },
        "checks": checks,
        "passed": all(checks.values()),
    }


def _runtime_snapshot(runtime: Any) -> dict[str, Any]:
    return {
        "counts": {str(name): int(value) for name, value in runtime.counts.items()},
        "timings_seconds": {
            str(name): float(value) for name, value in runtime.timings.items()
        },
        "histograms": {
            str(name): {
                str(value): int(count) for value, count in values.items()
            }
            for name, values in runtime.histograms.items()
        },
        "float_stats": {
            str(name): {
                "count": int(values["count"]),
                "sum": float(values["sum"]),
                "min": float(values["min"]),
                "max": float(values["max"]),
            }
            for name, values in runtime.float_stats.items()
        },
        "dtypes": json.loads(json.dumps(runtime.dtypes)),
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


def _runtime_delta(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    histograms = {}
    for name in sorted(set(before["histograms"]) | set(after["histograms"])):
        value = _numeric_delta(
            before["histograms"].get(name, {}),
            after["histograms"].get(name, {}),
            int,
        )
        if value:
            histograms[name] = value
    float_stats = {}
    for name in sorted(set(before["float_stats"]) | set(after["float_stats"])):
        left = before["float_stats"].get(name, {})
        right = after["float_stats"].get(name, {})
        count = int(right.get("count", 0)) - int(left.get("count", 0))
        total = float(right.get("sum", 0.0)) - float(left.get("sum", 0.0))
        if count or total:
            float_stats[name] = {
                "count": count,
                "sum": total,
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
        "dtypes_before": before["dtypes"],
        "dtypes_after": after["dtypes"],
        "mesh_cache_entries_before": int(before["mesh_cache_entries"]),
        "mesh_cache_entries_after": int(after["mesh_cache_entries"]),
    }


def _regular_file_sha(path: Path) -> str | None:
    if path.is_symlink():
        raise GateError(f"metrics path is a symlink: {path}")
    return _sha256_file(path) if path.is_file() else None


def _execute_with_observed_normal_flush(
    runtime: Any,
    operation: Callable[[], Any],
    synchronize: Callable[[], None],
    metrics_path: Path,
) -> tuple[Any, dict[str, Any], str | None]:
    """Observe every ordinary physical flush without changing its behavior."""

    if "flush" in runtime.__dict__:
        raise GateError("normal runtime already has an instance flush override")
    metrics_path = metrics_path.resolve()
    original_flush = runtime.flush
    physical_calls = 0

    def observed_flush() -> None:
        nonlocal physical_calls
        physical_calls += 1
        original_flush()

    before_sha = _regular_file_sha(metrics_path)
    started = time.perf_counter()
    result = None
    error = None
    runtime.flush = observed_flush
    try:
        result = operation()
        synchronize()
    except BaseException as caught:
        error = f"{type(caught).__name__}: {caught}"
    finally:
        del runtime.__dict__["flush"]
    endpoint = time.perf_counter()
    after_sha = _regular_file_sha(metrics_path)
    return result, {
        "logical_flush_calls": physical_calls,
        "physical_flush_calls": physical_calls,
        "started_perf_counter": started,
        "endpoint_perf_counter": endpoint,
        "wall_seconds": endpoint - started,
        "metrics_sha256_before": before_sha,
        "metrics_sha256_after": after_sha,
        "metrics_materialized": after_sha is not None,
        "runtime_instance_flush_restored": "flush" not in runtime.__dict__,
    }, error


def _execute_with_deferred_scene_flush(
    runtime: Any,
    operation: Callable[[], Any],
    synchronize: Callable[[], None],
    metrics_path: Path,
) -> tuple[Any, dict[str, Any], str | None]:
    """Inherit the proven instance-shadow design, generalized to repeated scenes."""

    if "flush" in runtime.__dict__:
        raise GateError("candidate runtime already has an instance flush override")
    metrics_path = metrics_path.resolve()
    original_flush = runtime.flush
    deferred_calls = 0
    physical_attempts = 0
    physical_successes = 0
    physical_started = None
    physical_ended = None

    def deferred_flush() -> None:
        nonlocal deferred_calls
        deferred_calls += 1

    before_sha = _regular_file_sha(metrics_path)
    started = time.perf_counter()
    result = None
    error = None
    runtime.flush = deferred_flush
    try:
        result = operation()
        synchronize()
    except BaseException as caught:
        error = f"{type(caught).__name__}: {caught}"
    finally:
        # Exact inherited invariant: restore class dispatch, then call the
        # original bound physical flush once inside this scene's wall.
        del runtime.__dict__["flush"]
        physical_attempts += 1
        physical_started = time.perf_counter()
        original_flush()
        physical_ended = time.perf_counter()
        physical_successes += 1
    endpoint = time.perf_counter()
    after_sha = _regular_file_sha(metrics_path)
    return result, {
        "deferred_logical_flush_calls": deferred_calls,
        "physical_flush_attempts": physical_attempts,
        "physical_flush_successes": physical_successes,
        "physical_flush_started_perf_counter": physical_started,
        "physical_flush_ended_perf_counter": physical_ended,
        "endpoint_perf_counter": endpoint,
        "physical_flush_inside_scene_wall": float(physical_ended) <= endpoint,
        "physical_flush_seconds": float(physical_ended - physical_started),
        "wall_seconds": endpoint - started,
        "metrics_sha256_before": before_sha,
        "metrics_sha256_after": after_sha,
        "metrics_materialized": after_sha is not None,
        "metrics_file_created_or_replaced": after_sha is not None
        and after_sha != before_sha,
        "runtime_instance_flush_restored": "flush" not in runtime.__dict__,
    }, error


def _metrics_path(config: Mapping[str, Any]) -> Path:
    return Path(config["op"]["grasp"]["runtime_metrics_dir"]) / (
        f"worker-{os.getpid()}.json"
    )


def _build_chunk(grasp: Any, scene: SmallScene, config: dict[str, Any]):
    return grasp.SceneTaskChunk(
        scene.scene_key,
        scene.canonical_index,
        tuple((ref, config, 0) for ref in scene.refs),
    )


def _deterministic_scene_delta(delta: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "counts": delta["counts"],
        "histograms": delta["histograms"],
        "float_stats": delta["float_stats"],
        "mesh_cache_entries_before": delta["mesh_cache_entries_before"],
        "mesh_cache_entries_after": delta["mesh_cache_entries_after"],
    }


def _run_worker_mode(
    grasp: Any,
    torch: Any,
    scenes: Sequence[SmallScene],
    config: dict[str, Any],
    *,
    deferred: bool,
) -> dict[str, Any]:
    runtime = grasp.mesh_query_runtime()
    mode_before = _runtime_snapshot(runtime)
    scene_reports = []
    all_results = []
    for scene in scenes:
        before = _runtime_snapshot(runtime)
        chunk = _build_chunk(grasp, scene, config)
        operation = lambda chunk=chunk: grasp._isolated_scene_chunk_worker(chunk)
        if deferred:
            results, flush, error = _execute_with_deferred_scene_flush(
                runtime,
                operation,
                lambda: torch.cuda.synchronize(0),
                _metrics_path(config),
            )
        else:
            results, flush, error = _execute_with_observed_normal_flush(
                runtime,
                operation,
                lambda: torch.cuda.synchronize(0),
                _metrics_path(config),
            )
        after = _runtime_snapshot(runtime)
        delta = _runtime_delta(before, after)
        materialization = deferred_authority._runtime_materialization_report(
            runtime, _metrics_path(config)
        )
        expected_paths = scene.logical_paths
        checks = {
            "operation_succeeded": error is None,
            "returned_exact_logical_paths": tuple(results or ()) == expected_paths,
            "six_inputs": int(delta["counts"].get("input_wall_logical_count", 0))
            == RECORDS_PER_SCENE,
            "six_hundred_qp": int(delta["counts"].get("qp_call_count", 0))
            == RECORDS_PER_SCENE * ADMM_STEPS,
            "three_b2_pairs": int(
                delta["counts"].get("grasp_batch2_physical_pair_count", 0)
            )
            == EXPECTED_BATCH2_PAIRS_PER_SCENE,
            "all_inputs_b2": int(
                delta["counts"].get("qp_batch2_logical_input_count", 0)
            )
            == RECORDS_PER_SCENE,
            "runtime_json_matches_memory": materialization["passed"] is True,
            "runtime_instance_flush_restored": flush[
                "runtime_instance_flush_restored"
            ]
            is True,
        }
        if deferred:
            checks.update(
                {
                    "three_logical_flushes_deferred": int(
                        flush["deferred_logical_flush_calls"]
                    )
                    == EXPECTED_BATCH2_PAIRS_PER_SCENE,
                    "one_physical_flush": int(flush["physical_flush_successes"])
                    == 1,
                    "physical_flush_inside_scene_wall": flush[
                        "physical_flush_inside_scene_wall"
                    ]
                    is True,
                    "metrics_file_created_or_replaced": flush[
                        "metrics_file_created_or_replaced"
                    ]
                    is True,
                }
            )
        else:
            checks["three_ordinary_physical_flushes"] = int(
                flush["physical_flush_calls"]
            ) == EXPECTED_BATCH2_PAIRS_PER_SCENE
        scene_reports.append(
            {
                "scene_index": scene.canonical_index,
                "scene_key": list(scene.scene_key),
                "record_count": len(scene.refs),
                "returned_paths": list(results or ()),
                "runtime_delta": delta,
                "deterministic_runtime_delta": _deterministic_scene_delta(delta),
                "flush": flush,
                "materialization": materialization,
                "checks": checks,
                "passed": all(checks.values()),
            }
        )
        all_results.extend(results or ())
    mode_after = _runtime_snapshot(runtime)
    return {
        "deferred": deferred,
        "scene_count": len(scenes),
        "record_count": len(all_results),
        "returned_paths": all_results,
        "runtime_delta": _runtime_delta(mode_before, mode_after),
        "final_runtime_snapshot": mode_after,
        "final_metrics": deferred_authority._runtime_materialization_report(
            runtime, _metrics_path(config)
        ),
        "scenes": scene_reports,
        "passed": all(row["passed"] for row in scene_reports),
    }


def _run_expected_exception_probe(
    grasp: Any, torch: Any, metrics_root: Path
) -> dict[str, Any]:
    runtime = grasp.mesh_query_runtime()
    runtime.configure(runtime.backend, runtime.cache_size, metrics_root.resolve())
    metrics_path = metrics_root.resolve() / f"worker-{os.getpid()}.json"
    before_marker = int(runtime.counts.get("lab_expected_exception_probe_count", 0))

    def operation():
        runtime.increment("lab_expected_exception_probe_count")
        runtime.flush()
        runtime.flush()
        raise ExpectedDeferredProbeError("expected deferred finally probe")

    _result, flush, error = _execute_with_deferred_scene_flush(
        runtime,
        operation,
        lambda: torch.cuda.synchronize(0),
        metrics_path,
    )
    materialization = deferred_authority._runtime_materialization_report(
        runtime, metrics_path
    )
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    checks = {
        "expected_error_observed": error
        == "ExpectedDeferredProbeError: expected deferred finally probe",
        "two_logical_flushes_deferred": flush["deferred_logical_flush_calls"] == 2,
        "one_final_physical_flush": flush["physical_flush_successes"] == 1,
        "final_flush_inside_exception_wall": flush[
            "physical_flush_inside_scene_wall"
        ]
        is True,
        "instance_flush_restored": flush["runtime_instance_flush_restored"] is True,
        "exception_metrics_materialized": materialization["passed"] is True,
        "exception_marker_cumulative": int(
            payload["counts"].get("lab_expected_exception_probe_count", 0)
        )
        == before_marker + 1,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "error": error,
        "flush": flush,
        "materialization": materialization,
    }


def _matched_process_scientific_reset(grasp: Any) -> dict[str, Any]:
    """Create the same cold scientific state before both sides of the A/B.

    ``gen_grasp_admm.init_worker`` resets the mesh, MuJoCo, exact-graph and
    batch-2 glue caches, but deliberately does not own
    ``qp_single._PROCESS_CONSTRAINT_CACHE``.  The first r1 side therefore
    warmed one NC=16 entry per PID for the second side.  This lab-only reset
    explicitly clears that remaining process cache and proves every observable
    scientific/runtime cache is empty before a mode starts.
    """

    from dexonomy.qp import qp_single

    grasp.init_worker(0, True)
    constraint_entries_before_clear = len(qp_single._PROCESS_CONSTRAINT_CACHE)
    qp_single._PROCESS_CONSTRAINT_CACHE.clear()
    runtime = grasp.mesh_query_runtime()
    checks = {
        "isolated_gpu_still_zero": grasp._ISOLATED_WORKER_GPU_ID == 0,
        "mujoco_model_cache_empty": not grasp._MUJOCO_MODEL_CACHE,
        "mesh_query_cache_empty": not runtime.cache,
        "runtime_counts_empty": not runtime.counts,
        "runtime_timings_empty": not runtime.timings,
        "runtime_histograms_empty": not runtime.histograms,
        "runtime_float_stats_empty": not runtime.float_stats,
        "runtime_dtypes_empty": not runtime.dtypes,
        "process_constraint_cache_empty_after_explicit_clear": not (
            qp_single._PROCESS_CONSTRAINT_CACHE
        ),
    }
    report = {
        "passed": all(checks.values()),
        "checks": checks,
        "process_constraint_entries_before_explicit_clear": (
            constraint_entries_before_clear
        ),
        "process_constraint_entries_after_explicit_clear": len(
            qp_single._PROCESS_CONSTRAINT_CACHE
        ),
    }
    if not report["passed"]:
        raise GateError(f"scientific state was not empty after matched reset: {report}")
    return report


def _ab_worker(task: WorkerABTask) -> dict[str, Any]:
    from dexonomy.op import gen_grasp_admm as grasp
    import torch

    pid = os.getpid()
    inventory = load_small_inventory()
    scenes = tuple(inventory.scenes[index] for index in task.scene_indices)
    report: dict[str, Any] = {
        "pid": pid,
        "worker_ordinal": task.worker_ordinal,
        "scene_indices": list(task.scene_indices),
        "scene_keys": [list(scene.scene_key) for scene in scenes],
        "passed": False,
    }
    try:
        if grasp._ISOLATED_WORKER_GPU_ID != 0:
            raise GateError("worker lost isolated logical GPU 0")
        props = torch.cuda.get_device_properties(0)
        if deferred_authority.authority_gate._normal_uuid(
            props.uuid
        ) != deferred_authority.authority_gate._normal_uuid(EXPECTED_GPU_UUID):
            raise GateError("worker physical UUID changed")
        normal_reset = _matched_process_scientific_reset(grasp)
        normal = _run_worker_mode(
            grasp, torch, scenes, task.normal_config, deferred=False
        )
        baseline_row = {
            "pid": pid,
            "worker_ordinal": task.worker_ordinal,
            "scene_indices": list(task.scene_indices),
            "passed": normal["passed"],
            "normal_physical_flushes": sum(
                row["flush"]["physical_flush_calls"] for row in normal["scenes"]
            ),
        }
        _BASELINE_READY_QUEUE.put(baseline_row)
        if not normal["passed"]:
            raise GateError("normal scene mode failed before barrier")
        if not _CANDIDATE_RELEASE_EVENT.wait(
            timeout=float(task.release_timeout_seconds)
        ):
            raise GateError("parent did not release candidate barrier")

        # Repeat the exact same lab-only reset while preserving this persistent
        # PID and CUDA client.  In particular, do not let A's process-global
        # QP constraint entry become an unearned B cache hit.
        candidate_reset = _matched_process_scientific_reset(grasp)
        candidate = _run_worker_mode(
            grasp, torch, scenes, task.candidate_config, deferred=True
        )
        candidate_endpoint = time.monotonic()
        _CANDIDATE_DONE_QUEUE.put(
            {
                "pid": pid,
                "worker_ordinal": task.worker_ordinal,
                "scene_indices": list(task.scene_indices),
                "passed": candidate["passed"],
                "ended_monotonic": candidate_endpoint,
                "candidate_physical_flushes": sum(
                    row["flush"]["physical_flush_successes"]
                    for row in candidate["scenes"]
                ),
            }
        )
        if not candidate["passed"]:
            raise GateError("candidate scene mode failed")

        paired_scene_checks = []
        for normal_scene, candidate_scene in zip(
            normal["scenes"], candidate["scenes"]
        ):
            paired_scene_checks.append(
                {
                    "scene_index": normal_scene["scene_index"],
                    "same_scene": normal_scene["scene_index"]
                    == candidate_scene["scene_index"],
                    "returned_paths_exact": normal_scene["returned_paths"]
                    == candidate_scene["returned_paths"],
                    "deterministic_runtime_delta_exact": normal_scene[
                        "deterministic_runtime_delta"
                    ]
                    == candidate_scene["deterministic_runtime_delta"],
                }
            )
        for row in paired_scene_checks:
            row["passed"] = all(
                value for name, value in row.items() if name != "scene_index"
            )
        exception_probe = _run_expected_exception_probe(
            grasp,
            torch,
            Path(task.exception_metrics_root) / f"worker-{task.worker_ordinal}",
        )
        report.update(
            {
                "passed": bool(
                    normal["passed"]
                    and candidate["passed"]
                    and all(row["passed"] for row in paired_scene_checks)
                    and exception_probe["passed"]
                ),
                "normal": normal,
                "candidate": candidate,
                "matched_resets": {
                    "normal": normal_reset,
                    "candidate": candidate_reset,
                },
                "paired_scene_checks": paired_scene_checks,
                "exception_probe": exception_probe,
                "cpu_affinity": sorted(os.sched_getaffinity(0)),
                "maximum_rss_kib": int(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                ),
                "source_hashes": {
                    "driver": _sha256_file(Path(__file__).resolve()),
                    "deferred_authority": _sha256_file(
                        Path(deferred_authority.__file__).resolve()
                    ),
                    "gen_grasp_admm": _sha256_file(
                        REPOSITORY / "dexonomy/op/gen_grasp_admm.py"
                    ),
                    "admm_mesh_query": _sha256_file(
                        REPOSITORY / "dexonomy/util/admm_mesh_query.py"
                    ),
                },
            }
        )
    except BaseException as error:
        report.update(
            {
                "passed": False,
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
        )
        # Prevent a parent barrier hang if failure happened before publication.
        try:
            _BASELINE_READY_QUEUE.put_nowait(
                {
                    "pid": pid,
                    "worker_ordinal": task.worker_ordinal,
                    "scene_indices": list(task.scene_indices),
                    "passed": False,
                    "error": report["error"],
                }
            )
        except BaseException:
            pass
        try:
            _CANDIDATE_DONE_QUEUE.put_nowait(
                {
                    "pid": pid,
                    "worker_ordinal": task.worker_ordinal,
                    "scene_indices": list(task.scene_indices),
                    "passed": False,
                    "error": report["error"],
                    "ended_monotonic": time.monotonic(),
                }
            )
        except BaseException:
            pass
    base._write_json_fresh(Path(task.sidecar_path), report)
    return report


def _initializer_adapter(
    startup_ready_queue,
    startup_release_event,
    baseline_ready_queue,
    candidate_release_event,
    candidate_done_queue,
    expected_namespace: Mapping[str, str | None],
    cpu_ids: Sequence[int],
    timeout_seconds: float,
) -> None:
    global _BASELINE_READY_QUEUE, _CANDIDATE_RELEASE_EVENT, _CANDIDATE_DONE_QUEUE
    # Reuse the fully audited CUDA-clean, full-H100 initializer from the frozen
    # deferred authority.  Its phase IPC slots safely carry this gate's own
    # baseline/candidate barrier objects; it only stores them process-locally.
    deferred_authority._worker_initializer(
        startup_ready_queue,
        startup_release_event,
        baseline_ready_queue,
        candidate_release_event,
        candidate_done_queue,
        EXPECTED_GPU_UUID,
        expected_namespace,
        cpu_ids,
        timeout_seconds,
    )
    _BASELINE_READY_QUEUE = baseline_ready_queue
    _CANDIDATE_RELEASE_EVENT = candidate_release_event
    _CANDIDATE_DONE_QUEUE = candidate_done_queue


class _PersistentABPool:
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
        self.baseline_ready_queue = context.Queue()
        self.candidate_done_queue = context.Queue()
        self.candidate_release_event = context.Event()
        ready_queue = context.Queue()
        release_event = context.Event()
        self._closed = False
        started = time.perf_counter()
        self.pool = context.Pool(
            processes=TOTAL_WORKERS,
            initializer=_initializer_adapter,
            initargs=(
                ready_queue,
                release_event,
                self.baseline_ready_queue,
                self.candidate_release_event,
                self.candidate_done_queue,
                dict(expected_namespace),
                tuple(cpu_ids),
                self.timeout_seconds,
            ),
        )
        try:
            records = [
                ready_queue.get(timeout=self.timeout_seconds)
                for _ in range(TOTAL_WORKERS)
            ]
            pids = {int(row["pid"]) for row in records}
            forkservers = {
                int(row["forkserver_attestation"]["server_pid"])
                for row in records
                if isinstance(row.get("forkserver_attestation"), Mapping)
            }
            checks = {
                "two_unique_workers": len(records) == TOTAL_WORKERS
                and len(pids) == TOTAL_WORKERS,
                "all_initializers_passed": all(
                    row.get("passed") is True for row in records
                ),
                "one_cuda_clean_forkserver": len(forkservers) == 1
                and not forkservers.intersection(pids),
                "single_expected_h100": all(
                    row.get("device_count") == 1
                    and row.get("logical_device") == 0
                    and deferred_authority.authority_gate._normal_uuid(
                        row.get("gpu_uuid")
                    )
                    == deferred_authority.authority_gate._normal_uuid(
                        EXPECTED_GPU_UUID
                    )
                    for row in records
                ),
                "full_h100_no_active_thread_limit": all(
                    row.get("cuda_mps_active_thread_percentage_pre_context")
                    is None
                    for row in records
                ),
                "all_60_cpu_affinities_exact": all(
                    row.get("cpu_affinity") == sorted(cpu_ids) for row in records
                ),
            }
            self.startup_report = {
                "workers": TOTAL_WORKERS,
                "all_ready_seconds": time.perf_counter() - started,
                "worker_pids": sorted(pids),
                "forkserver_pids": sorted(forkservers),
                "checks": checks,
                "passed": all(checks.values()),
                "records": sorted(records, key=lambda row: int(row["pid"])),
            }
            startup_root.mkdir(parents=True, exist_ok=False)
            for row in self.startup_report["records"]:
                base._write_json_fresh(
                    startup_root / f"worker-{row['pid']}.json", row
                )
            summary = dict(self.startup_report)
            summary.pop("records")
            base._write_json_fresh(startup_root / "summary.json", summary)
            if not self.startup_report["passed"]:
                raise GateError(f"startup gate failed: {checks}")
            release_event.set()
        except BaseException:
            release_event.set()
            self.terminate()
            raise
        finally:
            ready_queue.close()
            ready_queue.join_thread()

    def dispatch(self, tasks: Sequence[WorkerABTask]):
        if len(tasks) != TOTAL_WORKERS:
            raise GateError("A/B pool requires exactly two sticky worker tasks")
        return self.pool.map_async(_ab_worker, tasks, chunksize=1)

    def wait_baseline_barrier(self) -> list[dict[str, Any]]:
        rows = [
            self.baseline_ready_queue.get(timeout=self.timeout_seconds)
            for _ in range(TOTAL_WORKERS)
        ]
        checks = {
            "same_two_pids": {int(row["pid"]) for row in rows}
            == set(self.startup_report["worker_pids"]),
            "worker_ordinals_exact": {int(row["worker_ordinal"]) for row in rows}
            == set(range(TOTAL_WORKERS)),
            "all_baselines_passed": all(row.get("passed") is True for row in rows),
        }
        if not all(checks.values()):
            raise GateError(f"baseline barrier failed: {checks}, rows={rows}")
        return sorted(rows, key=lambda row: int(row["worker_ordinal"]))

    def wait_candidate_done(self) -> list[dict[str, Any]]:
        rows = [
            self.candidate_done_queue.get(timeout=self.timeout_seconds)
            for _ in range(TOTAL_WORKERS)
        ]
        checks = {
            "same_two_pids": {int(row["pid"]) for row in rows}
            == set(self.startup_report["worker_pids"]),
            "worker_ordinals_exact": {int(row["worker_ordinal"]) for row in rows}
            == set(range(TOTAL_WORKERS)),
            "all_candidates_passed": all(row.get("passed") is True for row in rows),
        }
        if not all(checks.values()):
            raise GateError(f"candidate endpoint failed: {checks}, rows={rows}")
        return sorted(rows, key=lambda row: int(row["worker_ordinal"]))

    def _close_ipc(self) -> None:
        if self._closed:
            return
        self._closed = True
        for value in (self.baseline_ready_queue, self.candidate_done_queue):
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
        self.candidate_release_event.set()
        try:
            self.pool.terminate()
            self.pool.join()
        except BaseException:
            pass
        self._close_ipc()


def _make_tasks(
    normal_config: dict[str, Any],
    candidate_config: dict[str, Any],
    artifact_root: Path,
    timeout_seconds: float,
) -> tuple[WorkerABTask, ...]:
    return tuple(
        WorkerABTask(
            worker_ordinal=worker,
            scene_indices=tuple(scene_indices),
            normal_config=normal_config,
            candidate_config=candidate_config,
            exception_metrics_root=str(
                artifact_root / "candidate_exception_metrics"
            ),
            sidecar_path=str(
                artifact_root / "worker_sidecars" / f"worker-{worker}.json"
            ),
            release_timeout_seconds=float(timeout_seconds),
        )
        for worker, scene_indices in enumerate(WORKER_SCENE_ASSIGNMENT)
    )


def _load_metric_payloads(root: Path) -> dict[int, dict[str, Any]]:
    metrics_root = root / "runtime_metrics"
    if metrics_root.is_symlink() or not metrics_root.is_dir():
        raise GateError(f"runtime metrics root absent: {metrics_root}")
    files = tuple(sorted(metrics_root.glob("worker-*.json")))
    if len(files) != TOTAL_WORKERS:
        raise GateError(f"expected two metrics files, found {len(files)}")
    result = {}
    for path in files:
        if path.is_symlink() or not path.is_file():
            raise GateError(f"non-regular metrics file: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        pid = int(payload["pid"])
        if path.name != f"worker-{pid}.json" or pid in result:
            raise GateError(f"metrics PID identity mismatch: {path}")
        result[pid] = payload
    return result


def _aggregate_counts(payloads: Mapping[int, Mapping[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for payload in payloads.values():
        counts.update({str(name): int(value) for name, value in payload["counts"].items()})
    return dict(sorted(counts.items()))


def compare_cumulative_metrics(normal_root: Path, candidate_root: Path) -> dict[str, Any]:
    normal = _load_metric_payloads(normal_root)
    candidate = _load_metric_payloads(candidate_root)
    same_pids = set(normal) == set(candidate)
    rows = []
    for pid in sorted(set(normal) | set(candidate)):
        left = normal.get(pid, {})
        right = candidate.get(pid, {})
        deterministic = {
            field: left.get(field) == right.get(field)
            for field in DETERMINISTIC_METRIC_FIELDS
        }
        timing_keys_equal = set(left.get("timings_seconds", {})) == set(
            right.get("timings_seconds", {})
        )
        finite_nonnegative_timings = all(
            math.isfinite(float(value)) and float(value) >= 0
            for payload in (left, right)
            for value in payload.get("timings_seconds", {}).values()
        )
        volatile_types_valid = all(
            isinstance(payload.get(field), (int, float))
            and float(payload[field]) >= 0
            for payload in (left, right)
            for field in VOLATILE_METRIC_FIELDS[1:]
        )
        checks = {
            "full_schema_keys_equal": set(left) == set(right),
            "all_deterministic_cumulative_fields_exact": all(
                deterministic.values()
            ),
            "timing_key_sets_equal": timing_keys_equal,
            "timings_finite_nonnegative": finite_nonnegative_timings,
            "volatile_memory_types_valid": volatile_types_valid,
        }
        rows.append(
            {
                "pid": pid,
                "checks": checks,
                "deterministic_field_checks": deterministic,
                "passed": all(checks.values()),
            }
        )
    normal_counts = _aggregate_counts(normal)
    candidate_counts = _aggregate_counts(candidate)
    checks = {
        "same_persistent_pid_files": same_pids and len(normal) == TOTAL_WORKERS,
        "all_worker_payloads_exact_where_nonvolatile": all(
            row["passed"] for row in rows
        ),
        "aggregate_counts_exact": normal_counts == candidate_counts,
        "18_inputs": int(normal_counts.get("input_wall_logical_count", 0))
        == EXPECTED_INPUTS,
        "1800_qp": int(normal_counts.get("qp_call_count", 0))
        == EXPECTED_QP_CALLS,
        "all_inputs_b2": int(normal_counts.get("qp_batch2_logical_input_count", 0))
        == EXPECTED_INPUTS,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "normal_counts": normal_counts,
        "candidate_counts": candidate_counts,
        "workers": rows,
        "volatile_policy": {
            "numeric_values_not_compared": list(VOLATILE_METRIC_FIELDS),
            "reason": "elapsed time and allocator watermarks are observations, not cumulative scientific state",
            "schema_keys_types_finiteness_still_gated": True,
        },
    }


def _snapshot_immutable(inventory: SmallInventory, fixed_files: Sequence[Path]):
    return {
        "templates": deferred_authority.authority_gate._snapshot_directory(
            TEMPLATE_ROOT, "*.npy"
        ),
        "production_sources": deferred_authority.authority_gate._snapshot_directory(
            PRODUCTION_ROOT, "*.py"
        ),
        "fixed_files": deferred_authority.authority_gate._snapshot_specific_files(
            fixed_files
        ),
        "authority_a1_npy": deferred_authority.authority_gate._snapshot_directory(
            deferred_authority.AUTHORITY_A1_ROOT, "*.npy"
        ),
        "authority_a2_npy": deferred_authority.authority_gate._snapshot_directory(
            deferred_authority.AUTHORITY_A2_ROOT, "*.npy"
        ),
        "authority_a1_metrics": deferred_authority.authority_gate._snapshot_directory(
            deferred_authority.AUTHORITY_A1_ROOT / "runtime_metrics", "*.json"
        ),
        "authority_a2_metrics": deferred_authority.authority_gate._snapshot_directory(
            deferred_authority.AUTHORITY_A2_ROOT / "runtime_metrics", "*.json"
        ),
        "selected_packed_raw_sha256": dict(inventory.raw_sha256),
        "selected_path_order_sha256": inventory.path_order_sha256,
    }


def run_runtime(args: argparse.Namespace) -> int:
    artifact_root = validate_fresh_lab_root(args.artifact_root)
    static = static_report()
    if not static["passed"]:
        raise GateError("static gate failed")
    environment = deferred_authority._runtime_environment_gate()
    cuda_probe = deferred_authority._cuda_client_probe()
    artifact_root.mkdir(parents=True, exist_ok=False)
    base._write_json_fresh(artifact_root / "static_gate.json", static)

    inventory = load_small_inventory()
    fixed_files = (
        base.PROFILE_CONFIG,
        base.PACKED_MANIFEST,
        Path(inventory.dataset_manifest),
        TEMPLATE_ROOT / f"{TEMPLATE_NAME}.npy",
        deferred_authority.AUTHORITY_REPORT,
        Path(deferred_authority.__file__).resolve(),
        Path(inventory_authority.__file__).resolve(),
        Path(__file__).resolve(),
        RUNTIME_LAUNCHER,
        REPOSITORY / "tools/accel_lab/grasp_worker_safe_preload.py",
    )
    immutable_before = _snapshot_immutable(inventory, fixed_files)
    normal_root = artifact_root / "normal"
    candidate_root = artifact_root / "candidate"
    normal_config, candidate_config, config_hashes = make_configs(
        normal_root, candidate_root
    )
    (artifact_root / "worker_sidecars").mkdir()
    tasks = _make_tasks(
        normal_config,
        candidate_config,
        artifact_root,
        float(args.timeout),
    )

    mp.set_forkserver_preload([PRELOAD_MODULE])
    context = mp.get_context("forkserver")
    pool = _PersistentABPool(
        context=context,
        expected_namespace=base._namespace_snapshot(),
        cpu_ids=tuple(environment["affinity_cpu_ids"]),
        startup_root=artifact_root / "startup",
        timeout_seconds=float(args.timeout),
    )
    try:
        normal_start = time.monotonic()
        async_result = pool.dispatch(tasks)
        baseline_rows = pool.wait_baseline_barrier()
        normal_end = time.monotonic()
        candidate_start = time.monotonic()
        pool.candidate_release_event.set()
        candidate_rows = pool.wait_candidate_done()
        candidate_end = max(float(row["ended_monotonic"]) for row in candidate_rows)
        worker_reports = async_result.get(timeout=float(args.timeout))
        pool.close()
    except BaseException:
        pool.terminate()
        raise

    all_worker_passed = all(row.get("passed") is True for row in worker_reports)
    worker_pids = {int(row["pid"]) for row in worker_reports}
    all_scenes = [
        scene
        for row in worker_reports
        for scene in row.get("candidate", {}).get("scenes", [])
    ]
    normal_physical = sum(
        int(scene["flush"]["physical_flush_calls"])
        for row in worker_reports
        for scene in row["normal"]["scenes"]
    )
    candidate_physical = sum(
        int(scene["flush"]["physical_flush_successes"])
        for row in worker_reports
        for scene in row["candidate"]["scenes"]
    )
    candidate_deferred = sum(
        int(scene["flush"]["deferred_logical_flush_calls"])
        for row in worker_reports
        for scene in row["candidate"]["scenes"]
    )
    normal_paths = [
        path
        for row in worker_reports
        for path in row["normal"]["returned_paths"]
    ]
    candidate_paths = [
        path
        for row in worker_reports
        for path in row["candidate"]["returned_paths"]
    ]

    scientific_comparison = deferred_authority.authority_gate._compact_comparison(
        grasp_authority._compare_scientific_outputs(normal_root, candidate_root)
    )
    cumulative_metrics = compare_cumulative_metrics(normal_root, candidate_root)
    normal_success = int(
        cumulative_metrics["normal_counts"].get("successful_grasp_count", 0)
    )
    candidate_success = int(
        cumulative_metrics["candidate_counts"].get("successful_grasp_count", 0)
    )
    output_count = int(scientific_comparison["reference_npy_count"])
    execution_checks = {
        "all_workers_passed": all_worker_passed,
        "same_two_persistent_pids_across_ab": worker_pids
        == set(pool.startup_report["worker_pids"])
        and len(worker_pids) == TOTAL_WORKERS,
        "three_distinct_production_scene_chunks": len(all_scenes) == EXPECTED_SCENES
        and {int(scene["scene_index"]) for scene in all_scenes}
        == set(range(EXPECTED_SCENES))
        and len({tuple(scene["scene_key"]) for scene in all_scenes})
        == EXPECTED_SCENES,
        "normal_nine_physical_flushes": normal_physical
        == EXPECTED_NORMAL_PHYSICAL_FLUSHES,
        "candidate_nine_logical_calls_deferred": candidate_deferred
        == EXPECTED_CANDIDATE_DEFERRED_CALLS,
        "candidate_one_physical_flush_per_scene": candidate_physical
        == EXPECTED_CANDIDATE_PHYSICAL_FLUSHES
        and all(
            scene["flush"]["physical_flush_successes"] == 1
            for scene in all_scenes
        ),
        "candidate_flushes_inside_scene_walls": all(
            scene["flush"]["physical_flush_inside_scene_wall"] is True
            for scene in all_scenes
        ),
        "same_exact_18_logical_paths": sorted(normal_paths)
        == sorted(candidate_paths)
        == sorted(inventory.logical_paths),
        "per_scene_deterministic_metric_deltas_exact": all(
            check["passed"]
            for row in worker_reports
            for check in row["paired_scene_checks"]
        ),
        "exception_finally_probe_every_worker": all(
            row["exception_probe"]["passed"] for row in worker_reports
        ),
        "matched_normal_candidate_resets_clear_constraint_cache": all(
            reset["passed"]
            and reset["process_constraint_entries_after_explicit_clear"] == 0
            and reset["checks"][
                "process_constraint_cache_empty_after_explicit_clear"
            ]
            for row in worker_reports
            for reset in row["matched_resets"].values()
        ),
        "cumulative_metrics_exact": cumulative_metrics["passed"],
        "raw_bytes_and_recursive_arrays_exact": scientific_comparison["exact"]
        is True,
        "successes_discovered_equal_and_nonzero": normal_success
        == candidate_success
        == output_count
        and output_count > 0,
        "worker_cleanup_complete": pool.cleanup_report["passed"] is True,
    }

    global _INVENTORY_CACHE
    _INVENTORY_CACHE = None
    immutable_after = _snapshot_immutable(load_small_inventory(), fixed_files)
    immutable = immutable_before == immutable_after
    gates = {
        "static_gate": static["passed"],
        "resource_mps_uuid_startup": pool.startup_report["passed"],
        "execution": all(execution_checks.values()),
        "inputs_templates_production_authorities_immutable": immutable,
    }
    normal_wall = normal_end - normal_start
    candidate_wall = candidate_end - candidate_start
    report = {
        "schema": "dexonomy-small-multiscene-deferred-metrics-ab-runtime-v1",
        "passed": all(gates.values()),
        "artifact_root": str(artifact_root),
        "static_gate": static,
        "environment": environment,
        "cuda_probe": cuda_probe,
        "config_hashes": config_hashes,
        "startup": pool.startup_report,
        "baseline_barrier_rows": baseline_rows,
        "candidate_endpoint_rows": candidate_rows,
        "worker_reports": worker_reports,
        "cleanup": pool.cleanup_report,
        "flush_counts": {
            "normal_physical": normal_physical,
            "candidate_logical_deferred": candidate_deferred,
            "candidate_physical": candidate_physical,
            "physical_reduction_factor": normal_physical / candidate_physical,
        },
        "wall_seconds": {
            "normal": normal_wall,
            "candidate": candidate_wall,
            "observed_ratio_normal_over_candidate": normal_wall / candidate_wall,
            "not_a_promotion_performance_gate": True,
        },
        "scientific_output_comparison": scientific_comparison,
        "cumulative_metrics_comparison": cumulative_metrics,
        "successful_outputs": {
            "normal_runtime": normal_success,
            "candidate_runtime": candidate_success,
            "recursive_npy_count": output_count,
        },
        "execution_checks": execution_checks,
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
                "normal_physical_flushes": normal_physical,
                "candidate_deferred_logical_calls": candidate_deferred,
                "candidate_physical_flushes": candidate_physical,
                "physical_reduction_factor": normal_physical / candidate_physical,
                "normal_seconds": normal_wall,
                "candidate_seconds": candidate_wall,
                "successful_outputs": output_count,
                "raw_and_array_exact": scientific_comparison["exact"],
                "cumulative_metrics_exact": cumulative_metrics["passed"],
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
