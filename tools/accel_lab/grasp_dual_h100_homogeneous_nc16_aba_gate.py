#!/usr/bin/env python3
"""Homogeneous-NC16, 60-scene, one/two-H100 A/B/A steady-state gate.

This is a lab-only benchmark adapter.  It never edits production code, the
33 Sharpa templates, or packed inputs.  The CPU/static commands select the
canonical first 60 real scenes from the packed n64 dataset and retain only
``15_Fixed_Hook``: ten NC=16 records per scene, 600 records total.

Runtime is authorized only by the companion job-62495 launcher.  A1 and A2
use one H100 with p15; every worker receives one sticky group containing four
complete scenes.  B uses two H100s with p15/card; every worker receives one
sticky group containing two complete scenes.  The wrapper calls production's
``_isolated_scene_chunk_worker`` separately for every scene, so B=2 pairing
can never cross a scene while the process-local shape-graph cache remains
alive across consecutive scenes owned by that worker.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path, PurePosixPath
import resource
import statistics
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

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
from tools.accel_lab import grasp_dual_h100_node_gate as base  # noqa: E402
from tools.accel_lab import grasp_worker_saturation_aba as authority  # noqa: E402


TEMPLATE_NAME = "15_Fixed_Hook"
EXPECTED_SCENES = 60
RECORDS_PER_SCENE = 10
EXPECTED_INPUTS = EXPECTED_SCENES * RECORDS_PER_SCENE
EXPECTED_NC = 16
ADMM_STEPS = 100
EXPECTED_QP_CALLS = EXPECTED_INPUTS * ADMM_STEPS
WORKERS_PER_GPU = 15
CPUS_PER_GPU_LANE = 30
MODE_ORDER = ("single_before", "dual", "single_after")
SAFE_OUTPUT_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/"
    "grasp_dual_h100_homogeneous_nc16_aba"
)
RUNTIME_LAUNCHER = (
    REPOSITORY
    / "tools/accel_lab/run_grasp_dual_h100_homogeneous_nc16_aba_gate.sh"
)
TEMPLATE_ROOT = REPOSITORY / "assets/hand/sharpa/init_tmpl"
PRODUCTION_ROOT = REPOSITORY / "dexonomy"


class GateError(RuntimeError):
    """A static or runtime invariant is not satisfied."""


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    return base._sha256_file(path)


def _rusage_cpu_seconds(value: resource.struct_rusage) -> float:
    return float(value.ru_utime + value.ru_stime)


def _summary(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "mean": None, "median": None, "max": None, "sum": 0.0}
    numbers = [float(value) for value in values]
    return {
        "min": min(numbers),
        "mean": statistics.fmean(numbers),
        "median": statistics.median(numbers),
        "max": max(numbers),
        "sum": sum(numbers),
    }


@dataclass(frozen=True)
class HomogeneousScene:
    canonical_index: int
    scene_key: tuple[str, ...]
    refs: tuple[PackedRecordRef, ...]
    relative_paths: tuple[str, ...]
    logical_paths: tuple[str, ...]


@dataclass(frozen=True)
class HomogeneousInventory:
    scenes: tuple[HomogeneousScene, ...]
    relative_paths: tuple[str, ...]
    logical_paths: tuple[str, ...]
    raw_sha256: Mapping[str, str]
    raw_input_tree_sha256: str
    dataset_id: str
    dataset_manifest: str
    dataset_manifest_sha256: str
    requested_manifest_sha256: str
    template_sha256: str


@dataclass(frozen=True)
class StickySceneTaskGroup:
    """One Pool task whose original scene chunks stay serial in one worker."""

    gpu_id: int
    group_ordinal: int
    scene_chunks: tuple[Any, ...]

    @property
    def params(self) -> tuple[tuple, ...]:
        return tuple(param for chunk in self.scene_chunks for param in chunk.params)

    @property
    def scene_key(self) -> tuple[str, ...]:
        return ("__lab_sticky_scene_group__", str(self.gpu_id), str(self.group_ordinal))

    @property
    def chunk_ordinal(self) -> int:
        return self.group_ordinal


_INVENTORY_CACHE: HomogeneousInventory | None = None


def _contact_count(value: Any) -> int:
    return base._contact_count(value)


def load_homogeneous_inventory() -> HomogeneousInventory:
    """Decode only the selected 600 records and prove all are real NC=16."""

    global _INVENTORY_CACHE
    if _INVENTORY_CACHE is not None:
        return _INVENTORY_CACHE
    if base.PACKED_MANIFEST.is_symlink() or not base.PACKED_MANIFEST.is_file():
        raise GateError(f"packed manifest is not a regular file: {base.PACKED_MANIFEST}")
    template_path = TEMPLATE_ROOT / f"{TEMPLATE_NAME}.npy"
    if template_path.is_symlink() or not template_path.is_file():
        raise GateError(f"selected Sharpa template is missing: {template_path}")

    packed = PackedDatasetManifest(base.PACKED_MANIFEST)
    layout = packed.scene_layout(max_templates=128)
    if TEMPLATE_NAME not in layout.template_names or len(layout.template_names) != 33:
        raise GateError("packed n64 layout is not the immutable 33-template dataset")

    selected_units = []
    for unit in packed.iter_scene_units(max_templates=128, max_records_per_scene=4096):
        refs = tuple(
            ref
            for ref in unit.input_sources
            if PurePosixPath(ref.logical_path).parts[0] == TEMPLATE_NAME
        )
        if len(refs) != RECORDS_PER_SCENE:
            raise GateError(
                f"scene {unit.scene_key} has {len(refs)} {TEMPLATE_NAME} records"
            )
        selected_units.append((tuple(unit.scene_key), refs))
        if len(selected_units) == EXPECTED_SCENES:
            break
    if len(selected_units) != EXPECTED_SCENES:
        raise GateError(f"packed dataset exposes only {len(selected_units)} scenes")

    all_refs = tuple(ref for _key, refs in selected_units for ref in refs)
    grouped: dict[str, list[PackedRecordRef]] = defaultdict(list)
    for ref in all_refs:
        grouped[ref.bundle_path].append(ref)
    raw_sha: dict[str, str] = {}
    nc_mix: Counter[int] = Counter()
    for bundle_name, refs in sorted(grouped.items()):
        with PackedBundleReader(Path(bundle_name)) as reader:
            for ref in refs:
                raw = reader.read_raw(ref.logical_path)
                if ref.logical_path in raw_sha:
                    raise GateError(f"duplicate selected path: {ref.logical_path}")
                raw_sha[ref.logical_path] = _sha256_bytes(raw)
                payload = np.load(io.BytesIO(raw), allow_pickle=True).item()
                nc_mix[_contact_count(payload)] += 1
    if nc_mix != Counter({EXPECTED_NC: EXPECTED_INPUTS}):
        raise GateError(f"selected records are not homogeneous NC16: {dict(nc_mix)}")

    scenes = []
    relative_paths = []
    logical_paths = []
    for index, (scene_key, refs) in enumerate(selected_units):
        relative = tuple(ref.logical_path for ref in refs)
        logical = tuple(
            logical_input_path(str(base.LOGICAL_INPUT_ROOT), ref) for ref in refs
        )
        if len(relative) != len(set(relative)):
            raise GateError(f"scene {scene_key} contains duplicate records")
        scenes.append(HomogeneousScene(index, scene_key, refs, relative, logical))
        relative_paths.extend(relative)
        logical_paths.extend(logical)
    if len(relative_paths) != EXPECTED_INPUTS or len(set(relative_paths)) != EXPECTED_INPUTS:
        raise GateError("the selected 60-scene input is not a unique 600-record set")

    ordered_raw = {path: raw_sha[path] for path in relative_paths}
    dataset_manifest = packed.dataset_manifest_path.resolve()
    _INVENTORY_CACHE = HomogeneousInventory(
        scenes=tuple(scenes),
        relative_paths=tuple(relative_paths),
        logical_paths=tuple(logical_paths),
        raw_sha256=ordered_raw,
        raw_input_tree_sha256=_sha256_bytes(
            json.dumps(ordered_raw, sort_keys=True, separators=(",", ":")).encode()
        ),
        dataset_id=str(packed.dataset["dataset_id"]),
        dataset_manifest=str(dataset_manifest),
        dataset_manifest_sha256=_sha256_file(dataset_manifest),
        requested_manifest_sha256=_sha256_file(base.PACKED_MANIFEST),
        template_sha256=_sha256_file(template_path),
    )
    return _INVENTORY_CACHE


def build_scene_group_plan(gpu_count: int) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Return matched A/B scene groups with exact one-task-per-worker geometry."""

    gpu_count = int(gpu_count)
    if gpu_count == 1:
        lanes = (tuple((i, i + 15, i + 30, i + 45) for i in range(15)),)
    elif gpu_count == 2:
        lanes = (
            tuple((i, i + 30) for i in range(15)),
            tuple((i + 15, i + 45) for i in range(15)),
        )
    else:
        raise GateError("homogeneous gate supports exactly one or two H100s")
    flattened = [index for lane in lanes for group in lane for index in group]
    if sorted(flattened) != list(range(EXPECTED_SCENES)):
        raise GateError("scene group plan is not a disjoint canonical 60-scene cover")
    if any(len(lane) != WORKERS_PER_GPU for lane in lanes):
        raise GateError("every GPU lane must contain exactly 15 sticky tasks")
    expected_per_group = 4 if gpu_count == 1 else 2
    if any(len(group) != expected_per_group for lane in lanes for group in lane):
        raise GateError("sticky task has the wrong number of whole scenes")
    return lanes


def assignment_report() -> dict[str, Any]:
    single = build_scene_group_plan(1)
    dual = build_scene_group_plan(2)
    a_worker_groups = single[0]
    matched = all(
        tuple(dual[0][i] + dual[1][i])
        == (a_worker_groups[i][0], a_worker_groups[i][2], a_worker_groups[i][1], a_worker_groups[i][3])
        for i in range(WORKERS_PER_GPU)
    )
    checks = {
        "single_15_groups_x4_scenes": len(single[0]) == 15
        and all(len(group) == 4 for group in single[0]),
        "dual_two_lanes_15_groups_x2_scenes": len(dual) == 2
        and all(len(lane) == 15 for lane in dual)
        and all(len(group) == 2 for lane in dual for group in lane),
        "single_canonical_disjoint_cover_60": sorted(
            index for group in single[0] for index in group
        ) == list(range(60)),
        "dual_canonical_disjoint_cover_60": sorted(
            index for lane in dual for group in lane for index in group
        ) == list(range(60)),
        "matched_worker_workload_between_a_and_b": matched,
    }
    return {
        "algorithm": (
            "A worker i serially owns scenes [i,i+15,i+30,i+45]; B GPU0 worker i "
            "owns [i,i+30] and GPU1 worker i owns [i+15,i+45]. Each B worker is "
            "therefore an exact two-scene subset of its matched A worker."
        ),
        "single": [[[int(v) for v in group] for group in single[0]]],
        "dual": [
            [[int(v) for v in group] for group in lane] for lane in dual
        ],
        "checks": checks,
        "passed": all(checks.values()),
    }


def runtime_contract() -> dict[str, Any]:
    return {
        "authorized_now": False,
        "node": "crane5",
        "allocation": {"job_id": base.EXPECTED_JOB_ID, "gpus": 2, "cpus": 60},
        "input": {
            "packed_manifest": str(base.PACKED_MANIFEST),
            "canonical_scene_slice": [0, 60],
            "template": TEMPLATE_NAME,
            "scenes": EXPECTED_SCENES,
            "records_per_scene": RECORDS_PER_SCENE,
            "records": EXPECTED_INPUTS,
            "contact_count": EXPECTED_NC,
        },
        "modes": [
            {"name": "single_before", "gpus": [0], "workers": 15, "scenes_per_worker": 4},
            {"name": "dual", "gpus": [0, 1], "workers_per_gpu": 15, "scenes_per_worker": 2},
            {"name": "single_after", "gpus": [0], "workers": 15, "scenes_per_worker": 4},
        ],
        "worker_semantics": (
            "one sticky Pool task per worker; wrapper invokes the original complete-scene "
            "worker once per scene; no cross-scene B2; same-process graph cache retained"
        ),
        "scientific_contract": {
            "admm_steps_per_record": ADMM_STEPS,
            "same_600_paths_in_every_mode": True,
            "a_b_a_recursive_npy_path_raw_and_value_exact": True,
            "success_output_count": "runtime-discovered; never hard-coded",
            "immutable_production_templates_and_packed_raw_inputs": True,
        },
        "measurement": {
            "per_scene_wall_and_runtime_delta": True,
            "cold": "local scene ordinal 0 in each worker",
            "warm": "all later scene ordinals in the same worker process",
            "gpu_power_utilization_memory_per_card": True,
        },
    }


def static_report() -> dict[str, Any]:
    inventory = load_homogeneous_inventory()
    assignment = assignment_report()
    scene_sizes = Counter(len(scene.refs) for scene in inventory.scenes)
    first = inventory.scenes[0]
    last = inventory.scenes[-1]
    source_paths = (
        REPOSITORY / "dexonomy/op/gen_grasp_admm.py",
        REPOSITORY / "dexonomy/qp/qp_batch2_exact.py",
        REPOSITORY / "dexonomy/qp/qp_cuda_graph_exact.py",
        REPOSITORY / "dexonomy/util/admm_mesh_query.py",
        Path(base.__file__).resolve(),
    )
    source_hashes = {
        str(path.relative_to(REPOSITORY)): _sha256_file(path) for path in source_paths
    }
    checks = {
        "canonical_first_60_scenes": len(inventory.scenes) == EXPECTED_SCENES
        and [scene.canonical_index for scene in inventory.scenes] == list(range(60)),
        "exactly_ten_records_per_scene": scene_sizes == Counter({10: 60}),
        "unique_600_paths": len(inventory.relative_paths) == EXPECTED_INPUTS
        and len(set(inventory.relative_paths)) == EXPECTED_INPUTS,
        "only_fixed_hook_template": all(
            PurePosixPath(path).parts[0] == TEMPLATE_NAME
            for path in inventory.relative_paths
        ),
        "all_decoded_nc16": bool(inventory.raw_input_tree_sha256),
        "assignment_geometry": assignment["passed"],
        "launcher_present": RUNTIME_LAUNCHER.is_file(),
        "production_sources_regular": all(path.is_file() and not path.is_symlink() for path in source_paths),
    }
    return {
        "schema": "dexonomy-homogeneous-nc16-60scene-aba-static-v1",
        "scope": "CPU/static only; no CUDA, Slurm, production, template, packed-input, or old-output writes",
        "packed_input": {
            "requested_manifest": str(base.PACKED_MANIFEST),
            "requested_manifest_sha256": inventory.requested_manifest_sha256,
            "dataset_manifest": inventory.dataset_manifest,
            "dataset_manifest_sha256": inventory.dataset_manifest_sha256,
            "dataset_id": inventory.dataset_id,
            "template": TEMPLATE_NAME,
            "template_sha256": inventory.template_sha256,
            "scene_count": len(inventory.scenes),
            "records_per_scene_histogram": {str(k): v for k, v in sorted(scene_sizes.items())},
            "record_count": len(inventory.relative_paths),
            "nc_mix": {str(EXPECTED_NC): EXPECTED_INPUTS},
            "first_scene": {"index": first.canonical_index, "key": list(first.scene_key)},
            "last_scene": {"index": last.canonical_index, "key": list(last.scene_key)},
            "raw_input_tree_sha256": inventory.raw_input_tree_sha256,
            "path_order_sha256": base._order_sha256(inventory.relative_paths),
        },
        "assignment": assignment,
        "source_hashes": source_hashes,
        "runtime_contract": runtime_contract(),
        "checks": checks,
        "passed": all(checks.values()),
    }


def validate_fresh_lab_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    allowed = SAFE_OUTPUT_PARENT.resolve()
    if resolved == allowed or allowed not in resolved.parents:
        raise GateError(f"artifact root must be a fresh child of {allowed}")
    if resolved.exists() or resolved.is_symlink():
        raise GateError(f"refusing to reuse artifact root: {resolved}")
    return resolved


def _assignment_iterator(
    _scene_units: Iterable[Any],
    *,
    cfg_dict: dict[str, Any],
    gpu_ids: Iterable[int],
    process_per_gpu: int,
    **_ignored: Any,
):
    from dexonomy.op.gen_grasp_admm import SceneTaskChunk

    gpu_ids = tuple(int(gpu) for gpu in gpu_ids)
    if int(process_per_gpu) != WORKERS_PER_GPU or len(gpu_ids) not in (1, 2):
        raise GateError("runtime topology must be one/two H100 at p15/card")
    inventory = load_homogeneous_inventory()
    plan = build_scene_group_plan(len(gpu_ids))
    lanes = []
    for lane, (gpu_id, groups) in enumerate(zip(gpu_ids, plan)):
        tasks = []
        for group_ordinal, scene_indices in enumerate(groups):
            chunks = []
            for scene_index in scene_indices:
                scene = inventory.scenes[scene_index]
                params = tuple((ref, cfg_dict, gpu_id) for ref in scene.refs)
                chunks.append(SceneTaskChunk(scene.scene_key, scene_index, params))
            tasks.append(StickySceneTaskGroup(gpu_id, group_ordinal, tuple(chunks)))
        lanes.append(tuple(tasks))
    yield tuple(lanes)


def _runtime_snapshot(runtime: Any) -> dict[str, Any]:
    return {
        "counts": {str(k): int(v) for k, v in runtime.counts.items()},
        "timings_seconds": {str(k): float(v) for k, v in runtime.timings.items()},
        "histograms": {
            str(name): {str(value): int(count) for value, count in values.items()}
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


def _numeric_delta(before: Mapping[str, Any], after: Mapping[str, Any], cast) -> dict[str, Any]:
    result = {}
    for name in sorted(set(before) | set(after)):
        delta = cast(after.get(name, 0)) - cast(before.get(name, 0))
        if delta:
            result[str(name)] = delta
    return result


def _runtime_delta(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    histogram_delta = {}
    before_hist = before["histograms"]
    after_hist = after["histograms"]
    for name in sorted(set(before_hist) | set(after_hist)):
        values = _numeric_delta(before_hist.get(name, {}), after_hist.get(name, {}), int)
        if values:
            histogram_delta[name] = values
    float_delta = {}
    before_float = before["float_stats"]
    after_float = after["float_stats"]
    for name in sorted(set(before_float) | set(after_float)):
        left = before_float.get(name, {})
        right = after_float.get(name, {})
        count_delta = int(right.get("count", 0)) - int(left.get("count", 0))
        sum_delta = float(right.get("sum", 0.0)) - float(left.get("sum", 0.0))
        if count_delta or sum_delta:
            float_delta[name] = {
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
        "histograms": histogram_delta,
        "float_stats": float_delta,
        "mesh_cache_entries_before": int(before["mesh_cache_entries"]),
        "mesh_cache_entries_after": int(after["mesh_cache_entries"]),
    }


def _sticky_scene_group_worker(group: StickySceneTaskGroup) -> list[str]:
    """Run original complete-scene workers serially and record every delta."""

    from dexonomy.op import gen_grasp_admm as grasp_module
    import torch

    if not isinstance(group, StickySceneTaskGroup) or not group.scene_chunks:
        raise GateError("worker received an invalid sticky scene group")
    params = group.params
    cfg_dict = params[0][1]
    gpu_ids = {int(param[2]) for param in params}
    if gpu_ids != {int(group.gpu_id)}:
        raise GateError(f"sticky group crosses GPUs: {gpu_ids}")
    if base._WORKER_INIT_ERROR is not None or base._WORKER_INITIALIZED_GPU != group.gpu_id:
        raise GateError(
            "forkserver worker was not safely initialized for this lane: "
            f"{base._WORKER_INIT_ERROR or base._WORKER_INITIALIZED_GPU}"
        )
    if grasp_module._ISOLATED_WORKER_GPU_ID != group.gpu_id:
        raise GateError("production worker lost its isolated GPU pin")
    actual_uuid = str(torch.cuda.get_device_properties(group.gpu_id).uuid)
    if base._normal_uuid(actual_uuid) != base._normal_uuid(base._WORKER_EXPECTED_UUID):
        raise GateError("forkserver worker GPU UUID changed before real work")

    output_root = Path(str(cfg_dict["save_dir"]))
    cpu_root = output_root / "cpu_metrics"
    scene_root = output_root / "scene_group_metrics"
    cpu_root.mkdir(parents=True, exist_ok=True)
    scene_root.mkdir(parents=True, exist_ok=True)
    before_usage = resource.getrusage(resource.RUSAGE_SELF)
    group_started = time.perf_counter()
    returned_all: list[str] = []
    scene_reports = []
    error_text = None
    try:
        for local_ordinal, scene_chunk in enumerate(group.scene_chunks):
            runtime = grasp_module.mesh_query_runtime()
            before = _runtime_snapshot(runtime)
            scene_started = time.perf_counter()
            returned = None
            scene_error = None
            try:
                # This exact call boundary is the no-cross-scene-B2 contract.
                returned = grasp_module._isolated_scene_chunk_worker(scene_chunk)
                returned_all.extend(returned)
            except BaseException as error:
                scene_error = f"{type(error).__name__}: {error}"
                raise
            finally:
                after = _runtime_snapshot(runtime)
                delta = _runtime_delta(before, after)
                scene_reports.append(
                    {
                        "canonical_scene_index": int(scene_chunk.chunk_ordinal),
                        "scene_key": list(scene_chunk.scene_key),
                        "local_scene_ordinal": local_ordinal,
                        "temperature": "cold" if local_ordinal == 0 else "warm",
                        "cold_first_scene": local_ordinal == 0,
                        "input_count": len(scene_chunk.params),
                        "returned_count": len(returned) if returned is not None else None,
                        "wall_seconds": time.perf_counter() - scene_started,
                        "runtime_delta": delta,
                        "error": scene_error,
                    }
                )
        return returned_all
    except BaseException as error:
        error_text = f"{type(error).__name__}: {error}"
        raise
    finally:
        after_usage = resource.getrusage(resource.RUSAGE_SELF)
        group_wall = time.perf_counter() - group_started
        scene_payload = {
            "schema_version": 1,
            "pid": os.getpid(),
            "gpu_id": int(group.gpu_id),
            "group_ordinal": int(group.group_ordinal),
            "scene_count": len(group.scene_chunks),
            "input_count": len(params),
            "returned_count": len(returned_all),
            "group_wall_seconds": group_wall,
            "error": error_text,
            "scenes": scene_reports,
        }
        authority._write_json_atomic(
            scene_root / f"worker-{os.getpid()}.json", scene_payload
        )
        cpu_payload = {
            "schema_version": 1,
            "pid": os.getpid(),
            "gpu_id": int(group.gpu_id),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "scene_key": list(group.scene_key),
            "chunk_ordinal": int(group.group_ordinal),
            "chunk_input_count": len(params),
            "returned_count": len(returned_all),
            "error": error_text,
            "task_wall_seconds": group_wall,
            "task_cpu_seconds": _rusage_cpu_seconds(after_usage)
            - _rusage_cpu_seconds(before_usage),
            "process_cpu_seconds_at_entry": _rusage_cpu_seconds(before_usage),
            "process_cpu_seconds_at_sidecar": _rusage_cpu_seconds(after_usage),
            "maximum_rss_kib": int(after_usage.ru_maxrss),
        }
        authority._write_json_atomic(cpu_root / f"worker-{os.getpid()}.json", cpu_payload)


def _read_json_records(root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    records = []
    errors = []
    for path in sorted(root.glob("worker-*.json")) if root.is_dir() else []:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as error:
            errors.append(f"{path.name}: {error}")
            continue
        records.append(value)
    return records, errors


def _sum_numeric_maps(values: Iterable[Mapping[str, Any]], cast) -> dict[str, Any]:
    total: dict[str, Any] = defaultdict(cast)
    for value in values:
        for name, amount in value.items():
            total[str(name)] += cast(amount)
    return dict(sorted(total.items()))


def _aggregate_scene_sidecars(
    root: Path,
    gpu_ids: Sequence[int],
) -> dict[str, Any]:
    inventory = load_homogeneous_inventory()
    plan = build_scene_group_plan(len(gpu_ids))
    records, errors = _read_json_records(root)
    expected_workers = len(gpu_ids) * WORKERS_PER_GPU
    if len(records) != expected_workers:
        errors.append(f"worker sidecars={len(records)} expected={expected_workers}")
    pids = [int(value.get("pid", -1)) for value in records]
    if len(set(pids)) != len(pids):
        errors.append("duplicate worker PID in scene sidecars")

    expected_groups = {
        (int(gpu_ids[lane]), group_ordinal): tuple(scene_indices)
        for lane, groups in enumerate(plan)
        for group_ordinal, scene_indices in enumerate(groups)
    }
    seen_groups = {}
    scene_rows = []
    for value in records:
        key = (int(value.get("gpu_id", -1)), int(value.get("group_ordinal", -1)))
        if key in seen_groups:
            errors.append(f"duplicate sticky group {key}")
        seen_groups[key] = value
        rows = value.get("scenes", [])
        actual_indices = tuple(int(row["canonical_scene_index"]) for row in rows)
        if actual_indices != expected_groups.get(key):
            errors.append(
                f"sticky group {key} scenes={actual_indices} expected={expected_groups.get(key)}"
            )
        if value.get("error") is not None:
            errors.append(f"sticky group {key} failed: {value.get('error')}")
        scene_rows.extend(rows)
    if set(seen_groups) != set(expected_groups):
        errors.append("sticky group key coverage mismatch")

    indices = [int(row.get("canonical_scene_index", -1)) for row in scene_rows]
    if sorted(indices) != list(range(EXPECTED_SCENES)):
        errors.append("per-scene sidecars do not cover canonical scenes 0..59 once")
    expected_keys = {scene.scene_key for scene in inventory.scenes}
    observed_keys = {tuple(row.get("scene_key", ())) for row in scene_rows}
    if observed_keys != expected_keys:
        errors.append("per-scene key set differs from the canonical packed selection")

    expected_scenes_per_worker = 4 if len(gpu_ids) == 1 else 2
    if any(int(value.get("scene_count", -1)) != expected_scenes_per_worker for value in records):
        errors.append("one or more workers did not execute its fixed scene count")
    if any(int(row.get("input_count", -1)) != RECORDS_PER_SCENE for row in scene_rows):
        errors.append("one or more scene calls did not retain all ten records")
    if any(int(row.get("returned_count", -1)) != RECORDS_PER_SCENE for row in scene_rows):
        errors.append("one or more scene calls did not return all ten paths")
    if any(row.get("error") is not None for row in scene_rows):
        errors.append("one or more scene calls raised an exception")
    if any(
        bool(row.get("cold_first_scene")) != (int(row.get("local_scene_ordinal", -1)) == 0)
        for row in scene_rows
    ):
        errors.append("cold/warm labels do not match worker-local scene ordinal")

    shape_cache_checks = []
    for row in scene_rows:
        counts = row.get("runtime_delta", {}).get("counts", {})
        cold = bool(row.get("cold_first_scene"))
        check = {
            "canonical_scene_index": int(row.get("canonical_scene_index", -1)),
            "cold": cold,
            "qp_calls_1000": int(counts.get("qp_call_count", 0))
            == RECORDS_PER_SCENE * ADMM_STEPS,
            "batch2_logical_10": int(
                counts.get("qp_batch2_logical_input_count", 0)
            ) == RECORDS_PER_SCENE,
            "five_physical_pairs": int(
                counts.get("grasp_batch2_physical_pair_count", 0)
            ) == RECORDS_PER_SCENE // 2,
            "cold_one_shape_miss_warm_zero": int(
                counts.get("qp_batch2_graph_cache_miss_count", 0)
            ) == (1 if cold else 0),
        }
        check["passed"] = all(
            value for name, value in check.items() if name not in {"canonical_scene_index", "cold"}
        )
        shape_cache_checks.append(check)
    if not all(check["passed"] for check in shape_cache_checks):
        errors.append(
            "per-scene NC16 B2/shape-cache metrics do not prove one cold miss "
            "and zero warm misses"
        )

    cold_warm = {}
    for temperature in ("cold", "warm"):
        rows = [row for row in scene_rows if row.get("temperature") == temperature]
        cold_warm[temperature] = {
            "scene_count": len(rows),
            "wall_seconds": _summary([float(row["wall_seconds"]) for row in rows]),
            "runtime_counts_delta_sum": _sum_numeric_maps(
                (row["runtime_delta"]["counts"] for row in rows), int
            ),
            "runtime_timings_seconds_delta_sum": _sum_numeric_maps(
                (row["runtime_delta"]["timings_seconds"] for row in rows), float
            ),
        }
    expected_cold = expected_workers
    expected_warm = EXPECTED_SCENES - expected_workers
    if cold_warm["cold"]["scene_count"] != expected_cold:
        errors.append("cold scene count does not equal one per worker")
    if cold_warm["warm"]["scene_count"] != expected_warm:
        errors.append("warm scene count does not cover all later worker-local scenes")

    total_counts = _sum_numeric_maps(
        (row["runtime_delta"]["counts"] for row in scene_rows), int
    )
    canonical_payload = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return {
        "passed": not errors,
        "errors": errors[:30],
        "sidecar_root": str(root),
        "worker_file_count": len(records),
        "unique_worker_pid_count": len(set(pids)),
        "fixed_scenes_per_worker": expected_scenes_per_worker,
        "scene_count": len(scene_rows),
        "input_count": sum(int(row.get("input_count", 0)) for row in scene_rows),
        "returned_count": sum(int(row.get("returned_count", 0)) for row in scene_rows),
        "scene_record_sha256": _sha256_bytes(canonical_payload),
        "group_wall_seconds": _summary(
            [float(value.get("group_wall_seconds", 0.0)) for value in records]
        ),
        "cold_warm": cold_warm,
        "runtime_counts_delta_sum": total_counts,
        "discovered_successful_grasp_count": int(
            total_counts.get("successful_grasp_count", 0)
        ),
        "no_cross_scene_b2_evidence": {
            "wrapper_call_unit": "one original SceneTaskChunk at a time",
            "scene_input_count": RECORDS_PER_SCENE,
            "scene_batch2_logical_expected": RECORDS_PER_SCENE,
            "aggregate_batch2_logical_observed": int(
                total_counts.get("qp_batch2_logical_input_count", 0)
            ),
        },
        "shape_graph_cache_evidence": {
            "expected": (
                "each worker's first NC16 scene has exactly one B2 graph-cache "
                "miss; every later scene in that same sticky task has zero misses"
            ),
            "all_scenes_passed": all(
                check["passed"] for check in shape_cache_checks
            ),
            "cold_miss_count": sum(
                int(
                    row.get("runtime_delta", {})
                    .get("counts", {})
                    .get("qp_batch2_graph_cache_miss_count", 0)
                )
                for row in scene_rows
                if row.get("cold_first_scene") is True
            ),
            "warm_miss_count": sum(
                int(
                    row.get("runtime_delta", {})
                    .get("counts", {})
                    .get("qp_batch2_graph_cache_miss_count", 0)
                )
                for row in scene_rows
                if row.get("cold_first_scene") is False
            ),
            "first_failures": [
                check for check in shape_cache_checks if not check["passed"]
            ][:20],
        },
    }


def _validate_path_log(path: Path, expected_paths: Sequence[str]) -> dict[str, Any]:
    lines = tuple(path.read_text(encoding="utf-8").splitlines()) if path.is_file() else ()
    expected = set(expected_paths)
    observed = set(lines)
    return {
        "passed": len(lines) == EXPECTED_INPUTS
        and len(observed) == EXPECTED_INPUTS
        and observed == expected,
        "line_count": len(lines),
        "unique_count": len(observed),
        "set_exact": observed == expected,
        "sequence_sha256": base._order_sha256(lines),
        "missing_count": len(expected - observed),
        "extra_count": len(observed - expected),
    }


def _aggregate_cpu_sidecars(
    root: Path,
    expected_workers: int,
    expected_chunk_size: int,
) -> dict[str, Any]:
    records, errors = _read_json_records(root)
    pids = [int(value.get("pid", -1)) for value in records]
    sizes = [int(value.get("chunk_input_count", 0)) for value in records]
    if len(records) != expected_workers or len(set(pids)) != expected_workers:
        errors.append("CPU sidecar worker count/PID uniqueness mismatch")
    if sizes != [expected_chunk_size] * len(sizes):
        errors.append("CPU sidecar sticky group size mismatch")
    if sum(sizes) != EXPECTED_INPUTS:
        errors.append("CPU sidecars do not account for 600 inputs")
    if any(value.get("error") is not None for value in records):
        errors.append("one or more CPU sidecars contain an error")
    return {
        "passed": not errors,
        "errors": errors[:20],
        "worker_file_count": len(records),
        "unique_worker_pid_count": len(set(pids)),
        "chunk_input_count": {
            "sum": sum(sizes),
            "histogram": {str(k): v for k, v in sorted(Counter(sizes).items())},
        },
        "task_wall_seconds": _summary(
            [float(value.get("task_wall_seconds", 0.0)) for value in records]
        ),
        "task_cpu_seconds_sum": sum(
            float(value.get("task_cpu_seconds", 0.0)) for value in records
        ),
        "maximum_worker_rss_kib": max(
            (int(value.get("maximum_rss_kib", 0)) for value in records), default=None
        ),
    }


def _make_mode_config(label: str, artifact_root: Path, gpu_ids: Sequence[int]):
    return base._make_mode_config(label, artifact_root, gpu_ids)


def _run_mode(
    *,
    label: str,
    gpu_ids: Sequence[int],
    expected_uuids: Sequence[str],
    cpu_sets: Sequence[Sequence[int]],
    cfg: Any,
    cfg_dict: dict[str, Any],
    output_root: Path,
    expected_paths: tuple[str, ...],
    forkserver_context: Any,
    expected_namespace: Mapping[str, str | None],
    startup_timeout_seconds: float,
) -> dict[str, Any]:
    from dexonomy.op import gen_grasp_admm as grasp_module

    original_iterator = grasp_module._iter_scene_gpu_windows
    original_pools = grasp_module._run_scene_local_gpu_pools
    pool_factory = base._ReadyForkserverLanePoolFactory(
        context=forkserver_context,
        gpu_ids=gpu_ids,
        expected_uuids=expected_uuids,
        cpu_sets=cpu_sets,
        expected_namespace=expected_namespace,
        startup_root=output_root.parent / f"{label}_startup_metrics",
        timeout_seconds=startup_timeout_seconds,
    )

    def instrumented_pools(*args, **kwargs):
        if "worker_fn" in kwargs or "pool_factory" in kwargs:
            raise GateError("unexpected preselected scene worker/pool")
        return original_pools(
            *args,
            worker_fn=_sticky_scene_group_worker,
            pool_factory=pool_factory,
            **kwargs,
        )

    grasp_module._iter_scene_gpu_windows = _assignment_iterator
    grasp_module._run_scene_local_gpu_pools = instrumented_pools
    samplers = [authority._NvmlSampler(uuid) for uuid in expected_uuids]
    child_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    self_before = resource.getrusage(resource.RUSAGE_SELF)
    caught = None
    result_count = None
    for sampler in samplers:
        sampler.start()
    started = time.perf_counter()
    try:
        result_count = grasp_module._operate_scene_local_grasp(
            cfg, cfg_dict, process_per_gpu=WORKERS_PER_GPU
        )
    except BaseException as error:
        caught = error
    finally:
        wall = time.perf_counter() - started
        gpu_reports = [sampler.finish() for sampler in samplers]
        self_after = resource.getrusage(resource.RUSAGE_SELF)
        child_after = resource.getrusage(resource.RUSAGE_CHILDREN)
        grasp_module._iter_scene_gpu_windows = original_iterator
        grasp_module._run_scene_local_gpu_pools = original_pools
    if caught is not None:
        authority._write_json_atomic(
            output_root.parent / f"{label}_failed.json",
            {
                "label": label,
                "error": f"{type(caught).__name__}: {caught}",
                "wall_seconds": wall,
                "gpus": gpu_reports,
            },
        )
        raise caught
    if pool_factory.report is None or pool_factory.call_count != len(gpu_ids):
        raise GateError("forkserver readiness report/call count is incomplete")

    expected_workers = len(gpu_ids) * WORKERS_PER_GPU
    runtime = authority._aggregate_worker_metrics(output_root / "runtime_metrics")
    expected_group_size = 40 if len(gpu_ids) == 1 else 20
    cpu = _aggregate_cpu_sidecars(
        output_root / "cpu_metrics", expected_workers, expected_group_size
    )
    affinity = base._aggregate_affinity_sidecars(
        output_root / "cpu_metrics", gpu_ids, cpu_sets
    )
    scene_metrics = _aggregate_scene_sidecars(
        output_root / "scene_group_metrics", gpu_ids
    )
    path_log = _validate_path_log(Path(str(cfg.log_path)), expected_paths)
    child_cpu = _rusage_cpu_seconds(child_after) - _rusage_cpu_seconds(child_before)
    parent_cpu = _rusage_cpu_seconds(self_after) - _rusage_cpu_seconds(self_before)
    counts = runtime.get("counts", {})
    logical_count = int(counts.get("input_wall_logical_count", 0))
    qp_count = int(counts.get("qp_call_count", 0))
    successful_count = int(counts.get("successful_grasp_count", 0))
    batch2_logical = int(counts.get("qp_batch2_logical_input_count", 0))
    physical_pairs = int(counts.get("grasp_batch2_physical_pair_count", 0))
    gpu_sampling = all(
        not report["errors"]
        and int(report["sample_count"]) >= 10
        and report["gpu_util_percent"]["max"] is not None
        for report in gpu_reports
    )
    admitted_cpus = len(gpu_ids) * CPUS_PER_GPU_LANE
    report = {
        "mode": label,
        "gpu_ids": list(gpu_ids),
        "workers_per_gpu": WORKERS_PER_GPU,
        "cpus_per_gpu_lane": CPUS_PER_GPU_LANE,
        "outer_workers": expected_workers,
        "scenes_per_worker": 4 if len(gpu_ids) == 1 else 2,
        "result_count": int(result_count),
        "successful_grasp_count_runtime_discovered": successful_count,
        "wall_seconds": wall,
        "records_per_second": EXPECTED_INPUTS / wall,
        "scenes_per_second": EXPECTED_SCENES / wall,
        "child_cpu_seconds": child_cpu,
        "parent_cpu_seconds": parent_cpu,
        "child_cpu_utilization_fraction_of_outer_workers": child_cpu
        / (wall * expected_workers),
        "child_cpu_utilization_fraction_of_admitted_lane_cpus": child_cpu
        / (wall * admitted_cpus),
        "forkserver_startup": pool_factory.report,
        "gpus": {str(gpu): value for gpu, value in zip(gpu_ids, gpu_reports)},
        "path_log": path_log,
        "runtime_metrics": runtime,
        "cpu_worker_sidecars": cpu,
        "cpu_affinity_sidecars": affinity,
        "per_scene_metrics": scene_metrics,
        "phase_summary": _phase_summary(runtime),
        "gates": {
            "result_count_600": int(result_count) == EXPECTED_INPUTS,
            "path_set_600": path_log["passed"],
            "runtime_worker_count": runtime.get("worker_file_count") == expected_workers,
            "logical_input_count_600": logical_count == EXPECTED_INPUTS,
            "qp_call_count_60000": qp_count == EXPECTED_QP_CALLS,
            "all_600_inputs_b2_within_scene": batch2_logical == EXPECTED_INPUTS
            and physical_pairs == EXPECTED_INPUTS // 2,
            "cpu_sidecars": cpu["passed"] and affinity["passed"],
            "sticky_per_scene_sidecars": scene_metrics["passed"],
            "per_scene_runtime_delta_equals_aggregate": scene_metrics[
                "runtime_counts_delta_sum"
            ] == counts,
            "per_scene_success_delta_equals_runtime": scene_metrics[
                "discovered_successful_grasp_count"
            ] == successful_count,
            "safe_forkserver": pool_factory.report["passed"] is True,
            "gpu_sampling": gpu_sampling,
        },
    }
    report["passed"] = all(report["gates"].values())
    authority._write_json_atomic(output_root.parent / f"{label}_run.json", report)
    return report


def _phase_summary(runtime: Mapping[str, Any]) -> dict[str, Any]:
    previous = authority.EXPECTED_INPUTS
    authority.EXPECTED_INPUTS = EXPECTED_INPUTS
    try:
        return authority._phase_summary(dict(runtime))
    finally:
        authority.EXPECTED_INPUTS = previous


def run_runtime(args: argparse.Namespace) -> int:
    expected_uuids = base._split_csv(args.expected_gpu_uuids)
    artifact_root = validate_fresh_lab_root(args.artifact_root)
    environment = base._runtime_environment_gate(args.expected_job_id, expected_uuids)
    cuda_probe = base._cuda_client_probe(expected_uuids)
    static = static_report()
    if not static["passed"]:
        raise GateError("CPU/static admission report failed")
    artifact_root.mkdir(parents=True, exist_ok=False)
    base._write_json_fresh(artifact_root / "static_gate.json", static)

    allocated_cpus = tuple(environment["allocated_cpu_ids"])
    cpu_sets = base.partition_cpu_sibling_groups(
        allocated_cpus, base._system_cpu_topology(allocated_cpus)
    )
    inventory = load_homogeneous_inventory()
    mode_specs = (
        ("single_before", (0,), (expected_uuids[0],), (cpu_sets[0],)),
        ("dual", (0, 1), tuple(expected_uuids), cpu_sets),
        ("single_after", (0,), (expected_uuids[0],), (cpu_sets[0],)),
    )
    mode_cfgs = {}
    config_hashes = {}
    production_gates = {}
    for label, gpu_ids, _uuids, _cpus in mode_specs:
        cfg, cfg_dict, output_root, production_gate = _make_mode_config(
            label, artifact_root, gpu_ids
        )
        mode_cfgs[label] = (cfg, cfg_dict, output_root)
        config_hashes[label] = base._normalized_semantic_config(cfg_dict, output_root)
        production_gates[label] = production_gate
    if len(set(config_hashes.values())) != 1:
        raise GateError(f"mode configs differ beyond topology/output: {config_hashes}")

    template_snapshots = [authority._directory_snapshot(TEMPLATE_ROOT, "*.npy")]
    source_snapshots = [authority._directory_snapshot(PRODUCTION_ROOT, "*.py")]
    input_tree_before = inventory.raw_input_tree_sha256
    mp.set_forkserver_preload([base.PRELOAD_MODULE])
    forkserver_context = mp.get_context("forkserver")
    expected_namespace = base._namespace_snapshot()
    runs = {}
    for label, gpu_ids, uuids, cpus in mode_specs:
        cfg, cfg_dict, output_root = mode_cfgs[label]
        runs[label] = _run_mode(
            label=label,
            gpu_ids=gpu_ids,
            expected_uuids=uuids,
            cpu_sets=cpus,
            cfg=cfg,
            cfg_dict=cfg_dict,
            output_root=output_root,
            expected_paths=inventory.logical_paths,
            forkserver_context=forkserver_context,
            expected_namespace=expected_namespace,
            startup_timeout_seconds=float(args.startup_timeout),
        )
        template_snapshots.append(authority._directory_snapshot(TEMPLATE_ROOT, "*.npy"))
        source_snapshots.append(authority._directory_snapshot(PRODUCTION_ROOT, "*.py"))

    comparisons = {
        "single_before_vs_dual": base._compact_scientific_comparison(
            authority._compare_scientific_outputs(
                artifact_root / "single_before", artifact_root / "dual"
            )
        ),
        "single_before_vs_single_after": base._compact_scientific_comparison(
            authority._compare_scientific_outputs(
                artifact_root / "single_before", artifact_root / "single_after"
            )
        ),
        "dual_vs_single_after": base._compact_scientific_comparison(
            authority._compare_scientific_outputs(
                artifact_root / "dual", artifact_root / "single_after"
            )
        ),
    }
    success_counts = {
        label: int(run["successful_grasp_count_runtime_discovered"])
        for label, run in runs.items()
    }
    discovered_success = next(iter(success_counts.values()))
    exact = all(value["exact"] for value in comparisons.values())
    comparison_counts_match_discovered = all(
        value["reference_npy_count"] == discovered_success
        and value["candidate_npy_count"] == discovered_success
        for value in comparisons.values()
    )
    template_gate = authority._snapshot_comparison(*template_snapshots)
    source_gate = authority._snapshot_comparison(*source_snapshots)
    global _INVENTORY_CACHE
    _INVENTORY_CACHE = None
    input_tree_after = load_homogeneous_inventory().raw_input_tree_sha256
    immutable = bool(
        template_gate["equal"]
        and source_gate["equal"]
        and input_tree_before == input_tree_after
    )
    forkserver_pids = {
        int(pid)
        for run in runs.values()
        for pid in run["forkserver_startup"].get("forkserver_pids", [])
    }
    one_forkserver = len(forkserver_pids) == 1 and all(
        run["forkserver_startup"].get("start_method") == "forkserver"
        and run["forkserver_startup"].get("passed") is True
        for run in runs.values()
    )
    success_equal = len(set(success_counts.values())) == 1
    single_walls = (
        float(runs["single_before"]["wall_seconds"]),
        float(runs["single_after"]["wall_seconds"]),
    )
    dual_wall = float(runs["dual"]["wall_seconds"])
    faster_single = min(single_walls)
    speedup = faster_single / dual_wall
    valid = bool(
        static["passed"]
        and all(run["passed"] for run in runs.values())
        and exact
        and comparison_counts_match_discovered
        and success_equal
        and immutable
        and one_forkserver
    )
    report = {
        "schema": "dexonomy-homogeneous-nc16-60scene-aba-runtime-v1",
        "passed": valid,
        "artifact_root": str(artifact_root),
        "environment": environment,
        "cuda_probe": cuda_probe,
        "runtime_contract": runtime_contract(),
        "cpu_lane_sets": [list(lane) for lane in cpu_sets],
        "config_hashes": config_hashes,
        "same_semantic_config_except_topology_and_output": len(set(config_hashes.values())) == 1,
        "production_profile_gates": production_gates,
        "runs": runs,
        "scientific_output_comparisons": comparisons,
        "successful_grasp_count": {
            "runtime_discovered_by_mode": success_counts,
            "equal_across_modes": success_equal,
            "discovered_value": discovered_success,
            "npy_counts_match_discovered": comparison_counts_match_discovered,
        },
        "forkserver": {
            "forkserver_pids": sorted(forkserver_pids),
            "one_cuda_clean_server_for_aba": one_forkserver,
            "preload_module": base.PRELOAD_MODULE,
        },
        "immutability": {
            "templates": template_gate,
            "production_sources": source_gate,
            "packed_raw_input_tree_before": input_tree_before,
            "packed_raw_input_tree_after": input_tree_after,
            "passed": immutable,
        },
        "throughput": {
            "single_walls_seconds": list(single_walls),
            "single_bracket_relative_spread": (max(single_walls) - min(single_walls))
            / statistics.fmean(single_walls),
            "dual_wall_seconds": dual_wall,
            "dual_speedup_vs_faster_single": speedup,
            "dual_scaling_efficiency": speedup / 2.0,
            "cold_warm_by_mode": {
                label: run["per_scene_metrics"]["cold_warm"]
                for label, run in runs.items()
            },
        },
        "gates": {
            "all_runtime_modes_valid": all(run["passed"] for run in runs.values()),
            "all_a_b_a_recursive_raw_exact": exact,
            "dynamic_success_counts_equal": success_equal
            and comparison_counts_match_discovered,
            "one_cuda_clean_forkserver": one_forkserver,
            "immutable_inputs_templates_sources": immutable,
        },
    }
    authority._write_json_atomic(artifact_root / "report.json", report)
    print(
        json.dumps(
            {
                "passed": valid,
                "artifact_root": str(artifact_root),
                "successful_grasp_count_runtime_discovered": discovered_success,
                "single_walls_seconds": list(single_walls),
                "dual_wall_seconds": dual_wall,
                "dual_speedup_vs_faster_single": speedup,
                "dual_scaling_efficiency": speedup / 2.0,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if valid else 1


def cpu_fixture_command(artifact_root: Path) -> int:
    root = validate_fresh_lab_root(artifact_root)
    report = static_report()
    root.mkdir(parents=True, exist_ok=False)
    base._write_json_fresh(root / "static_gate.json", report)
    summary = {
        "schema": "dexonomy-homogeneous-nc16-60scene-cpu-fixture-v1",
        "passed": report["passed"],
        "artifact_root": str(root),
        "runtime_authorized": False,
        "scenes": report["packed_input"]["scene_count"],
        "records": report["packed_input"]["record_count"],
        "nc_mix": report["packed_input"]["nc_mix"],
    }
    base._write_json_fresh(root / "report.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["passed"] else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("static-audit")
    cpu = subparsers.add_parser("cpu-fixture")
    cpu.add_argument("artifact_root", type=Path)
    subparsers.add_parser("runtime-plan")
    runtime = subparsers.add_parser("run")
    runtime.add_argument("artifact_root", type=Path)
    runtime.add_argument("--expected-job-id", required=True)
    runtime.add_argument("--expected-gpu-uuids", required=True)
    runtime.add_argument("--startup-timeout", type=float, default=180.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "static-audit":
        report = static_report()
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["passed"] else 1
    if args.command == "cpu-fixture":
        return cpu_fixture_command(args.artifact_root)
    if args.command == "runtime-plan":
        print(json.dumps(runtime_contract(), indent=2, sort_keys=True))
        return 0
    if args.command == "run":
        return run_runtime(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
