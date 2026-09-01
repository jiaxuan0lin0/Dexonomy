#!/usr/bin/env python3
"""Lab-only B8/B16/B32/B64 Sharpa NC16 GPU-island gate.

The gate consumes only unique, real ``15_Fixed_Hook`` records from the
canonical packed n64 dataset.  It has two deliberately separate layouts:

``diverse``
    Spread lanes over the canonical first 60 scenes.  B64 contains one record
    from every scene plus four second records.  This is the production-real
    cross-geometry capacity test.

``scene_local``
    Fill complete scene-local records before moving to the next scene.  This
    is the favorable upper bound for grouping Warp queries, but still contains
    no duplicated lane or synthetic/static QP.

For every width the runtime sequence is A1/B/A2 in fresh child processes.  A
uses the unchanged scalar state-machine boundaries and QP solver, splitting
the original solve/backward/commit helper only to place non-synchronizing CUDA
events.  B groups Warp
queries only when the packed scene key is identical, capture-unrolls every
Torch preprocess/residual lane so the original single-sample reduction ranks
remain unchanged, runs fresh CPU Clarabel calls in a bounded thread pool, and
commits every lane in canonical order.  MuJoCo/Sharpa hand work remains the
unchanged scalar helper and is timed separately.

The default three steps are consecutive dynamic ADMM steps.  Static replays,
duplicated lanes, cached fixed P/q solves, early stopping, output publication,
and production/template edits are outside this gate.  Every projection,
backward, object commit and hand/dual commit is raw-byte fingerprinted per
lane and step; B is eligible for timing interpretation only when A1 == B == A2.

Static-audit does not import Torch, Warp, MuJoCo or Clarabel.  Runtime is
accepted only from the companion one-GPU job-62495 launcher.  All artifacts
must be fresh children of the dedicated lab output directory.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import statistics
import subprocess
import sys
import time
import traceback
from typing import Any, Iterable, Mapping, Sequence


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from dexonomy.util.packed_dataset import PackedBundleReader, PackedRecordRef
from tools.accel_lab import grasp_dual_h100_homogeneous_nc16_aba_gate as inventory_gate
from tools.accel_lab import grasp_dual_h100_node_gate as dataset_gate


WIDTHS = (8, 16, 32, 64)
LAYOUTS = ("diverse", "scene_local")
TEMPLATE_NAME = "15_Fixed_Hook"
SCENE_COUNT = 60
RECORDS_PER_SCENE = 10
NC = 16
DEFAULT_STEPS = 3
EXPECTED_JOB_ID = "62495"
EXPECTED_GPU_UUID = "GPU-72c40760-0a8c-35d5-450a-de42413b0031"
ALLOWED_OUTPUT_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_nc16_gpu_island_width"
)
LAUNCHER = REPOSITORY / "tools/accel_lab/run_grasp_nc16_gpu_island_width_gate.sh"
BREAKDOWN_REPORT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/"
    "persistent_owner_breakdown_nc16_w8_job62495_r1/report.json"
)
GEOMETRY_REPORT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/"
    "grasp_geometry_reuse_gpu_job62495_r1/report.json"
)
PRODUCTION_SOURCES = (
    REPOSITORY / "dexonomy/op/gen_grasp_admm.py",
    REPOSITORY / "dexonomy/qp/qp_single.py",
    REPOSITORY / "dexonomy/qp/qp_batch2_exact.py",
    REPOSITORY / "dexonomy/qp/qp_batch_residual_oracle.py",
    REPOSITORY / "dexonomy/qp/qp_cuda_graph_prototype.py",
    REPOSITORY / "dexonomy/util/admm_mesh_query.py",
)
ORIGINAL_TEMPLATES = REPOSITORY / "assets/hand/sharpa/init_tmpl"


class GateError(RuntimeError):
    """Fail-closed lab contract error."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GateError(message)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_fresh(path: Path, value: Any) -> None:
    _require(not path.exists() and not path.is_symlink(), f"refusing existing {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise GateError(f"expected JSON object: {path}")
    return value


def fresh_artifact_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    allowed = ALLOWED_OUTPUT_PARENT.resolve()
    _require(
        resolved != allowed and allowed in resolved.parents,
        f"artifact root must be a fresh child of {allowed}",
    )
    _require(
        not resolved.exists() and not resolved.is_symlink(),
        f"artifact root exists: {resolved}",
    )
    return resolved


def _bit_reversal_scene_order() -> tuple[int, ...]:
    """Return a nested, spatially spread canonical order over 60 scenes."""

    values = []
    for value in range(64):
        reversed_value = int(f"{value:06b}"[::-1], 2)
        if reversed_value < SCENE_COUNT:
            values.append(reversed_value)
    result = tuple(values)
    _require(len(result) == SCENE_COUNT and set(result) == set(range(SCENE_COUNT)),
             "scene permutation is not a canonical cover")
    return result


SCENE_SPREAD_ORDER = _bit_reversal_scene_order()


def lane_coordinates(layout: str, width: int) -> tuple[tuple[int, int], ...]:
    """Select unique (scene index, within-scene record index) coordinates."""

    layout = str(layout)
    width = int(width)
    _require(layout in LAYOUTS, f"unknown layout: {layout}")
    _require(width in WIDTHS, f"unsupported width: {width}")
    if layout == "scene_local":
        coordinates = tuple(
            (lane // RECORDS_PER_SCENE, lane % RECORDS_PER_SCENE)
            for lane in range(width)
        )
    else:
        first = [(scene, 0) for scene in SCENE_SPREAD_ORDER]
        tail = [(scene, 1) for scene in SCENE_SPREAD_ORDER[: width - SCENE_COUNT]]
        coordinates = tuple((first + tail)[:width])
    _require(len(coordinates) == width, "lane plan width changed")
    _require(len(set(coordinates)) == width, "lane plan contains duplicates")
    _require(
        all(0 <= scene < SCENE_COUNT and 0 <= record < RECORDS_PER_SCENE
            for scene, record in coordinates),
        "lane plan coordinate escaped the frozen inventory",
    )
    return coordinates


def _lane_record(
    inventory: inventory_gate.HomogeneousInventory,
    scene_index: int,
    record_index: int,
) -> dict[str, Any]:
    scene = inventory.scenes[scene_index]
    ref = scene.refs[record_index]
    return {
        "scene_index": int(scene_index),
        "record_index": int(record_index),
        "scene_key": list(scene.scene_key),
        "bundle_path": str(ref.bundle_path),
        "logical_path": str(ref.logical_path),
        "logical_input_path": str(scene.logical_paths[record_index]),
        "raw_sha256": str(inventory.raw_sha256[ref.logical_path]),
    }


def width_plan(
    inventory: inventory_gate.HomogeneousInventory,
    layout: str,
    width: int,
) -> dict[str, Any]:
    coordinates = lane_coordinates(layout, width)
    lanes = [
        {"lane": lane, **_lane_record(inventory, scene, record)}
        for lane, (scene, record) in enumerate(coordinates)
    ]
    scene_counts = Counter(tuple(item["scene_key"]) for item in lanes)
    geometry_groups: list[dict[str, Any]] = []
    group_index: dict[tuple[str, ...], int] = {}
    for item in lanes:
        key = tuple(item["scene_key"])
        if key not in group_index:
            group_index[key] = len(geometry_groups)
            geometry_groups.append({"scene_key": list(key), "lanes": []})
        geometry_groups[group_index[key]]["lanes"].append(int(item["lane"]))
    return {
        "layout": layout,
        "width": int(width),
        "contact_count": NC,
        "unique_lane_count": len({item["logical_path"] for item in lanes}),
        "unique_scene_count": len(scene_counts),
        "maximum_lanes_per_scene": max(scene_counts.values()),
        "has_duplicate_lane": len({item["logical_path"] for item in lanes}) != width,
        "geometry_groups": geometry_groups,
        "lanes": lanes,
    }


def _source_snapshot() -> dict[str, str]:
    return {
        str(path.relative_to(REPOSITORY)): _sha256_file(path)
        for path in PRODUCTION_SOURCES
    }


def _template_snapshot() -> dict[str, Any]:
    paths = sorted(ORIGINAL_TEMPLATES.glob("*.npy"))
    _require(len(paths) == 33, f"expected 33 templates, found {len(paths)}")
    files = {path.name: _sha256_file(path) for path in paths}
    return {
        "count": len(paths),
        "files": files,
        "sha256": _sha256_bytes(
            json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
        ),
    }


def _selected_input_snapshot(plan: Mapping[str, Any]) -> dict[str, str]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for lane in plan["lanes"]:
        grouped[str(lane["bundle_path"])].append(lane)
    result: dict[str, str] = {}
    for bundle, lanes in sorted(grouped.items()):
        with PackedBundleReader(Path(bundle)) as reader:
            for lane in lanes:
                raw = reader.read_raw(str(lane["logical_path"]))
                digest = _sha256_bytes(raw)
                _require(
                    digest == lane["raw_sha256"],
                    f"selected packed payload changed: {lane['logical_path']}",
                )
                result[str(lane["logical_path"])] = digest
    return dict(sorted(result.items()))


def static_audit(layouts: Sequence[str] = LAYOUTS) -> dict[str, Any]:
    layouts = tuple(str(value) for value in layouts)
    _require(layouts and set(layouts).issubset(LAYOUTS), "invalid static layouts")
    inventory = inventory_gate.load_homogeneous_inventory()
    plans = [
        width_plan(inventory, layout, width)
        for layout in layouts
        for width in WIDTHS
    ]
    source_text = {
        str(path.relative_to(REPOSITORY)): path.read_text(encoding="utf-8")
        for path in PRODUCTION_SOURCES
    }
    breakdown = _load_json(BREAKDOWN_REPORT)
    geometry = _load_json(GEOMETRY_REPORT)
    checks = {
        "inventory_has_60_scenes": len(inventory.scenes) == SCENE_COUNT,
        "inventory_has_600_unique_records": (
            len(inventory.relative_paths) == SCENE_COUNT * RECORDS_PER_SCENE
            and len(set(inventory.relative_paths)) == SCENE_COUNT * RECORDS_PER_SCENE
        ),
        "inventory_is_fixed_hook": all(
            PurePosixPath(path).parts[0] == TEMPLATE_NAME
            for path in inventory.relative_paths
        ),
        "all_width_plans_unique": all(
            item["unique_lane_count"] == item["width"]
            and not item["has_duplicate_lane"]
            for item in plans
        ),
        "diverse_b64_covers_60_scenes": any(
            item["layout"] == "diverse"
            and item["width"] == 64
            and item["unique_scene_count"] == 60
            for item in plans
        ) if "diverse" in layouts else True,
        "scene_local_b64_is_real_7_scene_upper_bound": any(
            item["layout"] == "scene_local"
            and item["width"] == 64
            and item["unique_scene_count"] == 7
            and item["maximum_lanes_per_scene"] == 10
            for item in plans
        ) if "scene_local" in layouts else True,
        "persistent_b8_authority_passed": bool(breakdown["passed"]),
        "persistent_b8_raw_exact": bool(
            breakdown["gates"]["all_four_waves_raw_exact_to_r4"]
        ),
        "geometry_report_is_negative_not_promoted": not bool(geometry["passed"]),
        "production_has_original_scalar_boundaries": all(
            marker in source_text["dexonomy/op/gen_grasp_admm.py"]
            for marker in (
                "def _begin_batch2_object_step",
                "def _project_batch2_object_step",
                "def _finish_batch2_object_step",
                "def _advance_batch2_hand_dual",
                "def _solve_batch2_context_serially",
            )
        ),
        "exact_preprocess_is_capture_time_unrolled": all(
            marker in source_text[
                "dexonomy/qp/qp_cuda_graph_prototype.py"
            ] + source_text["dexonomy/qp/qp_batch_residual_oracle.py"]
            for marker in (
                "class GraspMatrixModule",
                "class ExactUnrolledBatchedResidual",
                "for index in range(self.batch_size)",
            )
        ),
        "launcher_exists": LAUNCHER.is_file(),
    }
    return {
        "schema": "dexonomy-sharpa-nc16-gpu-island-width-static-v1",
        "passed": all(checks.values()),
        "checks": checks,
        "scope": {
            "template": TEMPLATE_NAME,
            "contact_count": NC,
            "source_scene_count": SCENE_COUNT,
            "records_per_scene": RECORDS_PER_SCENE,
            "widths": list(WIDTHS),
            "layouts": list(layouts),
            "runtime_steps": DEFAULT_STEPS,
            "early_stop_allowed": False,
            "repeated_lanes_allowed": False,
            "fixed_cached_pq_allowed": False,
        },
        "scientific_contract": {
            "mode_order": ["scalar_before", "wide_island", "scalar_after"],
            "exactness": (
                "every lane/step projection, backward, object commit and "
                "hand/dual commit must have identical dtype/shape/raw bytes"
            ),
            "reduction_order": (
                "Torch preprocess/residual is capture-time Python-unrolled; "
                "each lane retains the original single-sample tensor rank and "
                "reduction dimension. Commit reductions remain a lane loop."
            ),
            "geometry_rule": (
                "Warp points may be concatenated only inside one exact packed "
                "scene key and only when every state shares the same cached "
                "Warp query object. Cross-scene meshes are never merged."
            ),
            "claim_rule": (
                "A component tens-fold claim requires A1/B/A2 raw exactness, "
                "unique real lanes, dynamic consecutive steps, equal lane work, "
                "and measured GPU-event time. It is never an endpoint/epoch claim."
            ),
        },
        "plans": plans,
        "frozen_evidence": {
            "persistent_breakdown": {
                "path": str(BREAKDOWN_REPORT),
                "sha256": _sha256_file(BREAKDOWN_REPORT),
                "b8_gpu_util_mean_percent": breakdown["gpu_telemetry"][
                    "gpu_util_percent"
                ]["mean"],
                "b8_gpu_memory_peak_mib": breakdown["gpu_telemetry"][
                    "memory_used_mib"
                ]["max"],
            },
            "geometry_gate_negative_control": {
                "path": str(GEOMETRY_REPORT),
                "sha256": _sha256_file(GEOMETRY_REPORT),
                "passed": geometry["passed"],
                "reason": geometry["decision"],
            },
        },
        "immutability": {
            "templates": _template_snapshot(),
            "production_sources": _source_snapshot(),
            "packed_manifest": {
                "path": str(dataset_gate.PACKED_MANIFEST),
                "sha256": _sha256_file(dataset_gate.PACKED_MANIFEST),
                "dataset_id": inventory.dataset_id,
            },
        },
        "sources": {
            "gate": _sha256_file(Path(__file__).resolve()),
            "launcher": _sha256_file(LAUNCHER) if LAUNCHER.is_file() else None,
        },
    }


def _normal_uuid(value: str) -> str:
    return str(value).lower().removeprefix("gpu-").replace("-", "")


def _validate_child_environment(spec: Mapping[str, Any]) -> dict[str, Any]:
    import torch

    expected = str(spec["expected_gpu_uuid"])
    _require(torch.cuda.device_count() == 1, "child requires one visible GPU")
    actual = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    _require(
        _normal_uuid(actual) == _normal_uuid(expected),
        f"GPU UUID mismatch: expected {expected}, observed {actual}",
    )
    thread_env = {
        name: os.environ.get(name)
        for name in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    }
    _require(all(value == "1" for value in thread_env.values()),
             f"native thread counts are not pinned: {thread_env}")
    return {"gpu_uuid": actual, "native_thread_environment": thread_env}


def _mode_config(spec: Mapping[str, Any]):
    from tools.check_grasp_scene_worker_330_exact import _scene_config_dict

    output = Path(spec["output_root"])
    config = _scene_config_dict(
        dataset_gate.PROFILE_CONFIG,
        dataset_gate.LOGICAL_INPUT_ROOT,
        output,
        int(spec["gpu"]),
    )
    config["strict_worker_errors"] = True
    config["legacy_api"] = False
    config["hand_name"] = "sharpa"
    config["tmpl_upd_mode"] = "hybrid"
    grasp = config["op"]["grasp"]
    grasp.update(
        {
            "device": "cuda",
            "mesh_query_backend": "warp_raw",
            "mesh_cache_size": 64,
            "mujoco_model_backend": "scene_cache",
            "mujoco_model_cache_size": 64,
            "qp_backend": "clarabel_cpu",
            "runtime_backend": "exact_cache",
            "step": int(spec["steps"]),
            "step_obj": 1,
            "step_hand": 1,
            "substep": 10,
            "rho_admm": 1e3,
            "lr_obj": 2e-4,
            "square_res": True,
            "fix_hand_local_cp": False,
            "opt_miu_coef": [0.1, 0.0],
            "runtime_metrics_dir": str(output / "runtime_metrics"),
        }
    )
    return config


def _refs_from_plan(plan: Mapping[str, Any]) -> tuple[PackedRecordRef, ...]:
    return tuple(
        PackedRecordRef(str(lane["bundle_path"]), str(lane["logical_path"]))
        for lane in plan["lanes"]
    )


def _state_contract(states: Sequence[Any], spec: Mapping[str, Any]) -> None:
    width = int(spec["width"])
    _require(len(states) == width, f"state width {len(states)} != {width}")
    _require(len({state.input_path for state in states}) == width,
             "runtime states contain duplicate logical inputs")
    _require({int(state.nc) for state in states} == {NC}, "runtime NC drift")
    _require(all(str(state.cfg.hand_name) == "sharpa" for state in states),
             "runtime hand is not Sharpa")
    _require(all(int(state.grasp_cfg.step) == int(spec["steps"]) for state in states),
             "runtime step count drift")
    _require(all(int(state.grasp_cfg.step_obj) == 1 for state in states),
             "runtime step_obj drift")
    _require(all(state.qpsolver.backend == "clarabel_cpu" for state in states),
             "runtime QP backend drift")
    _require(all(state.qpsolver.runtime_backend == "exact_cache" for state in states),
             "runtime QP cache semantics drift")


def _runtime_snapshot(states: Sequence[Any]) -> dict[str, Any]:
    """Snapshot the one process-owned metrics accumulator after preparation."""

    runtimes = []
    for state in states:
        if all(state.runtime is not value for value in runtimes):
            runtimes.append(state.runtime)
    _require(len(runtimes) == 1, "gate expected one process-owned runtime")
    runtime = runtimes[0]
    return {
        "timings_seconds": {
            str(key): float(value) for key, value in runtime.timings.items()
        },
        "counts": {str(key): int(value) for key, value in runtime.counts.items()},
    }


def _runtime_delta(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    timing_names = set(before["timings_seconds"]) | set(after["timings_seconds"])
    count_names = set(before["counts"]) | set(after["counts"])
    return {
        "timings_seconds": {
            name: float(after["timings_seconds"].get(name, 0.0))
            - float(before["timings_seconds"].get(name, 0.0))
            for name in sorted(timing_names)
        },
        "counts": {
            name: int(after["counts"].get(name, 0))
            - int(before["counts"].get(name, 0))
            for name in sorted(count_names)
        },
    }


class _ScalarCudaEvents:
    """CUDA-event timings without inserting subphase synchronizations."""

    def __init__(self) -> None:
        self.events: list[tuple[str, Any, Any]] = []

    def cuda(self, name: str, operation):
        import torch

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        value = operation()
        end.record()
        self.events.append((str(name), start, end))
        return value

    def finish(self) -> dict[str, Any]:
        import torch

        torch.cuda.synchronize()
        values: dict[str, float] = defaultdict(float)
        counts: Counter[str] = Counter()
        for name, start, end in self.events:
            values[name] += float(start.elapsed_time(end))
            counts[name] += 1
        return {
            "cuda_milliseconds": dict(sorted(values.items())),
            "call_counts": dict(sorted(counts.items())),
            "note": (
                "Events surround the same scalar production boundaries and "
                "are resolved once after the dynamic wave; no per-subphase "
                "CUDA synchronize was inserted. Transfers remain host fields."
            ),
        }


def _instrument_scalar_graphs(states: Sequence[Any], events: _ScalarCudaEvents):
    """Wrap only the two production graph calls and return a restore closure."""

    originals = []
    for state in states:
        solver = state.qpsolver
        original_preprocess = solver._graph_preprocess
        original_residual = solver._graph_residual

        def preprocess(position, normal, center, original=original_preprocess):
            return events.cuda(
                "torch_preprocess",
                lambda: original(position, normal, center),
            )

        def residual(grasp, solution, e_matrix, gravity, original=original_residual):
            return events.cuda(
                "torch_residual",
                lambda: original(grasp, solution, e_matrix, gravity),
            )

        solver._graph_preprocess = preprocess
        solver._graph_residual = residual
        originals.append((solver, original_preprocess, original_residual))

    def restore() -> None:
        for solver, preprocess, residual in originals:
            solver._graph_preprocess = preprocess
            solver._graph_residual = residual

    return restore


def geometry_group_lanes(plan: Mapping[str, Any]) -> tuple[tuple[int, ...], ...]:
    groups = tuple(
        tuple(int(lane) for lane in item["lanes"])
        for item in plan["geometry_groups"]
    )
    flattened = tuple(lane for group in groups for lane in group)
    _require(sorted(flattened) == list(range(int(plan["width"]))),
             "geometry groups are not a disjoint lane cover")
    return groups


def _grouped_projection(states, owner, step: int, groups):
    """Exact per-scene Warp grouping; never query one scene with another mesh."""

    import torch
    from dexonomy.op import gen_grasp_admm as grasp

    owner._inject("warp_preprocess", step)
    nc = int(states[0].nc)
    leaves = []
    previous = []
    for state in states:
        previous.append(state.cp_o)
        cp = torch.zeros((nc, 3), requires_grad=True)
        with torch.no_grad():
            cp[:] = state.cp_o
        leaves.append(cp)

    projected_by_lane: dict[int, Any] = {}
    normal_by_lane: dict[int, Any] = {}
    for group in groups:
        first_query = states[group[0]].mesh_query
        first_warp = first_query.warp_query
        _require(first_warp is not None, "grouped gate requires warp_raw")
        _require(
            all(states[lane].mesh_query.warp_query is first_warp for lane in group),
            "same scene did not retain one exact cached Warp query object",
        )
        flat = torch.cat([leaves[lane] for lane in group], dim=0)
        _, _, tri_vert, tri_norm = first_query.query(flat.detach())
        _, projected_flat, normal_flat = grasp.point_to_triangle_simple(
            flat, tri_vert, tri_norm
        )
        projected_group = projected_flat.reshape(len(group), nc, 3)
        normal_group = (-normal_flat).reshape(len(group), nc, 3)
        for offset, lane in enumerate(group):
            projected_by_lane[lane] = projected_group[offset]
            normal_by_lane[lane] = normal_group[offset]

    contexts = []
    for lane, state in enumerate(states):
        context = grasp._Batch2ObjectContext(
            state=state,
            started=time.perf_counter(),
            cp=leaves[lane],
            tri_vert=None,
            tri_norm=None,
            projected=projected_by_lane[lane],
            normal=normal_by_lane[lane],
            previous_cp_o=previous[lane],
        )
        context.projected.retain_grad()
        context.normal.retain_grad()
        contexts.append(context)
    for context in contexts:
        context.state.cp_o = context.projected
    return tuple(contexts)


def _grouped_commit(contexts, owner, step: int, groups) -> None:
    import numpy as np
    import torch

    owner._inject("warp_commit", step)
    updated = []
    with torch.no_grad():
        for context in contexts:
            state = context.state
            _require(context.cp.grad is not None, "wide backward lacks cp.grad")
            context.cp.grad += state.rho * (
                context.cp - state.cp_h - state.lam
            )
            # This remains the literal per-lane production reduction.
            context.cp.grad -= (
                torch.sum(
                    context.cp.grad * context.normal,
                    dim=-1,
                    keepdim=True,
                )
                * context.normal
            )
            context.cp -= state.alpha * context.cp.grad
            updated.append(context.cp)

        for group in groups:
            first_query = contexts[group[0]].state.mesh_query
            flat = torch.cat([updated[lane].detach() for lane in group], dim=0)
            closest, _, _, _ = first_query.query(flat)
            if isinstance(closest, np.ndarray):
                closest = torch.from_numpy(closest).to(device=flat.device)
            closest = closest.reshape(len(group), contexts[0].state.nc, 3)
            for offset, lane in enumerate(group):
                contexts[lane].cp.copy_(closest[offset])
                contexts[lane].state.cp_o[:] = contexts[lane].cp


def _scalar_step(states, step: int, trace, timer, events: _ScalarCudaEvents) -> None:
    from dexonomy.op import gen_grasp_admm as grasp
    from tools.accel_lab import grasp_persistent_owner_gate as owner_base

    for lane, state in enumerate(states):
        started = time.perf_counter()
        def project():
            context = grasp._begin_batch2_object_step(state)
            grasp._project_batch2_object_step(context)
            return context

        context = events.cuda("warp_projection", project)
        context.projected.retain_grad()
        context.normal.retain_grad()
        owner_base._trace_projection(trace, lane, step, context)

        qp_started = time.perf_counter()
        value = state.qpsolver.solve(
            context.projected,
            context.normal,
            state.grasp_data["ext_wrench"],
            state.grasp_data["ext_center"],
        )
        timer["scalar_qp_solve_host_seconds"] += time.perf_counter() - qp_started
        _require(value is not None, f"scalar QP returned None lane {lane}")
        state.runtime.increment("h2d_transfer_count", 3)
        if state.grasp_cfg.square_res or str(state.cfg.hand_name) == "shadow":
            value = value**2
        events.cuda("torch_backward", value.backward)
        events.cuda("warp_commit", lambda: grasp._finish_batch2_object_step(context))
        grasp._finish_batch2_object_timer(context)
        timer["scalar_object_host_seconds"] += time.perf_counter() - started
        owner_base._trace_backward(trace, lane, step, context)
        owner_base._trace_object(trace, lane, step, state)
        started = time.perf_counter()
        grasp._advance_batch2_hand_dual(state)
        timer["hand_mujoco_dual_host_seconds"] += time.perf_counter() - started
        owner_base._trace_hand(trace, lane, step, state)


def _wide_step(states, owner, step: int, trace, groups, timer) -> None:
    import torch
    from dexonomy.op import gen_grasp_admm as grasp
    from tools.accel_lab import grasp_persistent_owner_gate as owner_base

    owner.diagnostics["wide_wave_attempt_count"] += 1
    started = time.perf_counter()
    contexts = owner._host(
        "warp_projection_host",
        lambda: owner._cuda(
            "warp_projection",
            lambda: _grouped_projection(states, owner, step, groups),
        ),
    )
    for lane, context in enumerate(contexts):
        owner_base._trace_projection(trace, lane, step, context)
    outcome = owner.solve_qp_wave(contexts, step)
    owner._host(
        "torch_backward_enqueue",
        lambda: owner._cuda(
            "torch_backward", lambda: torch.autograd.backward(outcome.losses)
        ),
    )
    owner._host(
        "warp_commit_host",
        lambda: owner._cuda(
            "warp_commit", lambda: _grouped_commit(contexts, owner, step, groups)
        ),
    )
    timer["wide_object_host_seconds"] += time.perf_counter() - started
    for lane, (context, state) in enumerate(zip(contexts, states)):
        owner_base._trace_backward(trace, lane, step, context)
        owner_base._trace_object(trace, lane, step, state)
    owner.diagnostics["wide_wave_commit_count"] += 1

    for lane, state in enumerate(states):
        started = time.perf_counter()
        grasp._advance_batch2_hand_dual(state)
        timer["hand_mujoco_dual_host_seconds"] += time.perf_counter() - started
        owner_base._trace_hand(trace, lane, step, state)


def _child(spec_path: Path) -> int:
    import torch
    from dexonomy.op import gen_grasp_admm as grasp
    from tools.accel_lab import grasp_persistent_owner_breakdown_gate as breakdown
    from tools.accel_lab import grasp_persistent_owner_gate as owner_base

    spec = _load_json(spec_path)
    environment = _validate_child_environment(spec)
    output_root = Path(spec["output_root"])
    output_root.mkdir(parents=True, exist_ok=False)
    config = _mode_config(spec)
    refs = _refs_from_plan(spec["plan"])
    sampler = owner_base._GpuSampler(str(spec["expected_gpu_uuid"]), 0.05)
    sampler.start()
    child_started = time.perf_counter()
    grasp.init_worker(int(spec["gpu"]), True)
    prepare_started = time.perf_counter()
    states = tuple(
        grasp._prepare_batch2_grasp_state((ref, config, int(spec["gpu"])))
        for ref in refs
    )
    prepare_seconds = time.perf_counter() - prepare_started
    _state_contract(states, spec)
    runtime_before = _runtime_snapshot(states)
    trace = owner_base._TraceBook(enabled=True)
    timer = defaultdict(float)
    owner = None
    phase = None
    scalar_events = None
    restore_graphs = None
    try:
        if spec["mode"] == "wide_island":
            owner = breakdown._TimedOwner(
                width=int(spec["width"]),
                device=states[0].device,
                cpu_workers=int(spec["cpu_solver_workers"]),
                sequential_clarabel_shadow=False,
                fault_stage="none",
                fault_step=-1,
            )
            owner.begin_wave()
            groups = geometry_group_lanes(spec["plan"])
            for step in range(int(spec["steps"])):
                _wide_step(states, owner, step, trace, groups, timer)
            phase = owner.finish_wave()
        elif spec["mode"] in ("scalar_before", "scalar_after"):
            scalar_events = _ScalarCudaEvents()
            restore_graphs = _instrument_scalar_graphs(states, scalar_events)
            for step in range(int(spec["steps"])):
                _scalar_step(states, step, trace, timer, scalar_events)
            phase = scalar_events.finish()
        else:
            raise GateError(f"unknown mode: {spec['mode']}")
        _require(
            all(
                not state.terminated and state.iteration == int(spec["steps"])
                for state in states
            ),
            "a state did not finish every requested dynamic step",
        )
    finally:
        if restore_graphs is not None:
            restore_graphs()
        if owner is not None:
            owner.close()
    wall_seconds = time.perf_counter() - child_started
    runtime_after = _runtime_snapshot(states)
    runtime_delta = _runtime_delta(runtime_before, runtime_after)
    telemetry = sampler.finish()
    trace_payload = trace.payload()
    trace_path = output_root / "trace.json"
    _write_json_fresh(trace_path, trace_payload)
    owner_report = None
    if owner is not None:
        owner_report = {
            **owner.diagnostics,
            "graph_capture_by_nc": {
                str(key): int(value)
                for key, value in sorted(
                    owner.diagnostics["graph_capture_by_nc"].items()
                )
            },
        }
    lane_steps = len(states) * int(spec["steps"])
    if owner_report is None:
        counts = runtime_delta["counts"]
        fast_path_contract = all(
            (
                counts.get("qp_call_count", 0) == lane_steps,
                counts.get("qp_cuda_graph_preprocess_count", 0) == lane_steps,
                counts.get("qp_cuda_graph_residual_count", 0) == lane_steps,
                counts.get("qp_cuda_graph_fallback_count", 0) == 0,
                counts.get("qp_failure_count", 0) == 0,
            )
        )
    else:
        fast_path_contract = all(
            (
                owner_report["wide_wave_attempt_count"] == int(spec["steps"]),
                owner_report["wide_wave_commit_count"] == int(spec["steps"]),
                owner_report["wide_wave_rollback_count"] == 0,
                owner_report["ordered_scalar_fallback_lane_count"] == 0,
                owner_report["parallel_clarabel_call_count"] == lane_steps,
                owner_report["sequential_shadow_call_count"] == 0,
                owner_report["graph_capture_by_nc"] == {str(NC): 1},
            )
        )
    report = {
        "schema": "dexonomy-sharpa-nc16-gpu-island-width-child-v1",
        "mode": spec["mode"],
        "layout": spec["layout"],
        "width": int(spec["width"]),
        "steps": int(spec["steps"]),
        "unique_real_lane_count": len({state.input_path for state in states}),
        "dynamic_lane_steps": lane_steps,
        "fast_path_contract_passed": fast_path_contract,
        "wall_seconds": wall_seconds,
        "prepare_states_seconds": prepare_seconds,
        "stage_host_seconds": dict(sorted(timer.items())),
        "gpu_phases": phase,
        "runtime_delta": runtime_delta,
        "owner_diagnostics": owner_report,
        "trace": {
            "path": str(trace_path),
            "sha256": _sha256_file(trace_path),
            "rows": len(trace_payload),
        },
        "environment": environment,
        "gpu_telemetry": telemetry,
    }
    _write_json_fresh(output_root / "child_report.json", report)
    return 0


def _run_child(spec_path: Path) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    started = time.perf_counter()
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "child", str(spec_path)],
        cwd=str(REPOSITORY),
        text=True,
        capture_output=True,
        check=False,
    )
    execution = {
        "returncode": int(completed.returncode),
        "outer_wall_seconds": time.perf_counter() - started,
        "stdout_tail": completed.stdout[-8000:],
        "stderr_tail": completed.stderr[-16000:],
    }
    if completed.returncode:
        return None, execution
    spec = _load_json(spec_path)
    report = _load_json(Path(spec["output_root"]) / "child_report.json")
    return report, execution


def _trace_payload(report: Mapping[str, Any]) -> Any:
    with Path(report["trace"]["path"]).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _performance_summary(reports: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    candidate = reports["wide_island"]
    phase = candidate["gpu_phases"]
    cuda_ms = phase["cuda_milliseconds"]
    gpu_total_ms = sum(float(value) for value in cuda_ms.values())
    lane_steps = int(candidate["dynamic_lane_steps"])
    scalar_walls = [
        float(reports[name]["stage_host_seconds"]["scalar_object_host_seconds"])
        for name in ("scalar_before", "scalar_after")
    ]
    candidate_object = float(
        candidate["stage_host_seconds"]["wide_object_host_seconds"]
    )
    scalar_events = [
        reports[name]["gpu_phases"]["cuda_milliseconds"]
        for name in ("scalar_before", "scalar_after")
    ]
    scalar_gpu_totals = [
        sum(float(value) for value in record.values()) for record in scalar_events
    ]
    stage_speedups = {}
    for name in sorted(set(cuda_ms).intersection(*[set(item) for item in scalar_events])):
        denominator = float(cuda_ms[name])
        stage_speedups[name] = (
            statistics.median(float(item[name]) for item in scalar_events)
            / denominator
            if denominator
            else None
        )
    scalar_clarabel = [
        float(
            reports[name]["runtime_delta"]["timings_seconds"].get(
                "qp_clarabel_direct_seconds", 0.0
            )
        )
        for name in ("scalar_before", "scalar_after")
    ]
    runtime_timings = candidate["runtime_delta"]["timings_seconds"]
    gpu_component_speedup = (
        statistics.median(scalar_gpu_totals) / gpu_total_ms
        if gpu_total_ms
        else None
    )
    return {
        "equal_dynamic_lane_steps": len(
            {int(item["dynamic_lane_steps"]) for item in reports.values()}
        ) == 1,
        "dynamic_lane_steps": lane_steps,
        "candidate_gpu_event_total_ms": gpu_total_ms,
        "candidate_gpu_event_lane_steps_per_second": (
            lane_steps * 1000.0 / gpu_total_ms if gpu_total_ms else None
        ),
        "candidate_gpu_events_ms": cuda_ms,
        "scalar_gpu_event_bracket_total_ms": scalar_gpu_totals,
        "gpu_component_speedup_vs_scalar_event_bracket_median": gpu_component_speedup,
        "gpu_component_stage_speedups": stage_speedups,
        "candidate_cpu_clarabel_parallel_seconds": phase["host_seconds"].get(
            "cpu_clarabel_parallel"
        ),
        "scalar_cpu_clarabel_bracket_seconds": scalar_clarabel,
        "candidate_mujoco_seconds": runtime_timings.get("mujoco_seconds", 0.0),
        "candidate_sharpa_projection_seconds": runtime_timings.get(
            "hand_projection_seconds", 0.0
        ),
        "candidate_dual_update_seconds": runtime_timings.get(
            "admm_dual_update_seconds", 0.0
        ),
        "candidate_hand_mujoco_dual_seconds": candidate[
            "stage_host_seconds"
        ]["hand_mujoco_dual_host_seconds"],
        "candidate_gpu_telemetry": candidate["gpu_telemetry"],
        "scalar_object_bracket_seconds": scalar_walls,
        "scalar_object_bracket_median_seconds": statistics.median(scalar_walls),
        "wide_object_seconds": candidate_object,
        "wide_object_speedup_vs_scalar_bracket_median": (
            statistics.median(scalar_walls) / candidate_object
            if candidate_object
            else None
        ),
        "component_tens_fold_observed_before_exactness_gate": bool(
            gpu_component_speedup is not None and gpu_component_speedup >= 10.0
        ),
        "claim_scope": (
            "candidate GPU-event throughput is a component capacity result; "
            "wide/scalar host speedup includes fresh CPU Clarabel and transfers. "
            "Neither is an end-to-end grasp, epoch, or 10-epoch speedup."
        ),
    }


def _run_controller(args: argparse.Namespace) -> int:
    artifact = fresh_artifact_root(args.artifact_root)
    artifact.mkdir(parents=True)
    layouts = tuple(args.layout)
    static = static_audit(layouts)
    _require(static["passed"], f"static audit failed: {static['checks']}")
    _write_json_fresh(artifact / "static_audit.json", static)
    inventory = inventory_gate.load_homogeneous_inventory()
    source_before = _source_snapshot()
    templates_before = _template_snapshot()
    width_reports = []
    all_passed = True

    for layout in layouts:
        for width in args.width:
            plan = width_plan(inventory, layout, int(width))
            input_before = _selected_input_snapshot(plan)
            mode_reports: dict[str, Any] = {}
            executions: dict[str, Any] = {}
            failure = None
            for mode in ("scalar_before", "wide_island", "scalar_after"):
                mode_root = artifact / layout / f"b{width}" / mode
                spec = {
                    "mode": mode,
                    "layout": layout,
                    "width": int(width),
                    "steps": int(args.steps),
                    "gpu": int(args.gpu),
                    "cpu_solver_workers": min(int(args.cpu_solver_workers), int(width)),
                    "expected_gpu_uuid": str(args.expected_gpu_uuid),
                    "output_root": str(mode_root),
                    "plan": plan,
                }
                spec_path = artifact / layout / f"b{width}" / f"{mode}_spec.json"
                _write_json_fresh(spec_path, spec)
                report, execution = _run_child(spec_path)
                executions[mode] = execution
                if report is None:
                    failure = {"mode": mode, "execution": execution}
                    break
                mode_reports[mode] = report
                _require(_selected_input_snapshot(plan) == input_before,
                         "selected packed inputs changed during runtime")
                _require(_source_snapshot() == source_before,
                         "production source changed during runtime")
                _require(_template_snapshot() == templates_before,
                         "original templates changed during runtime")

            exact = False
            performance = None
            if failure is None and len(mode_reports) == 3:
                a1 = _trace_payload(mode_reports["scalar_before"])
                candidate = _trace_payload(mode_reports["wide_island"])
                a2 = _trace_payload(mode_reports["scalar_after"])
                exact = a1 == candidate == a2
                performance = _performance_summary(mode_reports)
                performance["component_tens_fold_strictly_qualified"] = bool(
                    exact
                    and performance[
                        "component_tens_fold_observed_before_exactness_gate"
                    ]
                )
            passed = bool(
                failure is None
                and exact
                and performance["equal_dynamic_lane_steps"]
                and all(
                    bool(item["fast_path_contract_passed"])
                    for item in mode_reports.values()
                )
            )
            all_passed &= passed
            width_reports.append(
                {
                    "layout": layout,
                    "width": int(width),
                    "passed": passed,
                    "failure": failure,
                    "raw_trace_a1_b_a2_exact": exact,
                    "plan": plan,
                    "mode_reports": mode_reports,
                    "executions": executions,
                    "performance": performance,
                }
            )

    report = {
        "schema": "dexonomy-sharpa-nc16-gpu-island-width-v1",
        "passed": all_passed,
        "artifact_root": str(artifact),
        "scope": {
            "layouts": list(layouts),
            "widths": [int(value) for value in args.width],
            "dynamic_steps": int(args.steps),
            "early_stop_allowed": False,
            "unique_real_lanes_only": True,
            "full_grasp_endpoint_measured": False,
        },
        "reports": width_reports,
        "immutability": {
            "production_before": source_before,
            "production_after": _source_snapshot(),
            "templates_before": templates_before,
            "templates_after": _template_snapshot(),
            "passed": (
                source_before == _source_snapshot()
                and templates_before == _template_snapshot()
            ),
        },
        "decision": (
            "component_widths_eligible_for_review"
            if all_passed
            else "do_not_promote_failed_capacity_or_exactness_gate"
        ),
    }
    report["passed"] = bool(report["passed"] and report["immutability"]["passed"])
    _write_json_fresh(artifact / "report.json", report)
    print(json.dumps({"passed": report["passed"], "report": str(artifact / 'report.json')}))
    return 0 if report["passed"] else 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    static = subparsers.add_parser("static-audit")
    static.add_argument("--output", type=Path)
    static.add_argument("--layout", action="append", choices=LAYOUTS)
    run = subparsers.add_parser("run")
    run.add_argument("artifact_root", type=Path)
    run.add_argument("--layout", action="append", choices=LAYOUTS)
    run.add_argument("--width", action="append", type=int, choices=WIDTHS)
    run.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    run.add_argument("--gpu", type=int, default=0)
    run.add_argument("--cpu-solver-workers", type=int, default=60)
    run.add_argument("--expected-gpu-uuid", default=EXPECTED_GPU_UUID)
    child = subparsers.add_parser("child")
    child.add_argument("spec", type=Path)
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        if args.command == "static-audit":
            layouts = tuple(args.layout) if args.layout else LAYOUTS
            report = static_audit(layouts)
            if args.output is not None:
                _write_json_fresh(args.output.resolve(), report)
            print(json.dumps({"passed": report["passed"], "checks": report["checks"]}, sort_keys=True))
            return 0 if report["passed"] else 2
        if args.command == "child":
            return _child(args.spec.resolve())
        args.layout = tuple(args.layout) if args.layout else LAYOUTS
        args.width = tuple(args.width) if args.width else WIDTHS
        _require(1 <= int(args.steps) <= 5, "runtime steps must stay in [1,5]")
        _require(int(args.cpu_solver_workers) >= 1, "CPU solver workers must be positive")
        return _run_controller(args)
    except Exception as error:
        traceback.print_exc()
        print(f"GATE_ERROR {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
