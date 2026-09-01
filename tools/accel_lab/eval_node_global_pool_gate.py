#!/usr/bin/env python3
"""Four-family, node-level exact eval-pool gate.

This is an acceleration-lab sidecar, not a production launcher.  It reuses the
real evaluator and selection helpers in :mod:`eval_fastpath_bench`, but compares
two node topologies over four immutable completed-family inputs:

``independent_fresh`` (A)
    Four coordinators start together.  Each creates the current production
    ``Pool(3 * n_worker)`` and evaluates only its own family with a fresh model
    for every record.  With the defaults this is 4 * 42 = 168 pool workers on a
    60-CPU allocation.

``node_global_scene_cache`` (B)
    One pool owns all four families, groups records across family boundaries by
    scene, splits each scene into chunks of five, and submits chunks in offline
    longest-processing-time-first order.  Its total pool width is hard-capped
    by the node CPU budget.

The A result is the oracle.  Comparison is keyed by ``family/input-relative``
and is raw-byte exact for success, the evaluator's returned state/control
trajectories, and an observer-only trace of qpos, qvel and ctrl after every
``reset_qpos`` and ``step_sim`` boundary.  The observer calls the original
methods first and performs only NumPy copies afterwards; it does not replace a
MuJoCo operation or change its order.

The script samples the Linux process tree during each topology and reports the
peak descendants and peak total processes.  It writes only to a fresh directory
under ``output/optimization/crane5_accel_lab/eval_node_global_pool``.  It never
calls Slurm, never imports ``operate_eval``, and never writes a production path.

No run is intentionally bundled with this file.  A future invocation must be
inside the explicitly named Slurm job and host; the four default roots are
completed epoch-0 outputs and are SHA-256 frozen before A, revalidated before B,
and revalidated once more after B.
"""

from __future__ import annotations

import argparse
import collections
from dataclasses import dataclass
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import queue
import re
import socket
import sys
import threading
import time
import traceback
from typing import Any, Mapping, Sequence

import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCHEMA_VERSION = 1
SAFE_OUTPUT_ROOT = (
    REPO_ROOT / "output/optimization/crane5_accel_lab/eval_node_global_pool"
)
DEFAULT_FAMILY_ROOTS = (
    (
        "02_3_Medium_Wrap",
        REPO_ROOT
        / "output/production/sharpa_dgn_full_e10_catalog_v3_onegpu"
        / "families/02_3_Medium_Wrap/epochs/epoch_00/grasp_data",
    ),
    (
        "03_4_Adducted_Thumb",
        REPO_ROOT
        / "output/production/sharpa_dgn_full_e10_catalog_v3_onegpu"
        / "families/03_4_Adducted_Thumb/epochs/epoch_00/grasp_data",
    ),
    (
        "06_7_Prismatic_3_Finger",
        REPO_ROOT
        / "output/production/sharpa_dgn_full_e10_catalog_v3_onegpu"
        / "families/06_7_Prismatic_3_Finger/epochs/epoch_00/grasp_data",
    ),
    (
        "07_8_Prismatic_2_Finger",
        REPO_ROOT
        / "output/production/sharpa_dgn_full_e10_catalog_v3_onegpu"
        / "families/07_8_Prismatic_2_Finger/epochs/epoch_00/grasp_data",
    ),
)
FAMILY_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
ARRAY_FIELDS = (
    "state_qpos",
    "control_qpos",
    "trace_state_qpos",
    "trace_state_qvel",
    "trace_control",
)


class GateError(RuntimeError):
    """The requested gate is unsafe, ambiguous, or violates its contract."""


@dataclass(frozen=True)
class FamilyInput:
    family_id: str
    input_root: Path


@dataclass(frozen=True)
class TopologyContract:
    family_count: int
    per_family_n_worker: int
    independent_pool_workers: int
    node_cpu_budget: int
    global_pool_workers: int
    cache_chunk_size: int

    @property
    def independent_oversubscription(self) -> float:
        return self.independent_pool_workers / self.node_cpu_budget


def _eval_lab() -> Any:
    # Lazy import keeps static/unit-test helpers independent of MuJoCo runtime
    # availability.  Real selection and evaluation still reuse the established
    # fastpath lab implementation directly.
    from tools.accel_lab import eval_fastpath_bench

    return eval_fastpath_bench


def selection_shape(records_per_family: int) -> tuple[int, int, int]:
    """Return the established 75% hot / 25% cold scene fixture shape.

    The prior 256-record fastpath gate used 32 hot scenes * 6 records plus 64
    one-record cold scenes.  Scaling that distribution to each family gives
    4*6+8=32 or 8*6+16=64 without rounding or changing hot-scene multiplicity.
    """

    if records_per_family not in (32, 64):
        raise GateError("records-per-family must be exactly 32 or 64")
    hot_per_scene = 6
    hot_scenes = records_per_family // 8
    cold_scenes = records_per_family // 4
    assert hot_scenes * hot_per_scene + cold_scenes == records_per_family
    return hot_scenes, hot_per_scene, cold_scenes


def make_topology_contract(
    *,
    family_count: int = 4,
    per_family_n_worker: int = 14,
    node_cpu_budget: int = 60,
    global_pool_workers: int = 8,
    cache_chunk_size: int = 5,
) -> TopologyContract:
    if family_count != 4:
        raise GateError("the node-level gate requires exactly four families")
    if per_family_n_worker < 1:
        raise GateError("per-family n_worker must be positive")
    if node_cpu_budget < 1:
        raise GateError("node CPU budget must be positive")
    if not 1 <= global_pool_workers <= node_cpu_budget:
        raise GateError(
            "global pool workers must be positive and no larger than the node CPU budget"
        )
    if cache_chunk_size != 5:
        raise GateError("this minimal gate fixes the proven scene chunk size at five")
    return TopologyContract(
        family_count=family_count,
        per_family_n_worker=per_family_n_worker,
        independent_pool_workers=family_count * 3 * per_family_n_worker,
        node_cpu_budget=node_cpu_budget,
        global_pool_workers=global_pool_workers,
        cache_chunk_size=cache_chunk_size,
    )


def parse_family_input(value: str) -> FamilyInput:
    family_id, separator, raw_root = value.partition("=")
    if not separator or not family_id or not raw_root:
        raise argparse.ArgumentTypeError("family inputs must be FAMILY_ID=GRASP_ROOT")
    if not FAMILY_ID_PATTERN.fullmatch(family_id):
        raise argparse.ArgumentTypeError(f"unsafe family id: {family_id!r}")
    return FamilyInput(family_id, Path(raw_root).expanduser())


def validate_family_inputs(families: Sequence[FamilyInput]) -> tuple[FamilyInput, ...]:
    if len(families) != 4:
        raise GateError(f"exactly four family inputs are required, got {len(families)}")
    ids = [family.family_id for family in families]
    if len(set(ids)) != len(ids):
        raise GateError("family ids must be unique")
    roots: set[Path] = set()
    validated: list[FamilyInput] = []
    for family in families:
        root = family.input_root.resolve()
        if root.is_symlink() or not root.is_dir():
            raise GateError(f"family input root is not a normal directory: {root}")
        try:
            root.relative_to(REPO_ROOT / "output/production")
        except ValueError as exc:
            raise GateError(f"family input is outside production outputs: {root}") from exc
        if root in roots:
            raise GateError(f"family input roots must be unique: {root}")
        roots.add(root)
        checkpoint = root.parent / "checkpoint.json"
        if checkpoint.is_symlink() or not checkpoint.is_file():
            raise GateError(f"missing normal epoch checkpoint: {checkpoint}")
        with checkpoint.open("r", encoding="utf-8") as stream:
            checkpoint_node = json.load(stream)
        if checkpoint_node.get("status") != "completed":
            raise GateError(f"family epoch is not completed: {checkpoint}")
        validated.append(FamilyInput(family.family_id, root))
    return tuple(validated)


def validate_fresh_run_root(run_root: Path) -> Path:
    root = run_root.expanduser().resolve()
    safe = SAFE_OUTPUT_ROOT.resolve()
    try:
        root.relative_to(safe)
    except ValueError as exc:
        raise GateError(f"run root must be fresh under {safe}: {root}") from exc
    if root == safe:
        raise GateError("run root must be a child of the safe lab output root")
    if root.exists() or root.is_symlink():
        raise GateError(f"refusing to reuse or overwrite run root: {root}")
    return root


def _freeze_selection(
    families: Sequence[FamilyInput],
    *,
    records_per_family: int,
) -> dict[str, Any]:
    eval_lab = _eval_lab()
    hot_scenes, hot_per_scene, cold_scenes = selection_shape(records_per_family)
    combined: list[dict[str, Any]] = []
    family_nodes: list[dict[str, Any]] = []
    for family in families:
        root = family.input_root.resolve()
        records = eval_lab._select_records(
            REPO_ROOT,
            root,
            hot_scenes=hot_scenes,
            hot_per_scene=hot_per_scene,
            cold_scenes=cold_scenes,
        )
        if len(records) != records_per_family:
            raise GateError(
                f"selection for {family.family_id} has {len(records)} records, "
                f"expected {records_per_family}"
            )
        checkpoint = root.parent / "checkpoint.json"
        family_nodes.append(
            {
                "family_id": family.family_id,
                "input_root": str(root),
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": eval_lab._sha256_file(checkpoint),
                "record_count": len(records),
                "scene_count": len({record["scene_path"] for record in records}),
            }
        )
        for record in records:
            relative = str(record["input_relative"])
            record = dict(record)
            record.update(
                {
                    "family_id": family.family_id,
                    "family_relative": relative,
                    "input_root": str(root),
                    # Fastpath task/result helpers use input_relative as their
                    # identity.  Prefixing prevents collisions across roots.
                    "input_relative": f"{family.family_id}/{relative}",
                }
            )
            combined.append(record)
    combined.sort(key=lambda record: record["input_relative"])
    identities = [record["input_relative"] for record in combined]
    if len(set(identities)) != len(identities):
        raise GateError("combined selection contains duplicate record identities")
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "dexonomy-four-family-eval-selection",
        "algorithm": "per-family-ordered-hot-cold-scenes-v1",
        "repo": str(REPO_ROOT),
        "records_per_family": records_per_family,
        "hot_scenes_per_family": hot_scenes,
        "hot_per_scene": hot_per_scene,
        "cold_scenes_per_family": cold_scenes,
        "record_count": len(combined),
        "scene_count": len({record["scene_path"] for record in combined}),
        "families": family_nodes,
        "records": combined,
    }


def _validate_frozen_selection(selection: Mapping[str, Any]) -> None:
    eval_lab = _eval_lab()
    records = selection.get("records")
    if (
        selection.get("schema_version") != SCHEMA_VERSION
        or selection.get("kind") != "dexonomy-four-family-eval-selection"
        or not isinstance(records, list)
        or len(records) not in (128, 256)
    ):
        raise GateError("invalid four-family frozen selection")
    seen: set[str] = set()
    for record in records:
        identity = str(record["input_relative"])
        if identity in seen:
            raise GateError(f"duplicate frozen record identity: {identity}")
        seen.add(identity)
        input_root = Path(str(record["input_root"])).resolve()
        path = Path(str(record["input_path"])).resolve()
        expected = (input_root / str(record["family_relative"])).resolve()
        if path != expected or path.is_symlink() or not path.is_file():
            raise GateError(f"frozen input path changed or escaped its root: {path}")
        if eval_lab._sha256_file(path) != record["input_sha256"]:
            raise GateError(f"frozen input bytes changed: {path}")
        scene = eval_lab._resolve_scene_path(REPO_ROOT, str(record["scene_path_raw"]))
        if str(scene) != record["scene_path"]:
            raise GateError(f"frozen scene resolution changed: {identity}")
        if eval_lab._sha256_file(scene) != record["scene_sha256"]:
            raise GateError(f"frozen scene bytes changed: {scene}")
    for family in selection.get("families", []):
        checkpoint = Path(str(family["checkpoint"])).resolve()
        if checkpoint.is_symlink() or not checkpoint.is_file():
            raise GateError(f"frozen checkpoint disappeared: {checkpoint}")
        if eval_lab._sha256_file(checkpoint) != family["checkpoint_sha256"]:
            raise GateError(f"completed-family checkpoint changed: {checkpoint}")


def _empty_trace() -> dict[str, Any]:
    return {
        "trace_event_kind": tuple(),
        "trace_state_qpos": None,
        "trace_state_qvel": None,
        "trace_control": None,
    }


def _evaluate_loaded_with_trace(
    sim_env: Any,
    grasp_data: dict[str, Any],
    scene_cfg: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[bool, Any, Any, dict[str, Any]]:
    """Run the established evaluator while observing state after boundaries."""

    eval_lab = _eval_lab()
    event_kinds: list[str] = []
    qpos_trace: list[np.ndarray] = []
    qvel_trace: list[np.ndarray] = []
    control_trace: list[np.ndarray] = []

    def capture(kind: str) -> None:
        event_kinds.append(kind)
        qpos_trace.append(np.array(sim_env._data.qpos, copy=True, order="C"))
        qvel_trace.append(np.array(sim_env._data.qvel, copy=True, order="C"))
        control_trace.append(np.array(sim_env._data.ctrl, copy=True, order="C"))

    original_reset = sim_env.reset_qpos
    original_step = sim_env.step_sim

    def traced_reset(*args: Any, **kwargs: Any) -> Any:
        value = original_reset(*args, **kwargs)
        capture("reset_qpos")
        return value

    def traced_step(*args: Any, **kwargs: Any) -> Any:
        value = original_step(*args, **kwargs)
        capture("step_sim")
        return value

    # These are instance attributes, so the closures intentionally receive only
    # the arguments supplied by eval_fc/eval_move; original_* are bound methods.
    sim_env.reset_qpos = traced_reset
    sim_env.step_sim = traced_step
    try:
        success, state_qpos, control_qpos = eval_lab._evaluate_loaded(
            sim_env, grasp_data, scene_cfg, cfg
        )
    finally:
        sim_env.reset_qpos = original_reset
        sim_env.step_sim = original_step

    trace = {
        "trace_event_kind": tuple(event_kinds),
        "trace_state_qpos": np.stack(qpos_trace, axis=0) if qpos_trace else None,
        "trace_state_qvel": np.stack(qvel_trace, axis=0) if qvel_trace else None,
        "trace_control": np.stack(control_trace, axis=0) if control_trace else None,
    }
    return success, state_qpos, control_qpos, trace


def _error_result(record: Mapping[str, Any], mode: str, started: float) -> dict[str, Any]:
    error = sys.exc_info()[1]
    result = {
        "input_relative": record["input_relative"],
        "family_id": record["family_id"],
        "scene_path": record["scene_path"],
        "mode": mode,
        "success": None,
        "state_qpos": None,
        "control_qpos": None,
        "error": {
            "type": type(error).__name__ if error is not None else "UnknownError",
            "message": str(error),
            "traceback": traceback.format_exc(),
        },
        "timings": {"total_seconds": time.perf_counter() - started},
    }
    result.update(_empty_trace())
    return result


def _fresh_trace_task(payload: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    record, cfg = payload
    eval_lab = _eval_lab()
    started = time.perf_counter()
    try:
        phase = time.perf_counter()
        grasp_data = eval_lab._load_grasp(record["input_path"], cfg)
        input_seconds = time.perf_counter() - phase
        phase = time.perf_counter()
        scene_cfg = eval_lab._prepare_scene(record["scene_path"], cfg)
        scene_seconds = time.perf_counter() - phase
        phase = time.perf_counter()
        sim_env = eval_lab._new_eval_env(scene_cfg, cfg)
        model_seconds = time.perf_counter() - phase
        phase = time.perf_counter()
        success, state_qpos, control_qpos, trace = _evaluate_loaded_with_trace(
            sim_env, grasp_data, scene_cfg, cfg
        )
        simulation_seconds = time.perf_counter() - phase
        result = {
            "input_relative": record["input_relative"],
            "family_id": record["family_id"],
            "scene_path": record["scene_path"],
            "mode": "independent_fresh",
            "success": bool(success),
            "state_qpos": state_qpos,
            "control_qpos": control_qpos,
            "error": None,
            "timings": {
                "input_seconds": input_seconds,
                "scene_seconds": scene_seconds,
                "model_seconds": model_seconds,
                "simulation_seconds": simulation_seconds,
                "total_seconds": time.perf_counter() - started,
            },
        }
        result.update(trace)
        return result
    except BaseException:
        return _error_result(record, "independent_fresh", started)


def _cache_trace_group_task(
    payload: tuple[list[dict[str, Any]], dict[str, Any], float],
) -> dict[str, Any]:
    records, cfg, estimated_seconds = payload
    eval_lab = _eval_lab()
    group_started = time.perf_counter()
    results: list[dict[str, Any]] = []
    scene_seconds = 0.0
    compile_seconds = 0.0
    try:
        phase = time.perf_counter()
        scene_cfg = eval_lab._prepare_scene(records[0]["scene_path"], cfg)
        scene_seconds = time.perf_counter() - phase
        phase = time.perf_counter()
        pristine = eval_lab._new_eval_env(scene_cfg, cfg)
        compile_seconds = time.perf_counter() - phase
    except BaseException:
        for record in records:
            results.append(_error_result(record, "node_global_scene_cache", group_started))
        return {
            "scene_path": records[0]["scene_path"],
            "record_count": len(records),
            "estimated_seconds": estimated_seconds,
            "scene_seconds": scene_seconds,
            "pristine_compile_seconds": compile_seconds,
            "group_seconds": time.perf_counter() - group_started,
            "results": results,
        }

    for record in records:
        started = time.perf_counter()
        try:
            if record["scene_path"] != records[0]["scene_path"]:
                raise GateError("one cache chunk contains more than one scene")
            phase = time.perf_counter()
            grasp_data = eval_lab._load_grasp(record["input_path"], cfg)
            input_seconds = time.perf_counter() - phase
            if str(grasp_data["scene_path"]) != record["scene_path_raw"]:
                raise GateError("grasp scene path differs from frozen selection")
            phase = time.perf_counter()
            sim_env = pristine.clone_compiled_model()
            clone_seconds = time.perf_counter() - phase
            phase = time.perf_counter()
            success, state_qpos, control_qpos, trace = _evaluate_loaded_with_trace(
                sim_env, grasp_data, scene_cfg, cfg
            )
            simulation_seconds = time.perf_counter() - phase
            result = {
                "input_relative": record["input_relative"],
                "family_id": record["family_id"],
                "scene_path": record["scene_path"],
                "mode": "node_global_scene_cache",
                "success": bool(success),
                "state_qpos": state_qpos,
                "control_qpos": control_qpos,
                "error": None,
                "timings": {
                    "input_seconds": input_seconds,
                    "scene_seconds": 0.0,
                    "model_seconds": clone_seconds,
                    "simulation_seconds": simulation_seconds,
                    "total_seconds": time.perf_counter() - started,
                },
            }
            result.update(trace)
            results.append(result)
        except BaseException:
            results.append(_error_result(record, "node_global_scene_cache", started))
    return {
        "scene_path": records[0]["scene_path"],
        "record_count": len(records),
        "estimated_seconds": estimated_seconds,
        "scene_seconds": scene_seconds,
        "pristine_compile_seconds": compile_seconds,
        "group_seconds": time.perf_counter() - group_started,
        "results": results,
    }


def validate_global_cache_task_plan(
    tasks: Sequence[tuple[Sequence[Mapping[str, Any]], float]],
    records: Sequence[Mapping[str, Any]],
    cost_by_record: Mapping[str, float],
) -> dict[str, Any]:
    """Independently audit chunk-5, scene locality, coverage and LPT order."""

    expected_ids = [str(record["input_relative"]) for record in records]
    if len(set(expected_ids)) != len(expected_ids):
        raise GateError("global task-plan input contains duplicate record identities")
    actual_ids: list[str] = []
    estimates: list[float] = []
    for chunk, estimated in tasks:
        if not 1 <= len(chunk) <= 5:
            raise GateError(f"global cache chunk width is outside 1..5: {len(chunk)}")
        scenes = {str(record["scene_path"]) for record in chunk}
        if len(scenes) != 1:
            raise GateError(f"global cache chunk crosses scenes: {sorted(scenes)}")
        chunk_ids = [str(record["input_relative"]) for record in chunk]
        recalculated = sum(float(cost_by_record.get(identity, 1.0)) for identity in chunk_ids)
        if float(estimated) != recalculated:
            raise GateError(
                f"global cache task estimate changed: {estimated} != {recalculated}"
            )
        actual_ids.extend(chunk_ids)
        estimates.append(float(estimated))
    if collections.Counter(actual_ids) != collections.Counter(expected_ids):
        raise GateError("global cache tasks do not cover every frozen record exactly once")
    if any(left < right for left, right in zip(estimates, estimates[1:])):
        raise GateError("global cache tasks are not in longest-processing-time-first order")

    families_by_scene: dict[str, set[str]] = collections.defaultdict(set)
    records_by_scene: collections.Counter[str] = collections.Counter()
    for record in records:
        scene = str(record["scene_path"])
        families_by_scene[scene].add(str(record["family_id"]))
        records_by_scene[scene] += 1
    return {
        "task_count": len(tasks),
        "max_chunk_width": max((len(chunk) for chunk, _ in tasks), default=0),
        "scene_count": len(families_by_scene),
        "cross_family_scene_count": sum(
            len(families) > 1 for families in families_by_scene.values()
        ),
        "max_families_per_scene": max(
            (len(families) for families in families_by_scene.values()), default=0
        ),
        "max_records_per_scene": max(records_by_scene.values(), default=0),
        "all_records_once": True,
        "scene_local_chunks": True,
        "lpt_nonincreasing": True,
    }


def _run_pool_mode(
    records: Sequence[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    mode: str,
    workers: int,
    cost_by_record: Mapping[str, float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    eval_lab = _eval_lab()
    context = mp.get_context("spawn")
    started = time.perf_counter()
    group_metrics: list[dict[str, Any]] = []
    worker_pids: list[int] = []
    task_plan_audit: dict[str, Any] | None = None
    with context.Pool(
        processes=workers,
        initializer=eval_lab._worker_init,
        initargs=(str(REPO_ROOT),),
    ) as pool:
        worker_pids = [int(process.pid) for process in pool._pool if process.pid]
        if mode == "independent_fresh":
            payloads = [(record, cfg) for record in records]
            results = list(pool.imap_unordered(_fresh_trace_task, payloads, chunksize=1))
            task_count = len(payloads)
        elif mode == "node_global_scene_cache":
            tasks = eval_lab._cache_tasks(
                records,
                chunk_size=5,
                schedule="lpt",
                cost_by_record={} if cost_by_record is None else dict(cost_by_record),
            )
            task_plan_audit = validate_global_cache_task_plan(
                tasks,
                records,
                {} if cost_by_record is None else cost_by_record,
            )
            payloads = [(chunk, cfg, estimated) for chunk, estimated in tasks]
            outputs = list(
                pool.imap_unordered(_cache_trace_group_task, payloads, chunksize=1)
            )
            results = []
            for output in outputs:
                results.extend(output.pop("results"))
                group_metrics.append(output)
            task_count = len(tasks)
        else:
            raise GateError(f"unknown eval topology mode: {mode}")
    wall_seconds = time.perf_counter() - started
    results.sort(key=lambda result: result["input_relative"])
    return results, {
        "mode": mode,
        "workers": workers,
        "pool_worker_pid_count": len(worker_pids),
        "pool_worker_pids": worker_pids,
        "record_count": len(records),
        "scene_count": len({record["scene_path"] for record in records}),
        "task_count": task_count,
        "wall_seconds": wall_seconds,
        "throughput_records_per_second": len(records) / wall_seconds,
        "group_metrics": group_metrics,
        "task_plan_audit": task_plan_audit,
    }


def _family_fresh_entry(
    family_id: str,
    records: list[dict[str, Any]],
    cfg: dict[str, Any],
    workers: int,
    start_event: Any,
    ready_queue: Any,
    result_queue: Any,
) -> None:
    try:
        ready_queue.put({"family_id": family_id, "pid": os.getpid()})
        if not start_event.wait(timeout=120.0):
            raise GateError("timed out waiting for four-family start barrier")
        results, summary = _run_pool_mode(
            records,
            cfg,
            mode="independent_fresh",
            workers=workers,
        )
        result_queue.put(
            {"family_id": family_id, "results": results, "summary": summary, "error": None}
        )
    except BaseException:
        result_queue.put(
            {
                "family_id": family_id,
                "results": None,
                "summary": None,
                "error": traceback.format_exc(),
            }
        )


def _read_ppid_map(proc_root: Path = Path("/proc")) -> dict[int, int]:
    parent_by_pid: dict[int, int] = {}
    try:
        entries = list(proc_root.iterdir())
    except OSError as exc:
        raise GateError(f"cannot enumerate process filesystem {proc_root}: {exc}") from exc
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "stat").read_text(encoding="utf-8")
            # comm is parenthesized and may itself contain spaces or ')'.
            tail = raw[raw.rfind(")") + 1 :].split()
            parent_by_pid[int(entry.name)] = int(tail[1])
        except (OSError, ValueError, IndexError):
            # Processes may exit between directory enumeration and stat read.
            continue
    return parent_by_pid


def _descendant_set(parent_by_pid: Mapping[int, int], root_pid: int) -> set[int]:
    children: dict[int, list[int]] = collections.defaultdict(list)
    for pid, ppid in parent_by_pid.items():
        children[ppid].append(pid)
    descendants: set[int] = set()
    frontier = list(children.get(root_pid, ()))
    while frontier:
        pid = frontier.pop()
        if pid in descendants:
            continue
        descendants.add(pid)
        frontier.extend(children.get(pid, ()))
    return descendants


class ProcessTreePeakSampler:
    def __init__(self, *, root_pid: int, interval_seconds: float = 0.02) -> None:
        if interval_seconds <= 0:
            raise GateError("process sample interval must be positive")
        self.root_pid = root_pid
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._baseline = 0
        self._peak = 0
        self._samples = 0
        self._peak_pids: list[int] = []

    def _sample_once(self) -> None:
        descendants = _descendant_set(_read_ppid_map(), self.root_pid)
        self._samples += 1
        if len(descendants) > self._peak:
            self._peak = len(descendants)
            self._peak_pids = sorted(descendants)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_seconds)
        self._sample_once()

    def start(self) -> None:
        self._baseline = len(_descendant_set(_read_ppid_map(), self.root_pid))
        self._peak = self._baseline
        self._thread = threading.Thread(target=self._run, name="process-peak", daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is None:
            raise GateError("process sampler was never started")
        self._thread.join(timeout=max(5.0, 10.0 * self.interval_seconds))
        if self._thread.is_alive():
            raise GateError("process sampler did not terminate")
        return {
            "sample_interval_seconds": self.interval_seconds,
            "sample_count": self._samples,
            "baseline_descendant_processes": self._baseline,
            "peak_descendant_processes": self._peak,
            "peak_incremental_descendant_processes": max(0, self._peak - self._baseline),
            "peak_total_processes_including_controller": self._peak + 1,
            "peak_descendant_pids": self._peak_pids,
        }


def _run_independent_topology(
    records: Sequence[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    workers_per_family: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_family: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for record in records:
        by_family[str(record["family_id"])].append(record)
    if len(by_family) != 4:
        raise GateError(f"independent topology expected four families, got {len(by_family)}")

    context = mp.get_context("spawn")
    start_event = context.Event()
    ready_queue = context.Queue()
    result_queue = context.Queue()
    processes = [
        context.Process(
            target=_family_fresh_entry,
            args=(
                family_id,
                sorted(family_records, key=lambda record: record["input_relative"]),
                cfg,
                workers_per_family,
                start_event,
                ready_queue,
                result_queue,
            ),
            name=f"eval-family-{family_id}",
        )
        for family_id, family_records in sorted(by_family.items())
    ]
    sampler = ProcessTreePeakSampler(root_pid=os.getpid())
    sampler.start()
    try:
        for process in processes:
            process.start()
        ready: list[dict[str, Any]] = []
        deadline = time.monotonic() + 120.0
        while len(ready) < len(processes):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise GateError("four family coordinators did not reach the start barrier")
            try:
                ready.append(ready_queue.get(timeout=min(1.0, remaining)))
            except queue.Empty:
                failed = [
                    process
                    for process in processes
                    if process.exitcode not in (None, 0)
                ]
                if failed:
                    raise GateError(f"family coordinator failed before barrier: {failed}")

        started = time.perf_counter()
        start_event.set()
        outputs: list[dict[str, Any]] = []
        deadline = time.monotonic() + 6 * 3600.0
        while len(outputs) < len(processes):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise GateError("independent four-pool topology exceeded six hours")
            try:
                outputs.append(result_queue.get(timeout=min(1.0, remaining)))
            except queue.Empty:
                failed = [
                    process
                    for process in processes
                    if process.exitcode not in (None, 0)
                ]
                if failed:
                    raise GateError(
                        f"family coordinator exited without a result: {failed}"
                    )
        for process in processes:
            process.join(timeout=60.0)
            if process.is_alive() or process.exitcode != 0:
                raise GateError(
                    "family coordinator did not exit cleanly: "
                    f"{process.name}/{process.exitcode}"
                )
        wall_seconds = time.perf_counter() - started
    except BaseException:
        # These are only gate-owned coordinator processes.  On a failed gate,
        # do not leave their nested pools consuming the allocation.
        start_event.set()
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            if process.pid is not None:
                process.join(timeout=10.0)
        sampler.stop()
        raise
    process_peak = sampler.stop()
    errors = [output for output in outputs if output["error"] is not None]
    if errors:
        raise GateError(f"independent family pool failed: {errors}")
    results = [result for output in outputs for result in output["results"]]
    results.sort(key=lambda result: result["input_relative"])
    family_summaries = {
        output["family_id"]: output["summary"] for output in sorted(outputs, key=lambda x: x["family_id"])
    }
    return results, {
        "mode": "independent_fresh",
        "family_count": 4,
        "workers_per_family": workers_per_family,
        "configured_pool_workers": 4 * workers_per_family,
        "coordinator_processes": 4,
        "wall_seconds": wall_seconds,
        "throughput_records_per_second": len(records) / wall_seconds,
        "ready_coordinators": ready,
        "family_summaries": family_summaries,
        "process_peak": process_peak,
    }


def _run_global_topology(
    records: Sequence[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    workers: int,
    cost_by_record: Mapping[str, float],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sampler = ProcessTreePeakSampler(root_pid=os.getpid())
    sampler.start()
    try:
        results, summary = _run_pool_mode(
            records,
            cfg,
            mode="node_global_scene_cache",
            workers=workers,
            cost_by_record=cost_by_record,
        )
    except BaseException:
        sampler.stop()
        raise
    summary["process_peak"] = sampler.stop()
    summary["cache_chunk_size"] = 5
    summary["cache_schedule"] = "offline_fresh_cost_lpt"
    summary["configured_pool_workers"] = workers
    return results, summary


def _raw_array_signature(value: Any) -> dict[str, Any]:
    if value is None:
        return {"kind": "none"}
    array = np.ascontiguousarray(np.asarray(value))
    raw = memoryview(array).cast("B")
    return {
        "kind": "array",
        "dtype": array.dtype.str,
        "shape": list(array.shape),
        "nbytes": array.nbytes,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _raw_array_equal(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is None and right is None
    left_array = np.ascontiguousarray(np.asarray(left))
    right_array = np.ascontiguousarray(np.asarray(right))
    return (
        left_array.dtype.str == right_array.dtype.str
        and left_array.shape == right_array.shape
        and memoryview(left_array).cast("B") == memoryview(right_array).cast("B")
    )


def result_signature(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "input_relative": result["input_relative"],
        "family_id": result["family_id"],
        "scene_path": result["scene_path"],
        "success": result["success"],
        "trace_event_kind": list(result["trace_event_kind"]),
        "state_qpos": _raw_array_signature(result["state_qpos"]),
        "control_qpos": _raw_array_signature(result["control_qpos"]),
        "trace_state_qpos": _raw_array_signature(result["trace_state_qpos"]),
        "trace_state_qvel": _raw_array_signature(result["trace_state_qvel"]),
        "trace_control": _raw_array_signature(result["trace_control"]),
        "error": result["error"],
        "timings": result["timings"],
    }


def compare_results_raw_exact(
    oracle: Sequence[Mapping[str, Any]],
    candidate: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    oracle_ids = [str(result["input_relative"]) for result in oracle]
    candidate_ids = [str(result["input_relative"]) for result in candidate]
    oracle_by_id = {str(result["input_relative"]): result for result in oracle}
    candidate_by_id = {str(result["input_relative"]): result for result in candidate}
    mismatches: list[dict[str, Any]] = []
    for side, identities in (("oracle", oracle_ids), ("candidate", candidate_ids)):
        duplicates = sorted(
            identity
            for identity, count in collections.Counter(identities).items()
            if count > 1
        )
        if duplicates:
            mismatches.append(
                {"kind": "duplicate-path", "side": side, "paths": duplicates}
            )
    if set(oracle_by_id) != set(candidate_by_id):
        mismatches.append(
            {
                "kind": "path-set",
                "missing": sorted(set(oracle_by_id) - set(candidate_by_id)),
                "extra": sorted(set(candidate_by_id) - set(oracle_by_id)),
            }
        )
    for identity in sorted(set(oracle_by_id) & set(candidate_by_id)):
        left = oracle_by_id[identity]
        right = candidate_by_id[identity]
        if left.get("error") is not None or right.get("error") is not None:
            mismatches.append(
                {
                    "kind": "worker-error",
                    "input_relative": identity,
                    "oracle_error": left.get("error"),
                    "candidate_error": right.get("error"),
                }
            )
            continue
        scalar_fields = ("family_id", "scene_path", "success", "trace_event_kind")
        for field in scalar_fields:
            if left[field] != right[field]:
                mismatches.append(
                    {
                        "kind": "scalar",
                        "input_relative": identity,
                        "field": field,
                        "oracle": left[field],
                        "candidate": right[field],
                    }
                )
        for field in ARRAY_FIELDS:
            if not _raw_array_equal(left[field], right[field]):
                mismatches.append(
                    {
                        "kind": "raw-array",
                        "input_relative": identity,
                        "field": field,
                        "oracle": _raw_array_signature(left[field]),
                        "candidate": _raw_array_signature(right[field]),
                    }
                )
    return {
        "exact": not mismatches,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "compared_record_count": len(set(oracle_by_id) & set(candidate_by_id)),
        "compared_fields": [
            "success",
            "state_qpos/raw",
            "control_qpos/raw",
            "trace_event_kind",
            "trace_state_qpos/raw",
            "trace_state_qvel/raw",
            "trace_control/raw",
        ],
    }


def _hardware_snapshot() -> dict[str, Any]:
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except AttributeError:
        affinity = []
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "numpy": np.__version__,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cpu_affinity": affinity,
        "cpu_affinity_count": len(affinity),
        "thread_environment": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--family",
        type=parse_family_input,
        action="append",
        help="repeat exactly four times as FAMILY_ID=GRASP_ROOT; defaults to four completed epoch-0 roots",
    )
    parser.add_argument("--records-per-family", type=int, choices=(32, 64), default=32)
    parser.add_argument("--per-family-n-worker", type=int, default=14)
    parser.add_argument("--node-cpu-budget", type=int, default=60)
    parser.add_argument(
        "--global-workers",
        type=int,
        default=8,
        help="single node-global pool width; prior real gate found chunk5/LPT/8 best",
    )
    parser.add_argument("--min-speedup", type=float, default=1.20)
    parser.add_argument("--expected-slurm-job-id", required=True)
    parser.add_argument("--expected-host", default="crane5")
    parser.add_argument(
        "--output-root", type=Path, default=SAFE_OUTPUT_ROOT
    )
    parser.add_argument(
        "--hand-xml", type=Path, default=REPO_ROOT / "assets/hand/sharpa/right.xml"
    )
    parser.add_argument("--obj-mass", type=float, default=0.1)
    parser.add_argument("--miu-coef", type=float, nargs=2, default=(0.6, 0.02))
    parser.add_argument("--trans-thre", type=float, default=0.05)
    parser.add_argument("--rot-thre", type=float, default=15.0)
    parser.add_argument("--hard", action="store_true")
    parser.add_argument("--skip-pregrasp", action="store_true")
    return parser


def _validate_launch(
    args: argparse.Namespace,
) -> tuple[tuple[FamilyInput, ...], TopologyContract, Path, Path]:
    if os.environ.get("SLURM_JOB_ID") != str(args.expected_slurm_job_id):
        raise GateError(
            f"must run inside requested Slurm job {args.expected_slurm_job_id}, "
            f"got {os.environ.get('SLURM_JOB_ID')!r}"
        )
    host = socket.gethostname().split(".", 1)[0]
    if host != args.expected_host:
        raise GateError(f"expected host {args.expected_host}, got {host}")
    family_inputs = tuple(
        args.family
        if args.family is not None
        else [FamilyInput(family_id, root) for family_id, root in DEFAULT_FAMILY_ROOTS]
    )
    families = validate_family_inputs(family_inputs)
    contract = make_topology_contract(
        family_count=len(families),
        per_family_n_worker=args.per_family_n_worker,
        node_cpu_budget=args.node_cpu_budget,
        global_pool_workers=args.global_workers,
        cache_chunk_size=5,
    )
    if args.min_speedup <= 0:
        raise GateError("minimum speedup must be positive")
    try:
        affinity_count = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity_count = os.cpu_count() or 0
    if affinity_count < contract.node_cpu_budget:
        raise GateError(
            f"CPU affinity has {affinity_count} CPUs, gate requires {contract.node_cpu_budget}"
        )
    output_root = args.output_root.expanduser().resolve()
    run_root = validate_fresh_run_root(output_root / args.run_id)
    hand_xml = args.hand_xml.expanduser().resolve()
    if hand_xml.is_symlink() or not hand_xml.is_file():
        raise GateError(f"hand XML is not a normal file: {hand_xml}")
    return families, contract, run_root, hand_xml


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    families, contract, run_root, hand_xml = _validate_launch(args)
    # Eval is MuJoCo/CPU-only.  Hide any allocation-visible device before the
    # lazy Dexonomy import so neither the controller nor spawned workers can
    # accidentally initialize CUDA while measuring process topology.
    cuda_visible_devices_at_launch = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    eval_lab = _eval_lab()
    os.chdir(REPO_ROOT)
    run_root.mkdir(parents=True, exist_ok=False)

    selection = _freeze_selection(
        families, records_per_family=args.records_per_family
    )
    _validate_frozen_selection(selection)
    eval_lab._atomic_json(run_root / "selection.json", selection)
    selection_sha256 = eval_lab._sha256_file(run_root / "selection.json")
    hand_xml_sha256 = eval_lab._sha256_file(hand_xml)
    records = list(selection["records"])
    cfg = {
        "hand_xml": str(hand_xml),
        "obj_mass": args.obj_mass,
        "miu_coef": list(args.miu_coef),
        "trans_thre": args.trans_thre,
        "rot_thre": args.rot_thre,
        "hard": args.hard,
        "skip_pregrasp": args.skip_pregrasp,
    }
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "dexonomy-four-family-node-global-eval-gate",
        "status": "running",
        "run_root": str(run_root),
        "script": str(SCRIPT_PATH),
        "script_sha256": eval_lab._sha256_file(SCRIPT_PATH),
        "selection": str(run_root / "selection.json"),
        "selection_sha256": selection_sha256,
        "hardware": _hardware_snapshot(),
        "cuda_visible_devices_at_launch": cuda_visible_devices_at_launch,
        "gpu_hidden_for_gate": True,
        "hand_xml_sha256": hand_xml_sha256,
        "topology_contract": {
            "family_count": contract.family_count,
            "per_family_n_worker": contract.per_family_n_worker,
            "independent_pool_workers": contract.independent_pool_workers,
            "node_cpu_budget": contract.node_cpu_budget,
            "independent_oversubscription": contract.independent_oversubscription,
            "global_pool_workers": contract.global_pool_workers,
            "cache_chunk_size": contract.cache_chunk_size,
            "cache_schedule": "offline_fresh_cost_lpt",
            "lpt_note": "diagnostic oracle costs from A; production must use prior-run learned costs",
        },
        "eval_config": cfg,
    }
    eval_lab._atomic_json(run_root / "report.partial.json", report)

    oracle, independent_summary = _run_independent_topology(
        records,
        cfg,
        workers_per_family=3 * contract.per_family_n_worker,
    )
    report["independent_fresh"] = independent_summary
    report["independent_error_count"] = sum(item["error"] is not None for item in oracle)
    eval_lab._atomic_json(
        run_root / "independent-result-signatures.json",
        {"records": [result_signature(result) for result in oracle]},
    )
    eval_lab._atomic_json(run_root / "report.partial.json", report)

    # Freeze validation between topologies makes an A/B pass invalid if an
    # input, scene or completed checkpoint changed while A was running.
    _validate_frozen_selection(selection)
    if eval_lab._sha256_file(hand_xml) != hand_xml_sha256:
        raise GateError(f"hand XML changed while A was running: {hand_xml}")
    oracle_costs = {
        result["input_relative"]: float(result["timings"].get("total_seconds", 0.0))
        for result in oracle
    }
    candidate, global_summary = _run_global_topology(
        records,
        cfg,
        workers=contract.global_pool_workers,
        cost_by_record=oracle_costs,
    )
    _validate_frozen_selection(selection)
    if eval_lab._sha256_file(hand_xml) != hand_xml_sha256:
        raise GateError(f"hand XML changed while B was running: {hand_xml}")
    report["node_global_scene_cache"] = global_summary
    report["node_global_error_count"] = sum(
        item["error"] is not None for item in candidate
    )
    eval_lab._atomic_json(
        run_root / "node-global-result-signatures.json",
        {"records": [result_signature(result) for result in candidate]},
    )

    exactness = compare_results_raw_exact(oracle, candidate)
    speedup = independent_summary["wall_seconds"] / global_summary["wall_seconds"]
    report["exactness"] = exactness
    report["speedup_a_over_b"] = speedup
    report["minimum_speedup"] = args.min_speedup
    report["selection_revalidated_after_b"] = True
    report["all_exact"] = bool(exactness["exact"])
    report["performance_passed"] = speedup >= args.min_speedup
    report["status"] = (
        "passed"
        if report["all_exact"]
        and report["performance_passed"]
        and report["independent_error_count"] == 0
        and report["node_global_error_count"] == 0
        else "failed"
    )
    report["finished_unix_seconds"] = time.time()
    eval_lab._atomic_json(run_root / "report.json", report)
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
