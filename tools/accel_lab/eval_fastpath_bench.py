#!/usr/bin/env python3
"""Exactness and throughput lab for a scene-local Dexonomy eval fast path.

This is deliberately a sidecar benchmark.  It reads immutable production grasp
records, writes only below ``output/optimization/crane5_accel_lab``, and never
imports or calls the production ``operate_eval`` entry point.  The scalar fresh
model path below mirrors ``dexonomy.op.eval_data._single_eval``; the candidate
path groups records by scene, compiles one pristine environment per group, and
uses ``clone_compiled_model`` for every record.

The first fresh run is the oracle.  Every subsequent fresh/cache run must match
success, state trajectory, control trajectory, input identity, and publication
paths byte-for-byte.  A separate metadata microbenchmark compares the current
shell-per-link behavior with ``os.symlink`` and a compact exact manifest.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import shlex
import socket
import sys
import time
import traceback
from typing import Any, Iterable, Sequence


SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_REPO = SCRIPT_PATH.parents[2]
if str(DEFAULT_REPO) not in sys.path:
    sys.path.insert(0, str(DEFAULT_REPO))

import numpy as np

from dexonomy.sim import HandCfg, MuJoCo_EvalCfg, MuJoCo_EvalEnv
from dexonomy.util.file_util import load_json, load_scene_cfg
from dexonomy.util.traj_util import get_planner


SCHEMA_VERSION = 1
SELECTION_ALGORITHM = "ordered-hot-cold-scenes-v1"
ALLOWED_OUTPUT_RELATIVE = Path("output/optimization/crane5_accel_lab")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with tmp.open("xb") as stream:
            stream.write(_canonical_json_bytes(value))
            stream.write(b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _resolve_scene_path(repo: Path, raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = repo / path
    path = path.resolve()
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"scene path is not a regular file: {path}")
    return path


def _load_record_metadata(repo: Path, input_root: Path, path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"input grasp is not a regular file: {path}")
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(input_root).as_posix()
    except ValueError as exc:
        raise RuntimeError(f"input escapes its root: {resolved}") from exc
    data = np.load(resolved, allow_pickle=True).item()
    if not isinstance(data, dict) or "scene_path" not in data:
        raise RuntimeError(f"input lacks a scene_path mapping: {resolved}")
    scene_raw = str(data["scene_path"])
    scene_path = _resolve_scene_path(repo, scene_raw)
    n_evo_array = np.asarray(data.get("n_evo", np.array([0], dtype=np.float32)))
    if n_evo_array.size != 1:
        raise RuntimeError(f"input has non-scalar n_evo: {resolved}")
    return {
        "input_relative": relative,
        "input_path": str(resolved),
        "input_sha256": _sha256_file(resolved),
        "scene_path_raw": scene_raw,
        "scene_path": str(scene_path),
        "scene_sha256": _sha256_file(scene_path),
        "n_evo": float(n_evo_array.reshape(-1)[0]),
    }


def _iter_input_files(input_root: Path) -> Iterable[Path]:
    for directory, dirnames, filenames in os.walk(input_root):
        dirnames.sort()
        for name in sorted(filenames):
            if name.endswith(".npy"):
                yield Path(directory, name)


def _select_records(
    repo: Path,
    input_root: Path,
    *,
    hot_scenes: int,
    hot_per_scene: int,
    cold_scenes: int,
) -> list[dict[str, Any]]:
    groups: collections.OrderedDict[str, list[dict[str, Any]]] = (
        collections.OrderedDict()
    )
    for path in _iter_input_files(input_root):
        metadata = _load_record_metadata(repo, input_root, path)
        scene_key = metadata["scene_path"]
        group = groups.setdefault(scene_key, [])
        if len(group) < hot_per_scene:
            group.append(metadata)

        hot_ready = sum(len(records) >= hot_per_scene for records in groups.values())
        if hot_ready >= hot_scenes and len(groups) >= hot_scenes + cold_scenes:
            break

    hot_keys = [
        scene for scene, records in groups.items() if len(records) >= hot_per_scene
    ][:hot_scenes]
    hot_set = set(hot_keys)
    cold_keys = [scene for scene in groups if scene not in hot_set][:cold_scenes]
    if len(hot_keys) != hot_scenes or len(cold_keys) != cold_scenes:
        raise RuntimeError(
            "insufficient real scene groups for requested selection: "
            f"hot={len(hot_keys)}/{hot_scenes}, cold={len(cold_keys)}/{cold_scenes}"
        )

    selected: list[dict[str, Any]] = []
    for scene in hot_keys:
        for metadata in groups[scene][:hot_per_scene]:
            selected.append(dict(metadata, cohort="hot"))
    for scene in cold_keys:
        selected.append(dict(groups[scene][0], cohort="cold"))
    selected.sort(key=lambda item: (item["cohort"], item["input_relative"]))
    return selected


def _validate_selection(
    repo: Path,
    input_root: Path,
    records: Sequence[dict[str, Any]],
    *,
    max_records: int,
) -> None:
    if not records or len(records) > max_records or len(records) > 256:
        raise RuntimeError(
            f"selection must contain 1..{min(max_records, 256)} records, got {len(records)}"
        )
    relative_seen: set[str] = set()
    scene_hashes: dict[str, str] = {}
    for record in records:
        relative = str(record["input_relative"])
        if relative in relative_seen:
            raise RuntimeError(f"duplicate selected input: {relative}")
        relative_seen.add(relative)
        path = (input_root / relative).resolve()
        if str(path) != record["input_path"]:
            raise RuntimeError(f"selection path conflict for {relative}")
        if _sha256_file(path) != record["input_sha256"]:
            raise RuntimeError(f"selected input changed: {path}")
        scene = _resolve_scene_path(repo, str(record["scene_path_raw"]))
        if str(scene) != record["scene_path"]:
            raise RuntimeError(f"selected scene path changed for {relative}")
        scene_digest = _sha256_file(scene)
        if scene_digest != record["scene_sha256"]:
            raise RuntimeError(f"selected scene changed: {scene}")
        old_digest = scene_hashes.setdefault(str(scene), scene_digest)
        if old_digest != scene_digest:
            raise RuntimeError(f"one scene has conflicting hashes: {scene}")


def _selection_document(
    repo: Path,
    input_root: Path,
    records: Sequence[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "dexonomy-eval-fastpath-selection",
        "algorithm": SELECTION_ALGORITHM,
        "repo": str(repo),
        "input_root": str(input_root),
        "hot_scenes": args.hot_scenes,
        "hot_per_scene": args.hot_per_scene,
        "cold_scenes": args.cold_scenes,
        "record_count": len(records),
        "scene_count": len({record["scene_path"] for record in records}),
        "records": list(records),
    }


def _load_selection_document(
    path: Path,
    repo: Path,
    input_root: Path,
) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        node = json.load(stream)
    if (
        not isinstance(node, dict)
        or node.get("schema_version") != SCHEMA_VERSION
        or node.get("kind") != "dexonomy-eval-fastpath-selection"
        or Path(str(node.get("repo"))).resolve() != repo
        or Path(str(node.get("input_root"))).resolve() != input_root
        or not isinstance(node.get("records"), list)
    ):
        raise RuntimeError(f"invalid or incompatible selection manifest: {path}")
    return [dict(record) for record in node["records"]]


def _prepare_scene(scene_path: str, cfg: dict[str, Any]) -> dict[str, Any]:
    scene_cfg = load_scene_cfg(scene_path)
    for object_cfg in scene_cfg["scene"].values():
        if object_cfg["type"] == "rigid_object":
            object_info = load_json(object_cfg["info_path"])
            coefficient = object_info["mass"] / (
                object_info["density"] * (object_info["scale"] ** 3)
            )
            object_cfg["density"] = cfg["obj_mass"] / (
                coefficient * np.prod(object_cfg["scale"])
            )
    return scene_cfg


def _new_eval_env(scene_cfg: dict[str, Any], cfg: dict[str, Any]) -> MuJoCo_EvalEnv:
    return MuJoCo_EvalEnv(
        hand_cfg=HandCfg(cfg["hand_xml"], freejoint=True),
        scene_cfg=scene_cfg,
        sim_cfg=MuJoCo_EvalCfg(miu_coef=list(cfg["miu_coef"])),
        debug_render=False,
        debug_view=False,
        hard=bool(cfg["hard"]),
    )


def _load_grasp(path: str, cfg: dict[str, Any]) -> dict[str, Any]:
    data = np.load(path, allow_pickle=True).item()
    if cfg["skip_pregrasp"]:
        data["pregrasp_qpos"] = data["grasp_qpos"].copy()
    return data


def _evaluate_loaded(
    sim_env: MuJoCo_EvalEnv,
    grasp_data: dict[str, Any],
    scene_cfg: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[bool, Any, Any]:
    initial_object_pose = np.copy(sim_env.get_active_obj_pose())
    planner = get_planner(scene_cfg["task"])
    control_qpos, control_type, external_direction, target_object_pose = (
        planner.plan_trajectory(
            initial_object_pose,
            grasp_data["pregrasp_qpos"],
            grasp_data["grasp_qpos"],
            grasp_data["squeeze_qpos"],
            grasp_data.get("robot_pose"),
        )
    )
    eval_function = (
        sim_env.eval_fc
        if scene_cfg["task"]["type"] == "force_closure"
        else sim_env.eval_move
    )
    success, state_qpos, real_control_qpos = eval_function(
        control_qpos,
        control_type,
        external_direction,
        target_object_pose,
        cfg["trans_thre"],
        cfg["rot_thre"],
    )
    return bool(success), state_qpos, real_control_qpos


def _error_result(record: dict[str, Any], mode: str, started: float) -> dict[str, Any]:
    active_exception = sys.exc_info()[1]
    return {
        "input_relative": record["input_relative"],
        "scene_path": record["scene_path"],
        "mode": mode,
        "success": None,
        "state_qpos": None,
        "control_qpos": None,
        "error": {
            "type": (
                type(active_exception).__name__
                if active_exception is not None
                else "UnknownError"
            ),
            "message": str(active_exception),
            "traceback": traceback.format_exc(),
        },
        "timings": {"total_seconds": time.perf_counter() - started},
    }


def _fresh_task(payload: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    record, cfg = payload
    started = time.perf_counter()
    try:
        phase = time.perf_counter()
        grasp_data = _load_grasp(record["input_path"], cfg)
        input_seconds = time.perf_counter() - phase

        phase = time.perf_counter()
        scene_cfg = _prepare_scene(record["scene_path"], cfg)
        scene_seconds = time.perf_counter() - phase

        phase = time.perf_counter()
        sim_env = _new_eval_env(scene_cfg, cfg)
        model_seconds = time.perf_counter() - phase

        phase = time.perf_counter()
        success, state_qpos, control_qpos = _evaluate_loaded(
            sim_env, grasp_data, scene_cfg, cfg
        )
        simulation_seconds = time.perf_counter() - phase
        return {
            "input_relative": record["input_relative"],
            "scene_path": record["scene_path"],
            "mode": "fresh",
            "success": success,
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
    except BaseException:
        return _error_result(record, "fresh", started)


def _cache_group_task(
    payload: tuple[list[dict[str, Any]], dict[str, Any], str, float],
) -> dict[str, Any]:
    records, cfg, candidate_label, estimated_seconds = payload
    group_started = time.perf_counter()
    results: list[dict[str, Any]] = []
    pristine_compile_seconds = 0.0
    try:
        phase = time.perf_counter()
        scene_cfg = _prepare_scene(records[0]["scene_path"], cfg)
        scene_seconds = time.perf_counter() - phase
        phase = time.perf_counter()
        pristine = _new_eval_env(scene_cfg, cfg)
        pristine_compile_seconds = time.perf_counter() - phase
    except BaseException:
        for record in records:
            results.append(_error_result(record, candidate_label, group_started))
        return {
            "scene_path": records[0]["scene_path"],
            "record_count": len(records),
            "candidate_label": candidate_label,
            "estimated_seconds": estimated_seconds,
            "scene_seconds": 0.0,
            "pristine_compile_seconds": pristine_compile_seconds,
            "group_seconds": time.perf_counter() - group_started,
            "results": results,
        }

    for record in records:
        started = time.perf_counter()
        try:
            if record["scene_path"] != records[0]["scene_path"]:
                raise RuntimeError("cache task contains more than one scene")
            phase = time.perf_counter()
            grasp_data = _load_grasp(record["input_path"], cfg)
            input_seconds = time.perf_counter() - phase
            if str(grasp_data["scene_path"]) != record["scene_path_raw"]:
                raise RuntimeError("grasp scene_path differs from frozen manifest")

            phase = time.perf_counter()
            sim_env = pristine.clone_compiled_model()
            clone_seconds = time.perf_counter() - phase
            phase = time.perf_counter()
            success, state_qpos, control_qpos = _evaluate_loaded(
                sim_env, grasp_data, scene_cfg, cfg
            )
            simulation_seconds = time.perf_counter() - phase
            results.append(
                {
                    "input_relative": record["input_relative"],
                    "scene_path": record["scene_path"],
                    "mode": candidate_label,
                    "success": success,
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
            )
        except BaseException:
            results.append(_error_result(record, candidate_label, started))
    return {
        "scene_path": records[0]["scene_path"],
        "record_count": len(records),
        "candidate_label": candidate_label,
        "estimated_seconds": estimated_seconds,
        "scene_seconds": scene_seconds,
        "pristine_compile_seconds": pristine_compile_seconds,
        "group_seconds": time.perf_counter() - group_started,
        "results": results,
    }


def _worker_init(repo: str) -> None:
    os.chdir(repo)


def _group_records(records: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    groups: collections.OrderedDict[str, list[dict[str, Any]]] = (
        collections.OrderedDict()
    )
    for record in sorted(records, key=lambda item: item["input_relative"]):
        groups.setdefault(record["scene_path"], []).append(record)
    return list(groups.values())


def _cache_tasks(
    records: Sequence[dict[str, Any]],
    *,
    chunk_size: int | None,
    schedule: str,
    cost_by_record: dict[str, float],
) -> list[tuple[list[dict[str, Any]], float]]:
    tasks: list[tuple[list[dict[str, Any]], float]] = []
    for group in _group_records(records):
        width = len(group) if chunk_size is None else chunk_size
        for offset in range(0, len(group), width):
            chunk = group[offset : offset + width]
            estimated = sum(
                float(cost_by_record.get(record["input_relative"], 1.0))
                for record in chunk
            )
            tasks.append((chunk, estimated))
    if schedule == "lpt":
        tasks.sort(
            key=lambda item: (
                -item[1],
                item[0][0]["scene_path"],
                item[0][0]["input_relative"],
            )
        )
    elif schedule != "fifo":
        raise ValueError(f"unknown cache schedule: {schedule}")
    return tasks


def _run_eval_mode(
    repo: Path,
    records: Sequence[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    mode: str,
    workers: int,
    cache_chunk_size: int | None = None,
    cache_schedule: str = "fifo",
    cost_by_record: dict[str, float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    context = mp.get_context("spawn")
    started = time.perf_counter()
    group_metrics: list[dict[str, Any]] = []
    with context.Pool(
        processes=workers,
        initializer=_worker_init,
        initargs=(str(repo),),
    ) as pool:
        if mode == "fresh":
            payloads = [(record, cfg) for record in records]
            results = list(pool.imap_unordered(_fresh_task, payloads, chunksize=1))
        elif mode == "scene_cache":
            chunk_label = "full" if cache_chunk_size is None else str(cache_chunk_size)
            candidate_label = f"scene_cache_chunk-{chunk_label}_{cache_schedule}"
            cache_tasks = _cache_tasks(
                records,
                chunk_size=cache_chunk_size,
                schedule=cache_schedule,
                cost_by_record={} if cost_by_record is None else cost_by_record,
            )
            payloads = [
                (group, cfg, candidate_label, estimated)
                for group, estimated in cache_tasks
            ]
            group_outputs = list(
                pool.imap_unordered(_cache_group_task, payloads, chunksize=1)
            )
            results = []
            for output in group_outputs:
                results.extend(output.pop("results"))
                group_metrics.append(output)
        else:
            raise ValueError(f"unknown eval mode: {mode}")
    wall_seconds = time.perf_counter() - started
    results.sort(key=lambda item: item["input_relative"])
    return results, {
        "mode": mode,
        "variant": (
            "fresh"
            if mode == "fresh"
            else (
                "scene_cache_chunk-"
                + ("full" if cache_chunk_size is None else str(cache_chunk_size))
                + f"_{cache_schedule}"
            )
        ),
        "workers": workers,
        "wall_seconds": wall_seconds,
        "throughput_records_per_second": len(records) / wall_seconds,
        "record_count": len(records),
        "scene_count": len({record["scene_path"] for record in records}),
        "task_count": (
            len(records)
            if mode == "fresh"
            else len(
                _cache_tasks(
                    records,
                    chunk_size=cache_chunk_size,
                    schedule=cache_schedule,
                    cost_by_record={}
                    if cost_by_record is None
                    else cost_by_record,
                )
            )
        ),
        "cache_chunk_size": cache_chunk_size,
        "cache_schedule": None if mode == "fresh" else cache_schedule,
        "group_metrics": group_metrics,
    }


def _array_signature(value: Any) -> dict[str, Any]:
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


def _serializable_result(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "input_relative": result["input_relative"],
        "scene_path": result["scene_path"],
        "mode": result["mode"],
        "success": result["success"],
        "state_qpos": _array_signature(result["state_qpos"]),
        "control_qpos": _array_signature(result["control_qpos"]),
        "error": result["error"],
        "timings": result["timings"],
    }


def _compare_results(
    oracle: Sequence[dict[str, Any]],
    candidate: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    oracle_by_path = {result["input_relative"]: result for result in oracle}
    candidate_by_path = {result["input_relative"]: result for result in candidate}
    mismatches: list[dict[str, Any]] = []
    if set(oracle_by_path) != set(candidate_by_path):
        mismatches.append(
            {
                "kind": "path-set",
                "missing": sorted(set(oracle_by_path) - set(candidate_by_path)),
                "extra": sorted(set(candidate_by_path) - set(oracle_by_path)),
            }
        )
    for path in sorted(set(oracle_by_path) & set(candidate_by_path)):
        left = _serializable_result(oracle_by_path[path])
        right = _serializable_result(candidate_by_path[path])
        compared_left = {
            key: left[key]
            for key in ("input_relative", "scene_path", "success", "state_qpos", "control_qpos")
        }
        compared_right = {
            key: right[key]
            for key in ("input_relative", "scene_path", "success", "state_qpos", "control_qpos")
        }
        if left["error"] is not None or right["error"] is not None:
            mismatches.append(
                {
                    "kind": "worker-error",
                    "input_relative": path,
                    "oracle_error": left["error"],
                    "candidate_error": right["error"],
                }
            )
        elif compared_left != compared_right:
            mismatches.append(
                {
                    "kind": "value",
                    "input_relative": path,
                    "oracle": compared_left,
                    "candidate": compared_right,
                }
            )
    return {
        "exact": not mismatches,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def _aggregate_record_timings(results: Sequence[dict[str, Any]]) -> dict[str, float]:
    keys = sorted(
        {
            key
            for result in results
            for key in result.get("timings", {})
            if isinstance(result["timings"][key], (int, float))
        }
    )
    return {
        key: float(sum(float(result.get("timings", {}).get(key, 0.0)) for result in results))
        for key in keys
    }


def _expected_publications(
    records: Sequence[dict[str, Any]],
    oracle: Sequence[dict[str, Any]],
    *,
    template_max_evolution: float,
) -> dict[str, str]:
    record_by_path = {record["input_relative"]: record for record in records}
    publications: dict[str, str] = {}
    for result in oracle:
        if result["error"] is not None or not result["success"]:
            continue
        relative = result["input_relative"]
        source = record_by_path[relative]["input_path"]
        publications[f"succ/{relative}"] = source
        if record_by_path[relative]["n_evo"] <= template_max_evolution:
            publications[f"new_tmpl/{relative}"] = source
    return dict(sorted(publications.items()))


def _write_shell_links(root: Path, expected: dict[str, str]) -> None:
    for relative, source in expected.items():
        output = root / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        target = os.path.relpath(source, output.parent)
        command = f"ln -s -- {shlex.quote(target)} {shlex.quote(str(output))}"
        status = os.system(command)
        if status != 0:
            raise RuntimeError(f"shell ln failed with wait status {status}: {output}")


def _write_direct_links(root: Path, expected: dict[str, str]) -> None:
    for relative, source in expected.items():
        output = root / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        target = os.path.relpath(source, output.parent)
        os.symlink(target, output)


def _write_publication_manifest(root: Path, expected: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=False)
    output = root / "eligible-publications.jsonl"
    with output.open("xb") as stream:
        for relative, source in expected.items():
            stream.write(
                _canonical_json_bytes(
                    {"output_relative": relative, "source": str(Path(source).resolve())}
                )
            )
            stream.write(b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    return output


def _validate_link_tree(root: Path, expected: dict[str, str]) -> dict[str, Any]:
    actual: dict[str, str] = {}
    for directory, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            path = Path(directory, name)
            relative = path.relative_to(root).as_posix()
            if not path.is_symlink():
                raise RuntimeError(f"link benchmark produced a regular file: {path}")
            actual[relative] = str(path.resolve(strict=True))
    expected_resolved = {
        relative: str(Path(source).resolve()) for relative, source in expected.items()
    }
    return {
        "exact": actual == expected_resolved,
        "expected_count": len(expected_resolved),
        "actual_count": len(actual),
        "actual": actual,
    }


def _validate_publication_manifest(path: Path, expected: dict[str, str]) -> dict[str, Any]:
    actual: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            node = json.loads(line)
            actual[str(node["output_relative"])] = str(Path(node["source"]).resolve())
    expected_resolved = {
        relative: str(Path(source).resolve()) for relative, source in expected.items()
    }
    return {
        "exact": actual == expected_resolved,
        "expected_count": len(expected_resolved),
        "actual_count": len(actual),
        "manifest_sha256": _sha256_file(path),
        "actual": actual,
    }


def _benchmark_publication_modes(
    root: Path,
    expected: dict[str, str],
    *,
    repeats: int,
) -> dict[str, Any]:
    mode_reports: list[dict[str, Any]] = []
    for repeat in range(repeats):
        for mode in ("os_system_ln", "os_symlink", "manifest"):
            mode_root = root / f"repeat-{repeat:02d}" / mode
            started = time.perf_counter()
            if mode == "os_system_ln":
                mode_root.mkdir(parents=True, exist_ok=False)
                _write_shell_links(mode_root, expected)
                write_seconds = time.perf_counter() - started
                validation = _validate_link_tree(mode_root, expected)
            elif mode == "os_symlink":
                mode_root.mkdir(parents=True, exist_ok=False)
                _write_direct_links(mode_root, expected)
                write_seconds = time.perf_counter() - started
                validation = _validate_link_tree(mode_root, expected)
            else:
                manifest_path = _write_publication_manifest(mode_root, expected)
                write_seconds = time.perf_counter() - started
                validation = _validate_publication_manifest(manifest_path, expected)
            validation_seconds = time.perf_counter() - started - write_seconds
            mode_reports.append(
                {
                    "mode": mode,
                    "repeat": repeat,
                    "write_seconds": write_seconds,
                    "validation_seconds": validation_seconds,
                    "publication_count": len(expected),
                    "publications_per_second": (
                        len(expected) / write_seconds if write_seconds else None
                    ),
                    "validation": validation,
                }
            )
    return {
        "expected_publications": expected,
        "runs": mode_reports,
        "all_exact": all(run["validation"]["exact"] for run in mode_reports),
    }


def _parse_workers(value: str) -> tuple[int, ...]:
    workers = tuple(int(item) for item in value.split(",") if item.strip())
    if not workers or any(worker < 1 for worker in workers):
        raise argparse.ArgumentTypeError("workers must be a comma-separated positive list")
    if len(set(workers)) != len(workers):
        raise argparse.ArgumentTypeError("workers must not contain duplicates")
    return workers


def _parse_cache_chunks(value: str) -> tuple[int | None, ...]:
    chunks: list[int | None] = []
    for raw in value.split(","):
        item = raw.strip().lower()
        if not item:
            continue
        if item == "full":
            chunk = None
        else:
            try:
                chunk = int(item)
            except ValueError as exc:
                raise argparse.ArgumentTypeError(
                    "cache chunks must be 'full' or positive integers"
                ) from exc
            if chunk < 1:
                raise argparse.ArgumentTypeError("cache chunks must be positive")
        if chunk in chunks:
            raise argparse.ArgumentTypeError("cache chunks must not contain duplicates")
        chunks.append(chunk)
    if not chunks:
        raise argparse.ArgumentTypeError("at least one cache chunk is required")
    return tuple(chunks)


def _parse_cache_schedules(value: str) -> tuple[str, ...]:
    schedules = tuple(item.strip().lower() for item in value.split(",") if item.strip())
    if not schedules or len(set(schedules)) != len(schedules):
        raise argparse.ArgumentTypeError("cache schedules must be unique and non-empty")
    invalid = sorted(set(schedules) - {"fifo", "lpt"})
    if invalid:
        raise argparse.ArgumentTypeError(f"unknown cache schedules: {','.join(invalid)}")
    return schedules


def _parse_candidate_plan(value: str) -> tuple[tuple[int | None, str, int], ...]:
    plans: list[tuple[int | None, str, int]] = []
    for raw in value.split(","):
        item = raw.strip().lower()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 3:
            raise argparse.ArgumentTypeError(
                "candidate plan entries must be CHUNK:SCHEDULE:WORKERS"
            )
        if parts[0] == "full":
            chunk = None
        else:
            try:
                chunk = int(parts[0])
            except ValueError as exc:
                raise argparse.ArgumentTypeError(f"invalid plan chunk: {parts[0]}") from exc
            if chunk < 1:
                raise argparse.ArgumentTypeError("plan chunks must be positive")
        schedule = parts[1]
        if schedule not in {"fifo", "lpt"}:
            raise argparse.ArgumentTypeError(f"invalid plan schedule: {schedule}")
        try:
            workers = int(parts[2])
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid plan workers: {parts[2]}") from exc
        if workers < 1:
            raise argparse.ArgumentTypeError("plan workers must be positive")
        plan = (chunk, schedule, workers)
        if plan in plans:
            raise argparse.ArgumentTypeError("candidate plan must not contain duplicates")
        plans.append(plan)
    if not plans:
        raise argparse.ArgumentTypeError("candidate plan must be non-empty")
    return tuple(plans)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_REPO / ALLOWED_OUTPUT_RELATIVE / "eval_fastpath",
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--selection-manifest", type=Path)
    parser.add_argument("--hot-scenes", type=int, default=16)
    parser.add_argument("--hot-per-scene", type=int, default=4)
    parser.add_argument("--cold-scenes", type=int, default=64)
    parser.add_argument("--max-records", type=int, default=128)
    parser.add_argument("--workers", type=_parse_workers, default=(15, 30, 45, 60, 84))
    parser.add_argument(
        "--fresh-workers",
        type=_parse_workers,
        help="optional fresh-only worker list; defaults to --workers",
    )
    parser.add_argument(
        "--cache-chunks",
        type=_parse_cache_chunks,
        default=(None, 2, 3, 5),
        help="comma-separated per-scene task widths: full,2,3,5",
    )
    parser.add_argument(
        "--cache-schedules",
        type=_parse_cache_schedules,
        default=("fifo", "lpt"),
        help="fifo and/or offline fresh-cost LPT ordering",
    )
    parser.add_argument(
        "--candidate-plan",
        type=_parse_candidate_plan,
        help=(
            "optional exact candidate list, e.g. 2:fifo:16,5:lpt:8; "
            "replaces the chunks x schedules x workers product"
        ),
    )
    parser.add_argument(
        "--fresh-repeat-end",
        type=int,
        default=0,
        help="repeat every --fresh-workers configuration after all candidates",
    )
    parser.add_argument("--link-repeats", type=int, default=3)
    parser.add_argument("--expected-slurm-job-id", required=True)
    parser.add_argument("--expected-host", default="crane5")
    parser.add_argument(
        "--hand-xml",
        type=Path,
        default=DEFAULT_REPO / "assets/hand/sharpa/right.xml",
    )
    parser.add_argument("--obj-mass", type=float, default=0.1)
    parser.add_argument("--miu-coef", type=float, nargs=2, default=(0.6, 0.02))
    parser.add_argument("--trans-thre", type=float, default=0.05)
    parser.add_argument("--rot-thre", type=float, default=15.0)
    parser.add_argument("--hard", action="store_true")
    parser.add_argument("--skip-pregrasp", action="store_true")
    parser.add_argument("--template-max-evolution", type=float, default=2.0)
    return parser


def _validate_launch(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    repo = args.repo.expanduser().resolve()
    if repo != DEFAULT_REPO or not (repo / "dexonomy").is_dir():
        raise RuntimeError(f"unexpected repository root: {repo}")
    actual_job = os.environ.get("SLURM_JOB_ID")
    if actual_job != str(args.expected_slurm_job_id):
        raise RuntimeError(
            f"must run inside requested Slurm job {args.expected_slurm_job_id}, got {actual_job!r}"
        )
    host = socket.gethostname().split(".", 1)[0]
    if host != args.expected_host:
        raise RuntimeError(f"expected host {args.expected_host}, got {host}")

    input_root = args.input_root.expanduser().resolve()
    if input_root.is_symlink() or not input_root.is_dir():
        raise RuntimeError(f"input root is not a normal directory: {input_root}")
    allowed_root = (repo / ALLOWED_OUTPUT_RELATIVE).resolve()
    output_root = args.output_root.expanduser().resolve()
    try:
        output_root.relative_to(allowed_root)
    except ValueError as exc:
        raise RuntimeError(f"output root escapes accel lab: {output_root}") from exc
    if input_root == allowed_root or allowed_root in input_root.parents:
        raise RuntimeError("production input must not come from the writable lab root")
    if not args.run_id or args.run_id in {".", ".."} or "/" in args.run_id:
        raise RuntimeError(f"unsafe run-id: {args.run_id!r}")
    run_root = output_root / args.run_id
    if run_root.exists() or run_root.is_symlink():
        raise RuntimeError(f"run output already exists; refusing overwrite: {run_root}")
    if not (1 <= args.hot_per_scene) or args.hot_scenes < 0 or args.cold_scenes < 0:
        raise RuntimeError("invalid scene selection sizes")
    if args.selection_manifest is None:
        requested = args.hot_scenes * args.hot_per_scene + args.cold_scenes
        if requested < 1 or requested > args.max_records or requested > 256:
            raise RuntimeError(
                f"requested unique record count {requested} exceeds the <=256 lab gate"
            )
    if args.link_repeats < 1:
        raise RuntimeError("link-repeats must be positive")
    if args.fresh_repeat_end < 0:
        raise RuntimeError("fresh-repeat-end must be non-negative")
    hand_xml = args.hand_xml.expanduser().resolve()
    if hand_xml.is_symlink() or not hand_xml.is_file():
        raise RuntimeError(f"hand XML is not a regular file: {hand_xml}")
    return repo, input_root, run_root


def _hardware_snapshot(repo: Path, args: argparse.Namespace) -> dict[str, Any]:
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
        "repo": str(repo),
        "script": str(SCRIPT_PATH),
        "script_sha256": _sha256_file(SCRIPT_PATH),
        "hand_xml_sha256": _sha256_file(args.hand_xml.expanduser().resolve()),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    repo, input_root, run_root = _validate_launch(args)
    os.chdir(repo)
    run_root.mkdir(parents=True, exist_ok=False)

    if args.selection_manifest is None:
        records = _select_records(
            repo,
            input_root,
            hot_scenes=args.hot_scenes,
            hot_per_scene=args.hot_per_scene,
            cold_scenes=args.cold_scenes,
        )
        selection = _selection_document(repo, input_root, records, args)
    else:
        records = _load_selection_document(
            args.selection_manifest.expanduser().resolve(), repo, input_root
        )
        selection = {
            "schema_version": SCHEMA_VERSION,
            "kind": "dexonomy-eval-fastpath-selection",
            "algorithm": "reused-frozen-manifest-v1",
            "repo": str(repo),
            "input_root": str(input_root),
            "source_manifest": str(args.selection_manifest.expanduser().resolve()),
            "source_manifest_sha256": _sha256_file(
                args.selection_manifest.expanduser().resolve()
            ),
            "record_count": len(records),
            "scene_count": len({record["scene_path"] for record in records}),
            "records": records,
        }
    _validate_selection(repo, input_root, records, max_records=args.max_records)
    _atomic_json(run_root / "selection.json", selection)

    eval_cfg = {
        "hand_xml": str(args.hand_xml.expanduser().resolve()),
        "obj_mass": args.obj_mass,
        "miu_coef": list(args.miu_coef),
        "trans_thre": args.trans_thre,
        "rot_thre": args.rot_thre,
        "hard": args.hard,
        "skip_pregrasp": args.skip_pregrasp,
    }
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "dexonomy-eval-fastpath-benchmark",
        "status": "running",
        "run_root": str(run_root),
        "hardware": _hardware_snapshot(repo, args),
        "selection_sha256": _sha256_file(run_root / "selection.json"),
        "selection_summary": {
            "record_count": len(records),
            "scene_count": len({record["scene_path"] for record in records}),
            "hot_count": sum(record.get("cohort") == "hot" for record in records),
            "cold_count": sum(record.get("cohort") == "cold" for record in records),
        },
        "eval_config": eval_cfg,
        "worker_sweep": list(args.workers),
        "fresh_workers": list(
            args.workers if args.fresh_workers is None else args.fresh_workers
        ),
        "cache_chunks": [
            "full" if chunk is None else chunk for chunk in args.cache_chunks
        ],
        "cache_schedules": list(args.cache_schedules),
        "candidate_plan": (
            None
            if args.candidate_plan is None
            else [
                {
                    "chunk": "full" if chunk is None else chunk,
                    "schedule": schedule,
                    "workers": workers,
                }
                for chunk, schedule, workers in args.candidate_plan
            ]
        ),
        "eval_runs": [],
    }
    _atomic_json(run_root / "report.partial.json", report)

    oracle: list[dict[str, Any]] | None = None
    all_exact = True
    oracle_costs: dict[str, float] = {}

    def record_run(
        results: list[dict[str, Any]],
        run_summary: dict[str, Any],
        *,
        phase: str,
    ) -> None:
        nonlocal oracle, all_exact
        if oracle is None:
            oracle = results
        exactness = _compare_results(oracle, results)
        all_exact = all_exact and bool(exactness["exact"])
        run_summary["record_timing_sums"] = _aggregate_record_timings(results)
        run_summary["error_count"] = sum(result["error"] is not None for result in results)
        run_summary["success_count"] = sum(result["success"] is True for result in results)
        run_summary["exactness_to_oracle"] = exactness
        run_summary["phase"] = phase
        result_document = {
            "summary": run_summary,
            "records": [_serializable_result(result) for result in results],
        }
        result_path = (
            run_root
            / "eval_results"
            / (
                f"{len(report['eval_runs']):03d}-{run_summary['variant']}"
                f"-workers-{run_summary['workers']:03d}.json"
            )
        )
        _atomic_json(result_path, result_document)
        run_summary["result_path"] = str(result_path)
        run_summary["result_sha256"] = _sha256_file(result_path)
        report["eval_runs"].append(run_summary)
        _atomic_json(run_root / "report.partial.json", report)

    fresh_workers = args.workers if args.fresh_workers is None else args.fresh_workers
    for workers in fresh_workers:
        results, run_summary = _run_eval_mode(
            repo, records, eval_cfg, mode="fresh", workers=workers
        )
        record_run(results, run_summary, phase="fresh_initial")
    assert oracle is not None
    oracle_costs = {
        result["input_relative"]: float(result["timings"].get("total_seconds", 0.0))
        for result in oracle
    }
    candidate_plan = (
        args.candidate_plan
        if args.candidate_plan is not None
        else tuple(
            (chunk_size, schedule, workers)
            for chunk_size in args.cache_chunks
            for schedule in args.cache_schedules
            for workers in args.workers
        )
    )
    for chunk_size, schedule, workers in candidate_plan:
        results, run_summary = _run_eval_mode(
            repo,
            records,
            eval_cfg,
            mode="scene_cache",
            workers=workers,
            cache_chunk_size=chunk_size,
            cache_schedule=schedule,
            cost_by_record=oracle_costs,
        )
        record_run(results, run_summary, phase="candidate")

    for repeat in range(args.fresh_repeat_end):
        for workers in fresh_workers:
            results, run_summary = _run_eval_mode(
                repo, records, eval_cfg, mode="fresh", workers=workers
            )
            record_run(
                results,
                run_summary,
                phase=f"fresh_end_repeat_{repeat + 1}",
            )

    assert oracle is not None
    expected_publications = _expected_publications(
        records,
        oracle,
        template_max_evolution=args.template_max_evolution,
    )
    publication_report = _benchmark_publication_modes(
        run_root / "publication_benchmark",
        expected_publications,
        repeats=args.link_repeats,
    )
    all_exact = all_exact and bool(publication_report["all_exact"])
    report["publication_benchmark"] = publication_report

    fresh_by_worker = {
        run["workers"]: run for run in report["eval_runs"] if run["mode"] == "fresh"
    }
    report["speedups_vs_fresh_same_worker"] = {
        f"{run['variant']}:workers-{run['workers']}": (
            fresh_by_worker[run["workers"]]["wall_seconds"] / run["wall_seconds"]
        )
        for run in report["eval_runs"]
        if run["mode"] == "scene_cache" and run["workers"] in fresh_by_worker
    }
    best_fresh = min(fresh_by_worker.values(), key=lambda run: run["wall_seconds"])
    report["best_fresh"] = {
        "workers": best_fresh["workers"],
        "wall_seconds": best_fresh["wall_seconds"],
        "throughput_records_per_second": best_fresh[
            "throughput_records_per_second"
        ],
    }
    report["speedups_vs_best_fresh"] = {
        f"{run['variant']}:workers-{run['workers']}": (
            best_fresh["wall_seconds"] / run["wall_seconds"]
        )
        for run in report["eval_runs"]
        if run["mode"] == "scene_cache"
    }
    report["all_eval_exact"] = all(
        run["exactness_to_oracle"]["exact"] for run in report["eval_runs"]
    )
    report["all_publication_exact"] = publication_report["all_exact"]
    report["all_exact"] = all_exact
    report["status"] = "passed" if all_exact else "failed"
    report["finished_unix_seconds"] = time.time()
    _atomic_json(run_root / "report.json", report)
    return 0 if all_exact else 2


if __name__ == "__main__":
    raise SystemExit(main())
