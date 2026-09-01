#!/usr/bin/env python3
"""Four-GPU, 64-scene exact A/B gate for the production scene scheduler.

The normal init tree is consumed twice in sequence from one driver/code
snapshot.  Baseline injects the private scalar oracle only at
``_run_scene_local_gpu_pools(..., worker_fn=...)``; candidate invokes ordinary
``_operate_scene_local_grasp`` with its default worker.  Both use four GPUs,
12 processes/GPU, whole scenes, no benchmark splitting, and 100 ADMM steps.
CUDA MPS is intentionally owned by the outer wrapper.

Crane6 job 62366 example (artifact root must not already exist)::

  srun --jobid=62366 --overlap --exact -N1 -n1 -c60 \
    --gpus-per-task=4 --mem=500G \
    tools/run_with_cuda_mps.sh \
    ~/miniconda3/envs/dexonomy-gpu/bin/python \
    tools/check_grasp_scene_local_64_ab_exact.py \
    output/optimization/crane6_62357/scene_local_init_n64_e1_r1/init_data \
    output/optimization/crane6_62357/c4_scene_local_cache1_p12_split8_benchmark_n64_21120/log/grasp/.hydra/config.yaml \
    output/optimization/crane6_62366/scene_local_64_ab_exact_r1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from omegaconf import OmegaConf

try:
    from tools.check_grasp_batch2_full_tree_exact import (
        _compare_grasp_values,
        _file_manifest,
        _write_json_atomic,
    )
    from tools.check_grasp_scene_worker_330_exact import (
        _prepare_artifact_root,
        _scene_config_dict,
    )
except ModuleNotFoundError:  # Direct ``python tools/...py`` execution.
    from check_grasp_batch2_full_tree_exact import (
        _compare_grasp_values,
        _file_manifest,
        _write_json_atomic,
    )
    from check_grasp_scene_worker_330_exact import (
        _prepare_artifact_root,
        _scene_config_dict,
    )


EXPECTED_SCENES = 64
EXPECTED_RECORDS_PER_SCENE = 330
EXPECTED_INPUTS = EXPECTED_SCENES * EXPECTED_RECORDS_PER_SCENE
GPU_IDS = (0, 1, 2, 3)
PROCESS_PER_GPU = 12


@dataclass(frozen=True)
class _SceneInventory:
    input_root: Path
    ordered_scenes: tuple[tuple[str, ...], ...]
    paths_by_scene: dict[tuple[str, ...], tuple[str, ...]]
    scene_by_path: dict[str, tuple[str, ...]]

    @property
    def all_paths(self) -> tuple[str, ...]:
        return tuple(
            path
            for scene in self.ordered_scenes
            for path in self.paths_by_scene[scene]
        )

    @property
    def records_per_scene(self) -> int:
        if not self.ordered_scenes:
            return 0
        return len(self.paths_by_scene[self.ordered_scenes[0]])


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input_root", type=Path)
    parser.add_argument("profile_config", type=Path)
    parser.add_argument("artifact_root", type=Path)
    return parser.parse_args()


def _inventory_normal_scenes(
    input_root: Path,
    *,
    expected_scenes: int = EXPECTED_SCENES,
    expected_records_per_scene: int = EXPECTED_RECORDS_PER_SCENE,
) -> _SceneInventory:
    """Read only paths from the exact production scene iterator."""

    from dexonomy.op.gen_grasp_admm import _iter_normal_scene_units

    root = input_root.resolve()
    ordered_scenes = []
    paths_by_scene = {}
    scene_by_path = {}
    for unit in _iter_normal_scene_units(
        str(root),
        max_templates=128,
        max_records_per_scene=4096,
    ):
        scene = tuple(unit.scene_key)
        paths = tuple(str(path) for path in unit.input_sources)
        if len(paths) != expected_records_per_scene:
            raise RuntimeError(
                f"Scene {scene} contains {len(paths)} records, expected "
                f"{expected_records_per_scene}"
            )
        if scene in paths_by_scene:
            raise RuntimeError(f"Duplicate scene key: {scene}")
        for path in paths:
            if path in scene_by_path:
                raise RuntimeError(f"Duplicate logical input path: {path}")
            scene_by_path[path] = scene
        ordered_scenes.append(scene)
        paths_by_scene[scene] = paths
    if len(ordered_scenes) != expected_scenes:
        raise RuntimeError(
            f"Found {len(ordered_scenes)} scenes, expected {expected_scenes}"
        )
    expected_inputs = expected_scenes * expected_records_per_scene
    if len(scene_by_path) != expected_inputs:
        raise RuntimeError(
            f"Found {len(scene_by_path)} unique inputs, expected {expected_inputs}"
        )
    return _SceneInventory(
        root,
        tuple(ordered_scenes),
        paths_by_scene,
        scene_by_path,
    )


def _path_sequence_sha256(paths: tuple[str, ...], input_root: Path) -> str:
    payload = "".join(
        Path(path).resolve().relative_to(input_root.resolve()).as_posix() + "\n"
        for path in paths
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_path_log(path: Path, inventory: _SceneInventory) -> dict:
    errors = []
    if not path.is_file():
        return {
            "passed": False,
            "errors": [f"missing path log: {path}"],
            "line_count": 0,
            "unique_count": 0,
        }
    lines = tuple(path.read_text(encoding="utf-8").splitlines())
    unique = set(lines)
    expected = set(inventory.scene_by_path)
    if len(lines) != len(expected):
        errors.append(f"line_count={len(lines)} expected={len(expected)}")
    if len(unique) != len(lines):
        errors.append(f"duplicate_line_count={len(lines) - len(unique)}")
    missing = expected.difference(unique)
    extra = unique.difference(expected)
    if missing:
        errors.append(f"missing_paths={len(missing)}")
    if extra:
        errors.append(f"unknown_paths={len(extra)}")

    scene_arrival_order = []
    block_size = inventory.records_per_scene
    if len(lines) == len(expected) and not missing and not extra:
        if len(lines) % block_size:
            errors.append("path log cannot be divided into complete scene blocks")
        else:
            seen_scenes = set()
            for offset in range(0, len(lines), block_size):
                block = tuple(lines[offset : offset + block_size])
                scene = inventory.scene_by_path.get(block[0])
                if scene is None:
                    errors.append(f"unknown block head at line {offset + 1}")
                    continue
                if scene in seen_scenes:
                    errors.append(f"scene repeated in path-log blocks: {scene}")
                seen_scenes.add(scene)
                if block != inventory.paths_by_scene[scene]:
                    errors.append(
                        f"scene block is not canonical filename-major order: {scene}"
                    )
                scene_arrival_order.append(scene)
            if seen_scenes != set(inventory.ordered_scenes):
                errors.append(
                    "scene block coverage mismatch: "
                    f"seen={len(seen_scenes)} expected={len(inventory.ordered_scenes)}"
                )

    return {
        "passed": not errors,
        "errors": errors[:20],
        "line_count": len(lines),
        "unique_count": len(unique),
        "set_equals_normal_input_tree": unique == expected,
        "complete_scene_blocks": len(scene_arrival_order),
        "each_scene_block_in_canonical_filename_major_order": not any(
            "canonical filename-major" in error for error in errors
        ),
        "arrival_order_sha256": _path_sequence_sha256(lines, inventory.input_root),
        "scene_arrival_order": [list(scene) for scene in scene_arrival_order],
    }


def _full_mode_config(
    profile: Path,
    input_root: Path,
    output_root: Path,
) -> tuple[object, dict]:
    cfg_dict = _scene_config_dict(profile, input_root, output_root, GPU_IDS[0])
    cfg_dict.update(
        {
            "n_worker": len(GPU_IDS) * PROCESS_PER_GPU,
            "skip_done": True,
            "debug_name": "",
            "debug_render": False,
            "debug_view": False,
        }
    )
    grasp = cfg_dict["op"]["grasp"]
    grasp.update(
        {
            "gpus": list(GPU_IDS),
            "process_per_gpu": PROCESS_PER_GPU,
            "worker_pool_mode": "isolated_per_gpu",
            "mesh_task_schedule": "scene_local",
            "scene_schedule_window_scenes": EXPECTED_SCENES,
            "scene_schedule_max_templates": 128,
            "scene_schedule_max_records_per_scene": 4096,
            "scene_test_target_tasks_per_worker": 0,
            "packed_input_manifest": None,
            "mesh_cache_size": 32,
            "mujoco_model_cache_size": 1,
            "worker_stall_timeout_seconds": 1800,
            "step": 100,
        }
    )
    cfg = OmegaConf.create(cfg_dict)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    return OmegaConf.create(resolved), resolved


def _normalized_config_sha256(cfg_dict: dict, output_root: Path) -> str:
    output_prefix = str(output_root.resolve())

    def normalize(value):
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in sorted(value.items())}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, str) and value.startswith(output_prefix):
            return "<MODE_OUTPUT_ROOT>" + value[len(output_prefix) :]
        return value

    payload = json.dumps(
        normalize(cfg_dict), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _run_operate_mode(mode: str, grasp_module, cfg, cfg_dict: dict) -> int:
    """Inject only the baseline worker_fn; candidate calls ordinary operate."""

    if mode == "candidate_default":
        return grasp_module._operate_scene_local_grasp(
            cfg, cfg_dict, process_per_gpu=PROCESS_PER_GPU
        )
    if mode != "baseline_scalar_oracle":
        raise ValueError(f"Unknown A/B mode: {mode}")

    original_pools = grasp_module._run_scene_local_gpu_pools

    def scalar_oracle_pools(*args, **kwargs):
        if "worker_fn" in kwargs:
            raise RuntimeError("Baseline injection received a preselected worker")
        return original_pools(
            *args,
            worker_fn=grasp_module._isolated_scene_chunk_scalar_oracle_worker,
            **kwargs,
        )

    grasp_module._run_scene_local_gpu_pools = scalar_oracle_pools
    try:
        return grasp_module._operate_scene_local_grasp(
            cfg, cfg_dict, process_per_gpu=PROCESS_PER_GPU
        )
    finally:
        grasp_module._run_scene_local_gpu_pools = original_pools


def _aggregate_worker_metrics(root: Path) -> dict:
    files = sorted(root.glob("worker-*.json")) if root.is_dir() else []
    counts = defaultdict(int)
    timings = defaultdict(float)
    histograms = defaultdict(lambda: defaultdict(int))
    float_stats = {}
    pids = set()
    errors = []
    for path in files:
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as exc:
            errors.append(f"cannot decode {path.name}: {exc}")
            continue
        if report.get("schema_version") != 1:
            errors.append(f"unexpected schema in {path.name}")
        pid = report.get("pid")
        if pid in pids:
            errors.append(f"duplicate worker pid {pid}")
        pids.add(pid)
        for name, value in report.get("counts", {}).items():
            counts[name] += int(value)
        for name, value in report.get("timings_seconds", {}).items():
            timings[name] += float(value)
        for name, values in report.get("histograms", {}).items():
            for value, count in values.items():
                histograms[name][str(value)] += int(count)
        for name, stats in report.get("float_stats", {}).items():
            current = float_stats.setdefault(
                name,
                {
                    "count": 0,
                    "sum": 0.0,
                    "min": float(stats["min"]),
                    "max": float(stats["max"]),
                },
            )
            current["count"] += int(stats["count"])
            current["sum"] += float(stats["sum"])
            current["min"] = min(current["min"], float(stats["min"]))
            current["max"] = max(current["max"], float(stats["max"]))
    return {
        "passed": bool(files) and not errors,
        "errors": errors,
        "worker_file_count": len(files),
        "unique_worker_pid_count": len(pids),
        "counts": dict(sorted(counts.items())),
        "timings_seconds": dict(sorted(timings.items())),
        "histograms": {
            name: dict(sorted(values.items()))
            for name, values in sorted(histograms.items())
        },
        "float_stats": dict(sorted(float_stats.items())),
    }


def _run_one_mode(
    mode: str,
    grasp_module,
    cfg,
    cfg_dict: dict,
    output_root: Path,
    inventory: _SceneInventory,
) -> dict:
    started = time.perf_counter()
    result_count = _run_operate_mode(mode, grasp_module, cfg, cfg_dict)
    physical_wall = time.perf_counter() - started
    path_log = _validate_path_log(Path(cfg.log_path), inventory)
    metrics = _aggregate_worker_metrics(output_root / "runtime_metrics")
    logical_metric_count = int(
        metrics["counts"].get("input_wall_logical_count", 0)
    )
    logical_exactly_once = (
        result_count == EXPECTED_INPUTS
        and path_log["passed"]
        and logical_metric_count == EXPECTED_INPUTS
    )
    result = {
        "mode": mode,
        "result_count": result_count,
        "physical_wall_seconds": physical_wall,
        "throughput_inputs_per_second": EXPECTED_INPUTS / physical_wall,
        "path_log": path_log,
        "metrics": metrics,
        "logical_input_exactly_once": logical_exactly_once,
        "physical_npy_load_exactly_once_observed": False,
        "physical_npy_load_observation_reason": (
            "The baseline must pass the exact private scalar worker as worker_fn; "
            "wrapping subprocess np.load would alter that gate. Logical exactly-"
            "once is observed independently by the path log and worker metrics."
        ),
    }
    _write_json_atomic(output_root.parent / f"{mode}_run.json", result)
    return result


def _compare_complete_trees(root: Path) -> dict:
    baseline_grasp = root / "serial" / "grasp_data"
    candidate_grasp = root / "batch2" / "grasp_data"
    baseline_debug = root / "serial" / "debug"
    candidate_debug = root / "batch2" / "debug"
    started = time.perf_counter()
    baseline_grasp_manifest = _file_manifest(baseline_grasp)
    candidate_grasp_manifest = _file_manifest(candidate_grasp)
    baseline_debug_manifest = _file_manifest(baseline_debug)
    candidate_debug_manifest = _file_manifest(candidate_debug)
    nested_differences, final_keys = _compare_grasp_values(
        baseline_grasp, candidate_grasp
    )
    output_paths_equal = set(baseline_grasp_manifest) == set(
        candidate_grasp_manifest
    )
    debug_paths_equal = set(baseline_debug_manifest) == set(
        candidate_debug_manifest
    )
    raw_output_equal = baseline_grasp_manifest == candidate_grasp_manifest
    raw_debug_equal = baseline_debug_manifest == candidate_debug_manifest
    nested_equal = not nested_differences
    return {
        "exact": (
            output_paths_equal
            and debug_paths_equal
            and raw_output_equal
            and raw_debug_equal
            and nested_equal
        ),
        "comparison_wall_seconds": time.perf_counter() - started,
        "output_file_paths_equal": output_paths_equal,
        "debug_file_paths_equal": debug_paths_equal,
        "raw_output_npy_bytes_equal": raw_output_equal,
        "raw_debug_file_bytes_equal": raw_debug_equal,
        "recursive_nested_atol0_rtol0": nested_equal,
        "first_nested_differences": nested_differences[:20],
        "baseline_output_files": len(baseline_grasp_manifest),
        "candidate_output_files": len(candidate_grasp_manifest),
        "baseline_debug_files": len(baseline_debug_manifest),
        "candidate_debug_files": len(candidate_debug_manifest),
        "final_value_keys": final_keys,
        "full_raw_file_read_was_not_skipped": True,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _directory_snapshot(root: Path, pattern: str) -> dict:
    entries = {
        path.relative_to(root).as_posix(): _file_sha256(path)
        for path in sorted(root.rglob(pattern))
        if path.is_file() and not path.is_symlink()
    }
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return {
        "root": str(root.resolve()),
        "file_count": len(entries),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "entries": entries,
    }


def _snapshot_comparison(*snapshots: dict) -> dict:
    reference = snapshots[0]
    equal = all(snapshot["entries"] == reference["entries"] for snapshot in snapshots[1:])
    changed = set()
    for snapshot in snapshots[1:]:
        names = set(reference["entries"]) | set(snapshot["entries"])
        changed.update(
            name
            for name in names
            if reference["entries"].get(name) != snapshot["entries"].get(name)
        )
    return {
        "equal": equal,
        "file_count": reference["file_count"],
        "sha256_snapshots": [snapshot["sha256"] for snapshot in snapshots],
        "changed_paths": sorted(changed)[:50],
    }


def main() -> None:
    args = _parse_args()
    repository = Path(__file__).resolve().parents[1]
    input_root = args.input_root.resolve()
    profile = args.profile_config.resolve()
    if not input_root.is_dir():
        raise SystemExit(f"Input root is not a directory: {input_root}")
    if not profile.is_file():
        raise SystemExit(f"Profile config is not a file: {profile}")
    try:
        artifact_root = _prepare_artifact_root(args.artifact_root)
    except FileExistsError as exc:
        raise SystemExit(str(exc)) from exc

    inventory = _inventory_normal_scenes(input_root)
    baseline_root = artifact_root / "serial"
    candidate_root = artifact_root / "batch2"
    baseline_cfg, baseline_cfg_dict = _full_mode_config(
        profile, input_root, baseline_root
    )
    candidate_cfg, candidate_cfg_dict = _full_mode_config(
        profile, input_root, candidate_root
    )
    baseline_cfg_sha = _normalized_config_sha256(
        baseline_cfg_dict, baseline_root
    )
    candidate_cfg_sha = _normalized_config_sha256(
        candidate_cfg_dict, candidate_root
    )
    if baseline_cfg_sha != candidate_cfg_sha:
        raise RuntimeError("Resolved A/B profiles differ beyond output roots")

    template_root = repository / "assets" / "hand" / "sharpa" / "init_tmpl"
    source_root = repository / "dexonomy"
    template_before = _directory_snapshot(template_root, "*.npy")
    source_before = _directory_snapshot(source_root, "*.py")

    from dexonomy.op import gen_grasp_admm as grasp_module

    mp.set_start_method("spawn", force=True)
    baseline = _run_one_mode(
        "baseline_scalar_oracle",
        grasp_module,
        baseline_cfg,
        baseline_cfg_dict,
        baseline_root,
        inventory,
    )
    template_between = _directory_snapshot(template_root, "*.npy")
    source_between = _directory_snapshot(source_root, "*.py")
    if source_between["entries"] != source_before["entries"]:
        raise RuntimeError("Production code changed between A/B modes")
    if template_between["entries"] != template_before["entries"]:
        raise RuntimeError("Sharpa templates changed during baseline mode")

    candidate = _run_one_mode(
        "candidate_default",
        grasp_module,
        candidate_cfg,
        candidate_cfg_dict,
        candidate_root,
        inventory,
    )
    template_after = _directory_snapshot(template_root, "*.npy")
    source_after = _directory_snapshot(source_root, "*.py")
    tree_comparison = _compare_complete_trees(artifact_root)
    template_gate = _snapshot_comparison(
        template_before, template_between, template_after
    )
    source_gate = _snapshot_comparison(source_before, source_between, source_after)

    baseline_b2_inputs = int(
        baseline["metrics"]["counts"].get("qp_batch2_logical_input_count", 0)
    )
    candidate_b2_inputs = int(
        candidate["metrics"]["counts"].get("qp_batch2_logical_input_count", 0)
    )
    candidate_logical_inputs = int(
        candidate["metrics"]["counts"].get("input_wall_logical_count", 0)
    )
    dispatch = {
        "baseline_dynamic_pair_count": baseline_b2_inputs // 2,
        "candidate_dynamic_pair_count": candidate_b2_inputs // 2,
        "candidate_paired_logical_input_count": candidate_b2_inputs,
        "candidate_odd_scalar_count": candidate_logical_inputs
        - candidate_b2_inputs,
        "candidate_dispatch_accounted": (
            candidate_b2_inputs <= candidate_logical_inputs
            and candidate_b2_inputs % 2 == 0
            and candidate_logical_inputs == EXPECTED_INPUTS
        ),
    }
    all_exact = all(
        (
            tree_comparison["exact"],
            baseline["logical_input_exactly_once"],
            candidate["logical_input_exactly_once"],
            baseline["metrics"]["passed"],
            candidate["metrics"]["passed"],
            baseline_b2_inputs == 0,
            dispatch["candidate_dispatch_accounted"],
            template_gate["equal"],
            source_gate["equal"],
            baseline_cfg_sha == candidate_cfg_sha,
        )
    )
    report = {
        "all_exact": all_exact,
        "artifact_root": str(artifact_root),
        "input_root": str(input_root),
        "profile_config": str(profile),
        "input_inventory": {
            "scene_count": len(inventory.ordered_scenes),
            "records_per_scene": EXPECTED_RECORDS_PER_SCENE,
            "input_count": len(inventory.scene_by_path),
            "canonical_path_sequence_sha256": _path_sequence_sha256(
                inventory.all_paths, input_root
            ),
            "normal_tree_only": True,
        },
        "execution_profile": {
            "gpus": list(GPU_IDS),
            "process_per_gpu": PROCESS_PER_GPU,
            "scene_local_whole_scenes": True,
            "scene_test_target_tasks_per_worker": 0,
            "step": 100,
            "mps_owned_by_outer_command": True,
            "resolved_normalized_config_sha256": baseline_cfg_sha,
            "same_resolved_profile": baseline_cfg_sha == candidate_cfg_sha,
            "baseline_injection": (
                "_run_scene_local_gpu_pools(worker_fn="
                "_isolated_scene_chunk_scalar_oracle_worker)"
            ),
            "candidate_entry": "_operate_scene_local_grasp default worker",
        },
        "baseline": baseline,
        "candidate": candidate,
        "dynamic_dispatch": dispatch,
        "tree_comparison": tree_comparison,
        "template_hash_gate": template_gate,
        "production_source_snapshot_gate": source_gate,
        "physical_wall_seconds": {
            "baseline": baseline["physical_wall_seconds"],
            "candidate": candidate["physical_wall_seconds"],
        },
        "throughput_inputs_per_second": {
            "baseline": baseline["throughput_inputs_per_second"],
            "candidate": candidate["throughput_inputs_per_second"],
        },
        "speedup": baseline["physical_wall_seconds"]
        / candidate["physical_wall_seconds"],
        "full_raw_file_comparison_required_and_completed": tree_comparison[
            "full_raw_file_read_was_not_skipped"
        ],
    }
    _write_json_atomic(artifact_root / "report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not all_exact:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
