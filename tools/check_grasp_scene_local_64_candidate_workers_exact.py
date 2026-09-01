#!/usr/bin/env python3
"""Candidate-only 64-scene exact gate for a scene-local worker count.

The ordinary production candidate consumes the unchanged 21,120-input tree on
four GPUs for 100 ADMM steps.  Its complete output/debug trees are compared to
the candidate tree from a previously passing four-GPU P12 A/B artifact with
relative paths, raw bytes, and recursively loaded values at atol=rtol=0.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Sequence

from omegaconf import OmegaConf

try:
    from tools.check_grasp_batch2_full_tree_exact import (
        _compare_grasp_values,
        _file_manifest,
        _write_json_atomic,
    )
    from tools.check_grasp_scene_local_64_ab_exact import (
        EXPECTED_INPUTS,
        GPU_IDS,
        _aggregate_worker_metrics,
        _directory_snapshot,
        _full_mode_config,
        _inventory_normal_scenes,
        _normalized_config_sha256,
        _path_sequence_sha256,
        _snapshot_comparison,
        _validate_path_log,
    )
    from tools.check_grasp_scene_worker_330_exact import _prepare_artifact_root
except ModuleNotFoundError:  # Direct ``python tools/...py`` execution.
    from check_grasp_batch2_full_tree_exact import (
        _compare_grasp_values,
        _file_manifest,
        _write_json_atomic,
    )
    from check_grasp_scene_local_64_ab_exact import (
        EXPECTED_INPUTS,
        GPU_IDS,
        _aggregate_worker_metrics,
        _directory_snapshot,
        _full_mode_config,
        _inventory_normal_scenes,
        _normalized_config_sha256,
        _path_sequence_sha256,
        _snapshot_comparison,
        _validate_path_log,
    )
    from check_grasp_scene_worker_330_exact import _prepare_artifact_root


REFERENCE_PROCESS_PER_GPU = 12


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("profile_config", type=Path)
    parser.add_argument(
        "reference_p12_artifact",
        type=Path,
        help="passing scene_local_64_ab_exact artifact root (or its batch2 directory)",
    )
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument("--processes-per-gpu", type=int, default=24)
    args = parser.parse_args(argv)
    if args.processes_per_gpu < 1:
        parser.error("--processes-per-gpu must be positive")
    return args


def _regular_json(path: Path, label: str) -> dict:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"{label} is not a regular file: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise RuntimeError(f"Cannot read {label}: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"{label} is not a JSON object: {path}")
    return value


def _resolve_reference(
    raw_root: Path, input_root: Path, profile_config: Path
) -> tuple[Path, Path, dict, float]:
    provided = raw_root.resolve()
    if (provided / "report.json").is_file():
        artifact_root = provided
        candidate_root = artifact_root / "batch2"
    elif provided.name == "batch2" and (provided.parent / "report.json").is_file():
        artifact_root = provided.parent
        candidate_root = provided
    else:
        raise RuntimeError(
            "Reference must be a passing P12 A/B artifact root or its batch2 directory"
        )
    report_path = artifact_root / "report.json"
    report = _regular_json(report_path, "reference report")
    profile = report.get("execution_profile")
    inventory = report.get("input_inventory")
    candidate = report.get("candidate")
    if (
        report.get("all_exact") is not True
        or not isinstance(profile, dict)
        or profile.get("gpus") != list(GPU_IDS)
        or profile.get("process_per_gpu") != REFERENCE_PROCESS_PER_GPU
        or profile.get("step") != 100
        or not isinstance(inventory, dict)
        or inventory.get("input_count") != EXPECTED_INPUTS
        or not isinstance(candidate, dict)
    ):
        raise RuntimeError(f"Reference is not a passing four-GPU P12 exact artifact: {report_path}")
    if Path(str(report.get("input_root", ""))).resolve() != input_root.resolve():
        raise RuntimeError("Reference and candidate input roots differ")
    if Path(str(report.get("profile_config", ""))).resolve() != profile_config.resolve():
        raise RuntimeError("Reference and candidate profile configs differ")
    wall = candidate.get("physical_wall_seconds")
    if not isinstance(wall, (int, float)) or wall <= 0:
        raise RuntimeError("Reference candidate wall time is invalid")
    if not (candidate_root / "grasp_data").is_dir():
        raise RuntimeError(f"Reference candidate grasp tree is missing: {candidate_root}")
    return artifact_root, candidate_root, report, float(wall)


def _candidate_config(
    profile: Path,
    input_root: Path,
    output_root: Path,
    processes_per_gpu: int,
) -> tuple[object, dict]:
    _cfg, cfg_dict = _full_mode_config(profile, input_root, output_root)
    cfg_dict["n_worker"] = len(GPU_IDS) * processes_per_gpu
    cfg_dict["op"]["grasp"]["process_per_gpu"] = processes_per_gpu
    resolved = OmegaConf.to_container(OmegaConf.create(cfg_dict), resolve=True)
    return OmegaConf.create(resolved), resolved


def _run_candidate(
    grasp_module,
    cfg,
    output_root: Path,
    inventory,
    processes_per_gpu: int,
) -> dict:
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    started = time.perf_counter()
    result_count = grasp_module._operate_scene_local_grasp(
        cfg, cfg_dict, process_per_gpu=processes_per_gpu
    )
    wall = time.perf_counter() - started
    path_log = _validate_path_log(Path(cfg.log_path), inventory)
    metrics = _aggregate_worker_metrics(output_root / "runtime_metrics")
    logical_metric_count = int(
        metrics["counts"].get("input_wall_logical_count", 0)
    )
    expected_workers = len(GPU_IDS) * processes_per_gpu
    worker_count = {
        "expected": expected_workers,
        "metric_files": metrics["worker_file_count"],
        "unique_pids": metrics["unique_worker_pid_count"],
        "exact": (
            metrics["worker_file_count"] == expected_workers
            and metrics["unique_worker_pid_count"] == expected_workers
        ),
    }
    return {
        "result_count": result_count,
        "physical_wall_seconds": wall,
        "throughput_inputs_per_second": EXPECTED_INPUTS / wall,
        "path_log": path_log,
        "metrics": metrics,
        "worker_count": worker_count,
        "logical_input_exactly_once": (
            result_count == EXPECTED_INPUTS
            and path_log["passed"]
            and logical_metric_count == EXPECTED_INPUTS
        ),
    }


def _compare_candidate_trees(reference_root: Path, candidate_root: Path) -> dict:
    reference_grasp = reference_root / "grasp_data"
    candidate_grasp = candidate_root / "grasp_data"
    reference_debug = reference_root / "debug"
    candidate_debug = candidate_root / "debug"
    started = time.perf_counter()
    reference_grasp_manifest = _file_manifest(reference_grasp)
    candidate_grasp_manifest = _file_manifest(candidate_grasp)
    reference_debug_manifest = _file_manifest(reference_debug)
    candidate_debug_manifest = _file_manifest(candidate_debug)
    nested_differences, final_keys = _compare_grasp_values(
        reference_grasp, candidate_grasp
    )
    output_paths_equal = set(reference_grasp_manifest) == set(candidate_grasp_manifest)
    debug_paths_equal = set(reference_debug_manifest) == set(candidate_debug_manifest)
    raw_output_equal = reference_grasp_manifest == candidate_grasp_manifest
    raw_debug_equal = reference_debug_manifest == candidate_debug_manifest
    nested_equal = not nested_differences
    return {
        "exact": all(
            (
                output_paths_equal,
                debug_paths_equal,
                raw_output_equal,
                raw_debug_equal,
                nested_equal,
            )
        ),
        "comparison_wall_seconds": time.perf_counter() - started,
        "output_relative_paths_equal": output_paths_equal,
        "debug_relative_paths_equal": debug_paths_equal,
        "raw_output_npy_bytes_equal": raw_output_equal,
        "raw_debug_file_bytes_equal": raw_debug_equal,
        "recursive_nested_atol0_rtol0": nested_equal,
        "first_nested_differences": nested_differences[:20],
        "reference_output_files": len(reference_grasp_manifest),
        "candidate_output_files": len(candidate_grasp_manifest),
        "reference_debug_files": len(reference_debug_manifest),
        "candidate_debug_files": len(candidate_debug_manifest),
        "final_value_keys": final_keys,
        "full_raw_file_read_was_not_skipped": True,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    repository = Path(__file__).resolve().parents[1]
    input_root = args.input_root.resolve()
    profile = args.profile_config.resolve()
    if not input_root.is_dir():
        raise SystemExit(f"Input root is not a directory: {input_root}")
    if not profile.is_file():
        raise SystemExit(f"Profile config is not a file: {profile}")
    reference_artifact, reference_candidate, reference_report, reference_wall = (
        _resolve_reference(args.reference_p12_artifact, input_root, profile)
    )
    try:
        artifact_root = _prepare_artifact_root(args.artifact_root)
    except FileExistsError as exc:
        raise SystemExit(str(exc)) from exc
    candidate_root = artifact_root / "candidate"
    inventory = _inventory_normal_scenes(input_root)
    cfg, cfg_dict = _candidate_config(
        profile, input_root, candidate_root, args.processes_per_gpu
    )
    config_sha = _normalized_config_sha256(cfg_dict, candidate_root)

    template_root = repository / "assets" / "hand" / "sharpa" / "init_tmpl"
    source_root = repository / "dexonomy"
    template_before = _directory_snapshot(template_root, "*.npy")
    source_before = _directory_snapshot(source_root, "*.py")
    reference_before = _directory_snapshot(reference_candidate, "*")

    from dexonomy.op import gen_grasp_admm as grasp_module

    mp.set_start_method("spawn", force=True)
    candidate = _run_candidate(
        grasp_module,
        cfg,
        candidate_root,
        inventory,
        args.processes_per_gpu,
    )
    comparison = _compare_candidate_trees(reference_candidate, candidate_root)
    template_after = _directory_snapshot(template_root, "*.npy")
    source_after = _directory_snapshot(source_root, "*.py")
    reference_after = _directory_snapshot(reference_candidate, "*")
    template_gate = _snapshot_comparison(template_before, template_after)
    source_gate = _snapshot_comparison(source_before, source_after)
    reference_gate = _snapshot_comparison(reference_before, reference_after)
    all_exact = all(
        (
            candidate["logical_input_exactly_once"],
            candidate["metrics"]["passed"],
            candidate["worker_count"]["exact"],
            comparison["exact"],
            template_gate["equal"],
            source_gate["equal"],
            reference_gate["equal"],
        )
    )
    report = {
        "all_exact": all_exact,
        "artifact_root": str(artifact_root),
        "input_root": str(input_root),
        "profile_config": str(profile),
        "reference": {
            "artifact_root": str(reference_artifact),
            "candidate_root": str(reference_candidate),
            "process_per_gpu": REFERENCE_PROCESS_PER_GPU,
            "physical_wall_seconds": reference_wall,
            "all_exact": reference_report["all_exact"],
        },
        "input_inventory": {
            "scene_count": len(inventory.ordered_scenes),
            "records_per_scene": inventory.records_per_scene,
            "input_count": len(inventory.scene_by_path),
            "canonical_path_sequence_sha256": _path_sequence_sha256(
                inventory.all_paths, input_root
            ),
        },
        "execution_profile": {
            "candidate_entry": "_operate_scene_local_grasp default worker",
            "gpus": list(GPU_IDS),
            "process_per_gpu": args.processes_per_gpu,
            "expected_worker_count": len(GPU_IDS) * args.processes_per_gpu,
            "scene_local_whole_scenes": True,
            "scene_test_target_tasks_per_worker": 0,
            "step": 100,
            "mps_owned_by_outer_command": True,
            "resolved_normalized_config_sha256": config_sha,
        },
        "candidate": candidate,
        "tree_comparison_to_p12_candidate": comparison,
        "template_hash_gate": template_gate,
        "production_source_snapshot_gate": source_gate,
        "reference_artifact_unchanged_gate": reference_gate,
        "physical_wall_seconds": {
            "reference_p12_candidate": reference_wall,
            "candidate": candidate["physical_wall_seconds"],
        },
        "throughput_inputs_per_second": {
            "reference_p12_candidate": EXPECTED_INPUTS / reference_wall,
            "candidate": candidate["throughput_inputs_per_second"],
        },
        "speedup_vs_reference_p12_candidate": (
            reference_wall / candidate["physical_wall_seconds"]
        ),
        "full_raw_file_comparison_required_and_completed": comparison[
            "full_raw_file_read_was_not_skipped"
        ],
    }
    _write_json_atomic(artifact_root / "report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if all_exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
