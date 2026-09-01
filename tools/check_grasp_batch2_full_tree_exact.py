#!/usr/bin/env python3
"""Full Sharpa B=2 gate against the untouched serial worker oracle.

The driver selects same-scene, same-NC pairs in deterministic production
order, runs serial and B=2 modes in fresh spawned CUDA processes and fresh
output roots, then compares return order, complete grasp/debug trees, raw file
bytes, and recursively loaded values with zero tolerance.  It includes real
success/success, success/no-output, and no-output/no-output pairs, plus forced
QP-None and ordinary-exception survivor transactions.

This tool calls a private candidate entry point.  It does not enable sample
pairing in the scene scheduler and never reads or writes hand templates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf


REQUIRED_OUTCOMES = ((True, True), (True, False), (False, False))
FINAL_VALUE_KEYS = (
    "grasp_qpos",
    "squeeze_qpos",
    "pregrasp_qpos",
    "hand_cpn_w",
    "hand_cbody",
    "ho_c",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("classification_grasp_root", type=Path)
    parser.add_argument("profile_config", type=Path)
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--regular-pairs",
        type=int,
        default=14,
        help="number of real pairs, including the three required outcomes",
    )
    parser.add_argument(
        "--skip-forced-failures",
        action="store_true",
        help="smoke-only; the release gate must not use this option",
    )
    return parser.parse_args()


def _relative_output(path: Path, input_root: Path, grasp_root: Path) -> Path:
    return grasp_root / path.relative_to(input_root)


def _ordered_pairs(
    input_root: Path, classification_root: Path
) -> list[dict]:
    """Pair consecutive same-NC candidates without crossing a scene."""

    scenes: dict[tuple[str, ...], dict[int, list[Path]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for path in sorted(input_root.rglob("*.npy")):
        relative = path.relative_to(input_root)
        if len(relative.parts) < 3:
            continue
        data = np.load(path, allow_pickle=True).item()
        count = len(data["hand_cbody"])
        scene_key = tuple(relative.parts[1:-1])
        scenes[scene_key][count].append(path)

    pairs = []
    for scene_key, groups in sorted(scenes.items()):
        for count, paths in sorted(groups.items()):
            for offset in range(0, len(paths) - 1, 2):
                pair = tuple(paths[offset : offset + 2])
                flags = tuple(
                    _relative_output(path, input_root, classification_root).is_file()
                    for path in pair
                )
                pairs.append(
                    {
                        "scene_key": scene_key,
                        "contact_count": count,
                        "paths": pair,
                        "classified_outputs": flags,
                    }
                )
    return pairs


def _select_pairs(candidates: list[dict], count: int) -> list[dict]:
    if count < len(REQUIRED_OUTCOMES):
        raise ValueError(
            f"--regular-pairs must be at least {len(REQUIRED_OUTCOMES)}"
        )
    selected = []
    used = set()
    for outcome in REQUIRED_OUTCOMES:
        match = next(
            (
                pair
                for pair in candidates
                if pair["classified_outputs"] == outcome
                and tuple(pair["paths"]) not in used
            ),
            None,
        )
        if match is None:
            raise RuntimeError(f"No real same-scene pair has outcome {outcome}")
        selected.append(match)
        used.add(tuple(match["paths"]))
    if len(selected) == count:
        return selected

    # Favor the same scene as the required cases so the benchmark exercises
    # the cumulative scene-cache profile rather than model compilation churn.
    # Within it, round-robin contact counts so the full-state gate does not
    # accidentally spend every pair on the first (usually NC=2) bucket.
    preferred_scenes = {pair["scene_key"] for pair in selected}
    ranks = {}
    count_depth = defaultdict(int)
    for pair in candidates:
        key = tuple(pair["paths"])
        ranks[key] = count_depth[pair["contact_count"]]
        count_depth[pair["contact_count"]] += 1
    ordered = sorted(
        candidates,
        key=lambda pair: (
            pair["scene_key"] not in preferred_scenes,
            pair["scene_key"],
            ranks[tuple(pair["paths"])],
            pair["contact_count"],
            tuple(str(path) for path in pair["paths"]),
        ),
    )
    for pair in ordered:
        key = tuple(pair["paths"])
        if key in used:
            continue
        selected.append(pair)
        used.add(key)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise RuntimeError(f"Only selected {len(selected)} of {count} pairs")
    return selected


def _config_dict(
    profile: Path,
    input_root: Path,
    output_root: Path,
    gpu: int,
) -> dict:
    cfg = OmegaConf.load(profile)
    repository = Path(__file__).resolve().parents[1]
    cfg.hand_name = "sharpa"
    cfg.op_name = "grasp_admm"
    cfg.asset_root = str((repository / "assets").resolve())
    cfg.init_dir = str(input_root.resolve())
    cfg.save_dir = str(output_root.resolve())
    cfg.grasp_dir = str((output_root / "grasp_data").resolve())
    cfg.debug_dir = str((output_root / "debug").resolve())
    cfg.log_dir = str((output_root / "log").resolve())
    cfg.log_path = str((output_root / "log" / "path_log.txt").resolve())
    cfg.strict_worker_errors = True
    cfg.debug_render = False
    cfg.debug_view = False
    cfg.op.grasp.device = "cuda"
    cfg.op.grasp.gpus = [int(gpu)]
    cfg.op.grasp.process_per_gpu = 1
    cfg.op.grasp.worker_pool_mode = "isolated_per_gpu"
    cfg.op.grasp.mesh_query_backend = "warp_raw"
    cfg.op.grasp.mesh_task_schedule = "scene_local"
    cfg.op.grasp.mujoco_model_backend = "scene_cache"
    cfg.op.grasp.mujoco_model_cache_size = 1
    cfg.op.grasp.qp_backend = "clarabel_cpu"
    cfg.op.grasp.runtime_backend = "exact_cache"
    cfg.op.grasp.runtime_metrics_dir = None
    cfg.op.grasp.step = 100
    cfg.op.grasp.step_obj = 1
    return OmegaConf.to_container(cfg, resolve=False)


def _install_forced_failure(mode: str, forced_failure: str | None):
    """Return a restoration callback for one first-sample failure."""

    if forced_failure is None:
        return lambda: None
    if mode == "serial":
        from dexonomy.qp.qp_single import ContactQPTorch

        original = ContactQPTorch.solve
        calls = 0

        def forced(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                if forced_failure == "none":
                    return None
                raise RuntimeError("forced ordinary QP failure")
            return original(self, *args, **kwargs)

        ContactQPTorch.solve = forced

        def restore():
            ContactQPTorch.solve = original

        return restore

    from dexonomy.qp.qp_batch2_exact import (
        Batch2QPSampleOutcome,
        ExactBatch2QPGlue,
    )

    original = ExactBatch2QPGlue.solve_pair
    calls = 0

    def forced(self, *args, **kwargs):
        nonlocal calls
        outcomes = original(self, *args, **kwargs)
        calls += 1
        if calls != 1:
            return outcomes
        first = (
            Batch2QPSampleOutcome(None)
            if forced_failure == "none"
            else Batch2QPSampleOutcome(
                None, RuntimeError("forced ordinary QP failure")
            )
        )
        return first, outcomes[1]

    ExactBatch2QPGlue.solve_pair = forced

    def restore():
        ExactBatch2QPGlue.solve_pair = original

    return restore


def _child_run(
    mode: str,
    pairs: list[tuple[str, str]],
    cfg_dict: dict,
    gpu: int,
    forced_failure: str | None,
    queue,
) -> None:
    try:
        from dexonomy.op import gen_grasp_admm as grasp_module

        grasp_module.init_worker(gpu, True)
        restore = _install_forced_failure(mode, forced_failure)
        returned = []
        started = time.perf_counter()
        try:
            for pair in pairs:
                params = tuple((path, cfg_dict, gpu) for path in pair)
                if mode == "serial":
                    returned.append(
                        [
                            grasp_module._single_grasp_impl(param)
                            for param in params
                        ]
                    )
                else:
                    returned.append(grasp_module._batch2_grasp_impl(params))
        finally:
            restore()
        queue.put(
            {
                "ok": True,
                "mode": mode,
                "returned": returned,
                "seconds": time.perf_counter() - started,
            }
        )
    except BaseException:
        queue.put(
            {
                "ok": False,
                "mode": mode,
                "traceback": traceback.format_exc(),
            }
        )
        raise


def _spawn_mode(
    mode: str,
    pairs: list[tuple[str, str]],
    cfg_dict: dict,
    gpu: int,
    forced_failure: str | None,
) -> dict:
    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(
        target=_child_run,
        args=(mode, pairs, cfg_dict, gpu, forced_failure, queue),
    )
    process.start()
    result = queue.get()
    process.join()
    if process.exitcode != 0 or not result["ok"]:
        raise RuntimeError(
            f"{mode} child failed with exit {process.exitcode}:\n"
            f"{result.get('traceback', '')}"
        )
    return result


def _file_manifest(root: Path) -> dict[str, dict]:
    if not root.exists():
        return {}
    manifest = {}
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        payload = path.read_bytes()
        manifest[path.relative_to(root).as_posix()] = {
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    return manifest


def _compare_nested(reference, candidate, path: str, differences: list[dict]):
    if type(reference) is not type(candidate):
        differences.append(
            {
                "path": path,
                "reason": "type",
                "reference": type(reference).__name__,
                "candidate": type(candidate).__name__,
            }
        )
        return
    if isinstance(reference, dict):
        if list(reference) != list(candidate):
            differences.append(
                {
                    "path": path,
                    "reason": "dict_keys_or_order",
                    "reference": list(reference),
                    "candidate": list(candidate),
                }
            )
            return
        for key in reference:
            _compare_nested(
                reference[key], candidate[key], f"{path}.{key}", differences
            )
        return
    if isinstance(reference, (list, tuple)):
        if len(reference) != len(candidate):
            differences.append(
                {
                    "path": path,
                    "reason": "length",
                    "reference": len(reference),
                    "candidate": len(candidate),
                }
            )
            return
        for index, (left, right) in enumerate(zip(reference, candidate)):
            _compare_nested(left, right, f"{path}[{index}]", differences)
        return
    if isinstance(reference, np.ndarray):
        if reference.dtype == object:
            _compare_nested(
                reference.tolist(), candidate.tolist(), path, differences
            )
            return
        if (
            reference.dtype != candidate.dtype
            or reference.shape != candidate.shape
            or reference.tobytes() != candidate.tobytes()
        ):
            maximum = (
                float(np.max(np.abs(reference - candidate), initial=0.0))
                if reference.shape == candidate.shape
                and np.issubdtype(reference.dtype, np.number)
                and np.issubdtype(candidate.dtype, np.number)
                else float("inf")
            )
            differences.append(
                {
                    "path": path,
                    "reason": "array_bytes",
                    "reference_dtype": str(reference.dtype),
                    "candidate_dtype": str(candidate.dtype),
                    "reference_shape": reference.shape,
                    "candidate_shape": candidate.shape,
                    "max_abs_error": maximum,
                }
            )
        return
    if isinstance(reference, (np.generic, float, int, bool, complex)):
        left = np.asarray(reference)
        right = np.asarray(candidate)
        if left.dtype != right.dtype or left.tobytes() != right.tobytes():
            differences.append(
                {"path": path, "reason": "scalar", "reference": repr(reference), "candidate": repr(candidate)}
            )
        return
    if reference != candidate:
        differences.append(
            {"path": path, "reason": "value", "reference": repr(reference), "candidate": repr(candidate)}
        )


def _compare_grasp_values(
    reference_root: Path, candidate_root: Path
) -> tuple[list[dict], dict]:
    differences = []
    final_keys = {}
    reference_files = sorted(reference_root.rglob("*.npy")) if reference_root.exists() else []
    for reference_path in reference_files:
        relative = reference_path.relative_to(reference_root)
        candidate_path = candidate_root / relative
        if not candidate_path.is_file():
            continue
        reference = np.load(reference_path, allow_pickle=True).item()
        candidate = np.load(candidate_path, allow_pickle=True).item()
        before = len(differences)
        _compare_nested(reference, candidate, relative.as_posix(), differences)
        final_keys[relative.as_posix()] = {}
        for key in FINAL_VALUE_KEYS:
            if key not in reference or key not in candidate:
                final_keys[relative.as_posix()][key] = "missing"
                continue
            key_differences = []
            _compare_nested(reference[key], candidate[key], key, key_differences)
            final_keys[relative.as_posix()][key] = not key_differences
        if len(differences) == before:
            final_keys[relative.as_posix()]["all_nested_values"] = True
    return differences, final_keys


def _compare_scenario(
    root: Path, serial_result: dict, batch_result: dict
) -> dict:
    serial_grasp = root / "serial" / "grasp_data"
    batch_grasp = root / "batch2" / "grasp_data"
    serial_debug = root / "serial" / "debug"
    batch_debug = root / "batch2" / "debug"
    serial_grasp_manifest = _file_manifest(serial_grasp)
    batch_grasp_manifest = _file_manifest(batch_grasp)
    serial_debug_manifest = _file_manifest(serial_debug)
    batch_debug_manifest = _file_manifest(batch_debug)
    nested_differences, final_keys = _compare_grasp_values(
        serial_grasp, batch_grasp
    )
    returned_equal = serial_result["returned"] == batch_result["returned"]
    paths_equal = (
        set(serial_grasp_manifest) == set(batch_grasp_manifest)
        and set(serial_debug_manifest) == set(batch_debug_manifest)
    )
    bytes_equal = (
        serial_grasp_manifest == batch_grasp_manifest
        and serial_debug_manifest == batch_debug_manifest
    )
    exact = returned_equal and paths_equal and bytes_equal and not nested_differences
    return {
        "exact": exact,
        "returned_paths_and_order_equal": returned_equal,
        "file_paths_equal": paths_equal,
        "raw_file_bytes_equal": bytes_equal,
        "nested_values_atol0_rtol0": not nested_differences,
        "first_nested_differences": nested_differences[:10],
        "final_value_keys": final_keys,
        "serial_grasp_files": len(serial_grasp_manifest),
        "batch2_grasp_files": len(batch_grasp_manifest),
        "serial_debug_files": len(serial_debug_manifest),
        "batch2_debug_files": len(batch_debug_manifest),
        "serial_seconds": serial_result["seconds"],
        "batch2_seconds": batch_result["seconds"],
        "speedup": serial_result["seconds"] / batch_result["seconds"],
    }


def _write_json_atomic(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _run_scenario(
    name: str,
    pairs: list[dict],
    base_cfg: Path,
    input_root: Path,
    artifact_root: Path,
    gpu: int,
    forced_failure: str | None,
) -> dict:
    scenario_root = artifact_root / name
    paths = [tuple(str(path) for path in pair["paths"]) for pair in pairs]
    serial_cfg = _config_dict(
        base_cfg, input_root, scenario_root / "serial", gpu
    )
    batch_cfg = _config_dict(
        base_cfg, input_root, scenario_root / "batch2", gpu
    )
    serial_result = _spawn_mode(
        "serial", paths, serial_cfg, gpu, forced_failure
    )
    batch_result = _spawn_mode(
        "batch2", paths, batch_cfg, gpu, forced_failure
    )
    comparison = _compare_scenario(
        scenario_root, serial_result, batch_result
    )
    return {
        "name": name,
        "forced_failure": forced_failure,
        "pairs": [
            {
                "scene_key": pair["scene_key"],
                "contact_count": pair["contact_count"],
                "paths": [str(path) for path in pair["paths"]],
                "classified_outputs": pair["classified_outputs"],
            }
            for pair in pairs
        ],
        "comparison": comparison,
    }


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    classification_root = args.classification_grasp_root.resolve()
    artifact_root = args.artifact_root.resolve()
    if artifact_root.exists():
        raise SystemExit(f"Refusing to overwrite artifact root: {artifact_root}")
    artifact_root.mkdir(parents=True)

    candidates = _ordered_pairs(input_root, classification_root)
    selected = _select_pairs(candidates, args.regular_pairs)
    scenarios = [
        _run_scenario(
            "real_outcomes",
            selected,
            args.profile_config.resolve(),
            input_root,
            artifact_root,
            args.gpu,
            None,
        )
    ]
    if not args.skip_forced_failures:
        survivor_pair = next(
            pair for pair in selected if pair["classified_outputs"] == (True, True)
        )
        for forced_failure in ("none", "exception"):
            scenarios.append(
                _run_scenario(
                    f"forced_qp_{forced_failure}_survivor",
                    [survivor_pair],
                    args.profile_config.resolve(),
                    input_root,
                    artifact_root,
                    args.gpu,
                    forced_failure,
                )
            )

    all_exact = all(scenario["comparison"]["exact"] for scenario in scenarios)
    result = {
        "all_exact": all_exact,
        "input_root": str(input_root),
        "classification_grasp_root": str(classification_root),
        "profile_config": str(args.profile_config.resolve()),
        "artifact_root": str(artifact_root),
        "regular_pair_count": len(selected),
        "required_real_outcomes": REQUIRED_OUTCOMES,
        "forced_failure_gate_included": not args.skip_forced_failures,
        "scheduler_default_enabled": False,
        "runtime_metrics_gate": {
            "passed": False,
            "reason": (
                "B=2 glue runtime counters have not yet been reconciled with "
                "two ContactQPTorch.solve calls; default remains blocked"
            ),
        },
        "scenarios": scenarios,
    }
    _write_json_atomic(artifact_root / "report.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    if not all_exact:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
