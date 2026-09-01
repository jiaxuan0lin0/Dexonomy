#!/usr/bin/env python3
"""Gate and benchmark private B=2 Sharpa on one complete 330-input scene.

Inputs are stably grouped by contact count while preserving their original
logical-path order inside each group.  Every group must be even, producing
exactly 165 same-NC pairs with no omission or duplication.  Serial and B=2
workers run in separate fresh spawned CUDA processes and fresh output roots.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from tools.check_grasp_batch2_full_tree_exact import (
        _compare_scenario,
        _config_dict,
        _write_json_atomic,
    )
except ModuleNotFoundError:  # Direct ``python tools/...py`` execution.
    from check_grasp_batch2_full_tree_exact import (
        _compare_scenario,
        _config_dict,
        _write_json_atomic,
    )


EXPECTED_SCENE_INPUTS = 330
EXPECTED_PAIRS = EXPECTED_SCENE_INPUTS // 2


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("classification_grasp_root", type=Path)
    parser.add_argument("profile_config", type=Path)
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args()


def _complete_scene_pairs(input_root: Path) -> tuple[tuple[str, ...], list[dict]]:
    scenes = defaultdict(list)
    for path in sorted(input_root.rglob("*.npy")):
        relative = path.relative_to(input_root)
        if len(relative.parts) < 3:
            continue
        scenes[tuple(relative.parts[1:-1])].append(path)
    complete = [
        (scene_key, paths)
        for scene_key, paths in sorted(scenes.items())
        if len(paths) == EXPECTED_SCENE_INPUTS
    ]
    if not complete:
        raise RuntimeError(
            f"No scene contains exactly {EXPECTED_SCENE_INPUTS} inputs"
        )
    scene_key, scene_paths = complete[0]
    groups = defaultdict(list)
    for path in scene_paths:
        data = np.load(path, allow_pickle=True).item()
        groups[len(data["hand_cbody"])].append(path)
    odd = {count: len(paths) for count, paths in groups.items() if len(paths) % 2}
    if odd:
        raise RuntimeError(f"Complete scene has odd same-NC groups: {odd}")

    pairs = []
    for count, paths in sorted(groups.items()):
        # ``scene_paths`` was globally sorted, so filtering into a group keeps
        # the original logical-path order without a second ordering rule.
        for offset in range(0, len(paths), 2):
            pairs.append(
                {
                    "contact_count": int(count),
                    "paths": (paths[offset], paths[offset + 1]),
                }
            )
    flattened = [path for pair in pairs for path in pair["paths"]]
    if len(pairs) != EXPECTED_PAIRS:
        raise RuntimeError(
            f"Expected {EXPECTED_PAIRS} pairs, constructed {len(pairs)}"
        )
    if len(flattened) != len(set(flattened)):
        raise RuntimeError("Complete-scene pairing duplicated an input")
    if set(flattened) != set(scene_paths):
        missing = set(scene_paths) - set(flattened)
        extra = set(flattened) - set(scene_paths)
        raise RuntimeError(
            f"Complete-scene pairing coverage mismatch: missing={len(missing)}, "
            f"extra={len(extra)}"
        )
    return scene_key, pairs


def _runtime_snapshot() -> dict:
    from dexonomy.util.admm_mesh_query import mesh_query_runtime

    runtime = mesh_query_runtime()
    return {
        "counts": dict(runtime.counts),
        "timings_seconds": dict(runtime.timings),
        "histograms": {
            name: {str(value): count for value, count in sorted(values.items())}
            for name, values in runtime.histograms.items()
        },
        "float_stats": dict(runtime.float_stats),
    }


def _child_run(
    mode: str,
    pairs: list[tuple[int, tuple[str, str]]],
    cfg: dict,
    gpu: int,
    result_path: str,
    queue,
) -> None:
    try:
        from dexonomy.op import gen_grasp_admm as grasp_module

        grasp_module.init_worker(gpu, True)
        returned = []
        pair_timings = []
        started = time.perf_counter()
        for contact_count, pair in pairs:
            params = tuple((path, cfg, gpu) for path in pair)
            pair_started = time.perf_counter()
            if mode == "serial":
                values = [
                    grasp_module._single_grasp_impl(param) for param in params
                ]
            else:
                values = grasp_module._batch2_grasp_impl(params)
            pair_timings.append(
                {
                    "contact_count": contact_count,
                    "seconds": time.perf_counter() - pair_started,
                }
            )
            returned.append(values)
        result = {
            "ok": True,
            "mode": mode,
            "returned": returned,
            "seconds": time.perf_counter() - started,
            "pair_timings": pair_timings,
            "runtime": _runtime_snapshot(),
        }
        temporary = Path(result_path).with_name(
            f".{Path(result_path).name}.{os.getpid()}.tmp"
        )
        temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, result_path)
        queue.put({"ok": True, "mode": mode})
    except BaseException:
        queue.put(
            {"ok": False, "mode": mode, "traceback": traceback.format_exc()}
        )
        raise


def _spawn(
    mode: str,
    pairs: list[tuple[int, tuple[str, str]]],
    cfg: dict,
    gpu: int,
    result_path: Path,
) -> dict:
    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(
        target=_child_run,
        args=(mode, pairs, cfg, gpu, str(result_path), queue),
    )
    process.start()
    result = queue.get()
    process.join()
    if process.exitcode != 0 or not result["ok"]:
        raise RuntimeError(
            f"{mode} child failed with exit {process.exitcode}:\n"
            f"{result.get('traceback', '')}"
        )
    return json.loads(result_path.read_text())


def _timing_summary(serial: dict, batch2: dict) -> dict:
    grouped = defaultdict(lambda: {"serial": [], "batch2": []})
    for mode, result in (("serial", serial), ("batch2", batch2)):
        for item in result["pair_timings"]:
            grouped[int(item["contact_count"])][mode].append(
                float(item["seconds"])
            )

    per_nc = {}
    serial_steady = 0.0
    batch2_steady = 0.0
    for contact_count, values in sorted(grouped.items()):
        serial_values = values["serial"]
        batch_values = values["batch2"]
        if len(serial_values) != len(batch_values):
            raise RuntimeError("Serial/B2 per-NC pair timing count mismatch")
        # The first pair for each NC owns lazy graph capture.  Excluding exactly
        # that pair on both sides yields the production warm-cache steady state.
        serial_warm = serial_values[1:]
        batch_warm = batch_values[1:]
        serial_warm_total = sum(serial_warm)
        batch_warm_total = sum(batch_warm)
        serial_steady += serial_warm_total
        batch2_steady += batch_warm_total
        per_nc[str(contact_count)] = {
            "pair_count": len(serial_values),
            "input_count": len(serial_values) * 2,
            "serial_seconds_capture_included": sum(serial_values),
            "batch2_seconds_capture_included": sum(batch_values),
            "capture_included_speedup": (
                sum(serial_values) / sum(batch_values)
            ),
            "steady_pair_count": len(serial_warm),
            "serial_seconds_first_pair": serial_values[0],
            "batch2_seconds_first_pair": batch_values[0],
            "serial_seconds_steady": serial_warm_total,
            "batch2_seconds_steady": batch_warm_total,
            "steady_speedup": (
                serial_warm_total / batch_warm_total
                if batch_warm_total
                else None
            ),
        }
    return {
        "overall_serial_seconds": float(serial["seconds"]),
        "overall_batch2_seconds": float(batch2["seconds"]),
        "overall_speedup_capture_included": (
            float(serial["seconds"]) / float(batch2["seconds"])
        ),
        "steady_serial_seconds_excluding_first_pair_per_nc": serial_steady,
        "steady_batch2_seconds_excluding_first_pair_per_nc": batch2_steady,
        "steady_speedup_excluding_first_pair_per_nc": (
            serial_steady / batch2_steady
        ),
        "per_contact_count": per_nc,
    }


def main() -> None:
    args = _parse_args()
    artifact_root = args.artifact_root.resolve()
    if artifact_root.exists():
        raise SystemExit(f"Refusing to overwrite artifact root: {artifact_root}")
    artifact_root.mkdir(parents=True)
    input_root = args.input_root.resolve()
    scene_key, selected = _complete_scene_pairs(input_root)
    pairs = [
        (
            pair["contact_count"],
            tuple(str(path) for path in pair["paths"]),
        )
        for pair in selected
    ]
    serial_root = artifact_root / "serial"
    batch_root = artifact_root / "batch2"
    serial_cfg = _config_dict(
        args.profile_config.resolve(), input_root, serial_root, args.gpu
    )
    batch_cfg = _config_dict(
        args.profile_config.resolve(), input_root, batch_root, args.gpu
    )
    serial = _spawn(
        "serial",
        pairs,
        serial_cfg,
        args.gpu,
        artifact_root / "serial_run.json",
    )
    batch2 = _spawn(
        "batch2",
        pairs,
        batch_cfg,
        args.gpu,
        artifact_root / "batch2_run.json",
    )
    comparison = _compare_scenario(artifact_root, serial, batch2)
    report = {
        "all_exact": comparison["exact"],
        "artifact_root": str(artifact_root),
        "input_root": str(input_root),
        "classification_grasp_root": str(
            args.classification_grasp_root.resolve()
        ),
        "profile_config": str(args.profile_config.resolve()),
        "scene_key": scene_key,
        "input_count": EXPECTED_SCENE_INPUTS,
        "pair_count": EXPECTED_PAIRS,
        "pairing_invariants": {
            "no_omissions": True,
            "no_duplicates": True,
            "pair_same_contact_count": True,
            "stable_original_path_order_within_nc": True,
        },
        "contact_count_pair_counts": {
            str(count): sum(1 for current, _ in pairs if current == count)
            for count in sorted({current for current, _ in pairs})
        },
        "comparison": comparison,
        "timing": _timing_summary(serial, batch2),
        "runtime_metrics": {
            "serial": serial["runtime"],
            "batch2": batch2["runtime"],
        },
        "scheduler_default_enabled": False,
        "runtime_metrics_gate": {
            "passed": False,
            "reason": (
                "B=2 logical/physical QP graph counters are under final audit; "
                "numeric and performance gates do not enable scheduling"
            ),
        },
    }
    _write_json_atomic(artifact_root / "report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["all_exact"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
