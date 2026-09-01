#!/usr/bin/env python3
"""Strict 330-record gate for the default production Sharpa scene worker.

The baseline calls ``_isolated_scene_chunk_scalar_oracle_worker`` and the
candidate calls the default ``_isolated_scene_chunk_worker``.  Both receive the
same complete scene in the scheduler's original filename-major order; this
driver never groups or reorders inputs by NC.  Modes run in independent fresh
spawned processes with distinct output, debug, and runtime-metrics roots.

Crane6 example (artifact root must not already exist)::

  srun --jobid=$SLURM_JOB_ID --exclusive -N1 -n1 -c16 --gres=gpu:1 \
    ~/miniconda3/envs/dexonomy-gpu/bin/python \
    tools/check_grasp_scene_worker_330_exact.py \
    output/optimization/crane6_62357/scene_local_init_n64_e1_r1/init_data \
    output/optimization/crane6_62357/c4_scene_local_cache1_p12_split8_benchmark_n64_21120/log/grasp/.hydra/config.yaml \
    output/optimization/crane6_${SLURM_JOB_ID}/scene_worker_330_exact_r1 --gpu 0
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
MODES = ("baseline_scalar_oracle", "candidate_default")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input_root", type=Path)
    parser.add_argument("profile_config", type=Path)
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args()


def _prepare_artifact_root(path: Path) -> Path:
    root = path.resolve()
    if root.exists():
        raise FileExistsError(f"Refusing to overwrite artifact root: {root}")
    root.mkdir(parents=True)
    return root


def _complete_scene_filename_major(
    input_root: Path,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Select one complete scene using the production iterator unchanged."""

    from dexonomy.op.gen_grasp_admm import _iter_normal_scene_units

    root = input_root.resolve()
    for unit in _iter_normal_scene_units(
        str(root),
        max_templates=128,
        max_records_per_scene=4096,
    ):
        if len(unit.input_sources) == EXPECTED_SCENE_INPUTS:
            paths = tuple(str(path) for path in unit.input_sources)
            if len(paths) != len(set(paths)):
                raise RuntimeError("Complete production scene contains duplicates")
            return unit.scene_key, paths
    raise RuntimeError(
        f"No production scene contains exactly {EXPECTED_SCENE_INPUTS} inputs"
    )


def _order_sha256(paths: tuple[str, ...], input_root: Path) -> str:
    payload = "".join(
        Path(path).resolve().relative_to(input_root.resolve()).as_posix() + "\n"
        for path in paths
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _scene_config_dict(
    profile: Path,
    input_root: Path,
    output_root: Path,
    gpu: int,
) -> dict:
    """Build the exact fixed profile accepted by automatic production B=2."""

    cfg = _config_dict(profile, input_root, output_root, gpu)
    cfg["strict_worker_errors"] = True
    cfg["legacy_api"] = False
    cfg["hand_name"] = "sharpa"
    cfg["tmpl_upd_mode"] = "hybrid"
    grasp = cfg["op"]["grasp"]
    grasp.update(
        {
            "device": "cuda",
            "mesh_query_backend": "warp_raw",
            "mujoco_model_backend": "scene_cache",
            "qp_backend": "clarabel_cpu",
            "runtime_backend": "exact_cache",
            "step": 100,
            "step_obj": 1,
            "step_hand": 1,
            "substep": 10,
            "rho_admm": 1e3,
            "lr_obj": 2e-4,
            "square_res": True,
            "fix_hand_local_cp": False,
            "opt_miu_coef": [0.1, 0.0],
            "runtime_metrics_dir": str(
                (output_root / "runtime_metrics").resolve()
            ),
        }
    )
    return cfg


class _PhysicalInputLoadTracker:
    """Count only physical reads of the 330 logical init NPY paths."""

    def __init__(self, paths: tuple[str, ...]):
        self._targets = {os.path.realpath(path): path for path in paths}
        self.counts = {path: 0 for path in paths}
        self.physical_seconds = 0.0
        self._original = None

    def install(self) -> None:
        if self._original is not None:
            raise RuntimeError("Input load tracker is already installed")
        self._original = np.load

        def tracked(file, *args, **kwargs):
            target = None
            if isinstance(file, (str, os.PathLike)):
                target = self._targets.get(os.path.realpath(os.fspath(file)))
            started = time.perf_counter() if target is not None else None
            try:
                return self._original(file, *args, **kwargs)
            finally:
                if target is not None:
                    self.counts[target] += 1
                    self.physical_seconds += time.perf_counter() - started

        np.load = tracked

    def restore(self) -> None:
        if self._original is not None:
            np.load = self._original
            self._original = None

    def report(self) -> dict:
        failures = {
            path: count for path, count in self.counts.items() if count != 1
        }
        values = tuple(self.counts.values())
        return {
            "logical_input_count": len(self.counts),
            "physical_load_call_count": sum(values),
            "unique_physically_loaded_count": sum(count > 0 for count in values),
            "minimum_loads_per_input": min(values, default=0),
            "maximum_loads_per_input": max(values, default=0),
            "exactly_once": not failures and len(self.counts) == EXPECTED_SCENE_INPUTS,
            "not_exactly_once": failures,
            "physical_input_load_seconds": self.physical_seconds,
        }


class _CandidateDispatchTracker:
    """Observe actual default-worker pairs/tails without changing decisions."""

    def __init__(self, grasp_module):
        self.module = grasp_module
        self._original_batch = None
        self._original_scalar = None
        self.dynamic_pair_count = 0
        self.odd_scalar_count = 0
        self.incompatible_scalar_count = 0
        self.pair_nc = defaultdict(int)
        self.odd_scalar_nc = defaultdict(int)

    def install(self) -> None:
        self._original_batch = self.module._batch2_grasp
        self._original_scalar = self.module._scene_scalar_grasp

        def tracked_batch(params):
            counts = []
            for param in params:
                record = self.module._preloaded_grasp_record(param)
                count = self.module._grasp_record_contact_count(record.data)
                counts.append(count)
            if len(counts) != 2 or counts[0] is None or counts[0] != counts[1]:
                raise RuntimeError(
                    f"Default worker emitted an incompatible B=2 pair: {counts}"
                )
            self.dynamic_pair_count += 1
            self.pair_nc[int(counts[0])] += 1
            return self._original_batch(params)

        def tracked_scalar(param):
            count = None
            if len(param) >= 4:
                record = self.module._preloaded_grasp_record(param)
                key = self.module._batch2_scene_compatibility_key(param, record)
                if key is not None:
                    count = self.module._grasp_record_contact_count(record.data)
            if count is None:
                self.incompatible_scalar_count += 1
            else:
                self.odd_scalar_count += 1
                self.odd_scalar_nc[int(count)] += 1
            return self._original_scalar(param)

        self.module._batch2_grasp = tracked_batch
        self.module._scene_scalar_grasp = tracked_scalar

    def restore(self) -> None:
        if self._original_batch is not None:
            self.module._batch2_grasp = self._original_batch
            self._original_batch = None
        if self._original_scalar is not None:
            self.module._scene_scalar_grasp = self._original_scalar
            self._original_scalar = None

    def report(self) -> dict:
        accounted = (
            self.dynamic_pair_count * 2
            + self.odd_scalar_count
            + self.incompatible_scalar_count
        )
        nc_input_counts = {
            str(count): self.pair_nc[count] * 2 + self.odd_scalar_nc[count]
            for count in sorted(set(self.pair_nc) | set(self.odd_scalar_nc))
        }
        return {
            "dynamic_pair_count": self.dynamic_pair_count,
            "paired_logical_input_count": self.dynamic_pair_count * 2,
            "odd_scalar_count": self.odd_scalar_count,
            "incompatible_scalar_count": self.incompatible_scalar_count,
            "accounted_logical_input_count": accounted,
            "pair_count_by_nc": {
                str(count): value for count, value in sorted(self.pair_nc.items())
            },
            "odd_scalar_count_by_nc": {
                str(count): value
                for count, value in sorted(self.odd_scalar_nc.items())
            },
            "logical_input_count_by_nc": nc_input_counts,
        }


def _runtime_snapshot(grasp_module) -> dict:
    runtime = grasp_module.mesh_query_runtime()
    return {
        "counts": dict(runtime.counts),
        "timings_seconds": dict(runtime.timings),
        "histograms": {
            name: {str(value): count for value, count in sorted(values.items())}
            for name, values in runtime.histograms.items()
        },
        "float_stats": dict(runtime.float_stats),
    }


def _run_mode_worker(mode: str, grasp_module, chunk):
    if mode == "baseline_scalar_oracle":
        return grasp_module._isolated_scene_chunk_scalar_oracle_worker(chunk)
    if mode == "candidate_default":
        return grasp_module._isolated_scene_chunk_worker(chunk)
    raise ValueError(f"Unknown scene gate mode: {mode}")


def _child_run(
    mode: str,
    scene_key: tuple[str, ...],
    paths: tuple[str, ...],
    cfg: dict,
    gpu: int,
    result_path: str,
    queue,
) -> None:
    load_tracker = None
    dispatch_tracker = None
    try:
        from dexonomy.op import gen_grasp_admm as grasp_module

        grasp_module.init_worker(gpu, True)
        params = tuple((path, cfg, gpu) for path in paths)
        chunk = grasp_module.SceneTaskChunk(scene_key, 0, params)
        load_tracker = _PhysicalInputLoadTracker(paths)
        load_tracker.install()
        if mode == "candidate_default":
            dispatch_tracker = _CandidateDispatchTracker(grasp_module)
            dispatch_tracker.install()

        started = time.perf_counter()
        returned = _run_mode_worker(mode, grasp_module, chunk)
        worker_seconds = time.perf_counter() - started
        runtime = _runtime_snapshot(grasp_module)
        result = {
            "ok": True,
            "mode": mode,
            "returned": returned,
            "seconds": worker_seconds,
            "input_loads": load_tracker.report(),
            "dispatch": (
                dispatch_tracker.report()
                if dispatch_tracker is not None
                else {
                    "scalar_oracle_logical_input_count": len(paths),
                    "dynamic_pair_count": 0,
                    "odd_scalar_count": 0,
                    "incompatible_scalar_count": 0,
                }
            ),
            "runtime": runtime,
            "physical_input_wall_seconds": float(
                runtime["timings_seconds"].get("input_wall_seconds", 0.0)
            ),
            "input_wall_logical_count": int(
                runtime["counts"].get("input_wall_logical_count", 0)
            ),
        }
        _write_json_atomic(Path(result_path), result)
        queue.put({"ok": True, "mode": mode})
    except BaseException:
        queue.put(
            {"ok": False, "mode": mode, "traceback": traceback.format_exc()}
        )
        raise
    finally:
        if dispatch_tracker is not None:
            dispatch_tracker.restore()
        if load_tracker is not None:
            load_tracker.restore()


def _spawn_mode(
    mode: str,
    scene_key: tuple[str, ...],
    paths: tuple[str, ...],
    cfg: dict,
    gpu: int,
    result_path: Path,
) -> dict:
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")
    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(
        target=_child_run,
        args=(mode, scene_key, paths, cfg, gpu, str(result_path), queue),
    )
    process.start()
    status = queue.get()
    process.join()
    if process.exitcode != 0 or not status["ok"]:
        raise RuntimeError(
            f"{mode} child failed with exit {process.exitcode}:\n"
            f"{status.get('traceback', '')}"
        )
    return json.loads(result_path.read_text())


def _accounting_gate(
    baseline: dict, candidate: dict, canonical_paths: tuple[str, ...]
) -> dict:
    baseline_once = bool(baseline["input_loads"]["exactly_once"])
    candidate_once = bool(candidate["input_loads"]["exactly_once"])
    baseline_wall_count = baseline["input_wall_logical_count"]
    candidate_wall_count = candidate["input_wall_logical_count"]
    dispatch = candidate["dispatch"]
    dispatch_complete = (
        dispatch["accounted_logical_input_count"] == EXPECTED_SCENE_INPUTS
        and dispatch["incompatible_scalar_count"] == 0
    )
    canonical = list(canonical_paths)
    baseline_canonical = baseline["returned"] == canonical
    candidate_canonical = candidate["returned"] == canonical
    return {
        "passed": (
            baseline_once
            and candidate_once
            and baseline_wall_count == EXPECTED_SCENE_INPUTS
            and candidate_wall_count == EXPECTED_SCENE_INPUTS
            and dispatch_complete
            and baseline_canonical
            and candidate_canonical
        ),
        "baseline_input_exactly_once": baseline_once,
        "candidate_input_exactly_once": candidate_once,
        "baseline_input_wall_logical_count": baseline_wall_count,
        "candidate_input_wall_logical_count": candidate_wall_count,
        "candidate_dispatch_complete": dispatch_complete,
        "baseline_returned_canonical_order": baseline_canonical,
        "candidate_returned_canonical_order": candidate_canonical,
    }


def main() -> None:
    args = _parse_args()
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

    scene_key, paths = _complete_scene_filename_major(input_root)
    baseline_root = artifact_root / "serial"
    candidate_root = artifact_root / "batch2"
    baseline_cfg = _scene_config_dict(
        profile, input_root, baseline_root, args.gpu
    )
    candidate_cfg = _scene_config_dict(
        profile, input_root, candidate_root, args.gpu
    )
    baseline = _spawn_mode(
        "baseline_scalar_oracle",
        scene_key,
        paths,
        baseline_cfg,
        args.gpu,
        artifact_root / "baseline_run.json",
    )
    candidate = _spawn_mode(
        "candidate_default",
        scene_key,
        paths,
        candidate_cfg,
        args.gpu,
        artifact_root / "candidate_run.json",
    )

    comparison = _compare_scenario(artifact_root, baseline, candidate)
    accounting = _accounting_gate(baseline, candidate, paths)
    all_exact = bool(comparison["exact"] and accounting["passed"])
    report = {
        "all_exact": all_exact,
        "artifact_root": str(artifact_root),
        "input_root": str(input_root),
        "profile_config": str(profile),
        "scene_key": scene_key,
        "input_count": len(paths),
        "input_order": {
            "kind": "production_filename_major_scene_task_params",
            "sha256": _order_sha256(paths, input_root),
            "baseline_and_candidate_received_identical_params": True,
            "driver_preordered_by_nc": False,
        },
        "execution": {
            "baseline_worker": "_isolated_scene_chunk_scalar_oracle_worker",
            "candidate_worker": "_isolated_scene_chunk_worker",
            "independent_spawned_processes": True,
            "step": 100,
            "gpu": args.gpu,
        },
        "comparison": comparison,
        "accounting_gate": accounting,
        "dynamic_dispatch": candidate["dispatch"],
        "input_accounting": {
            "baseline": baseline["input_loads"],
            "candidate": candidate["input_loads"],
        },
        "physical_input_wall_seconds": {
            "baseline": baseline["physical_input_wall_seconds"],
            "candidate": candidate["physical_input_wall_seconds"],
        },
        "scene_worker_wall_seconds": {
            "baseline": baseline["seconds"],
            "candidate": candidate["seconds"],
            "speedup": baseline["seconds"] / candidate["seconds"],
        },
        "runtime_metrics": {
            "baseline": baseline["runtime"],
            "candidate": candidate["runtime"],
            "baseline_root": str(baseline_root / "runtime_metrics"),
            "candidate_root": str(candidate_root / "runtime_metrics"),
        },
    }
    _write_json_atomic(artifact_root / "report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not all_exact:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
