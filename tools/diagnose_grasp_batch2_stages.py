#!/usr/bin/env python3
"""Locate the first raw-byte divergence in the private Sharpa B=2 worker.

The diagnostic runs the established serial worker and the private B=2 state
machine in fresh spawned CUDA processes.  It observes existing function
boundaries rather than changing either numerical implementation.  Every
artifact root is write-once and no template path is opened for writing.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

try:
    from tools.check_grasp_batch2_full_tree_exact import (
        _config_dict,
        _ordered_pairs,
        _select_pairs,
    )
except ModuleNotFoundError:  # Direct ``python tools/...py`` execution.
    from check_grasp_batch2_full_tree_exact import (
        _config_dict,
        _ordered_pairs,
        _select_pairs,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("classification_grasp_root", type=Path)
    parser.add_argument("profile_config", type=Path)
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=3)
    return parser.parse_args()


def _snapshot(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().copy()
    return np.asarray(value).copy()


class _StageTracer:
    def __init__(self, grasp_module):
        self.grasp_module = grasp_module
        self.current_path: str | None = None
        self.records = defaultdict(lambda: defaultdict(list))
        self.tensor_paths: dict[int, str] = {}
        self.env_paths: dict[int, str] = {}
        self.restorers = []

    def _record(self, path: str | None, stage: str, value) -> None:
        if path is None:
            return
        self.records[path][stage].append(_snapshot(value))

    def _replace(self, owner, name: str, replacement) -> None:
        original = getattr(owner, name)
        setattr(owner, name, replacement)
        self.restorers.append(lambda: setattr(owner, name, original))

    def install(self) -> None:
        module = self.grasp_module
        tracer = self

        original_acquire = module._acquire_mujoco_env

        def acquire(*args, **kwargs):
            result = original_acquire(*args, **kwargs)
            tracer.env_paths[id(result[0])] = tracer.current_path
            tracer._record(
                tracer.current_path,
                "mujoco_initial_qpos",
                result[0]._data.qpos,
            )
            return result

        self._replace(module, "_acquire_mujoco_env", acquire)

        original_factory = module.create_admm_object_mesh_query

        class QueryProxy:
            def __init__(self, query, path):
                self._query = query
                self._path = path

            def __getattr__(self, name):
                return getattr(self._query, name)

            def query(self, points):
                tracer._record(self._path, "mesh_query_input", points)
                result = self._query.query(points)
                tracer._record(self._path, "mesh_query_closest", result[0])
                tracer._record(self._path, "mesh_query_tri_vert", result[2])
                tracer._record(self._path, "mesh_query_tri_norm", result[3])
                tracer.tensor_paths[id(result[2])] = self._path
                tracer.tensor_paths[id(result[3])] = self._path
                return result

        def factory(*args, **kwargs):
            return QueryProxy(
                original_factory(*args, **kwargs), tracer.current_path
            )

        self._replace(module, "create_admm_object_mesh_query", factory)

        original_projection = module.point_to_triangle_simple

        def point_to_triangle(points, triangles, normals=None, *args, **kwargs):
            path = tracer.tensor_paths.get(id(triangles), tracer.current_path)
            tracer._record(path, "object_projection_input", points)
            tracer._record(path, "object_projection_tri_vert", triangles)
            if normals is not None:
                tracer._record(path, "object_projection_tri_norm", normals)
            result = original_projection(
                points, triangles, normals, *args, **kwargs
            )
            tracer._record(path, "object_projected", result[1])
            if len(result) > 2:
                tracer._record(path, "object_normal_before_negate", result[2])
                tracer.tensor_paths[id(result[2])] = path
                if result[2].requires_grad:
                    result[2].register_hook(
                        lambda grad, p=path: tracer._record(
                            p, "object_normal_grad", grad
                        )
                    )
            tracer.tensor_paths[id(result[1])] = path
            if result[1].requires_grad:
                result[1].register_hook(
                    lambda grad, p=path: tracer._record(
                        p, "object_projected_grad", grad
                    )
                )
            if points.requires_grad:
                points.register_hook(
                    lambda grad, p=path: tracer._record(
                        p, "object_cp_qp_grad", grad
                    )
                )
            return result

        self._replace(module, "point_to_triangle_simple", point_to_triangle)

        from dexonomy.qp import qp_single

        original_single_solve = qp_single.ContactQPTorch.solve

        def single_solve(solver, position, normal, gravity, center):
            path = tracer.tensor_paths.get(id(position), tracer.current_path)
            tracer._record(path, "qp_position", position)
            tracer._record(path, "qp_normal", normal)
            result = original_single_solve(
                solver, position, normal, gravity, center
            )
            if result is None:
                tracer._record(path, "qp_is_none", np.asarray(True))
            else:
                tracer._record(path, "qp_wrench_error", result)
            return result

        self._replace(qp_single.ContactQPTorch, "solve", single_solve)

        from dexonomy.qp import qp_batch2_exact

        original_pair_solve = qp_batch2_exact.ExactBatch2QPGlue.solve_pair

        def pair_solve(glue, solvers, positions, normals, gravities, centers):
            paths = [
                tracer.tensor_paths.get(id(position), tracer.current_path)
                for position in positions
            ]
            for path, position, normal in zip(paths, positions, normals):
                tracer._record(path, "qp_position", position)
                tracer._record(path, "qp_normal", normal)
            outcomes = original_pair_solve(
                glue, solvers, positions, normals, gravities, centers
            )
            for path, outcome in zip(paths, outcomes):
                if outcome.wrench_error is None:
                    tracer._record(path, "qp_is_none", np.asarray(True))
                else:
                    tracer._record(
                        path, "qp_wrench_error", outcome.wrench_error
                    )
            return outcomes

        self._replace(qp_batch2_exact.ExactBatch2QPGlue, "solve_pair", pair_solve)

        original_hand_projection = module.project_to_sharpa_exact

        def hand_projection(points, env, plan, *args, **kwargs):
            path = tracer.env_paths.get(id(env), tracer.current_path)
            tracer._record(path, "hand_projection_input", points)
            result = original_hand_projection(
                points, env, plan, *args, **kwargs
            )
            tracer._record(path, "hand_projection_world", result[0])
            tracer._record(path, "hand_projection_body", result[1])
            return result

        self._replace(module, "project_to_sharpa_exact", hand_projection)

        env_class = module.MuJoCo_OptEnv
        original_apply = env_class.apply_contact_forces_no_normal

        def apply_no_normal(env, hand_cbody, hand_cpn_b, points):
            path = tracer.env_paths.get(id(env), tracer.current_path)
            tracer._record(path, "mujoco_apply_hand_cpn_b", hand_cpn_b)
            tracer._record(path, "mujoco_apply_target", points)
            result = original_apply(env, hand_cbody, hand_cpn_b, points)
            tracer._record(path, "mujoco_apply_diff", result)
            return result

        self._replace(env_class, "apply_contact_forces_no_normal", apply_no_normal)

        original_step = env_class.step_sim

        def step_sim(env, count):
            result = original_step(env, count)
            path = tracer.env_paths.get(id(env), tracer.current_path)
            tracer._record(path, "mujoco_qpos_after_step", env._data.qpos)
            tracer._record(path, "mujoco_qvel_after_step", env._data.qvel)
            return result

        self._replace(env_class, "step_sim", step_sim)

        original_transform = env_class.transform_cpn_b2w

        def transform_b2w(env, hand_cbody, hand_cpn_b):
            result = original_transform(env, hand_cbody, hand_cpn_b)
            path = tracer.env_paths.get(id(env), tracer.current_path)
            tracer._record(path, "dual_transform_cpn_world", result)
            return result

        self._replace(env_class, "transform_cpn_b2w", transform_b2w)

        original_filter = module.GraspFilter.forward

        def filter_forward(filter_object, info):
            path = tracer.env_paths.get(
                id(filter_object.sim_env), tracer.current_path
            )
            tracer._record(
                path, "filter_qpos_before", filter_object.sim_env._data.qpos
            )
            result = original_filter(filter_object, info)
            tracer._record(path, "filter_success", np.asarray(result[0]))
            return result

        self._replace(module.GraspFilter, "forward", filter_forward)

        original_prepare = module._prepare_batch2_grasp_state

        def prepare(param):
            previous = tracer.current_path
            tracer.current_path = str(param[0])
            try:
                return original_prepare(param)
            finally:
                tracer.current_path = previous

        self._replace(module, "_prepare_batch2_grasp_state", prepare)

    def restore(self) -> None:
        for restore in reversed(self.restorers):
            restore()

    def serializable(self) -> dict:
        return {
            path: {stage: values for stage, values in stages.items()}
            for path, stages in self.records.items()
        }


def _child_run(
    mode: str,
    pairs: list[tuple[str, str]],
    cfg: dict,
    gpu: int,
    trace_path: str,
    queue,
) -> None:
    try:
        from dexonomy.op import gen_grasp_admm as grasp_module

        grasp_module.init_worker(gpu, True)
        tracer = _StageTracer(grasp_module)
        tracer.install()
        try:
            for pair in pairs:
                params = tuple((path, cfg, gpu) for path in pair)
                if mode == "serial":
                    for param in params:
                        tracer.current_path = str(param[0])
                        grasp_module._single_grasp_impl(param)
                else:
                    tracer.current_path = None
                    grasp_module._batch2_grasp_impl(params)
        finally:
            tracer.restore()
        trace = tracer.serializable()
        np.save(trace_path, trace, allow_pickle=True)
        queue.put({"ok": True, "mode": mode})
    except BaseException:
        queue.put(
            {"ok": False, "mode": mode, "traceback": traceback.format_exc()}
        )
        raise


def _spawn(
    mode: str,
    pairs: list[tuple[str, str]],
    cfg: dict,
    gpu: int,
    trace_path: Path,
) -> None:
    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(
        target=_child_run,
        args=(mode, pairs, cfg, gpu, str(trace_path), queue),
    )
    process.start()
    result = queue.get()
    process.join()
    if process.exitcode != 0 or not result["ok"]:
        raise RuntimeError(
            f"{mode} trace failed with exit {process.exitcode}:\n"
            f"{result.get('traceback', '')}"
        )


def _array_difference(reference: np.ndarray, candidate: np.ndarray) -> dict | None:
    if (
        reference.dtype == candidate.dtype
        and reference.shape == candidate.shape
        and reference.tobytes() == candidate.tobytes()
    ):
        return None
    maximum = None
    if (
        reference.shape == candidate.shape
        and np.issubdtype(reference.dtype, np.number)
        and np.issubdtype(candidate.dtype, np.number)
    ):
        maximum = float(np.max(np.abs(reference - candidate), initial=0.0))
    return {
        "reference_dtype": str(reference.dtype),
        "candidate_dtype": str(candidate.dtype),
        "reference_shape": list(reference.shape),
        "candidate_shape": list(candidate.shape),
        "max_abs_error": maximum,
    }


def _compare(serial: dict, batch2: dict) -> dict:
    result = {}
    all_paths = sorted(set(serial) | set(batch2))
    for path in all_paths:
        serial_stages = serial.get(path, {})
        batch_stages = batch2.get(path, {})
        stages = sorted(set(serial_stages) | set(batch_stages))
        stage_results = {}
        for stage in stages:
            left = serial_stages.get(stage, [])
            right = batch_stages.get(stage, [])
            stage_result = {
                "serial_count": len(left),
                "batch2_count": len(right),
                "first_difference": None,
            }
            if len(left) != len(right):
                stage_result["first_difference"] = {"reason": "count"}
            else:
                for index, (reference, candidate) in enumerate(zip(left, right)):
                    difference = _array_difference(reference, candidate)
                    if difference is not None:
                        difference["index"] = index
                        stage_result["first_difference"] = difference
                        break
            stage_results[stage] = stage_result
        result[path] = stage_results
    return result


def _key_evidence(comparison: dict) -> dict:
    ordered_stages = (
        "mujoco_initial_qpos",
        "mesh_query_input",
        "mesh_query_tri_vert",
        "mesh_query_tri_norm",
        "object_projection_input",
        "object_projected",
        "object_normal_before_negate",
        "qp_position",
        "qp_normal",
        "qp_wrench_error",
        "object_projected_grad",
        "object_normal_grad",
        "object_cp_qp_grad",
        "hand_projection_input",
        "hand_projection_body",
        "mujoco_apply_diff",
        "mujoco_qpos_after_step",
        "mujoco_qvel_after_step",
        "dual_transform_cpn_world",
        "filter_qpos_before",
        "filter_success",
    )
    evidence = {}
    for path, stages in comparison.items():
        evidence[path] = {
            stage: stages[stage]
            for stage in ordered_stages
            if stage in stages
        }
    return evidence


def main() -> None:
    args = _parse_args()
    artifact_root = args.artifact_root.resolve()
    if artifact_root.exists():
        raise SystemExit(f"Refusing to overwrite artifact root: {artifact_root}")
    artifact_root.mkdir(parents=True)
    input_root = args.input_root.resolve()
    selected = _select_pairs(
        _ordered_pairs(
            input_root, args.classification_grasp_root.resolve()
        ),
        args.pairs,
    )
    pairs = [tuple(str(path) for path in pair["paths"]) for pair in selected]
    serial_root = artifact_root / "serial"
    batch_root = artifact_root / "batch2"
    serial_cfg = _config_dict(
        args.profile_config.resolve(), input_root, serial_root, args.gpu
    )
    batch_cfg = _config_dict(
        args.profile_config.resolve(), input_root, batch_root, args.gpu
    )
    serial_trace_path = artifact_root / "serial_trace.npy"
    batch_trace_path = artifact_root / "batch2_trace.npy"
    _spawn("serial", pairs, serial_cfg, args.gpu, serial_trace_path)
    _spawn("batch2", pairs, batch_cfg, args.gpu, batch_trace_path)
    serial = np.load(serial_trace_path, allow_pickle=True).item()
    batch2 = np.load(batch_trace_path, allow_pickle=True).item()
    comparison = _compare(serial, batch2)
    report = {
        "artifact_root": str(artifact_root),
        "pid": os.getpid(),
        "pairs": pairs,
        "evidence": _key_evidence(comparison),
    }
    report_path = artifact_root / "first_difference.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
