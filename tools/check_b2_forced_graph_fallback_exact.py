#!/usr/bin/env python3
"""Strict one-H100 gate for production B=2 fallback transactions.

The gate uses one real same-scene/same-NC Sharpa pair and 100 ADMM steps.  For
each scenario it runs the established scalar production wrapper and the B=2
production wrapper in separate spawned processes and fresh output trees.  The
B=2 process then injects exactly one failure at each transactional boundary:

* process glue factory;
* graph capture;
* preprocess replay;
* preprocess D2H synchronization;
* residual replay; and
* deferred backward after sample 0 has already produced a leaf gradient.

It also covers normal per-sample ``None`` and ordinary solver-exception
outcomes while sample 1 survives.  Injected graph failures do not return fake
QP values: they must enter the real scalar ``ContactQPTorch.solve`` fallback in
sample order 0 then 1.  Outputs are gated on returned order, relative paths,
raw NPY/debug bytes, and recursively loaded values at atol=rtol=0.  Runtime
counters are checked independently because fallback diagnostics intentionally
differ from the no-failure scalar oracle.

The artifact root must not exist.  The final report is committed atomically as
``report.json``.  This tool never reads or writes hand-template directories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import time
import traceback
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

try:
    from tools.check_grasp_batch2_full_tree_exact import (
        _compare_nested,
        _config_dict,
        _ordered_pairs,
    )
except ModuleNotFoundError:  # Direct ``python tools/...py`` execution.
    from check_grasp_batch2_full_tree_exact import (  # type: ignore
        _compare_nested,
        _config_dict,
        _ordered_pairs,
    )


@dataclass(frozen=True)
class Scenario:
    name: str
    injection: str
    expected_fallback_stage: str | None
    per_sample_outcome: bool = False
    partial_gradient: bool = False
    failed_sample_index: int | None = None


SCENARIOS = (
    Scenario("forced_factory_fallback", "factory", "factory"),
    Scenario("forced_capture_fallback", "capture", "capture"),
    Scenario("forced_preprocess_fallback", "preprocess", "preprocess"),
    Scenario(
        "forced_preprocess_sync_fallback",
        "preprocess_sync",
        "preprocess_sync",
    ),
    Scenario("forced_residual_fallback", "residual", "residual"),
    Scenario(
        "forced_deferred_backward_partial_grad_fallback",
        "backward_partial_grad",
        "backward",
        partial_gradient=True,
    ),
    Scenario(
        "forced_qp_none_survivor",
        "qp_none",
        None,
        per_sample_outcome=True,
        failed_sample_index=0,
    ),
    Scenario(
        "forced_qp_none_sample1_survivor",
        "qp_none_sample1",
        None,
        per_sample_outcome=True,
        failed_sample_index=1,
    ),
    Scenario(
        "forced_qp_exception_survivor",
        "qp_exception",
        None,
        per_sample_outcome=True,
        failed_sample_index=0,
    ),
)

GRAPH_INJECTIONS = frozenset(
    scenario.injection for scenario in SCENARIOS if not scenario.per_sample_outcome
)
QP_OUTCOME_INJECTIONS = frozenset(
    ("qp_none", "qp_none_sample1", "qp_exception")
)
REQUIRED_INPUT_KEYS = frozenset(
    (
        "hand_cbody",
        "hand_cpn_w",
        "obj_cpn_w",
        "grasp_qpos",
        "ext_wrench",
        "ext_center",
    )
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("classification_grasp_root", type=Path)
    parser.add_argument("profile_config", type=Path)
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
        help=(
            "logical CUDA index; the release command must expose exactly one "
            "H100, so this is normally 0"
        ),
    )
    return parser.parse_args(argv)


class _PatchStack:
    """Small restoration stack used inside a disposable spawned child."""

    def __init__(self) -> None:
        self._restore: list[tuple[object, str, object]] = []

    def replace(self, owner: object, name: str, value: object) -> object:
        previous = getattr(owner, name)
        self._restore.append((owner, name, previous))
        setattr(owner, name, value)
        return previous

    def close(self) -> None:
        while self._restore:
            owner, name, previous = self._restore.pop()
            setattr(owner, name, previous)


class _PreprocessSyncFailureProxy:
    """Retain the real preprocess tensor but fail at its mandatory D2H sync."""

    def __init__(self, tensor: object, telemetry: dict[str, Any]):
        self._tensor = tensor
        self._telemetry = telemetry

    def detach(self):
        self._telemetry["preprocess_sync_detach_calls"] += 1
        return self

    def cpu(self):
        self._telemetry["injection_trigger_count"] += 1
        raise RuntimeError("forced batch preprocess D2H synchronization failure")


def _new_telemetry(mode: str, scenario: Scenario) -> dict[str, Any]:
    return {
        "mode": mode,
        "scenario": scenario.name,
        "injection": scenario.injection,
        "injection_trigger_count": 0,
        "batch_pair_attempt_count": 0,
        "batch_pair_return_count": 0,
        "real_scalar_solve_calls": 0,
        "real_scalar_graph_preprocess_calls": 0,
        "real_scalar_graph_residual_calls": 0,
        "scalar_fallback_paths": [],
        "scalar_object_update_paths": [],
        "fallback_retry_count": 0,
        "retry_begin_paths": [],
        "retry_restored_previous_cp_o": [],
        "retry_cleared_old_cp_grad": [],
        "retry_old_context_fields_released": [],
        "retry_tape_weakrefs_released": [],
        "rollback_stages": [],
        "partial_backward_completed": False,
        "partial_grad_observed_before_retry": False,
        "preprocess_sync_detach_calls": 0,
        "batch_outcomes": [],
    }


def _install_common_probes(
    patches: _PatchStack,
    telemetry: dict[str, Any],
    grasp_module,
    batch2_module,
) -> None:
    """Count real scalar work, retry order, transactions, and outcomes."""

    from dexonomy.qp.qp_single import ContactQPTorch

    original_scalar_solve = ContactQPTorch.solve

    def scalar_solve(self, *args, **kwargs):
        telemetry["real_scalar_solve_calls"] += 1
        return original_scalar_solve(self, *args, **kwargs)

    patches.replace(ContactQPTorch, "solve", scalar_solve)

    original_graph_preprocess = ContactQPTorch._graph_preprocess

    def graph_preprocess(self, *args, **kwargs):
        telemetry["real_scalar_graph_preprocess_calls"] += 1
        return original_graph_preprocess(self, *args, **kwargs)

    patches.replace(ContactQPTorch, "_graph_preprocess", graph_preprocess)

    original_graph_residual = ContactQPTorch._graph_residual

    def graph_residual(self, *args, **kwargs):
        telemetry["real_scalar_graph_residual_calls"] += 1
        return original_graph_residual(self, *args, **kwargs)

    patches.replace(ContactQPTorch, "_graph_residual", graph_residual)

    original_scalar_context = grasp_module._solve_batch2_context_serially
    retry_state: dict[str, Any] = {
        "active": False,
        "snapshots": {},
    }

    def scalar_context(context):
        telemetry["scalar_fallback_paths"].append(str(context.state.input_path))
        return original_scalar_context(context)

    patches.replace(
        grasp_module, "_solve_batch2_context_serially", scalar_context
    )

    original_begin = grasp_module._begin_batch2_object_step

    def begin(state):
        if retry_state["active"]:
            snapshot = retry_state["snapshots"][id(state)]
            old_context = snapshot["context"]
            telemetry["retry_begin_paths"].append(str(state.input_path))
            telemetry["retry_restored_previous_cp_o"].append(
                state.cp_o is snapshot["previous_cp_o"]
            )
            telemetry["retry_cleared_old_cp_grad"].append(
                snapshot["cp"].grad is None
            )
            telemetry["retry_old_context_fields_released"].append(
                all(
                    getattr(old_context, name) is None
                    for name in (
                        "cp",
                        "projected",
                        "normal",
                        "tri_vert",
                        "tri_norm",
                        "previous_cp_o",
                    )
                )
            )
            telemetry["retry_tape_weakrefs_released"].append(
                all(
                    reference() is None
                    for reference in snapshot["tape_weakrefs"]
                )
            )
        return original_begin(state)

    patches.replace(grasp_module, "_begin_batch2_object_step", begin)

    original_finish = grasp_module._finish_batch2_object_step

    def finish(context):
        value = original_finish(context)
        if retry_state["active"]:
            telemetry["scalar_object_update_paths"].append(
                str(context.state.input_path)
            )
        return value

    patches.replace(grasp_module, "_finish_batch2_object_step", finish)

    original_restore = grasp_module._restore_and_release_batch2_contexts

    def restore(contexts):
        snapshots = {}
        for context in contexts:
            cp = context.cp
            snapshots[id(context.state)] = {
                "context": context,
                "previous_cp_o": context.previous_cp_o,
                "cp": cp,
                "tape_weakrefs": tuple(
                    weakref.ref(getattr(context, name))
                    for name in ("projected", "normal", "tri_vert", "tri_norm")
                ),
            }
        if any(snapshot["cp"].grad is not None for snapshot in snapshots.values()):
            telemetry["partial_grad_observed_before_retry"] = True
        retry_state["snapshots"] = snapshots
        return original_restore(contexts)

    patches.replace(
        grasp_module, "_restore_and_release_batch2_contexts", restore
    )

    original_retry_states = grasp_module._retry_batch2_states_serially

    def retry_states(states):
        telemetry["fallback_retry_count"] += 1
        retry_state["active"] = True
        try:
            return original_retry_states(states)
        finally:
            retry_state["active"] = False
            retry_state["snapshots"] = {}

    patches.replace(grasp_module, "_retry_batch2_states_serially", retry_states)

    original_rollback = batch2_module.Batch2QPTransaction.rollback

    def rollback(transaction, stage):
        telemetry["rollback_stages"].append(str(stage))
        return original_rollback(transaction, stage)

    patches.replace(batch2_module.Batch2QPTransaction, "rollback", rollback)

    original_pair_solve = batch2_module.ExactBatch2QPGlue.solve_pair

    def pair_solve(self, *args, **kwargs):
        telemetry["batch_pair_attempt_count"] += 1
        result = original_pair_solve(self, *args, **kwargs)
        telemetry["batch_pair_return_count"] += 1
        telemetry["batch_outcomes"].append(
            [
                (
                    "error"
                    if outcome.solver_error is not None
                    else ("none" if outcome.solution_is_none else "value")
                )
                for outcome in result
            ]
        )
        return result

    patches.replace(batch2_module.ExactBatch2QPGlue, "solve_pair", pair_solve)


def _install_solver_outcome(
    patches: _PatchStack,
    telemetry: dict[str, Any],
    mode: str,
    injection: str,
    batch2_module,
) -> None:
    """Inject one real solver-backend outcome, never a fake wrench tensor."""

    import dexonomy.qp.qp_single as qp_single_module

    owner = qp_single_module if mode == "serial" else batch2_module
    original = owner.solve_qp_numpy_interface
    call_index = 0
    failed_sample = 1 if injection == "qp_none_sample1" else 0
    # Scalar mode completes all 100 steps for sample 0 before it starts sample
    # 1.  B=2 invokes both CPU solvers in index order inside its first pair.
    injection_call_index = failed_sample * (100 if mode == "serial" else 1)

    def solve(*args, **kwargs):
        nonlocal call_index
        current = call_index
        call_index += 1
        if (
            current == injection_call_index
            and telemetry["injection_trigger_count"] == 0
        ):
            telemetry["injection_trigger_count"] += 1
            if injection.startswith("qp_none"):
                return None
            raise RuntimeError("forced ordinary Clarabel wrapper failure")
        return original(*args, **kwargs)

    patches.replace(owner, "solve_qp_numpy_interface", solve)


def _install_graph_failure(
    patches: _PatchStack,
    telemetry: dict[str, Any],
    injection: str,
    batch2_module,
) -> None:
    """Inject once at a B=2 boundary while preserving all fallback work."""

    if injection == "factory":
        original_factory = batch2_module.get_process_exact_batch2_qp_glue

        def factory(*args, **kwargs):
            if telemetry["injection_trigger_count"] == 0:
                telemetry["injection_trigger_count"] += 1
                raise RuntimeError("forced batch graph factory failure")
            return original_factory(*args, **kwargs)

        patches.replace(
            batch2_module, "get_process_exact_batch2_qp_glue", factory
        )
        return

    if injection in {"capture", "preprocess", "preprocess_sync", "residual"}:
        original_pair = batch2_module.ExactBatch2QPGlue._pair

        def graph_pair(self, num_contacts):
            preprocess, residual = original_pair(self, num_contacts)
            if injection == "capture" and telemetry["injection_trigger_count"] == 0:
                # A genuine graph pair has been captured.  Throwing here lands
                # in solve_pair's capture transaction and exercises its reset.
                telemetry["injection_trigger_count"] += 1
                raise RuntimeError("forced batch graph capture failure")

            def wrapped_preprocess(*args, **kwargs):
                value = preprocess(*args, **kwargs)
                if (
                    injection == "preprocess"
                    and telemetry["injection_trigger_count"] == 0
                ):
                    telemetry["injection_trigger_count"] += 1
                    raise RuntimeError("forced batch graph preprocess failure")
                if (
                    injection == "preprocess_sync"
                    and telemetry["injection_trigger_count"] == 0
                ):
                    return _PreprocessSyncFailureProxy(value, telemetry)
                return value

            def wrapped_residual(*args, **kwargs):
                value = residual(*args, **kwargs)
                if (
                    injection == "residual"
                    and telemetry["injection_trigger_count"] == 0
                ):
                    telemetry["injection_trigger_count"] += 1
                    raise RuntimeError("forced batch graph residual failure")
                return value

            return wrapped_preprocess, wrapped_residual

        patches.replace(batch2_module.ExactBatch2QPGlue, "_pair", graph_pair)
        return

    if injection == "backward_partial_grad":
        import torch

        original_backward = torch.autograd.backward

        def backward(tensors, *args, **kwargs):
            roots = tuple(tensors) if isinstance(tensors, (tuple, list)) else (tensors,)
            # Graph capture/warmup happens inside solve_pair.  The common probe
            # increments return_count only after a live deferred transaction is
            # returned to the ADMM owner, so this cannot trigger during capture.
            armed = telemetry["batch_pair_return_count"] > 0
            if (
                armed
                and len(roots) == 2
                and telemetry["injection_trigger_count"] == 0
            ):
                telemetry["injection_trigger_count"] += 1
                original_backward((roots[0],), retain_graph=True)
                telemetry["partial_backward_completed"] = True
                raise RuntimeError("forced failure after sample-0 partial backward")
            return original_backward(tensors, *args, **kwargs)

        patches.replace(torch.autograd, "backward", backward)
        return

    raise ValueError(f"Unknown graph failure injection: {injection}")


def _runtime_snapshot() -> dict[str, Any]:
    from dexonomy.util.admm_mesh_query import mesh_query_runtime

    runtime = mesh_query_runtime()
    return {
        "counts": dict(runtime.counts),
        "timings_seconds": dict(runtime.timings),
        "histograms": {
            name: {str(key): value for key, value in sorted(values.items())}
            for name, values in runtime.histograms.items()
        },
    }


def _child_run(
    mode: str,
    scenario: Scenario,
    pair_paths: tuple[str, str],
    cfg_dict: dict,
    gpu: int,
    queue,
) -> None:
    telemetry = _new_telemetry(mode, scenario)
    patches = _PatchStack()
    try:
        import torch
        from dexonomy.op import gen_grasp_admm as grasp_module
        from dexonomy.qp import qp_batch2_exact as batch2_module

        if torch.cuda.device_count() != 1:
            raise RuntimeError(
                "Strict gate requires exactly one visible CUDA device; set "
                "CUDA_VISIBLE_DEVICES to one H100"
            )
        grasp_module.init_worker(gpu, True)
        current = torch.cuda.current_device()
        gpu_name = torch.cuda.get_device_name(current)
        if re.search(r"\bH100\b", gpu_name, re.IGNORECASE) is None:
            raise RuntimeError(f"Strict gate requires H100, got {gpu_name!r}")
        telemetry.update(
            {
                "cuda_visible_device_count": torch.cuda.device_count(),
                "cuda_current_device": current,
                "cuda_device_name": gpu_name,
                "production_entry_point": (
                    "_single_grasp" if mode == "serial" else "_batch2_grasp"
                ),
            }
        )

        _install_common_probes(
            patches, telemetry, grasp_module, batch2_module
        )
        if scenario.injection in QP_OUTCOME_INJECTIONS:
            _install_solver_outcome(
                patches,
                telemetry,
                mode,
                scenario.injection,
                batch2_module,
            )
        elif mode == "batch2":
            _install_graph_failure(
                patches, telemetry, scenario.injection, batch2_module
            )

        params = tuple((path, cfg_dict, gpu) for path in pair_paths)
        started = time.perf_counter()
        if mode == "serial":
            returned = [grasp_module._single_grasp(param) for param in params]
        else:
            returned = grasp_module._batch2_grasp(params)
        seconds = time.perf_counter() - started
        runtime = _runtime_snapshot()
        queue.put(
            {
                "ok": True,
                "mode": mode,
                "returned": [returned],
                "seconds": seconds,
                "telemetry": telemetry,
                "runtime": runtime,
            }
        )
    except BaseException:
        queue.put(
            {
                "ok": False,
                "mode": mode,
                "telemetry": telemetry,
                "traceback": traceback.format_exc(),
            }
        )
        raise
    finally:
        patches.close()


def _spawn_mode(
    mode: str,
    scenario: Scenario,
    pair_paths: tuple[str, str],
    cfg_dict: dict,
    gpu: int,
) -> dict[str, Any]:
    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(
        target=_child_run,
        args=(mode, scenario, pair_paths, cfg_dict, gpu, queue),
    )
    process.start()
    result = queue.get()
    process.join()
    if process.exitcode != 0 or not result["ok"]:
        raise RuntimeError(
            f"{mode}/{scenario.name} child failed with exit "
            f"{process.exitcode}:\n{result.get('traceback', '')}"
        )
    return result


def _file_manifest(root: Path, *, suffix: str | None = None) -> dict[str, dict]:
    if not root.exists():
        return {}
    result = {}
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if suffix is not None and path.suffix != suffix:
            continue
        payload = path.read_bytes()
        result[path.relative_to(root).as_posix()] = {
            "size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    return result


def _nested_npy_differences(
    reference_root: Path, candidate_root: Path
) -> list[dict]:
    differences: list[dict] = []
    for reference in sorted(reference_root.rglob("*.npy")):
        relative = reference.relative_to(reference_root)
        candidate = candidate_root / relative
        if not candidate.is_file():
            differences.append(
                {"path": relative.as_posix(), "reason": "missing_candidate"}
            )
            continue
        left = np.load(reference, allow_pickle=True)
        right = np.load(candidate, allow_pickle=True)
        if left.shape == () and right.shape == ():
            left = left.item()
            right = right.item()
        _compare_nested(left, right, relative.as_posix(), differences)
    return differences


def _compare_outputs(
    scenario_root: Path,
    pair_paths: tuple[str, str],
    serial_result: dict,
    batch_result: dict,
) -> dict[str, Any]:
    expected_returned = [list(pair_paths)]
    serial_grasp = scenario_root / "serial" / "grasp_data"
    batch_grasp = scenario_root / "batch2" / "grasp_data"
    serial_debug = scenario_root / "serial" / "debug"
    batch_debug = scenario_root / "batch2" / "debug"

    serial_all = {
        "grasp": _file_manifest(serial_grasp),
        "debug": _file_manifest(serial_debug),
    }
    batch_all = {
        "grasp": _file_manifest(batch_grasp),
        "debug": _file_manifest(batch_debug),
    }
    serial_npy = {
        "grasp": _file_manifest(serial_grasp, suffix=".npy"),
        "debug": _file_manifest(serial_debug, suffix=".npy"),
    }
    batch_npy = {
        "grasp": _file_manifest(batch_grasp, suffix=".npy"),
        "debug": _file_manifest(batch_debug, suffix=".npy"),
    }
    nested_differences = _nested_npy_differences(serial_grasp, batch_grasp)
    checks = {
        "serial_returned_expected_paths_in_order": (
            serial_result["returned"] == expected_returned
        ),
        "batch2_returned_expected_paths_in_order": (
            batch_result["returned"] == expected_returned
        ),
        "returned_paths_and_order_equal": (
            serial_result["returned"] == batch_result["returned"]
        ),
        "relative_output_paths_equal": (
            {group: set(values) for group, values in serial_all.items()}
            == {group: set(values) for group, values in batch_all.items()}
        ),
        "raw_npy_bytes_equal": serial_npy == batch_npy,
        "all_grasp_and_debug_file_bytes_equal": serial_all == batch_all,
        "nested_values_atol0_rtol0": not nested_differences,
    }
    return {
        "exact": all(checks.values()),
        "checks": checks,
        "first_nested_differences": nested_differences[:20],
        "serial_grasp_file_count": len(serial_all["grasp"]),
        "batch2_grasp_file_count": len(batch_all["grasp"]),
        "serial_debug_file_count": len(serial_all["debug"]),
        "batch2_debug_file_count": len(batch_all["debug"]),
        "serial_seconds": serial_result["seconds"],
        "batch2_seconds": batch_result["seconds"],
    }


def _runtime_metric_checks(
    scenario: Scenario,
    pair_paths: tuple[str, str],
    serial_result: dict,
    batch_result: dict,
) -> dict[str, Any]:
    serial_telemetry = serial_result["telemetry"]
    batch_telemetry = batch_result["telemetry"]
    serial_counts = serial_result["runtime"]["counts"]
    batch_counts = batch_result["runtime"]["counts"]
    serial_histograms = serial_result["runtime"]["histograms"]
    batch_histograms = batch_result["runtime"]["histograms"]
    expected_paths = list(pair_paths)

    checks: dict[str, bool] = {
        "one_visible_h100_serial": (
            serial_telemetry.get("cuda_visible_device_count") == 1
            and re.search(
                r"\bH100\b",
                serial_telemetry.get("cuda_device_name", ""),
                re.IGNORECASE,
            )
            is not None
        ),
        "one_visible_h100_batch2": (
            batch_telemetry.get("cuda_visible_device_count") == 1
            and re.search(
                r"\bH100\b",
                batch_telemetry.get("cuda_device_name", ""),
                re.IGNORECASE,
            )
            is not None
        ),
        "production_wrappers_used": (
            serial_telemetry.get("production_entry_point") == "_single_grasp"
            and batch_telemetry.get("production_entry_point") == "_batch2_grasp"
        ),
        "injection_triggered_once_in_each_applicable_process": (
            batch_telemetry["injection_trigger_count"] == 1
            and (
                serial_telemetry["injection_trigger_count"] == 1
                if scenario.per_sample_outcome
                else serial_telemetry["injection_trigger_count"] == 0
            )
        ),
        "logical_qp_call_count_matches_serial": (
            batch_counts.get("qp_call_count", 0)
            == serial_counts.get("qp_call_count", 0)
        ),
        "logical_input_metric_is_two": (
            batch_counts.get("qp_batch2_logical_input_count", 0) == 2
        ),
    }

    if not scenario.per_sample_outcome:
        stage = scenario.expected_fallback_stage
        checks.update(
            {
                "fallback_rebuilt_contexts_once": (
                    batch_telemetry["fallback_retry_count"] == 1
                ),
                "real_scalar_fallback_called_twice": (
                    batch_telemetry["real_scalar_solve_calls"] >= 2
                ),
                "real_scalar_gpu_graph_preprocess_used": (
                    batch_telemetry["real_scalar_graph_preprocess_calls"] >= 2
                ),
                "real_scalar_gpu_graph_residual_used": (
                    batch_telemetry["real_scalar_graph_residual_calls"] >= 2
                ),
                "scalar_fallback_order_is_sample0_then_sample1": (
                    batch_telemetry["scalar_fallback_paths"] == expected_paths
                ),
                "retry_rebuild_order_is_sample0_then_sample1": (
                    batch_telemetry["retry_begin_paths"] == expected_paths
                ),
                "scalar_object_update_order_is_sample0_then_sample1": (
                    batch_telemetry["scalar_object_update_paths"]
                    == expected_paths
                ),
                "old_cp_o_reference_restored_before_each_rebuild": (
                    batch_telemetry["retry_restored_previous_cp_o"]
                    == [True, True]
                ),
                "old_partial_grads_cleared_before_each_rebuild": (
                    batch_telemetry["retry_cleared_old_cp_grad"]
                    == [True, True]
                ),
                "old_context_fields_released_before_each_rebuild": (
                    batch_telemetry["retry_old_context_fields_released"]
                    == [True, True]
                ),
                "one_batch_graph_fallback_metric": (
                    batch_counts.get("qp_batch2_graph_fallback_count", 0) == 1
                ),
                "one_exact_stage_fallback_metric": (
                    batch_counts.get(
                        f"qp_batch2_{stage}_fallback_count", 0
                    )
                    == 1
                ),
                "no_scalar_graph_failure_hidden": (
                    batch_counts.get("qp_cuda_graph_fallback_count", 0) == 0
                ),
                "exact_100step_batch_pair_metric": (
                    batch_counts.get("qp_batch2_pair_count", 0) == 100
                ),
                "exact_200_logical_qp_calls_per_mode": (
                    serial_counts.get("qp_call_count", 0) == 200
                    and batch_counts.get("qp_call_count", 0) == 200
                ),
                "failed_attempt_did_not_commit_logical_replays": (
                    batch_counts.get(
                        "qp_batch2_graph_preprocess_replay_count", 0
                    )
                    == 99
                    and batch_counts.get("qp_batch2_residual_pair_count", 0)
                    == 99
                ),
                "exact_scalar_oracle_graph_cache_metrics": (
                    serial_counts.get("qp_cuda_graph_cache_miss_count", 0) == 1
                    and serial_counts.get("qp_cuda_graph_cache_hit_count", 0)
                    == 399
                    and serial_histograms.get(
                        "qp_cuda_graph_cache_entries", {}
                    )
                    == {"1": 400}
                ),
                "exact_fallback_graph_cache_metrics": (
                    batch_counts.get("qp_cuda_graph_cache_miss_count", 0) == 2
                    and batch_counts.get("qp_cuda_graph_cache_hit_count", 0)
                    == 398
                    and batch_histograms.get(
                        "qp_cuda_graph_cache_entries", {}
                    )
                    == {"1": 400}
                ),
            }
        )
        if scenario.partial_gradient:
            checks.update(
                {
                    "sample0_partial_backward_completed": bool(
                        batch_telemetry["partial_backward_completed"]
                    ),
                    "partial_leaf_grad_seen_before_retry_clear": bool(
                        batch_telemetry[
                            "partial_grad_observed_before_retry"
                        ]
                    ),
                    "transaction_rollback_stage_is_backward": (
                        batch_telemetry["rollback_stages"] == ["backward"]
                    ),
                    "failed_tape_weakrefs_released_before_retry": (
                        batch_telemetry["retry_tape_weakrefs_released"]
                        == [True, True]
                    ),
                }
            )
        else:
            checks["no_deferred_transaction_rollback"] = (
                batch_telemetry["rollback_stages"] == []
            )
    else:
        expected_outcome = (
            "none" if scenario.injection.startswith("qp_none") else "error"
        )
        failed_index = int(scenario.failed_sample_index)
        expected_first_outcomes = ["value", "value"]
        expected_first_outcomes[failed_index] = expected_outcome
        checks.update(
            {
                "one_batch_pair_before_survivor_runs_scalar": (
                    batch_counts.get("qp_batch2_pair_count", 0) == 1
                ),
                "exact_101_logical_qp_calls_per_mode": (
                    serial_counts.get("qp_call_count", 0) == 101
                    and batch_counts.get("qp_call_count", 0) == 101
                ),
                "no_batch_graph_fallback_for_normal_outcome": (
                    batch_counts.get("qp_batch2_graph_fallback_count", 0) == 0
                ),
                "first_batch_outcome_mapping_exact": (
                    batch_telemetry["batch_outcomes"][:1]
                    == [expected_first_outcomes]
                ),
                "one_qp_failure_per_mode": (
                    serial_counts.get("qp_failure_count", 0) == 1
                    and batch_counts.get("qp_failure_count", 0) == 1
                ),
                "survivor_used_real_scalar_gpu_path": (
                    batch_telemetry["real_scalar_solve_calls"] >= 1
                    and batch_telemetry["real_scalar_graph_preprocess_calls"] >= 1
                    and batch_telemetry["real_scalar_graph_residual_calls"] >= 1
                ),
                "exact_partial_valid_replay_metrics": (
                    batch_counts.get(
                        "qp_batch2_graph_preprocess_replay_count", 0
                    )
                    == 1
                    and batch_counts.get("qp_batch2_residual_single_count", 0)
                    == 1
                    and batch_counts.get("qp_batch2_residual_pair_count", 0)
                    == 0
                ),
                "exact_201_graph_replays_per_mode": (
                    serial_counts.get("qp_cuda_graph_cache_miss_count", 0) == 1
                    and serial_counts.get("qp_cuda_graph_cache_hit_count", 0)
                    == 200
                    and serial_histograms.get(
                        "qp_cuda_graph_cache_entries", {}
                    )
                    == {"1": 201}
                    and batch_counts.get("qp_cuda_graph_cache_miss_count", 0)
                    == 1
                    and batch_counts.get("qp_cuda_graph_cache_hit_count", 0)
                    == 200
                    and batch_histograms.get(
                        "qp_cuda_graph_cache_entries", {}
                    )
                    == {"1": 201}
                ),
            }
        )
        if scenario.injection.startswith("qp_none"):
            checks["one_solution_none_per_mode"] = (
                serial_counts.get("qp_solution_none_count", 0) == 1
                and batch_counts.get("qp_solution_none_count", 0) == 1
            )

    return {
        "passed": all(checks.values()),
        "checks": checks,
        "serial_counts": serial_counts,
        "batch2_counts": batch_counts,
        "serial_telemetry": serial_telemetry,
        "batch2_telemetry": batch_telemetry,
    }


def _select_real_sharpa_pair(
    input_root: Path, classification_root: Path
) -> dict[str, Any]:
    candidates = _ordered_pairs(input_root, classification_root)
    selected = next(
        (
            pair
            for pair in candidates
            if tuple(pair["classified_outputs"]) == (True, True)
        ),
        None,
    )
    if selected is None:
        raise RuntimeError(
            "No real same-scene/same-NC Sharpa success/success pair was found"
        )
    paths = tuple(Path(path) for path in selected["paths"])
    if len(paths) != 2 or paths[0] == paths[1]:
        raise RuntimeError("Selected pair must contain two distinct real inputs")
    for path in paths:
        if not path.is_file() or not path.is_relative_to(input_root):
            raise RuntimeError(f"Unsafe or missing input path: {path}")
        value = np.load(path, allow_pickle=True).item()
        missing = sorted(REQUIRED_INPUT_KEYS - set(value))
        if missing:
            raise RuntimeError(f"{path} lacks required Sharpa keys: {missing}")
        if len(value["hand_cbody"]) != int(selected["contact_count"]):
            raise RuntimeError(f"Contact-count classification mismatch: {path}")
    return selected


def _scenario_config(
    profile: Path,
    input_root: Path,
    output_root: Path,
    gpu: int,
) -> dict:
    cfg = _config_dict(profile, input_root, output_root, gpu)
    cfg["hand_name"] = "sharpa"
    cfg["strict_worker_errors"] = True
    grasp = cfg["op"]["grasp"]
    grasp["step"] = 100
    grasp["step_obj"] = 1
    grasp["runtime_metrics_dir"] = str((output_root / "runtime").resolve())
    return cfg


def _run_scenario(
    scenario: Scenario,
    pair: dict[str, Any],
    profile: Path,
    input_root: Path,
    artifact_root: Path,
    gpu: int,
) -> dict[str, Any]:
    scenario_root = artifact_root / scenario.name
    pair_paths = tuple(str(Path(path).resolve()) for path in pair["paths"])
    serial_cfg = _scenario_config(
        profile, input_root, scenario_root / "serial", gpu
    )
    batch_cfg = _scenario_config(
        profile, input_root, scenario_root / "batch2", gpu
    )
    serial_result = _spawn_mode(
        "serial", scenario, pair_paths, serial_cfg, gpu
    )
    batch_result = _spawn_mode(
        "batch2", scenario, pair_paths, batch_cfg, gpu
    )
    output_comparison = _compare_outputs(
        scenario_root, pair_paths, serial_result, batch_result
    )
    metric_gate = _runtime_metric_checks(
        scenario, pair_paths, serial_result, batch_result
    )
    return {
        "name": scenario.name,
        "injection": scenario.injection,
        "expected_fallback_stage": scenario.expected_fallback_stage,
        "per_sample_outcome": scenario.per_sample_outcome,
        "partial_gradient": scenario.partial_gradient,
        "failed_sample_index": scenario.failed_sample_index,
        "output_comparison": output_comparison,
        "runtime_metric_gate": metric_gate,
        "passed": output_comparison["exact"] and metric_gate["passed"],
    }


def _prepare_fresh_artifact_root(path: Path) -> None:
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise RuntimeError(f"Refusing to overwrite artifact root: {path}") from error


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def run_gate(args: argparse.Namespace) -> dict[str, Any]:
    input_root = args.input_root.resolve(strict=True)
    classification_root = args.classification_grasp_root.resolve(strict=True)
    profile = args.profile_config.resolve(strict=True)
    artifact_root = args.artifact_root.resolve()
    _prepare_fresh_artifact_root(artifact_root)
    pair = _select_real_sharpa_pair(input_root, classification_root)

    scenarios = []
    failure = None
    try:
        for scenario in SCENARIOS:
            scenarios.append(
                _run_scenario(
                    scenario,
                    pair,
                    profile,
                    input_root,
                    artifact_root,
                    int(args.gpu),
                )
            )
    except BaseException:
        failure = traceback.format_exc()

    all_passed = failure is None and len(scenarios) == len(SCENARIOS) and all(
        scenario["passed"] for scenario in scenarios
    )
    report = {
        "schema_version": 1,
        "all_passed": all_passed,
        "gate": "production_b2_forced_graph_fallback_exact",
        "one_visible_gpu_required": True,
        "required_gpu_model": "H100",
        "hand": "sharpa",
        "admm_steps": 100,
        "input_root": str(input_root),
        "classification_grasp_root": str(classification_root),
        "profile_config": str(profile),
        "artifact_root": str(artifact_root),
        "selected_pair": {
            "scene_key": list(pair["scene_key"]),
            "contact_count": int(pair["contact_count"]),
            "paths": [str(Path(path).resolve()) for path in pair["paths"]],
            "classified_outputs": list(pair["classified_outputs"]),
        },
        "scenario_count": len(scenarios),
        "required_scenario_count": len(SCENARIOS),
        "failure_traceback": failure,
        "scenarios": scenarios,
    }
    _write_json_atomic(artifact_root / "report.json", report)
    return report


def main() -> None:
    args = parse_args()
    report = run_gate(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
