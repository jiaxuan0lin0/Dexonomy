#!/usr/bin/env python3
"""Lab-only exactness gate for a persistent, NC-wide Sharpa grasp owner.

This file is intentionally outside every production entry point.  It has two
purposes:

* ``static-audit`` turns the already recorded H100/RTX8000/B32/H2 evidence
  into conservative Amdahl bounds and checks that the private production
  boundaries on which the proposed gate depends have not drifted; and
* ``run`` (reserved for a later clean GPU window) compares fresh scalar and
  persistent-owner processes on a small same-NC input set.  The candidate
  batches both Warp mesh queries and the capture-safe Torch islands, keeps the
  original single-lane reductions by capture-time unrolling, runs independent
  Clarabel calls in a bounded CPU thread pool, and publishes every lane in
  canonical order.

The runtime gate is deliberately stricter than a performance benchmark:

* exactly 100 ADMM steps, with termination/early exit rejected;
* a fresh scalar oracle and candidate process/output root;
* every per-lane, per-step projected point, normal, gradient, ADMM state and
  MuJoCo qpos compared by dtype/shape/raw-byte SHA256;
* every scientific output/debug file compared byte for byte;
* every parallel Clarabel result shadowed by the unchanged sequential call;
* whole-wave rollback to ordered scalar execution after any candidate-stage
  failure (fault injection is supported); and
* source, selected input and the original 33 Sharpa templates snapshotted
  before/between/after the modes.

No command in this tool changes production defaults, Slurm state, templates,
or Git.  Artifact roots must be new and are never overwritten.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

OFFICIAL_NC = (2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 15, 16)
ADMM_STEPS = 100
FAULT_STAGES = (
    "none",
    "warp_preprocess",
    "torch_preprocess",
    "clarabel",
    "backward",
    "warp_commit",
)

EVIDENCE = {
    "b32_owner": REPOSITORY
    / "output/optimization/crane5_62438/cupiqp_sandbox/b32_owner_audit/throughput_model.json",
    "real_p12": REPOSITORY
    / "output/optimization/crane2_62379/scene_local_64_ab_exact_p12_r1/report.json",
    "worker_aba": REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_worker_saturation/job62495_p24_p30_p24_packed_r1/report.json",
    "h2_full": REPOSITORY
    / "output/optimization/crane5_accel_lab/h2_full_grasp_gate/full_nc16_pair_s100_aligned_r4/report.json",
    "h2_width": REPOSITORY
    / "output/optimization/crane5_accel_lab/h2_nc16_width_screen/runtime_r1/report.json",
    "thread2": REPOSITORY
    / "output/optimization/crane5_62438/cupiqp_sandbox/b2_thread_parallel/scene330_p15_nc12_r2_reverse/report.json",
}

PRODUCTION_DEPENDENCIES = (
    REPOSITORY / "dexonomy/op/gen_grasp_admm.py",
    REPOSITORY / "dexonomy/qp/qp_batch2_exact.py",
    REPOSITORY / "dexonomy/qp/qp_batch_residual_oracle.py",
    REPOSITORY / "dexonomy/qp/qp_cuda_graph_prototype.py",
    REPOSITORY / "dexonomy/qp/qp_single.py",
)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _file_sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def _load_json_list(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, list) or any(
        not isinstance(item, dict) for item in value
    ):
        raise TypeError(f"Expected JSON array of objects: {path}")
    return value


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def _finite_speedup(wall: float, removable: float) -> float:
    wall = float(wall)
    removable = max(0.0, min(float(removable), wall))
    remaining = wall - removable
    return float("inf") if remaining <= 0.0 else wall / remaining


def _mode_by_name(report: dict, name: str) -> dict:
    runs = report["runs"]
    values = runs.values() if isinstance(runs, dict) else runs
    matches = [item for item in values if item["mode"] == name]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {name!r} run, found {len(matches)}")
    return matches[0]


def _static_evidence_report() -> dict:
    missing = [str(path) for path in EVIDENCE.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required frozen evidence is missing: {missing}")

    b32 = _load_json(EVIDENCE["b32_owner"])
    p12 = _load_json(EVIDENCE["real_p12"])
    aba = _load_json(EVIDENCE["worker_aba"])
    h2_full = _load_json(EVIDENCE["h2_full"])
    h2_width = _load_json(EVIDENCE["h2_width"])
    thread2 = _load_json(EVIDENCE["thread2"])

    outer = b32["real_pipeline_outer_concurrency"]
    wall = float(outer["wall_seconds"])
    workers = int(p12["candidate"]["metrics"]["unique_worker_pid_count"])
    gpu_count = int(outer["gpus"])
    timings = p12["candidate"]["metrics"]["timings_seconds"]
    counts = p12["candidate"]["metrics"]["counts"]
    capture_worker_seconds = float(timings["qp_cuda_graph_capture_seconds"])
    capture_full_overlap_proxy = capture_worker_seconds / workers
    capture_per_gpu_serial_proxy = capture_worker_seconds / gpu_count
    qp_total_proxy = float(timings["qp_total_seconds"]) / workers
    object_proxy = float(timings["admm_object_step_seconds"]) / workers
    hand_proxy = float(timings["admm_hand_step_seconds"]) / workers
    dual_proxy = float(timings["admm_dual_update_seconds"]) / workers
    mujoco_proxy = float(timings["mujoco_seconds"]) / workers
    mesh_query_proxy = float(timings["mesh_query_host_seconds"]) / workers

    warm = _mode_by_name(aba, "a24_after")
    cold = _mode_by_name(aba, "a24_before")
    b30 = _mode_by_name(aba, "b30")

    def startup_bound(item: dict) -> dict:
        item_wall = float(item["wall_seconds"])
        task_max = float(item["cpu_worker_sidecars"]["task_wall_seconds"]["max"])
        pretask = max(0.0, item_wall - task_max)
        return {
            "wall_seconds": item_wall,
            "maximum_worker_task_seconds": task_max,
            "pretask_upper_bound_seconds": pretask,
            "optimistic_speedup_if_all_pretask_vanished": _finite_speedup(
                item_wall, pretask
            ),
            "warning": (
                "Pretask is wall minus the longest sidecar task; it includes "
                "spawn/import/NFS/CUDA-context delay and is not all removable."
            ),
        }

    h2_full_cpu = h2_full.get("cpu", {})
    h2_full_h2 = h2_full.get("h2", {})
    width_rows = []
    for item in h2_width["reports"]:
        width_rows.append(
            {
                "width": int(item["width"]),
                "strict_accuracy_passed": bool(item["strict_accuracy_passed"]),
                "first_divergence": item["first_divergence"],
                "cpu_steady_qp_per_second": float(
                    item["cpu"]["qp_batch_wall"]["steady_qp_per_second"]
                ),
                "h2_steady_qp_per_second": float(
                    item["h2"]["roundtrip"]["steady_qp_per_second"]
                ),
            }
        )

    required_fragments = {
        "dexonomy/op/gen_grasp_admm.py": (
            "def _prepare_batch2_grasp_state",
            "def _begin_batch2_object_step",
            "def _project_batch2_object_step",
            "def _finish_batch2_object_step",
            "def _advance_batch2_hand_dual",
            "def _solve_batch2_context_serially",
        ),
        "dexonomy/qp/qp_batch2_exact.py": (
            "def _solve_cpu_one",
            "class ExactUnrolledBatch2GraspMatrix",
            "class Batch2QPTransaction",
        ),
        "dexonomy/qp/qp_batch_residual_oracle.py": (
            "class ExactUnrolledBatchedResidual",
            "for index in range(self.batch_size)",
        ),
    }
    source_contract = {}
    for relative, fragments in required_fragments.items():
        path = REPOSITORY / relative
        text = path.read_text(encoding="utf-8")
        absent = [fragment for fragment in fragments if fragment not in text]
        source_contract[relative] = {
            "sha256": _sha256_bytes(text.encode()),
            "required_fragments": list(fragments),
            "missing_fragments": absent,
            "passed": not absent,
        }

    graph_misses = int(counts["qp_cuda_graph_cache_miss_count"])
    one_owner_minimum_misses = len(OFFICIAL_NC)
    report = {
        "schema": "dexonomy-persistent-owner-static-audit-v1",
        "decision": {
            "run_small_exact_gate_later": True,
            "claim_three_x_full_epoch_now": False,
            "claim_tens_x_full_epoch_now": False,
            "h2_allowed_as_candidate_backend": False,
            "cpu_clarabel_is_initial_backend": True,
            "reason": (
                "Existing data rules out a multi-x solver-only win.  A small "
                "owner gate is justified to test process/context and cross-stage "
                "scheduling, but a full-epoch claim requires new clean timing."
            ),
        },
        "long_run_21120_input_100step": {
            "wall_seconds": wall,
            "workers": workers,
            "gpus": gpu_count,
            "graph_capture_worker_seconds": capture_worker_seconds,
            "graph_capture_wall_proxy_range_seconds": {
                "all_48_workers_fully_overlap_lower_proxy": (
                    capture_full_overlap_proxy
                ),
                "workers_serialize_within_each_gpu_upper_proxy": (
                    capture_per_gpu_serial_proxy
                ),
            },
            "speedup_if_all_graph_capture_vanished_proxy_range": {
                "full_worker_overlap": _finite_speedup(
                    wall, capture_full_overlap_proxy
                ),
                "per_gpu_serial": _finite_speedup(
                    wall, capture_per_gpu_serial_proxy
                ),
            },
            "qp_wrapper_zero_cost_optimistic_speedup": float(
                outer["optimistic_pipeline_speedup_if_cpu_wrapper_cost_vanished"]
            ),
            "qp_total_balanced_wall_proxy_seconds": qp_total_proxy,
            "qp_total_zero_cost_proxy_speedup": _finite_speedup(
                wall, qp_total_proxy
            ),
            "nested_balanced_wall_proxies_seconds": {
                "admm_object_step": object_proxy,
                "admm_hand_step": hand_proxy,
                "admm_dual_update": dual_proxy,
                "mujoco_inside_hand_step": mujoco_proxy,
                "mesh_query_inside_object_step": mesh_query_proxy,
            },
            "graph_cache_misses_current": graph_misses,
            "graph_cache_misses_one_owner_lower_bound": one_owner_minimum_misses,
            "capture_count_reduction": graph_misses / one_owner_minimum_misses,
            "warning": (
                "Worker timings are nested sums, not a measured critical path. "
                "The capture contribution lies between ideal full-worker overlap "
                "and a per-GPU-serialized proxy; even the latter pretends all "
                "capture can vanish, while one owner must still capture 12 NC "
                "graphs. Nested fields must never be added."
            ),
        },
        "short_330_input_h100_startup_bounds": {
            "p24_cold": startup_bound(cold),
            "p24_warm": startup_bound(warm),
            "p30": startup_bound(b30),
            "scope": (
                "These 3-4x ceilings apply only to the one-scene cold-start gate. "
                "They are not full-epoch speedup predictions."
            ),
        },
        "solver_boundary": {
            "weighted_qp_per_second": {
                "clarabel_thread4": float(
                    b32["real_b32_torch_islands"][
                        "clarabel_thread4_weighted_qp_per_second"
                    ]
                ),
                "exact_unrolled_cupiqp": float(
                    b32["real_b32_torch_islands"][
                        "exact_unrolled_plus_cupiqp_weighted_qp_per_second"
                    ]
                ),
                "fully_batched_cupiqp": float(
                    b32["real_b32_torch_islands"][
                        "fully_batched_plus_cupiqp_weighted_qp_per_second"
                    ]
                ),
            },
            "exact_unrolled_all_nc_bitwise": bool(
                b32["real_b32_torch_islands"][
                    "all_exact_unrolled_preprocess_residual_gradient_bitwise"
                ]
            ),
            "fully_batched_residual_gradient_bitwise_only_nc": b32[
                "real_b32_torch_islands"
            ]["fully_batched_residual_gradient_bitwise_nc"],
            "threadpool2_full_tree_exact": bool(
                thread2["scientific_output_tree"]["exact"]
            ),
            "threadpool2_observed_speedup": float(thread2["speedup"]),
            "initial_gate_choice": (
                "capture-time exact unroll + bounded persistent CPU Clarabel; "
                "no cross-lane reduction"
            ),
        },
        "h2_boundary": {
            "full_100step_strict_accuracy_passed": bool(
                h2_full.get("raw_complete_output_trees_exact", False)
            ),
            "cpu_seconds": h2_full_cpu.get("seconds"),
            "h2_seconds": h2_full_h2.get("seconds"),
            "cpu_time_over_h2_time": h2_full.get(
                "candidate_speed_ratio_cpu_over_h2"
            ),
            "width_screen": width_rows,
            "decision": (
                "H2 is excluded from the first owner gate: it diverged at step 0 "
                "and was slower than CPU at widths 8, 16 and 32."
            ),
        },
        "minimum_runtime_gate": {
            "phase_1": {
                "unique_inputs": 8,
                "target_nc": 16,
                "width": 8,
                "mode_executions": 2,
                "logical_admm_lane_steps": 8 * ADMM_STEPS * 2,
                "estimated_clean_wall_minutes": [3, 8],
                "timing_use_allowed": False,
                "reason": (
                    "The candidate shadows every parallel Clarabel result with "
                    "an unchanged sequential solve and emits every-step traces; "
                    "its wall time is an exactness cost, not performance data."
                ),
            },
            "timing_only_after_phase_1_exact": {
                "candidate_sequential_clarabel_shadow": False,
                "candidate_per_step_trace": False,
                "baseline": (
                    "same single-GPU/CPU Slurm allocation using the current "
                    "production isolated concurrent workers in an ABA bracket; "
                    "never the serial scalar oracle"
                ),
                "candidate_output_authority": (
                    "raw-byte scientific tree from the passing shadowed phase 1"
                ),
            },
            "phase_2_after_phase_1_exact": {
                "unique_inputs": 24,
                "coverage": "2 canonical lanes for each of 12 official NCs",
                "mode_executions": 2,
                "logical_admm_lane_steps": 24 * ADMM_STEPS * 2,
                "estimated_clean_wall_minutes": [6, 15],
            },
            "fault_gate": {
                "unique_inputs": 2,
                "target_nc": 16,
                "fault_stages": list(FAULT_STAGES[1:]),
                "steps_per_mode": ADMM_STEPS,
                "estimated_additional_wall_minutes": [5, 12],
            },
            "promotion_requires": (
                "phase 1, all-NC phase 2, and every injected rollback mode all "
                "byte exact before any timing-only expansion"
            ),
        },
        "source_contract": source_contract,
        "evidence": {
            name: {"path": str(path), "sha256": _file_sha256(path)}
            for name, path in EVIDENCE.items()
        },
    }
    report["static_contract_passed"] = all(
        item["passed"] for item in source_contract.values()
    )
    return report


def _raw_leaf(value: Any) -> dict:
    """Return a strict dtype/shape/raw-byte fingerprint for one state leaf."""

    import numpy as np

    try:
        import torch
    except ImportError:  # pragma: no cover - runtime gate requires torch.
        torch = None
    if torch is not None and isinstance(value, torch.Tensor):
        array = value.detach().cpu().numpy()
        kind = "torch"
    else:
        array = np.asarray(value)
        kind = "numpy"
    contiguous = np.ascontiguousarray(array)
    return {
        "kind": kind,
        "dtype": str(contiguous.dtype),
        "shape": list(contiguous.shape),
        "sha256": _sha256_bytes(contiguous.tobytes(order="C")),
    }


class _TraceBook:
    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self._rows: dict[tuple[int, int, str], dict] = {}

    def add(self, lane: int, admm_step: int, phase: str, **fields: Any) -> None:
        if not self.enabled:
            return
        key = (int(lane), int(admm_step), str(phase))
        if key in self._rows:
            raise RuntimeError(f"Duplicate trace key: {key}")
        self._rows[key] = {
            name: _raw_leaf(value) for name, value in sorted(fields.items())
        }

    def payload(self) -> list[dict]:
        return [
            {
                "lane": lane,
                "iteration": iteration,
                "phase": phase,
                "fields": self._rows[(lane, iteration, phase)],
            }
            for lane, iteration, phase in sorted(self._rows)
        ]

    def merge(self, other: "_TraceBook") -> None:
        if not self.enabled:
            return
        if not other.enabled:
            raise RuntimeError("Cannot merge a disabled trace into an enabled trace")
        overlap = set(self._rows).intersection(other._rows)
        if overlap:
            raise RuntimeError(f"Trace transaction has duplicate keys: {overlap}")
        self._rows.update(other._rows)


class _ExactUnrolledWideGraspMatrix:
    """Factory wrapper kept import-light for the static-audit command."""

    @staticmethod
    def build(width: int):
        import torch

        from dexonomy.qp.qp_cuda_graph_prototype import GraspMatrixModule

        class Module(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.width = int(width)
                self.single = GraspMatrixModule()

            def forward(self, position, normal, gravity_center):
                if position.shape[0] != self.width:
                    raise ValueError(
                        f"Expected fixed width {self.width}, got {position.shape[0]}"
                    )
                # Deliberate capture-time unroll: no cross-lane reduction and
                # exactly the original rank/reduction dimensions in every lane.
                return torch.stack(
                    [
                        self.single(
                            position[index],
                            normal[index],
                            gravity_center[index],
                        )
                        for index in range(self.width)
                    ]
                )

        return Module()


def _make_exact_wide_graphs(width: int, nc: int, device):
    import torch

    from dexonomy.qp.qp_batch_residual_oracle import (
        ExactUnrolledBatchedResidual,
    )

    preprocess = _ExactUnrolledWideGraspMatrix.build(width).to(device)
    residual = ExactUnrolledBatchedResidual(width).to(device)
    position = torch.zeros(
        (width, nc, 3), dtype=torch.float64, device=device, requires_grad=True
    )
    normal = torch.zeros((width, nc, 3), dtype=torch.float64, device=device)
    normal[..., 0] = 1.0
    normal.requires_grad_(True)
    center = torch.zeros((width, 3), dtype=torch.float32, device=device)
    grasp = torch.zeros(
        (width, nc, 6, 6),
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    solution = torch.zeros(
        (width, nc, 6), dtype=torch.float32, device=device
    )
    e_matrix = torch.zeros((nc, 6, 6), dtype=torch.float32, device=device)
    gravity = torch.zeros((width, 6), dtype=torch.float32, device=device)
    graph_preprocess = torch.cuda.make_graphed_callables(
        preprocess, (position, normal, center), num_warmup_iters=3
    )
    graph_residual = torch.cuda.make_graphed_callables(
        residual, (grasp, solution, e_matrix, gravity), num_warmup_iters=3
    )
    return graph_preprocess, graph_residual


@dataclass(frozen=True)
class _WideOutcome:
    losses: tuple[Any, ...]
    solutions: tuple[Any, ...]
    grasp_batch: Any


class _PersistentNcOwner:
    """One-process/device cache for an exact fixed-width QP/Warp wave."""

    def __init__(
        self,
        *,
        width: int,
        device,
        cpu_workers: int,
        sequential_clarabel_shadow: bool,
        fault_stage: str,
        fault_step: int,
    ) -> None:
        import torch

        if width < 2:
            raise ValueError("The NC-wide gate requires width >= 2")
        if cpu_workers < 1:
            raise ValueError("cpu_workers must be positive")
        if fault_stage not in FAULT_STAGES:
            raise ValueError(f"Unknown fault stage: {fault_stage}")
        self.width = int(width)
        self.device = torch.device(device)
        self.cpu_workers = min(int(cpu_workers), self.width)
        self.sequential_clarabel_shadow = bool(sequential_clarabel_shadow)
        self.fault_stage = str(fault_stage)
        self.fault_step = int(fault_step)
        self.fault_used = False
        self.graphs: dict[int, tuple[Any, Any]] = {}
        self.pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.cpu_workers,
            thread_name_prefix="clarabel-owner-lane",
        )
        self.diagnostics = {
            "wide_wave_attempt_count": 0,
            "wide_wave_commit_count": 0,
            "wide_wave_rollback_count": 0,
            "ordered_scalar_fallback_lane_count": 0,
            "parallel_clarabel_call_count": 0,
            "sequential_shadow_call_count": 0,
            "graph_capture_by_nc": Counter(),
            "fault_stage": self.fault_stage,
            "fault_step": self.fault_step,
            "fault_used": False,
        }

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)

    def _inject(self, stage: str, step: int) -> None:
        if (
            not self.fault_used
            and self.fault_stage == stage
            and int(step) == self.fault_step
        ):
            self.fault_used = True
            self.diagnostics["fault_used"] = True
            raise RuntimeError(f"Injected persistent-owner fault: {stage}")

    def _graph_pair(self, nc: int):
        pair = self.graphs.get(int(nc))
        if pair is None:
            pair = _make_exact_wide_graphs(
                self.width, int(nc), self.device
            )
            self.graphs[int(nc)] = pair
            self.diagnostics["graph_capture_by_nc"][int(nc)] += 1
        return pair

    @staticmethod
    def _solve_one(solver, grasp, gravity):
        from dexonomy.qp.qp_batch2_exact import _solve_cpu_one

        return _solve_cpu_one(solver, grasp, gravity)

    def solve_qp_wave(self, contexts: tuple[Any, ...], step: int) -> _WideOutcome:
        import numpy as np
        import torch

        if len(contexts) != self.width:
            raise ValueError(
                f"Expected {self.width} contexts, got {len(contexts)}"
            )
        states = tuple(context.state for context in contexts)
        nc_values = {int(state.nc) for state in states}
        if len(nc_values) != 1:
            raise ValueError(f"NC-wide wave crossed buckets: {sorted(nc_values)}")
        nc = next(iter(nc_values))
        for state in states:
            state.qpsolver.set_num_contact(nc)
        if not all(
            np.array_equal(states[0].qpsolver.E_matrix, state.qpsolver.E_matrix)
            for state in states[1:]
        ):
            raise RuntimeError("Same-NC solvers produced different E matrices")

        centers = torch.stack(
            [
                torch.from_numpy(np.asarray(state.grasp_data["ext_center"])).to(
                    dtype=torch.float32, device=self.device
                )
                for state in states
            ]
        )
        positions = torch.stack([context.projected for context in contexts])
        normals = torch.stack([context.normal for context in contexts])
        preprocess, residual = self._graph_pair(nc)
        self._inject("torch_preprocess", step)
        grasp_batch = preprocess(positions, normals, centers)
        grasp_numpy = grasp_batch.detach().cpu().numpy()
        gravities = tuple(
            np.asarray(state.grasp_data["ext_wrench"]) for state in states
        )

        self._inject("clarabel", step)
        futures = tuple(
            self.pool.submit(
                self._solve_one,
                state.qpsolver,
                grasp_numpy[lane],
                gravities[lane],
            )
            for lane, state in enumerate(states)
        )
        self.diagnostics["parallel_clarabel_call_count"] += self.width
        solutions = []
        for lane, future in enumerate(futures):
            value = future.result()
            if value is None:
                raise RuntimeError(f"Clarabel returned None in lane {lane}")
            solutions.append(np.asarray(value))
        if self.sequential_clarabel_shadow:
            for lane, state in enumerate(states):
                shadow = self._solve_one(
                    state.qpsolver, grasp_numpy[lane], gravities[lane]
                )
                self.diagnostics["sequential_shadow_call_count"] += 1
                if shadow is None or not np.array_equal(
                    solutions[lane], np.asarray(shadow)
                ):
                    raise RuntimeError(
                        f"Parallel Clarabel lane {lane} differs from scalar shadow"
                    )

        solution_batch = torch.from_numpy(
            np.stack([value.reshape(nc, 6) for value in solutions])
        ).to(dtype=torch.float32, device=self.device).detach()
        e_matrix = torch.from_numpy(states[0].qpsolver.E_matrix).to(
            dtype=torch.float32, device=self.device
        )
        gravity_batch = torch.stack(
            [
                torch.from_numpy(gravity).to(
                    dtype=torch.float32, device=self.device
                )
                for gravity in gravities
            ]
        )
        error_batch = residual(
            grasp_batch, solution_batch, e_matrix, gravity_batch
        )
        losses = tuple(
            error_batch[lane] ** 2
            if states[lane].grasp_cfg.square_res
            or str(states[lane].cfg.hand_name) == "shadow"
            else error_batch[lane]
            for lane in range(self.width)
        )
        return _WideOutcome(tuple(losses), tuple(solutions), grasp_batch)


def _trace_projection(trace: _TraceBook, lane: int, step: int, context) -> None:
    trace.add(
        lane,
        step,
        "projection",
        projected=context.projected,
        normal=context.normal,
    )


def _trace_backward(trace: _TraceBook, lane: int, step: int, context) -> None:
    fields = {"cp_grad": context.cp.grad}
    if context.projected.grad is not None:
        fields["projected_grad"] = context.projected.grad
    if context.normal.grad is not None:
        fields["normal_grad"] = context.normal.grad
    trace.add(lane, step, "backward", **fields)


def _trace_object(trace: _TraceBook, lane: int, step: int, state) -> None:
    trace.add(lane, step, "object_commit", cp_o=state.cp_o)


def _trace_hand(trace: _TraceBook, lane: int, step: int, state) -> None:
    values = {
        "cp_o": state.cp_o,
        "cp_h": state.cp_h,
        "lam": state.lam,
        "qpos": state.sim_env.get_hand_qpos(),
        "iteration": [state.iteration],
    }
    if state.prev_diff is not None:
        values["prev_diff"] = state.prev_diff
    trace.add(lane, step, "hand_dual_commit", **values)


def _retain_context_grads(context) -> None:
    context.projected.retain_grad()
    context.normal.retain_grad()


def _scalar_object_step(state, lane: int, step: int, trace: _TraceBook) -> None:
    from dexonomy.op import gen_grasp_admm as grasp

    context = grasp._begin_batch2_object_step(state)
    grasp._project_batch2_object_step(context)
    _retain_context_grads(context)
    _trace_projection(trace, lane, step, context)
    grasp._solve_batch2_context_serially(context)
    if state.terminated:
        raise RuntimeError(
            f"Scalar oracle terminated at lane={lane}, step={step}"
        )
    _trace_backward(trace, lane, step, context)
    _trace_object(trace, lane, step, state)


def _wide_projection(states: tuple[Any, ...], owner: _PersistentNcOwner, step: int):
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
    flat = torch.cat(leaves, dim=0)
    _, _, tri_vert, tri_norm = states[0].mesh_query.query(flat.detach())
    _, projected_flat, normal_flat = grasp.point_to_triangle_simple(
        flat, tri_vert, tri_norm
    )
    projected = projected_flat.reshape(owner.width, nc, 3)
    normal = (-normal_flat).reshape(owner.width, nc, 3)
    contexts = []
    for lane, state in enumerate(states):
        context = grasp._Batch2ObjectContext(
            state=state,
            started=time.perf_counter(),
            cp=leaves[lane],
            tri_vert=None,
            tri_norm=None,
            projected=projected[lane],
            normal=normal[lane],
            previous_cp_o=previous[lane],
        )
        _retain_context_grads(context)
        contexts.append(context)
    # Publish only after every context/view/retain_grad operation succeeds.
    # This leaves the pre-wave state untouched if construction raises.
    for context in contexts:
        context.state.cp_o = context.projected
    return tuple(contexts)


def _wide_object_commit(
    contexts: tuple[Any, ...], owner: _PersistentNcOwner, step: int
) -> None:
    import numpy as np
    import torch

    owner._inject("warp_commit", step)
    updated = []
    with torch.no_grad():
        for context in contexts:
            state = context.state
            if context.cp.grad is None:
                raise RuntimeError("Wide backward did not populate cp.grad")
            context.cp.grad += state.rho * (
                context.cp - state.cp_h - state.lam
            )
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
        flat = torch.cat([value.detach() for value in updated], dim=0)
        closest, _, _, _ = contexts[0].state.mesh_query.query(flat)
        if isinstance(closest, np.ndarray):
            closest = torch.from_numpy(closest).to(device=flat.device)
        closest = closest.reshape(owner.width, contexts[0].state.nc, 3)
        for lane, context in enumerate(contexts):
            context.cp.copy_(closest[lane])
            context.state.cp_o[:] = context.cp


def _solver_snapshots(states: Iterable[Any]):
    import dexonomy.qp.qp_single as qp_single
    from dexonomy.qp.qp_batch2_exact import _snapshot_solver

    return (
        tuple(_snapshot_solver(state.qpsolver) for state in states),
        dict(qp_single._PROCESS_CONSTRAINT_CACHE),
    )


def _restore_wave(states, contexts, snapshots, owner: _PersistentNcOwner) -> None:
    import dexonomy.qp.qp_single as qp_single
    from dexonomy.qp.qp_batch2_exact import _restore_solver
    from dexonomy.qp.qp_cuda_graph_exact import (
        reset_process_exact_cuda_graph_qp_glue_cache,
    )

    solver_states, process_constraints = snapshots
    for state, context, snapshot in zip(states, contexts, solver_states):
        state.cp_o = context.previous_cp_o
        if context.cp is not None:
            context.cp.grad = None
        _restore_solver(state.qpsolver, snapshot)
    qp_single._PROCESS_CONSTRAINT_CACHE.clear()
    qp_single._PROCESS_CONSTRAINT_CACHE.update(process_constraints)
    owner.graphs.pop(int(states[0].nc), None)
    reset_process_exact_cuda_graph_qp_glue_cache()
    for context in contexts:
        context.projected = None
        context.normal = None
        context.cp = None
        context.previous_cp_o = None
    gc.collect()


def _wide_wave(
    states: tuple[Any, ...],
    owner: _PersistentNcOwner,
    step: int,
    trace: _TraceBook,
) -> None:
    import torch

    owner.diagnostics["wide_wave_attempt_count"] += 1
    snapshots = _solver_snapshots(states)
    contexts = ()
    attempt_trace = _TraceBook(enabled=trace.enabled)
    try:
        contexts = _wide_projection(states, owner, step)
        for lane, context in enumerate(contexts):
            _trace_projection(attempt_trace, lane, step, context)
        outcome = owner.solve_qp_wave(contexts, step)
        owner._inject("backward", step)
        torch.autograd.backward(outcome.losses)
        _wide_object_commit(contexts, owner, step)
        for lane, (context, state) in enumerate(zip(contexts, states)):
            # The scalar helper returns only after _finish_batch2_object_step,
            # which has added the ADMM/projection terms to cp.grad.  Record the
            # wide lane at the same boundary, not immediately after QP backward.
            _trace_backward(attempt_trace, lane, step, context)
            _trace_object(attempt_trace, lane, step, state)
        trace.merge(attempt_trace)
        owner.diagnostics["wide_wave_commit_count"] += 1
    except Exception:
        owner.diagnostics["wide_wave_rollback_count"] += 1
        if not contexts:
            # Projection failed before it published state.cp_o; no tensor or
            # solver state has committed, so ordered scalar retry is sufficient.
            pass
        else:
            _restore_wave(states, contexts, snapshots, owner)
        for lane, state in enumerate(states):
            _scalar_object_step(state, lane, step, trace)
            owner.diagnostics["ordered_scalar_fallback_lane_count"] += 1


def _assert_state_contract(states: tuple[Any, ...], width: int, nc: int) -> None:
    if len(states) != width:
        raise RuntimeError(f"Expected {width} states, got {len(states)}")
    paths = [state.input_path for state in states]
    if len(paths) != len(set(paths)):
        raise RuntimeError("Persistent owner refuses duplicate input records")
    if {int(state.nc) for state in states} != {int(nc)}:
        raise RuntimeError("Selected records do not share the requested NC")
    signatures = {
        (
            str(state.cfg.hand_name),
            int(state.grasp_cfg.step),
            int(state.grasp_cfg.step_obj),
            int(state.grasp_cfg.step_hand),
            int(state.grasp_cfg.substep),
            float(state.grasp_cfg.rho_admm),
            float(state.grasp_cfg.lr_obj),
            bool(state.grasp_cfg.square_res),
            bool(state.grasp_cfg.fix_hand_local_cp),
            state.qpsolver.backend,
            state.qpsolver.runtime_backend,
        )
        for state in states
    }
    expected = (
        "sharpa",
        ADMM_STEPS,
        1,
        1,
        10,
        1e3,
        2e-4,
        True,
        False,
        "clarabel_cpu",
        "exact_cache",
    )
    if signatures != {expected}:
        raise RuntimeError(f"State semantics differ from gate contract: {signatures}")


def _normal_uuid(value: str) -> str:
    return str(value).lower().removeprefix("gpu-").replace("-", "")


def _gpu_uuid(expected_uuid: str) -> str:
    completed = subprocess.run(
        [
            "nvidia-smi",
            f"--id={expected_uuid}",
            "--query-gpu=uuid",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    rows = [row.strip() for row in completed.stdout.splitlines() if row.strip()]
    if len(rows) != 1:
        raise RuntimeError(f"Expected exactly one UUID-scoped GPU, observed {rows}")
    return rows[0]


def _assert_current_torch_uuid(expected_uuid: str) -> str:
    import torch

    actual = f"GPU-{torch.cuda.get_device_properties(torch.cuda.current_device()).uuid}"
    if _normal_uuid(actual) != _normal_uuid(expected_uuid):
        raise RuntimeError(
            f"Torch CUDA client UUID mismatch: expected {expected_uuid}, got {actual}"
        )
    return actual


def _uuid_checked_production_worker(chunk):
    """Current production worker with only a fail-closed CUDA UUID preflight."""

    from dexonomy.op import gen_grasp_admm as grasp

    expected = os.environ["DEXONOMY_OWNER_EXPECTED_GPU_UUID"]
    if not chunk.params:
        raise RuntimeError("Production timing chunk is empty")
    grasp._ensure_isolated_grasp_worker(chunk.params[0])
    _assert_current_torch_uuid(expected)
    return grasp._isolated_scene_chunk_worker(chunk)


class _GpuSampler:
    """UUID-scoped telemetry for a later timing run; never used by static audit."""

    def __init__(self, uuid: str, interval_seconds: float = 0.25) -> None:
        self.uuid = str(uuid)
        self.interval_seconds = float(interval_seconds)
        self.samples: list[dict[str, float]] = []
        self.errors: list[str] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        completed = subprocess.run(
            [
                "nvidia-smi",
                f"--id={self.uuid}",
                "--query-gpu=utilization.gpu,power.draw,memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        rows = [row for row in completed.stdout.splitlines() if row.strip()]
        if len(rows) != 1:
            raise RuntimeError(f"UUID telemetry returned {len(rows)} rows")
        values = [float(item.strip()) for item in rows[0].split(",")]
        if len(values) != 3:
            raise RuntimeError(f"Malformed nvidia-smi telemetry row: {rows[0]}")
        self.samples.append(
            {
                "gpu_util_percent": values[0],
                "power_watts": values[1],
                "memory_used_mib": values[2],
            }
        )

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._sample()
            except BaseException as error:
                self.errors.append(f"{type(error).__name__}: {error}")
            self._stop.wait(self.interval_seconds)

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._loop,
            name="persistent-owner-gpu-sampler",
            daemon=True,
        )
        self._thread.start()

    def finish(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        summary = {
            "expected_uuid": self.uuid,
            "sample_interval_seconds": self.interval_seconds,
            "sample_count": len(self.samples),
            "errors": self.errors[:20],
        }
        for field in ("gpu_util_percent", "power_watts", "memory_used_mib"):
            values = [item[field] for item in self.samples]
            summary[field] = {
                "min": min(values) if values else None,
                "mean": statistics.fmean(values) if values else None,
                "median": statistics.median(values) if values else None,
                "max": max(values) if values else None,
            }
        return summary


def _child_run(spec_path: Path) -> dict:
    import multiprocessing as mp

    from omegaconf import OmegaConf

    from dexonomy.op import gen_grasp_admm as grasp

    spec = _load_json(spec_path)
    mps_pipe = os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
    if not mps_pipe or not Path(mps_pipe).is_dir():
        raise RuntimeError(
            "Persistent-owner gate requires an active allocation-local MPS pipe"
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
    if any(value != "1" for value in thread_env.values()):
        raise RuntimeError(
            f"Every native CPU thread count must be pinned to 1: {thread_env}"
        )
    expected_uuid = spec["expected_gpu_uuid"]
    observed_uuid = _gpu_uuid(expected_uuid)
    if _normal_uuid(observed_uuid) != _normal_uuid(expected_uuid):
        raise RuntimeError(
            f"GPU UUID mismatch: expected {expected_uuid}, got {observed_uuid}"
        )
    mode = str(spec["mode"])
    width = int(spec["width"])
    nc = int(spec["nc"])
    gpu = int(spec["gpu"])
    config = OmegaConf.create(spec["config"])
    trace = _TraceBook(enabled=bool(spec.get("trace_enabled", True)))
    owner = None
    states = ()
    started = time.perf_counter()

    if mode == "production":
        mp.set_start_method("spawn", force=True)
        os.environ["DEXONOMY_OWNER_EXPECTED_GPU_UUID"] = expected_uuid
        chunks = tuple(
            grasp.SceneTaskChunk(
                tuple(spec["scene_key"]),
                lane,
                ((path, spec["config"], gpu),),
            )
            for lane, path in enumerate(spec["input_paths"])
        )
        # Benchmark-only split: all width current-production workers become
        # active, but their worker body, independent CUDA contexts, Warp/Torch/
        # Clarabel stack and output commits are completely unchanged.
        results = grasp._run_scene_local_gpu_pools(
            iter(((chunks,),)),
            (gpu,),
            width,
            stall_timeout_seconds=1800.0,
            worker_fn=_uuid_checked_production_worker,
        )
        wall = time.perf_counter() - started
        from tools.check_grasp_scene_local_64_ab_exact import (
            _aggregate_worker_metrics,
        )

        production_metrics = _aggregate_worker_metrics(
            Path(spec["output_root"]) / "runtime_metrics"
        )
        production_counts = production_metrics["counts"]
        completed_iterations = [ADMM_STEPS] * len(results)
        all_100_steps = (
            len(results) == width
            and int(production_counts.get("qp_call_count", 0))
            == width * ADMM_STEPS
        )
        no_termination = int(production_counts.get("terminated_count", 0)) == 0
    else:
        grasp.init_worker(gpu, True)
        observed_uuid = _assert_current_torch_uuid(expected_uuid)
        states = tuple(
            grasp._prepare_batch2_grasp_state((path, config, gpu))
            for path in spec["input_paths"]
        )
        _assert_state_contract(states, width, nc)
        try:
            if mode == "candidate":
                owner = _PersistentNcOwner(
                    width=width,
                    device=states[0].device,
                    cpu_workers=int(spec["cpu_solver_workers"]),
                    sequential_clarabel_shadow=bool(
                        spec["sequential_clarabel_shadow"]
                    ),
                    fault_stage=spec["fault_stage"],
                    fault_step=int(spec["fault_step"]),
                )
            elif mode != "scalar":
                raise ValueError(f"Unknown child mode: {mode}")
            for step in range(ADMM_STEPS):
                if mode == "scalar":
                    for lane, state in enumerate(states):
                        _scalar_object_step(state, lane, step, trace)
                        grasp._advance_batch2_hand_dual(state)
                        _trace_hand(trace, lane, step, state)
                else:
                    _wide_wave(states, owner, step, trace)
                    for lane, state in enumerate(states):
                        if state.terminated:
                            raise RuntimeError(
                                f"Candidate terminated at lane={lane}, step={step}"
                            )
                        grasp._advance_batch2_hand_dual(state)
                        _trace_hand(trace, lane, step, state)
            if any(
                state.terminated or state.iteration != ADMM_STEPS
                for state in states
            ):
                raise RuntimeError("A state did not complete exactly 100 ADMM steps")
            results = [
                grasp._finalize_batch2_grasp_state(state) for state in states
            ]
        finally:
            wall = time.perf_counter() - started
            if owner is not None:
                owner.close()
        completed_iterations = [state.iteration for state in states]
        all_100_steps = all(state.iteration == ADMM_STEPS for state in states)
        no_termination = not any(state.terminated for state in states)

    trace_payload = trace.payload()
    trace_path = Path(spec["output_root"]) / "owner_trace.json"
    _atomic_json(trace_path, trace_payload)
    result = {
        "mode": mode,
        "wall_seconds_inside_child": wall,
        "trace_enabled": trace.enabled,
        "input_count": len(spec["input_paths"]),
        "result_count": len(results),
        "result_paths": results,
        "completed_iterations": completed_iterations,
        "all_100_steps": all_100_steps,
        "no_termination": no_termination,
        "trace": {
            "path": str(trace_path),
            "row_count": len(trace_payload),
            "sha256": _file_sha256(trace_path),
        },
        "owner": None
        if owner is None
        else {
            **owner.diagnostics,
            "graph_capture_by_nc": {
                str(key): int(value)
                for key, value in sorted(
                    owner.diagnostics["graph_capture_by_nc"].items()
                )
            },
        },
        "gpu_uuid": observed_uuid,
        "production_metrics": (
            production_metrics if mode == "production" else None
        ),
        "mps_pipe": mps_pipe,
        "native_thread_environment": thread_env,
    }
    _atomic_json(Path(spec["output_root"]) / "child_report.json", result)
    return result


def _snapshot_files(root: Path, pattern: str = "**/*") -> dict[str, str]:
    if not root.exists():
        return {}
    return {
        path.relative_to(root).as_posix(): _file_sha256(path)
        for path in sorted(root.glob(pattern))
        if path.is_file()
    }


def _select_same_nc(input_root: Path, nc: int, width: int):
    import numpy as np

    from dexonomy.op.gen_grasp_admm import (
        _grasp_record_contact_count,
        _iter_normal_scene_units,
    )

    for unit in _iter_normal_scene_units(
        str(input_root.resolve()),
        max_templates=128,
        max_records_per_scene=4096,
    ):
        selected = []
        for source in unit.input_sources:
            path = Path(source)
            with path.open("rb") as stream:
                record = np.load(stream, allow_pickle=True).item()
            if int(_grasp_record_contact_count(record)) == int(nc):
                selected.append(str(path.resolve()))
                if len(selected) == width:
                    return tuple(unit.scene_key), tuple(selected)
    raise RuntimeError(f"No scene has {width} canonical NC={nc} records")


def _scientific_manifest(root: Path) -> dict:
    result = {}
    for subdir in ("grasp_data", "debug"):
        base = root / subdir
        for path in sorted(base.rglob("*")) if base.exists() else ():
            if path.is_file():
                result[f"{subdir}/{path.relative_to(base).as_posix()}"] = (
                    _file_sha256(path)
                )
    return result


def _run_child(spec_path: Path) -> dict:
    started = time.perf_counter()
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "child", str(spec_path)],
        cwd=str(REPOSITORY),
        text=True,
        capture_output=True,
        check=False,
    )
    outer_wall = time.perf_counter() - started
    if completed.returncode:
        raise RuntimeError(
            f"Child failed ({spec_path}):\nSTDOUT:\n{completed.stdout}\n"
            f"STDERR:\n{completed.stderr}"
        )
    report = _load_json(
        Path(_load_json(spec_path)["output_root"]) / "child_report.json"
    )
    report["wall_seconds_subprocess"] = outer_wall
    return report


def _run_gate(args: argparse.Namespace) -> dict:
    from tools.check_grasp_scene_worker_330_exact import _scene_config_dict

    input_root = args.input_root.resolve()
    profile = args.profile_config.resolve()
    artifact = args.artifact_root.resolve()
    if artifact.exists():
        raise FileExistsError(f"Refusing to overwrite artifact root: {artifact}")
    if not input_root.is_dir() or not profile.is_file():
        raise FileNotFoundError("Input root or profile config is missing")
    if args.nc not in OFFICIAL_NC:
        raise ValueError(f"NC must be one of {OFFICIAL_NC}")
    if args.width < 2:
        raise ValueError("Width must be at least two")
    artifact.mkdir(parents=True)
    scene_key, input_paths = _select_same_nc(
        input_root, args.nc, args.width
    )
    selected_before = {path: _file_sha256(Path(path)) for path in input_paths}
    templates = REPOSITORY / "assets/hand/sharpa/init_tmpl"
    template_before = _snapshot_files(templates, "*.npy")
    production_before = {str(path): _file_sha256(path) for path in PRODUCTION_DEPENDENCIES}
    if len(template_before) != 33:
        raise RuntimeError(
            f"Expected original 33 Sharpa templates, found {len(template_before)}"
        )

    mode_reports = {}
    for mode in ("scalar", "candidate"):
        output_root = artifact / mode
        output_root.mkdir()
        config = _scene_config_dict(profile, input_root, output_root, args.gpu)
        config["strict_worker_errors"] = True
        config["legacy_api"] = False
        config["hand_name"] = "sharpa"
        config["tmpl_upd_mode"] = "hybrid"
        grasp = config["op"]["grasp"]
        grasp.update(
            {
                "device": "cuda",
                "mesh_query_backend": "warp_raw",
                "mujoco_model_backend": "scene_cache",
                "mujoco_model_cache_size": max(args.width, 1),
                "qp_backend": "clarabel_cpu",
                "runtime_backend": "exact_cache",
                "step": ADMM_STEPS,
                "step_obj": 1,
                "step_hand": 1,
                "substep": 10,
                "rho_admm": 1e3,
                "lr_obj": 2e-4,
                "square_res": True,
                "fix_hand_local_cp": False,
                "opt_miu_coef": [0.1, 0.0],
                "runtime_metrics_dir": str(output_root / "runtime_metrics"),
            }
        )
        spec = {
            "mode": mode,
            "input_paths": list(input_paths),
            "output_root": str(output_root),
            "config": config,
            "gpu": int(args.gpu),
            "expected_gpu_uuid": args.expected_gpu_uuid,
            "width": int(args.width),
            "nc": int(args.nc),
            "cpu_solver_workers": int(args.cpu_solver_workers),
            "sequential_clarabel_shadow": True,
            "trace_enabled": True,
            "fault_stage": args.fault_stage if mode == "candidate" else "none",
            "fault_step": int(args.fault_step),
        }
        spec_path = artifact / f"{mode}_spec.json"
        _atomic_json(spec_path, spec)
        mode_reports[mode] = _run_child(spec_path)
        selected_now = {path: _file_sha256(Path(path)) for path in input_paths}
        templates_now = _snapshot_files(templates, "*.npy")
        production_now = {
            str(path): _file_sha256(path) for path in PRODUCTION_DEPENDENCIES
        }
        if selected_now != selected_before:
            raise RuntimeError("Selected input bytes changed during gate")
        if templates_now != template_before:
            raise RuntimeError("Original Sharpa templates changed during gate")
        if production_now != production_before:
            raise RuntimeError("Production source changed during gate")

    scalar_trace = _load_json_list(artifact / "scalar/owner_trace.json")
    candidate_trace = _load_json_list(artifact / "candidate/owner_trace.json")
    scalar_files = _scientific_manifest(artifact / "scalar")
    candidate_files = _scientific_manifest(artifact / "candidate")
    trace_exact = scalar_trace == candidate_trace
    outputs_exact = scalar_files == candidate_files
    candidate_owner = mode_reports["candidate"]["owner"]
    rollback_expected = args.fault_stage != "none"
    rollback_gate = (
        candidate_owner["wide_wave_rollback_count"] == (1 if rollback_expected else 0)
        and candidate_owner["fault_used"] == rollback_expected
        and candidate_owner["ordered_scalar_fallback_lane_count"]
        == (args.width if rollback_expected else 0)
    )
    # The ordinary phase-1 gate must prove that the candidate actually ran
    # the intended exact path. In particular, every parallel Clarabel call is
    # deliberately repeated by the sequential shadow. That makes this run an
    # exactness proof only; none of its wall fields can authorize a speed claim.
    phase1_fast_exact_contract = rollback_expected or all(
        (
            candidate_owner["wide_wave_attempt_count"] == ADMM_STEPS,
            candidate_owner["wide_wave_commit_count"] == ADMM_STEPS,
            candidate_owner["wide_wave_rollback_count"] == 0,
            candidate_owner["ordered_scalar_fallback_lane_count"] == 0,
            candidate_owner["parallel_clarabel_call_count"]
            == args.width * ADMM_STEPS,
            candidate_owner["sequential_shadow_call_count"]
            == args.width * ADMM_STEPS,
            candidate_owner["graph_capture_by_nc"] == {str(args.nc): 1},
        )
    )
    exact = all(
        (
            trace_exact,
            outputs_exact,
            mode_reports["scalar"]["all_100_steps"],
            mode_reports["candidate"]["all_100_steps"],
            mode_reports["scalar"]["no_termination"],
            mode_reports["candidate"]["no_termination"],
            rollback_gate,
            phase1_fast_exact_contract,
        )
    )
    report = {
        "schema": "dexonomy-persistent-owner-exact-gate-v1",
        "passed": exact,
        "performance_claim_allowed": False,
        "timing_contract": {
            "candidate_sequential_clarabel_shadow_enabled": True,
            "candidate_sequential_shadow_expected_call_count": (
                args.width * ADMM_STEPS
                if args.fault_stage == "none"
                else None
            ),
            "candidate_per_step_trace_enabled": True,
            "wall_fields_are_performance_measurements": False,
            "warning": (
                "The candidate repeats Clarabel sequentially after the parallel "
                "solve and emits full raw traces. Run the separate timing mode "
                "only after this exactness gate passes."
            ),
        },
        "artifact_root": str(artifact),
        "gate_source_sha256": _file_sha256(Path(__file__).resolve()),
        "scope": {
            "scene_key": list(scene_key),
            "nc": args.nc,
            "width": args.width,
            "admm_steps": ADMM_STEPS,
            "early_stop_allowed": False,
            "cpu_solver_workers": args.cpu_solver_workers,
            "fault_stage": args.fault_stage,
            "fault_step": args.fault_step,
        },
        "modes": mode_reports,
        "gates": {
            "every_step_raw_trace_exact": trace_exact,
            "all_scientific_files_raw_exact": outputs_exact,
            "whole_wave_rollback_exact": rollback_gate,
            "phase1_fast_exact_path_exercised": phase1_fast_exact_contract,
            "selected_inputs_immutable": {
                "passed": True,
                "sha256": selected_before,
            },
            "original_33_templates_immutable": {
                "passed": True,
                "file_count": len(template_before),
                "snapshot_sha256": _sha256_bytes(
                    json.dumps(template_before, sort_keys=True).encode()
                ),
            },
            "production_dependencies_immutable": {
                "passed": True,
                "sha256": production_before,
            },
        },
        "first_trace_difference": next(
            (
                {"scalar": left, "candidate": right}
                for left, right in zip(scalar_trace, candidate_trace)
                if left != right
            ),
            None,
        ),
        "scientific_file_counts": {
            "scalar": len(scalar_files),
            "candidate": len(candidate_files),
        },
        "decision": (
            "eligible_for_clean_timing_gate"
            if exact and args.fault_stage == "none"
            else "fallback_contract_passed"
            if exact
            else "reject_or_debug_first_divergence"
        ),
    }
    _atomic_json(artifact / "report.json", report)
    return report


def _timing_config(profile, input_root, output_root, gpu: int, width: int) -> dict:
    from tools.check_grasp_scene_worker_330_exact import _scene_config_dict

    config = _scene_config_dict(profile, input_root, output_root, gpu)
    config["strict_worker_errors"] = True
    config["legacy_api"] = False
    config["hand_name"] = "sharpa"
    config["tmpl_upd_mode"] = "hybrid"
    config["skip_done"] = False
    config["n_worker"] = int(width)
    grasp = config["op"]["grasp"]
    grasp.update(
        {
            "device": "cuda",
            "gpus": [int(gpu)],
            "process_per_gpu": int(width),
            "worker_pool_mode": "isolated_per_gpu",
            "mesh_task_schedule": "scene_local",
            "mesh_query_backend": "warp_raw",
            "mesh_cache_size": 32,
            "mujoco_model_backend": "scene_cache",
            "mujoco_model_cache_size": max(int(width), 1),
            "qp_backend": "clarabel_cpu",
            "runtime_backend": "exact_cache",
            "step": ADMM_STEPS,
            "step_obj": 1,
            "step_hand": 1,
            "substep": 10,
            "rho_admm": 1e3,
            "lr_obj": 2e-4,
            "square_res": True,
            "fix_hand_local_cp": False,
            "opt_miu_coef": [0.1, 0.0],
            "runtime_metrics_dir": str(output_root / "runtime_metrics"),
        }
    )
    return config


def _run_timing_gate(args: argparse.Namespace) -> dict:
    """Time only after an exact gate, with production-concurrent ABA baseline."""

    exact_root = args.exact_artifact_root.resolve()
    exact_report_path = exact_root / "report.json"
    exact = _load_json(exact_report_path)
    current_source_sha = _file_sha256(Path(__file__).resolve())
    if not exact.get("passed"):
        raise RuntimeError("Timing requires a passing exactness report")
    if exact.get("gate_source_sha256") != current_source_sha:
        raise RuntimeError(
            "Gate source changed since exactness proof; rerun exactness first"
        )
    exact_scope = exact["scope"]
    if exact_scope["fault_stage"] != "none":
        raise RuntimeError("Fault-injection output cannot authorize timing")
    if int(exact_scope["nc"]) != args.nc or int(exact_scope["width"]) != args.width:
        raise RuntimeError("Timing NC/width differs from the exactness proof")

    input_root = args.input_root.resolve()
    profile = args.profile_config.resolve()
    artifact = args.artifact_root.resolve()
    if artifact.exists():
        raise FileExistsError(f"Refusing to overwrite artifact root: {artifact}")
    if not input_root.is_dir() or not profile.is_file():
        raise FileNotFoundError("Input root or profile config is missing")
    allocated_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "0") or 0)
    required_cpus = max(int(args.width), int(args.cpu_solver_workers))
    if allocated_cpus < required_cpus:
        raise RuntimeError(
            f"Timing needs at least {required_cpus} CPUs, got {allocated_cpus}"
        )
    artifact.mkdir(parents=True)
    scene_key, input_paths = _select_same_nc(input_root, args.nc, args.width)
    selected_before = {path: _file_sha256(Path(path)) for path in input_paths}
    exact_selected = exact["gates"]["selected_inputs_immutable"]["sha256"]
    if selected_before != exact_selected:
        raise RuntimeError("Timing selected inputs differ from exactness inputs")

    templates = REPOSITORY / "assets/hand/sharpa/init_tmpl"
    template_before = _snapshot_files(templates, "*.npy")
    production_before = {
        str(path): _file_sha256(path) for path in PRODUCTION_DEPENDENCIES
    }
    exact_production = exact["gates"]["production_dependencies_immutable"][
        "sha256"
    ]
    if production_before != exact_production:
        raise RuntimeError("Production dependencies differ from exactness proof")
    if len(template_before) != 33:
        raise RuntimeError("Original Sharpa template inventory is not 33")
    exact_scalar_files = _scientific_manifest(exact_root / "scalar")
    exact_candidate_files = _scientific_manifest(exact_root / "candidate")
    if exact_scalar_files != exact_candidate_files:
        raise RuntimeError("Exactness artifact scientific trees are not identical")

    mode_reports = {}
    mode_order = ("production_before", "owner", "production_after")
    for label in mode_order:
        output_root = artifact / label
        output_root.mkdir()
        config = _timing_config(
            profile, input_root, output_root, args.gpu, args.width
        )
        child_mode = "candidate" if label == "owner" else "production"
        spec = {
            "mode": child_mode,
            "scene_key": list(scene_key),
            "input_paths": list(input_paths),
            "output_root": str(output_root),
            "config": config,
            "gpu": int(args.gpu),
            "expected_gpu_uuid": args.expected_gpu_uuid,
            "width": int(args.width),
            "nc": int(args.nc),
            "cpu_solver_workers": int(args.cpu_solver_workers),
            # Timing is authorized only after the shadowed exact gate.  A
            # sequential shadow here would double Clarabel work and invalidate
            # the measurement.
            "sequential_clarabel_shadow": False,
            "trace_enabled": False,
            "fault_stage": "none",
            "fault_step": -1,
        }
        spec_path = artifact / f"{label}_spec.json"
        _atomic_json(spec_path, spec)
        sampler = _GpuSampler(args.expected_gpu_uuid)
        sampler.start()
        try:
            child = _run_child(spec_path)
        finally:
            telemetry = sampler.finish()
        observed_files = _scientific_manifest(output_root)
        reference_files = (
            exact_candidate_files if label == "owner" else exact_scalar_files
        )
        mode_reports[label] = {
            **child,
            "gpu_telemetry": telemetry,
            "exact_reference_file_count": len(reference_files),
            "scientific_file_count": len(observed_files),
            "scientific_output_exact_to_shadowed_gate": (
                observed_files == reference_files
            ),
        }
        if not mode_reports[label][
            "scientific_output_exact_to_shadowed_gate"
        ]:
            raise RuntimeError(f"{label} output differs from exactness artifact")
        if not child["all_100_steps"] or not child["no_termination"]:
            raise RuntimeError(f"{label} did not complete all 100 ADMM steps")
        if telemetry["errors"] or telemetry["sample_count"] < 1:
            raise RuntimeError(f"{label} GPU telemetry failed: {telemetry}")
        if {path: _file_sha256(Path(path)) for path in input_paths} != selected_before:
            raise RuntimeError("Selected inputs changed during timing")
        if _snapshot_files(templates, "*.npy") != template_before:
            raise RuntimeError("Original 33 templates changed during timing")
        if {
            str(path): _file_sha256(path) for path in PRODUCTION_DEPENDENCIES
        } != production_before:
            raise RuntimeError("Production dependencies changed during timing")

    owner = mode_reports["owner"]
    owner_diag = owner["owner"]
    owner_contract = all(
        (
            owner["trace_enabled"] is False,
            owner_diag["sequential_shadow_call_count"] == 0,
            owner_diag["wide_wave_attempt_count"] == ADMM_STEPS,
            owner_diag["wide_wave_commit_count"] == ADMM_STEPS,
            owner_diag["wide_wave_rollback_count"] == 0,
            owner_diag["ordered_scalar_fallback_lane_count"] == 0,
            owner_diag["parallel_clarabel_call_count"]
            == args.width * ADMM_STEPS,
            owner_diag["graph_capture_by_nc"] == {str(args.nc): 1},
        )
    )
    if not owner_contract:
        raise RuntimeError("Timing owner did not exercise the authorized fast path")

    baseline_walls = [
        float(mode_reports[label]["wall_seconds_subprocess"])
        for label in ("production_before", "production_after")
    ]
    owner_wall = float(owner["wall_seconds_subprocess"])
    baseline_mean = statistics.fmean(baseline_walls)
    baseline_spread = (
        max(baseline_walls) - min(baseline_walls)
    ) / baseline_mean
    conservative_speedup = min(baseline_walls) / owner_wall
    bracket_stable = baseline_spread <= 0.10
    passed = all(
        item["scientific_output_exact_to_shadowed_gate"]
        and item["all_100_steps"]
        and item["no_termination"]
        for item in mode_reports.values()
    ) and owner_contract
    report = {
        "schema": "dexonomy-persistent-owner-timing-gate-v1",
        "passed": passed,
        "artifact_root": str(artifact),
        "gate_source_sha256": current_source_sha,
        "exactness_authority": {
            "report": str(exact_report_path),
            "sha256": _file_sha256(exact_report_path),
        },
        "scope": {
            "scene_key": list(scene_key),
            "nc": args.nc,
            "width": args.width,
            "admm_steps": ADMM_STEPS,
            "allocated_cpus": allocated_cpus,
            "allocated_gpus": 1,
            "gpu_uuid": args.expected_gpu_uuid,
            "mps_v4_required": True,
            "owner_cpu_solver_workers": args.cpu_solver_workers,
            "production_outer_workers": args.width,
            "mode_order": list(mode_order),
        },
        "timing_contract": {
            "candidate_sequential_shadow_enabled": False,
            "candidate_per_step_trace_enabled": False,
            "baseline": (
                "same Slurm CPU/GPU allocation, current production isolated "
                "concurrent workers; not the serial scalar oracle"
            ),
            "wall_field": "wall_seconds_subprocess",
            "includes_python_process_startup": True,
            "warning": (
                "This width-8 short gate measures context/startup plus one NC "
                "wave. It is not a full-epoch speedup claim."
            ),
        },
        "modes": mode_reports,
        "performance": {
            "production_wall_seconds": baseline_walls,
            "production_mean_wall_seconds": baseline_mean,
            "production_relative_spread": baseline_spread,
            "production_bracket_stable_at_10_percent": bracket_stable,
            "owner_wall_seconds": owner_wall,
            "owner_speedup_vs_faster_production_bracket": conservative_speedup,
        },
        "gates": {
            "owner_fast_path_exercised": owner_contract,
            "all_outputs_exact_to_shadowed_gate": True,
            "all_100_steps_no_termination": True,
            "selected_inputs_immutable": True,
            "original_33_templates_immutable": True,
            "production_dependencies_immutable": True,
        },
        "decision": (
            "timing_profitable_on_short_nc16_gate"
            if passed and bracket_stable and conservative_speedup > 1.0
            else "timing_inconclusive_unstable_bracket"
            if passed and not bracket_stable
            else "timing_not_profitable_on_short_nc16_gate"
            if passed
            else "timing_gate_failed"
        ),
    }
    _atomic_json(artifact / "report.json", report)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser(
        "static-audit", help="Read frozen reports and print the Amdahl/contract audit."
    )
    audit.add_argument(
        "--output",
        type=Path,
        help="Optional new JSON path; omitted prints only to stdout.",
    )

    run = subparsers.add_parser(
        "run", help="Run a future clean scalar-vs-owner exactness gate."
    )
    run.add_argument("input_root", type=Path)
    run.add_argument("profile_config", type=Path)
    run.add_argument("artifact_root", type=Path)
    run.add_argument("--gpu", type=int, default=0)
    run.add_argument("--expected-gpu-uuid", required=True)
    run.add_argument("--nc", type=int, default=16)
    run.add_argument("--width", type=int, default=8)
    run.add_argument("--cpu-solver-workers", type=int, default=4)
    run.add_argument("--fault-stage", choices=FAULT_STAGES, default="none")
    run.add_argument("--fault-step", type=int, default=1)

    timing = subparsers.add_parser(
        "timing",
        help=(
            "After a passing exact run, compare no-shadow owner against a "
            "current-production concurrent ABA bracket."
        ),
    )
    timing.add_argument("input_root", type=Path)
    timing.add_argument("profile_config", type=Path)
    timing.add_argument("exact_artifact_root", type=Path)
    timing.add_argument("artifact_root", type=Path)
    timing.add_argument("--gpu", type=int, default=0)
    timing.add_argument("--expected-gpu-uuid", required=True)
    timing.add_argument("--nc", type=int, default=16)
    timing.add_argument("--width", type=int, default=8)
    timing.add_argument("--cpu-solver-workers", type=int, default=8)

    child = subparsers.add_parser("child", help=argparse.SUPPRESS)
    child.add_argument("spec", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.command == "static-audit":
        report = _static_evidence_report()
        if args.output is not None:
            output = args.output.resolve()
            if output.exists():
                raise FileExistsError(f"Refusing to overwrite output: {output}")
            _atomic_json(output, report)
    elif args.command == "run":
        report = _run_gate(args)
    elif args.command == "timing":
        report = _run_timing_gate(args)
    else:
        try:
            report = _child_run(args.spec.resolve())
        except BaseException as error:
            traceback.print_exc()
            raise SystemExit(2) from error
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.command in ("run", "timing") and not report["passed"]:
        raise SystemExit(1)
    if args.command == "static-audit" and not report["static_contract_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
