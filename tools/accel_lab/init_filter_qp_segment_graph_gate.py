#!/usr/bin/env python3
"""Lab-only exact gate for cached InitFilter ReLUQP CUDA-Graph segments.

The production ReLUQP loop has a mandatory, data-dependent host decision every
25 iterations.  Consequently the exact graph boundary is one 25-step segment,
not the complete 1000-step solve.  This gate keeps all floating-point work,
``_RELU`` calls, residual calculations, rho updates, convergence thresholds and
early stopping unchanged.  It only:

* caches shape-constant constraints and one solver/workspace per exact
  ``(QP batch, contact count, device)`` key; and
* replays 25 literal production ``_RELU`` calls from a CUDA graph before
  returning to the unchanged eager convergence check.

The GPU experiment uses one frozen real Sharpa B=10/H=8192 matcher result and
the already-validated lazy InitFilter on both sides.  Cold capture is excluded
from an A/B/A timing bracket.  Nothing in this file is selected by production.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import math
import os
import random
import statistics
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

import numpy as np
import torch

from dexonomy.qp import qp_batched as qp_module
from tools.accel_lab.init_exact_lab import (
    ALLOWED_OUTPUT_ROOT,
    StageBook,
    _base_cfg,
    _build_payloads,
    _environment_report,
    _family_sample_key,
    _import_production,
    _load_object_cache,
    _new_template_loader,
    _object_block_fingerprint,
    _to_device,
    _variant_telemetry,
    _write_json_create,
)
from tools.accel_lab.init_filter_lazy_index_gate import (
    LazyIndexInitFilter,
    _assert_gpu,
    _compare_filtered_tensors,
    _static_source_audit as _lazy_source_audit,
    _tensor_dict_contract,
)
from tools.accel_lab.init_object_superbatch_gate import (
    CANONICAL_B,
    DEFAULT_GPU_UUID,
    MemoryPayloadSink,
    OFFICIAL_H,
    _compare_payload_records,
    _mapping_fingerprint,
    _normal_uuid,
    _record_identity,
    _sha256_file,
)


DEFAULT_FAMILY = "12_Precision_Disk"
OFFICIAL_CONTACTS = 7
EXPECTED_REAL_QP_BATCH = 2065
CHECK_INTERVAL = 25
MAX_STEPS = 1000
MAX_SEGMENTS = MAX_STEPS // CHECK_INTERVAL
ABBA_BLOCKS = 2
EXPECTED_QP_SOURCE_SHA256 = (
    "7fe3efc5d8160ea29ae80e588e151cc038ac38e9843caf5b8bea2e041a9c2ff4"
)
EXPECTED_GEN_INIT_SHA256 = (
    "b16256531d34a40c78fc4662fd9dbe143e6bcc0ca61d1623a15d3fff70671a23"
)
MAX_GRAPH_MEMORY_OVERHEAD_BYTES = 8 * 1024**3
LAZY_FILTER_EVIDENCE = (
    ALLOWED_OUTPUT_ROOT / "init_filter_lazy_b10_job62495_runtime_r2" / "report.json"
)


class GateError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise GateError(message)


def _raw(value: torch.Tensor) -> bytes:
    return value.detach().cpu().contiguous().numpy().tobytes(order="C")


def _tensor_identity(value: torch.Tensor) -> dict[str, object]:
    raw = _raw(value)
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _raw_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    return (
        left.shape == right.shape
        and left.dtype == right.dtype
        and _raw(left) == _raw(right)
    )


def _validated_lazy_evidence() -> dict[str, object]:
    require(LAZY_FILTER_EVIDENCE.is_file(), "validated lazy-filter evidence is missing")
    raw = LAZY_FILTER_EVIDENCE.read_bytes()
    report = json.loads(raw)
    exact = bool(report.get("gates", {}).get("exact", {}).get("passed"))
    invariants = bool(report.get("gates", {}).get("invariants", {}).get("passed"))
    speedup = float(report.get("timings", {}).get("filter_speedup", 0.0))
    protected = report.get("protected_sha256", {})
    gen_path = str(REPOSITORY / "dexonomy" / "op" / "gen_init.py")
    qp_stage_inputs = []
    for variant_name in ("lazy_a", "lazy_b"):
        filters = (
            report.get("variants", {})
            .get(variant_name, {})
            .get("lazy_detail", {})
            .get("filters", [])
        )
        qp_stage_inputs.extend(
            int(stage["input_count"])
            for stage in filters
            if stage.get("name") == "qp"
        )
    checks = {
        "status_passed": report.get("status") == "go_exact_timing",
        "family12_real_b10": report.get("family") == DEFAULT_FAMILY
        and int(report.get("scenes", -1)) == CANONICAL_B,
        "official_h8192": int(report.get("h", -1)) == OFFICIAL_H,
        "complete_raw_gate_passed": exact,
        "immutable_gate_passed": invariants,
        "measured_positive_gain": speedup > 1.0,
        "production_gen_init_matches_evidence": (
            protected.get(gen_path) == EXPECTED_GEN_INIT_SHA256
        ),
        "real_qp_batch_is_2065": qp_stage_inputs
        == [EXPECTED_REAL_QP_BATCH, EXPECTED_REAL_QP_BATCH],
    }
    return {
        "passed": all(checks.values()),
        "path": str(LAZY_FILTER_EVIDENCE),
        "report_sha256": hashlib.sha256(raw).hexdigest(),
        "checks": checks,
        "filter_speedup": speedup,
        "real_qp_stage_input_counts": qp_stage_inputs,
        "filter_plus_payload_speedup": float(
            report.get("timings", {}).get("filter_plus_payload_speedup", 0.0)
        ),
    }


def _source_audit() -> dict[str, object]:
    qp_path = REPOSITORY / "dexonomy" / "qp" / "qp_batched.py"
    init_path = REPOSITORY / "dexonomy" / "op" / "gen_init.py"
    qp_source = qp_path.read_text()
    init_source = init_path.read_text()
    qp_hash = _sha256_file(qp_path)
    init_hash = _sha256_file(init_path)
    checks = {
        "qp_source_version_locked": qp_hash == EXPECTED_QP_SOURCE_SHA256,
        "init_source_version_locked": init_hash == EXPECTED_GEN_INIT_SHA256,
        "max_step_is_1000": "self.max_step = 1000" in qp_source,
        "check_interval_is_25": "self.check_interval = 25" in qp_source,
        "fp32_solver_workspace": (
            "dtype=torch.float32" in qp_source
            and "self.W_ks = torch.zeros(" in qp_source
            and "self.output = torch.zeros(" in qp_source
        ),
        "literal_relu_bmm_out": (
            "torch.bmm(W[rho_ind, help_ind], input, out=tmp)" in qp_source
        ),
        "literal_relu_copy_add_clamp": all(
            marker in qp_source
            for marker in (
                "input[:] = tmp",
                "input[..., 0].add_(b[rho_ind, help_ind, :, 0])",
                "input[:, nx : nx + nc, 0].clamp_(l, u)",
            )
        ),
        "residual_every_interval": "if k % self.check_interval == 0:" in qp_source,
        "same_convergence_thresholds": all(
            marker in qp_source
            for marker in (
                "primal_res < self.eps_abs * (self.nc**0.5)",
                "dual_res < self.eps_abs * (self.nx**0.5)",
            )
        ),
        "host_early_stop_is_mandatory": "if torch.all(converge_flag):" in qp_source,
        "qp_chunk_depends_on_contact_count": (
            "batch_size = qp_cfg.batch_size // obj_point.shape[-2]" in init_source
        ),
        "qp_threshold_unchanged": "valid_bool = qp_error < qp_cfg.thre" in init_source,
        "scripted_original_relu": isinstance(
            qp_module._RELU, torch.jit.ScriptFunction
        ),
        "cuda_graph_api_present": all(
            (
                hasattr(torch.cuda, "CUDAGraph"),
                hasattr(torch.cuda.CUDAGraph, "replay"),
                hasattr(torch.cuda, "graph"),
            )
        ),
        "cuda_graph_stream_parameter_present": (
            "stream" in inspect.signature(torch.cuda.graph).parameters
        ),
    }
    blockers = {
        "whole_1000_step_graph": (
            "Not exact: torch.all(converge_flag) performs a GPU-to-host decision "
            "every 25 steps and controls early termination."
        ),
        "cache_by_contact_count_only": (
            "Not safe: loss/collision/padding determine a dynamic leading QP "
            "batch. Graphs and workspaces must key exact (batch, contacts, device)."
        ),
        "cache_dynamic_matrix_values": (
            "Not valid: P/q and the W/b blocks derived from H/g/A change for every "
            "real batch. Only their allocations and shape-constant blocks may persist."
        ),
        "capture_setup_without_runtime_gate": (
            "Deferred: setup contains torch.linalg.solve/cuSOLVER and dynamic inputs. "
            "The first gate leaves setup eager and captures only the original _RELU island."
        ),
    }
    lazy = _lazy_source_audit()
    lazy_evidence = _validated_lazy_evidence()
    return {
        "passed": (
            all(checks.values())
            and bool(lazy["passed"])
            and bool(lazy_evidence["passed"])
        ),
        "checks": checks,
        "qp_source_sha256": qp_hash,
        "gen_init_sha256": init_hash,
        "lazy_filter_source_gate": lazy,
        "lazy_filter_runtime_evidence": lazy_evidence,
        "exact_graph_boundary": {
            "steps_per_segment": CHECK_INTERVAL,
            "maximum_segments": MAX_SEGMENTS,
            "convergence_residual_and_host_check": "eager after every replay",
        },
        "structural_blockers": blockers,
        "next_best_if_capture_fails": (
            "Keep the same fixed-shape constraint/solver workspace cache and run each "
            "25-call segment eagerly. This preserves bytes and still removes repeated "
            "constraint construction and large solver allocation/initialization."
        ),
    }


@dataclass
class SegmentStats:
    graph_captures: int = 0
    capture_seconds: float = 0.0
    segment_replays: int = 0
    eager_segment_calls: int = 0
    solves: int = 0


class OriginalReluSegment:
    """One fixed-pointer segment of 25 literal production _RELU calls."""

    def __init__(self, solver: Any, *, use_cuda_graph: bool):
        self.solver = solver
        self.use_cuda_graph = bool(use_cuda_graph)
        self.graph: torch.cuda.CUDAGraph | None = None
        self.static_rho_select: torch.Tensor | None = None
        self.pointer_contract: tuple[int, ...] | None = None
        self.stats = SegmentStats()

    @staticmethod
    def _contract(
        solver: Any, l: torch.Tensor, u: torch.Tensor, rho_select: torch.Tensor
    ) -> tuple[int, ...]:
        return tuple(
            int(value.data_ptr())
            for value in (
                solver.output,
                solver.W_ks,
                solver.b_ks,
                l,
                u,
                solver.help_arange,
                solver.tmp_output,
                rho_select,
            )
        )

    def _literal_segment(
        self, l: torch.Tensor, u: torch.Tensor, rho_select: torch.Tensor
    ) -> None:
        for _ in range(CHECK_INTERVAL):
            self.solver.output = qp_module._RELU(
                input=self.solver.output,
                W=self.solver.W_ks,
                b=self.solver.b_ks,
                l=l,
                u=u,
                rho_ind=rho_select,
                help_ind=self.solver.help_arange,
                tmp=self.solver.tmp_output,
                nx=self.solver.nx,
                nc=self.solver.nc,
            )

    def _capture(
        self, l: torch.Tensor, u: torch.Tensor, rho_select: torch.Tensor
    ) -> None:
        require(self.solver.device.type == "cuda", "CUDA graph requested on CPU")
        require(torch.cuda.is_available(), "CUDA graph requested without CUDA")
        started = time.perf_counter()
        self.static_rho_select = torch.empty_like(rho_select)
        self.static_rho_select.copy_(rho_select)
        device = self.solver.device
        current = torch.cuda.current_stream(device)
        capture_stream = torch.cuda.Stream(device=device)
        capture_stream.wait_stream(current)
        with torch.cuda.stream(capture_stream):
            # Warm the exact scripted/index/bmm/clamp route outside capture.
            for _ in range(2):
                self.solver.output.zero_()
                self._literal_segment(l, u, self.static_rho_select)
            self.solver.output.zero_()
        capture_stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        # The final warm-up reset above ran on capture_stream and was fully
        # synchronized.  Do not enqueue another reset on the default stream
        # here: capture_stream would otherwise race that write at capture start.
        with torch.cuda.graph(self.graph, stream=capture_stream):
            self._literal_segment(l, u, self.static_rho_select)
        capture_stream.synchronize()
        self.solver.output.zero_()
        self.solver.tmp_output.zero_()
        self.pointer_contract = self._contract(
            self.solver, l, u, self.static_rho_select
        )
        self.stats.graph_captures += 1
        self.stats.capture_seconds += time.perf_counter() - started

    def run(
        self, l: torch.Tensor, u: torch.Tensor, rho_select: torch.Tensor
    ) -> None:
        if not self.use_cuda_graph:
            self._literal_segment(l, u, rho_select)
            self.stats.eager_segment_calls += 1
            return
        if self.graph is None:
            self._capture(l, u, rho_select)
        require(self.graph is not None, "CUDA graph capture did not produce a graph")
        require(self.static_rho_select is not None, "static rho buffer is missing")
        require(self.pointer_contract is not None, "graph pointer contract is missing")
        current_contract = self._contract(
            self.solver, l, u, self.static_rho_select
        )
        require(
            current_contract == self.pointer_contract,
            "fixed-shape ReLUQP graph pointer changed; refusing unsafe replay",
        )
        self.static_rho_select.copy_(rho_select)
        self.graph.replay()
        self.stats.segment_replays += 1


class FixedShapeReluQPSolver:
    """Cached production workspace with an exact 25-step loop boundary."""

    def __init__(
        self, batch: int, nx: int, nc: int, device: torch.device, *, use_cuda_graph: bool
    ):
        self.device = torch.device(device)
        self.solver = qp_module._RELUQP(batch, nx, nc, self.device)
        require(self.solver.max_step == MAX_STEPS, "production max_step drifted")
        require(
            self.solver.check_interval == CHECK_INTERVAL,
            "production convergence interval drifted",
        )
        require(self.solver.W_ks.dtype == torch.float32, "solver is no longer FP32")
        self.segment = OriginalReluSegment(
            self.solver, use_cuda_graph=use_cuda_graph
        )

    @torch.no_grad()
    def solve(
        self,
        H: torch.Tensor,
        g: torch.Tensor,
        A: torch.Tensor,
        l: torch.Tensor,
        u: torch.Tensor,
        *,
        trace: bool,
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        # Lines below intentionally preserve production _RELUQP.solve's FP32
        # setup operation order.  Source hashing fails closed if that oracle moves.
        solver = self.solver
        H = H.unsqueeze(0)
        g = g.unsqueeze(0)
        A = A.unsqueeze(0)
        solver.output[:] = 0

        rhosA = torch.matmul(
            solver.rhos_matrix,
            A,
            out=solver.W_ks[1:, :, -solver.nc :, : solver.nx],
        )
        ArA = torch.matmul(
            A.transpose(-1, -2),
            rhosA,
            out=solver.W_ks[
                1:, :, solver.nx : 2 * solver.nx, solver.nx : 2 * solver.nx
            ],
        )
        require(solver.nx < solver.nc, "production nx < nc invariant changed")
        nK_inv = torch.add(
            solver.sigma + H,
            ArA,
            out=solver.W_ks[
                1:, :, solver.nx : 2 * solver.nx, 2 * solver.nx : 3 * solver.nx
            ],
        )
        torch.linalg.solve(
            -nK_inv, g.unsqueeze(-1), out=solver.b_ks[1:, :, : solver.nx, :]
        )
        torch.matmul(
            A,
            solver.b_ks[1:, :, : solver.nx, :],
            out=solver.b_ks[1:, :, solver.nx : -solver.nc, :],
        )
        sig_ArA = torch.sub(
            solver.sigma,
            ArA,
            out=solver.W_ks[
                1:, :, solver.nx : 2 * solver.nx, solver.nx : 2 * solver.nx
            ],
        )
        torch.linalg.solve(
            nK_inv,
            sig_ArA,
            out=solver.W_ks[1:, :, : solver.nx, : solver.nx],
        )
        nK_AT = torch.linalg.solve(
            nK_inv,
            A.transpose(-1, -2),
            out=solver.W_ks[1:, :, : solver.nx, -solver.nc :],
        )
        K_AT_rhos = torch.matmul(
            nK_AT,
            solver.rhos_matrix,
            out=solver.W_ks[1:, :, : solver.nx, solver.nx : -solver.nc],
        )
        K_AT_rhos.mul_(2.0)
        torch.sub(
            0.0, nK_AT, out=solver.W_ks[1:, :, : solver.nx, -solver.nc :]
        )
        torch.matmul(
            A,
            solver.W_ks[1:, :, : solver.nx, :],
            out=solver.W_ks[1:, :, solver.nx : -solver.nc, :],
        )
        solver.W_ks[1:, :, solver.nx : -solver.nc, : solver.nx].add_(A)
        solver.W_ks[
            1:, :, solver.nx : -solver.nc, solver.nx : -solver.nc
        ].sub_(solver.W_ks[1:, :, -solver.nc :, -solver.nc :])
        solver.W_ks[1:, :, solver.nx : -solver.nc, -solver.nc :].add_(
            solver.rhos_inv_matrix
        )

        rho_ind = solver.rho_ind
        rho = solver.rhos[rho_ind]
        flags: list[torch.Tensor] = []
        check_steps: list[int] = []
        x = None
        for segment_index in range(MAX_SEGMENTS):
            # rho_ind is constant between checks.  Computing +1 once instead of
            # 25 times only removes redundant integer launches; every FP32
            # _RELU operation and its order stays literal.
            rho_select = rho_ind + 1
            self.segment.run(l, u, rho_select)
            step = (segment_index + 1) * CHECK_INTERVAL
            x, z, lam = (
                solver.output[:, : solver.nx, 0],
                solver.output[:, solver.nx : solver.nx + solver.nc, 0],
                solver.output[
                    :, solver.nx + solver.nc : solver.nx + 2 * solver.nc, 0
                ],
            )
            primal_res, dual_res, rho = qp_module.compute_residuals(
                H.squeeze(0),
                A.squeeze(0),
                g.squeeze(0),
                x,
                z,
                lam,
                rho,
                solver.rho_min,
                solver.rho_max,
            )
            rho_larger = (
                (rho > solver.rhos[rho_ind] * solver.adaptive_rho_tolerance)
                & (rho_ind < len(solver.rhos) - 1)
                & (rho_ind > -1)
            )
            rho_smaller = (
                rho < solver.rhos[rho_ind] / solver.adaptive_rho_tolerance
            ) & (rho_ind > 0)
            rho_ind = rho_ind + rho_larger.int() - rho_smaller.int()
            converge_flag = (
                primal_res < solver.eps_abs * (solver.nc**0.5)
            ) & (dual_res < solver.eps_abs * (solver.nx**0.5))
            if trace:
                flags.append(converge_flag.detach().clone())
                check_steps.append(step)
            rho_ind = torch.where(converge_flag, -1, rho_ind)
            # Preserve the production host synchronization and exact early stop.
            if torch.all(converge_flag):
                break
        require(x is not None, "ReLUQP returned before its first convergence check")
        self.segment.stats.solves += 1
        record = None
        if trace:
            record = {
                "key": [solver.batch, solver.nx, solver.nc],
                "check_steps": check_steps,
                "converge_flags": flags,
                "solution": x.detach().clone(),
            }
        return x, record


class FixedShapeQPBank:
    """Lab cache keyed by exact QP batch/contact/device shape."""

    def __init__(self, *, use_cuda_graph: bool):
        self.use_cuda_graph = bool(use_cuda_graph)
        self.constraints: dict[tuple[int, int, str], tuple[torch.Tensor, ...]] = {}
        self.solvers: dict[tuple[int, int, str], FixedShapeReluQPSolver] = {}
        self.trace_enabled = False
        self.trace_records: list[dict[str, Any]] = []
        self.constraint_hits = 0
        self.constraint_misses = 0
        self.solver_hits = 0
        self.solver_misses = 0

    @staticmethod
    def _key(batch: int, contacts: int, device: torch.device) -> tuple[int, int, str]:
        return int(batch), int(contacts), str(torch.device(device))

    def _constraints(
        self, batch: int, contacts: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = self._key(batch, contacts, device)
        values = self.constraints.get(key)
        if values is None:
            values = qp_module.build_constraint_batched(batch, contacts, device)
            self.constraints[key] = values
            self.constraint_misses += 1
        else:
            self.constraint_hits += 1
        return values  # type: ignore[return-value]

    def _solver(
        self, batch: int, contacts: int, device: torch.device
    ) -> FixedShapeReluQPSolver:
        key = self._key(batch, contacts, device)
        value = self.solvers.get(key)
        if value is None:
            nx = contacts * 6
            nc = nx + contacts + 1
            value = FixedShapeReluQPSolver(
                batch, nx, nc, device, use_cuda_graph=self.use_cuda_graph
            )
            self.solvers[key] = value
            self.solver_misses += 1
        else:
            self.solver_hits += 1
        return value

    def get_qp_error(
        self,
        pos: torch.Tensor,
        normal: torch.Tensor,
        gravity: torch.Tensor,
        gravity_center: torch.Tensor,
        miu_coef: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        require(pos.dtype == torch.float32, "candidate only accepts original FP32")
        require(normal.dtype == torch.float32, "candidate only accepts original FP32")
        batch, contacts = pos.shape[:-1]
        device = pos.device
        G, l, h = self._constraints(batch, contacts, device)
        versions = tuple(value._version for value in (G, l, h))
        P, q, param2force = qp_module.build_target_batched(
            pos, normal, gravity, gravity_center, miu_coef
        )
        solver = self._solver(batch, contacts, device)
        solution, record = solver.solve(
            P, q, G, l, h, trace=self.trace_enabled
        )
        require(
            versions == tuple(value._version for value in (G, l, h)),
            "shape-constant constraint cache was mutated",
        )
        solution_view = solution.reshape(batch, contacts, 6)
        contact_wrenches = (param2force @ solution_view[..., None]).squeeze(-1)
        wrench_error = (contact_wrenches.sum(dim=1) + gravity).norm(dim=-1)
        if record is not None:
            record["contact_wrenches"] = contact_wrenches.detach().clone()
            record["wrench_error"] = wrench_error.detach().clone()
            record["shape_key"] = [int(batch), int(contacts), str(device)]
            self.trace_records.append(record)
        return contact_wrenches, wrench_error

    def stats(self) -> dict[str, object]:
        segment = {
            str(key): {
                "graph_captures": value.segment.stats.graph_captures,
                "capture_seconds": value.segment.stats.capture_seconds,
                "segment_replays": value.segment.stats.segment_replays,
                "eager_segment_calls": value.segment.stats.eager_segment_calls,
                "solves": value.segment.stats.solves,
            }
            for key, value in sorted(self.solvers.items())
        }
        return {
            "shape_keys": [list(key) for key in sorted(self.solvers)],
            "constraint_hits": self.constraint_hits,
            "constraint_misses": self.constraint_misses,
            "solver_hits": self.solver_hits,
            "solver_misses": self.solver_misses,
            "segments": segment,
        }


class CachedQPFilterMethod:
    """Drop-in lab method for one production InitFilter oracle."""

    def __init__(self, oracle: Any, bank: FixedShapeQPBank):
        self.oracle = oracle
        self.bank = bank

    def __call__(self, data: dict[str, torch.Tensor]) -> torch.Tensor:
        obj_point = data["obj_cp_w"]
        obj_normal = data["obj_cn_w"]
        ext_wrench = data["ext_wrench"]
        ext_center = data["ext_center"]
        qp_cfg = self.oracle.cfg.qp
        qp_error = torch.ones(
            obj_point.shape[0], dtype=torch.float32, device=self.oracle.device
        )
        require(qp_cfg.batch_size is not None, "official batched QP was disabled")
        batch_size = qp_cfg.batch_size // obj_point.shape[-2]
        n_batch = math.ceil(obj_point.shape[0] / batch_size)
        for index in range(n_batch):
            start = index * batch_size
            end = min((index + 1) * batch_size, obj_point.shape[0])
            _, qp_error[start:end] = self.bank.get_qp_error(
                obj_point[start:end],
                obj_normal[start:end],
                ext_wrench[start:end],
                ext_center[start:end],
                qp_cfg.miu_coef,
            )
        return qp_error < qp_cfg.thre


@contextlib.contextmanager
def _reference_qp_trace(
    *, patch_init_global: bool = False
) -> Iterator[list[dict[str, Any]]]:
    """Trace production solve without replacing any numerical operation."""

    records: list[dict[str, Any]] = []
    original_solver_call = qp_module.batched_reluqp
    original_get = qp_module.get_qp_error_batched
    init_module = None
    original_init_get = None
    if patch_init_global:
        # Deliberately delayed: the CPU/static gate must not import Warp or
        # initialize any CUDA-facing production component.
        from dexonomy.op import gen_init as init_module

        original_init_get = init_module.get_qp_error_batched

    def traced_solver(P, q, G, l, h):
        solver = qp_module._RELUQP(G.shape[0], G.shape[2], G.shape[1], G.device)
        flags: list[torch.Tensor] = []
        steps: list[int] = []
        original_residual = qp_module.compute_residuals

        def traced_residual(*args, **kwargs):
            result = original_residual(*args, **kwargs)
            primal, dual, _ = result
            flag = (primal < solver.eps_abs * (solver.nc**0.5)) & (
                dual < solver.eps_abs * (solver.nx**0.5)
            )
            flags.append(flag.detach().clone())
            steps.append(len(flags) * solver.check_interval)
            return result

        qp_module.compute_residuals = traced_residual
        try:
            solution = solver.solve(P, q, G, l, h)
        finally:
            qp_module.compute_residuals = original_residual
        records.append(
            {
                "key": [solver.batch, solver.nx, solver.nc],
                "check_steps": steps,
                "converge_flags": flags,
                "solution": solution.detach().clone(),
            }
        )
        return solution

    def traced_get(*args, **kwargs):
        before = len(records)
        result = original_get(*args, **kwargs)
        require(len(records) == before + 1, "reference QP trace lost a solver call")
        records[-1]["contact_wrenches"] = result[0].detach().clone()
        records[-1]["wrench_error"] = result[1].detach().clone()
        pos = args[0]
        records[-1]["shape_key"] = [
            int(pos.shape[0]),
            int(pos.shape[1]),
            str(pos.device),
        ]
        # Retain one immutable copy so the GPU gate can exercise the same graph
        # with changed values but the exact same (batch, NC, device) shape.
        records[-1]["qp_inputs"] = tuple(
            value.detach().clone() for value in args[:4]
        )
        records[-1]["miu_coef"] = [float(value) for value in args[4]]
        return result

    qp_module.batched_reluqp = traced_solver
    qp_module.get_qp_error_batched = traced_get
    if init_module is not None:
        init_module.get_qp_error_batched = traced_get
    try:
        yield records
    finally:
        if init_module is not None:
            init_module.get_qp_error_batched = original_init_get
        qp_module.get_qp_error_batched = original_get
        qp_module.batched_reluqp = original_solver_call


def _compare_qp_traces(
    reference: list[dict[str, Any]], candidate: list[dict[str, Any]]
) -> dict[str, object]:
    passed = len(reference) == len(candidate)
    first_mismatch = None
    solves = []
    for index, (left, right) in enumerate(zip(reference, candidate)):
        metadata_exact = (
            left["key"] == right["key"]
            and left["shape_key"] == right["shape_key"]
            and left["check_steps"] == right["check_steps"]
        )
        left_flags = left["converge_flags"]
        right_flags = right["converge_flags"]
        flag_exact = len(left_flags) == len(right_flags) and all(
            _raw_equal(a, b) for a, b in zip(left_flags, right_flags)
        )
        fields = {
            name: {
                "raw_exact": _raw_equal(left[name], right[name]),
                "reference": _tensor_identity(left[name]),
                "candidate": _tensor_identity(right[name]),
            }
            for name in ("solution", "contact_wrenches", "wrench_error")
        }
        solve_passed = metadata_exact and flag_exact and all(
            bool(value["raw_exact"]) for value in fields.values()
        )
        flag_hashes = [
            {
                "step": int(step),
                "reference": _tensor_identity(flag),
                "candidate": _tensor_identity(right_flags[flag_index])
                if flag_index < len(right_flags)
                else None,
                "raw_exact": flag_index < len(right_flags)
                and _raw_equal(flag, right_flags[flag_index]),
            }
            for flag_index, (step, flag) in enumerate(
                zip(left["check_steps"], left_flags)
            )
        ]
        solves.append(
            {
                "passed": solve_passed,
                "metadata_exact": metadata_exact,
                "convergence_flag_count_reference": len(left_flags),
                "convergence_flag_count_candidate": len(right_flags),
                "all_convergence_flags_raw_exact": flag_exact,
                "convergence_flags": flag_hashes,
                "fields": fields,
            }
        )
        if not solve_passed and first_mismatch is None:
            first_mismatch = {"solve": index}
        passed &= solve_passed
    if len(reference) != len(candidate):
        first_mismatch = first_mismatch or {
            "solve_count": [len(reference), len(candidate)]
        }
    return {
        "passed": bool(passed),
        "solve_count_reference": len(reference),
        "solve_count_candidate": len(candidate),
        "first_mismatch": first_mismatch,
        "solves": solves,
    }


def _run_fresh_reference_qp(
    args: tuple[Any, ...]
) -> tuple[list[dict[str, Any]], tuple[torch.Tensor, torch.Tensor]]:
    with _reference_qp_trace() as trace:
        values = qp_module.get_qp_error_batched(*args)
    return trace, values


def _different_same_shape_args(
    args: tuple[Any, ...]
) -> tuple[tuple[Any, ...], dict[str, object]]:
    batch = int(args[0].shape[0])
    require(batch > 1, "dynamic reuse gate requires at least two QP rows")
    permutation = torch.roll(torch.arange(batch, device=args[0].device), shifts=1)
    changed = tuple(value.index_select(0, permutation) for value in args[:4]) + (
        args[4],
    )
    changed_fields = [
        not _raw_equal(left, right)
        for left, right in zip(args[:4], changed[:4])
    ]
    require(any(changed_fields), "deterministic QP permutation did not change data")
    return changed, {
        "method": "cyclic leading-axis permutation",
        "batch": batch,
        "permutation_sha256": _tensor_identity(permutation)["sha256"],
        "changed_input_fields": changed_fields,
    }


def _dynamic_reuse_aba_gate(
    bank: FixedShapeQPBank, real_record: dict[str, Any]
) -> dict[str, object]:
    inputs = tuple(real_record["qp_inputs"]) + (real_record["miu_coef"],)
    changed, change_detail = _different_same_shape_args(inputs)
    sequence = (("a0", inputs), ("b", changed), ("a1", inputs))
    variants: dict[str, object] = {}
    passed = True
    bank.trace_enabled = True
    try:
        for name, args in sequence:
            reference_trace, reference_values = _run_fresh_reference_qp(args)
            bank.trace_records.clear()
            candidate_values = bank.get_qp_error(*args)
            candidate_trace = list(bank.trace_records)
            trace_gate = _compare_qp_traces(reference_trace, candidate_trace)
            output_exact = all(
                _raw_equal(left, right)
                for left, right in zip(reference_values, candidate_values)
            )
            variant_passed = bool(trace_gate["passed"] and output_exact)
            variants[name] = {
                "passed": variant_passed,
                "all_get_qp_outputs_raw_exact": output_exact,
                "trace": trace_gate,
            }
            passed &= variant_passed
    finally:
        bank.trace_enabled = False
        bank.trace_records.clear()
    return {
        "passed": passed,
        "order": [name for name, _ in sequence],
        "same_shape_changed_values": change_detail,
        "variants": variants,
    }


def _dynamic_reuse_all_real_shapes_gate(
    bank: FixedShapeQPBank, real_records: list[dict[str, Any]]
) -> dict[str, object]:
    require(real_records, "real filter produced no QP calls")
    shapes: dict[str, object] = {}
    occurrences: dict[str, int] = {}
    passed = True
    for index, record in enumerate(real_records):
        key = "batch={}:contacts={}".format(
            int(record["shape_key"][0]), int(record["shape_key"][1])
        )
        occurrences[key] = occurrences.get(key, 0) + 1
        if key in shapes:
            continue
        gate = _dynamic_reuse_aba_gate(bank, record)
        shapes[key] = gate
        passed &= bool(gate["passed"])
    return {
        "passed": passed,
        "shape_count": len(shapes),
        "real_call_occurrences": occurrences,
        "shapes": shapes,
    }


def _template_contact_count(path: Path) -> int:
    payload = np.load(path, allow_pickle=True).item()
    contacts = np.asarray(payload["hand_cpn_w"])
    require(contacts.ndim == 2 and contacts.shape[1] == 6, "invalid template contacts")
    require(contacts.dtype == np.float32, "template contacts are no longer FP32")
    require(payload["tmpl_name"] == path.stem, "template name does not match path")
    require(len(payload["hand_cbody"]) == contacts.shape[0], "contact/body mismatch")
    return int(contacts.shape[0])


def _cpu_exact_gate() -> dict[str, object]:
    batch, contacts = 3, OFFICIAL_CONTACTS

    def make_args(seed: int) -> tuple[Any, ...]:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        return (
            torch.randn(
                (batch, contacts, 3), generator=generator, dtype=torch.float32
            ),
            torch.randn(
                (batch, contacts, 3), generator=generator, dtype=torch.float32
            ),
            torch.randn((batch, 6), generator=generator, dtype=torch.float32),
            torch.randn((batch, 3), generator=generator, dtype=torch.float32),
            [0.2, 0.001],
        )

    args_a = make_args(8)
    args_b = make_args(19)
    sequence = (("a0", args_a), ("b", args_b), ("a1", args_a))
    torch_state = torch.get_rng_state().clone()
    python_state = random.getstate()
    bank = FixedShapeQPBank(use_cuda_graph=False)
    bank.trace_enabled = True
    variants: dict[str, object] = {}
    multiple_checks = True
    for name, args in sequence:
        reference, reference_values = _run_fresh_reference_qp(args)
        bank.trace_records.clear()
        candidate_values = bank.get_qp_error(*args)
        candidate_trace = list(bank.trace_records)
        trace_gate = _compare_qp_traces(reference, candidate_trace)
        outputs_exact = all(
            _raw_equal(left, right)
            for left, right in zip(reference_values, candidate_values)
        )
        multiple_checks &= bool(reference) and len(
            reference[0]["converge_flags"]
        ) > 1
        variants[name] = {
            "passed": bool(trace_gate["passed"] and outputs_exact),
            "all_get_qp_outputs_raw_exact": outputs_exact,
            "trace": trace_gate,
        }
    rng_unchanged = (
        torch.equal(torch_state, torch.get_rng_state())
        and python_state == random.getstate()
    )
    inputs_changed = any(
        not _raw_equal(left, right)
        for left, right in zip(args_a[:4], args_b[:4])
    )
    fresh_constraints = qp_module.build_constraint_batched(batch, contacts, "cpu")
    cached_constraints = bank.constraints[(batch, contacts, "cpu")]
    constraints_exact = all(
        _raw_equal(left, right)
        for left, right in zip(fresh_constraints, cached_constraints)
    )
    checks = {
        "official_nc7_shape": contacts == OFFICIAL_CONTACTS,
        "reference_and_candidate_rng_unchanged": rng_unchanged,
        "cached_constraints_raw_exact": constraints_exact,
        "same_shape_inputs_really_changed": inputs_changed,
        "dynamic_a_b_a_all_flags_and_results_raw_exact": all(
            bool(value["passed"]) for value in variants.values()
        ),
        "multiple_convergence_checks_exercised": multiple_checks,
        "cache_hit_exercised": bank.constraint_hits >= 2 and bank.solver_hits >= 2,
    }
    return {
        "passed": all(checks.values()),
        "shape": {"batch": batch, "contacts": contacts, "nx": 42, "nc": 50},
        "checks": checks,
        "dynamic_reuse_order": [name for name, _ in sequence],
        "variants": variants,
        "cache": bank.stats(),
    }


def _validate_output(path: Path) -> Path:
    require(
        not path.exists() and not path.is_symlink(),
        f"refusing to overwrite {path}",
    )
    resolved = path.resolve()
    validated = Path(resolved)
    try:
        relative = validated.relative_to(ALLOWED_OUTPUT_ROOT)
    except ValueError as exc:
        raise GateError(f"output must stay below {ALLOWED_OUTPUT_ROOT}") from exc
    require(len(relative.parts) == 1, "gate output must be one fresh lab directory")
    require(
        relative.name.startswith("init_filter_qp_segment_graph"),
        "output directory must begin with init_filter_qp_segment_graph",
    )
    require(not validated.exists(), f"refusing to overwrite {validated}")
    return validated


def _launcher(output_root: Path) -> str:
    script = REPOSITORY / "tools" / "accel_lab" / "run_init_filter_qp_segment_graph_gate.sh"
    return f"{script} {output_root}"


def _run_static(args: argparse.Namespace) -> int:
    output_root = _validate_output(args.output_root)
    output_root.mkdir(parents=True, exist_ok=False)
    source = _source_audit()
    cpu = _cpu_exact_gate()
    report = {
        "kind": "dexonomy_init_filter_qp_segment_graph_static_gate",
        "status": "static_ready_for_one_gpu_gate"
        if source["passed"] and cpu["passed"]
        else "static_no_go",
        "source_audit": source,
        "cpu_exact_gate": cpu,
        "gpu_not_started": True,
        "fresh_launcher_not_executed": _launcher(
            ALLOWED_OUTPUT_ROOT
            / "init_filter_qp_segment_graph_b10_nc7_runtime_r1"
        ),
        "runtime_scope": {
            "family": DEFAULT_FAMILY,
            "B": CANONICAL_B,
            "H": OFFICIAL_H,
            "contacts": OFFICIAL_CONTACTS,
            "expected_real_qp_batch": EXPECTED_REAL_QP_BATCH,
            "matcher_runs": 1,
            "cold_capture_excluded": True,
            "paired_abba_blocks": ABBA_BLOCKS,
            "timing_order": [
                "reference_0_before",
                "candidate_0_first",
                "candidate_0_second",
                "reference_0_after",
                "reference_1_before",
                "candidate_1_first",
                "candidate_1_second",
                "reference_1_after",
            ],
            "dynamic_cache_exact_order": ["real_a0", "permuted_b", "real_a1"],
        },
    }
    _write_json_create(output_root / "report.json", report)
    return 0 if report["status"] == "static_ready_for_one_gpu_gate" else 2


def _run_filter_variant(
    *,
    name: str,
    output_root: Path,
    matched: dict[str, torch.Tensor],
    filter_seed: int,
    lazy_filter: LazyIndexInitFilter,
    cfg: Any,
    family: str,
    tmpl_sample: dict[str, Any],
    obj_sample: dict[str, Any],
    prod: dict[str, Any],
) -> tuple[dict[str, object], dict[str, torch.Tensor], list[tuple[str, bytes]]]:
    book = StageBook()
    sink = MemoryPayloadSink()
    with _variant_telemetry(name, output_root) as telemetry:
        with book.measure("lazy_filter", synchronize=True):
            filtered, lazy_detail = lazy_filter.forward(
                dict(matched), deterministic_seed=filter_seed
            )
        filter_elapsed = float(book.samples["lazy_filter"][-1])
        with book.measure("complete_payload", synchronize=True):
            _build_payloads(
                cfg=cfg,
                family=family,
                extra=tmpl_sample,
                filtered=filtered,
                obj_sample=obj_sample,
                sink=sink,
                prod=prod,
                book=book,
            )
    telemetry["filter_elapsed_s"] = filter_elapsed
    telemetry["stages"] = book.summary()
    telemetry["lazy_detail"] = lazy_detail
    telemetry["record_identity"] = _record_identity(sink.records)
    return telemetry, filtered, sink.records


def _synchronized_elapsed(callable_: Any) -> float:
    torch.cuda.synchronize()
    started = time.perf_counter()
    value = callable_()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    del value
    return elapsed


def _paired_abba_timing(
    reference: Any,
    candidate: Any,
    *,
    abba_blocks: int = ABBA_BLOCKS,
) -> dict[str, object]:
    blocks: list[dict[str, object]] = []
    speedups: list[float] = []
    order: list[str] = []
    require(abba_blocks > 0, "ABBA timing requires at least one block")
    for block_index in range(abba_blocks):
        reference_before = _synchronized_elapsed(reference)
        candidate_first = _synchronized_elapsed(candidate)
        candidate_second = _synchronized_elapsed(candidate)
        reference_after = _synchronized_elapsed(reference)
        bracket = statistics.mean((reference_before, reference_after))
        block_speedups = [bracket / candidate_first, bracket / candidate_second]
        speedups.extend(block_speedups)
        block_order = [
            f"reference_{block_index}_before",
            f"candidate_{block_index}_first",
            f"candidate_{block_index}_second",
            f"reference_{block_index}_after",
        ]
        order.extend(block_order)
        blocks.append(
            {
                "order": block_order,
                "reference_seconds": [reference_before, reference_after],
                "candidate_seconds": [candidate_first, candidate_second],
                "reference_bracket_mean_seconds": bracket,
                "candidate_speedups": block_speedups,
            }
        )
    median_speedup = statistics.median(speedups)
    return {
        "passed": median_speedup > 1.0,
        "order": order,
        "blocks": blocks,
        "candidate_speedups": speedups,
        "median_bracket_speedup": median_speedup,
        "abba_blocks": abba_blocks,
        "sync_contract": "one synchronize immediately before and after each measured callable",
    }


def _qp_only_paired_abba_timing(
    bank: FixedShapeQPBank,
    real_records: list[dict[str, Any]],
    *,
    abba_blocks: int = ABBA_BLOCKS,
) -> dict[str, object]:
    require(real_records, "QP-only timing requires at least one real call")
    argument_sequence = [
        tuple(record["qp_inputs"]) + (record["miu_coef"],)
        for record in real_records
    ]

    def reference_stage():
        return tuple(
            qp_module.get_qp_error_batched(*args) for args in argument_sequence
        )

    def candidate_stage():
        return tuple(bank.get_qp_error(*args) for args in argument_sequence)

    bank.trace_enabled = False
    result = _paired_abba_timing(
        reference_stage,
        candidate_stage,
        abba_blocks=abba_blocks,
    )
    result["real_qp_call_count"] = len(argument_sequence)
    result["shape_keys"] = [
        [int(args[0].shape[0]), int(args[0].shape[1]), str(args[0].device)]
        for args in argument_sequence
    ]
    return result


def _variant_exact(
    reference_filtered: dict[str, torch.Tensor],
    reference_payload: list[tuple[str, bytes]],
    candidate_filtered: dict[str, torch.Tensor],
    candidate_payload: list[tuple[str, bytes]],
) -> dict[str, object]:
    filtered = _compare_filtered_tensors(reference_filtered, candidate_filtered)
    payload = _compare_payload_records(reference_payload, candidate_payload)
    return {
        "passed": bool(filtered["passed"] and payload["passed"]),
        "filtered_tensor_raw": filtered,
        "complete_payload_raw": payload,
    }


def _run_gpu(args: argparse.Namespace) -> int:
    output_root = _validate_output(args.output_root)
    require(1 <= args.workers <= 30, "workers must stay in 1..30")
    template_path = (
        REPOSITORY
        / "assets"
        / "hand"
        / "sharpa"
        / "init_tmpl"
        / f"{args.family}.npy"
    )
    require(template_path.is_file(), f"unknown official Sharpa template: {args.family}")
    expected_contacts = _template_contact_count(template_path)
    require(1 <= args.abba_blocks <= 32, "ABBA blocks must be in [1, 32]")
    gpu = _assert_gpu(args.expected_gpu_uuid)
    source = _source_audit()
    require(bool(source["passed"]), "static source contract changed")
    protected = [
        template_path,
        REPOSITORY / "dexonomy" / "qp" / "qp_batched.py",
        REPOSITORY / "dexonomy" / "op" / "gen_init.py",
        REPOSITORY / "dexonomy" / "data" / "obj_loader.py",
        REPOSITORY / "dexonomy" / "data" / "hand_loader.py",
    ]
    if args.object_block_cache is not None:
        require(args.object_block_cache.is_file(), "shared object-block cache is missing")
        protected.append(args.object_block_cache)
    protected_before = {str(path): _sha256_file(path) for path in protected}
    output_root.mkdir(parents=True, exist_ok=False)
    _write_json_create(output_root / "environment.json", _environment_report(args))
    report: dict[str, Any] = {
        "kind": "dexonomy_init_filter_qp_segment_graph_exact_gate",
        "status": "running",
        "family": args.family,
        "B": CANONICAL_B,
        "H": OFFICIAL_H,
        "contacts": expected_contacts,
        "gpu": gpu,
        "source_audit": source,
        "order": [
            "matcher_once",
            "reference_exact",
            "candidate_cold_capture",
            "candidate_exact_reuse",
            "dynamic_real_a_permuted_b_real_a_exact",
            "paired_abba_filter_timing",
            "paired_abba_qp_only_timing",
        ],
        "variants": {},
        "gates": {},
    }
    try:
        prod = _import_production()
        from dexonomy.op.gen_init import valid_index_padding

        cfg = _base_cfg(
            scenes=CANONICAL_B,
            workers=args.workers,
            seed=args.seed,
            output_root=output_root,
        )
        cfg.tmpl_name = args.family
        require(int(cfg.op.object.batch_size) == CANONICAL_B, "B10 contract changed")
        require(int(cfg.op.matcher.opt_step) == 100, "matcher 100-step contract changed")
        require(int(cfg.op.filter.qp.batch_size) == 30000, "official QP batch changed")

        cache_book = StageBook()
        with _variant_telemetry("object_cache", output_root) as cache_telemetry:
            if args.object_block_cache is None:
                blocks, fingerprints = _load_object_cache(cfg, prod, cache_book)
                cache_telemetry["shared_cache"] = False
            else:
                with cache_book.measure("shared_object_block_load"):
                    shared = torch.load(
                        args.object_block_cache,
                        map_location="cpu",
                        weights_only=False,
                    )
                require(
                    shared.get("kind") == "dexonomy_real_b10_object_block_cache",
                    "invalid shared object-block cache kind",
                )
                blocks = [shared["block"]]
                fingerprints = [_object_block_fingerprint(blocks[0])]
                require(
                    fingerprints[0] == shared.get("fingerprint"),
                    "shared object-block fingerprint mismatch",
                )
                require(
                    len(blocks[0]["scene_path"]) == CANONICAL_B,
                    "shared object block is not B10",
                )
                cache_telemetry["shared_cache"] = True
                cache_telemetry["shared_cache_path"] = str(args.object_block_cache)
        cache_telemetry["stages"] = cache_book.summary()
        report["variants"]["object_cache"] = cache_telemetry
        require(len(blocks) == 1, "gate requires exactly one real B10 block")
        block = blocks[0]
        require(len(block["scene_path"]) == CANONICAL_B, "real block is not B10")
        object_before = fingerprints[0]

        loader = _new_template_loader(cfg, args.family, prod)
        sample_key = _family_sample_key(cfg, args.family, block, prod)
        try:
            obj_sample = _to_device(block, "cuda:0")
            tmpl_sample = loader.get_batched_data(
                obj_sample["rot_o2c_init"].shape[:2], "cuda:0", sample_key=sample_key
            )
        finally:
            loader.stop()
        require(
            tuple(obj_sample["rot_o2c_init"].shape[:2])
            == (CANONICAL_B, OFFICIAL_H),
            "real matcher input is not B10/H8192",
        )
        require(
            int(tmpl_sample["hand_cpn_c"].shape[-2]) == expected_contacts,
            "loaded template contact count differs from official npy",
        )
        template_before = _mapping_fingerprint(tmpl_sample)

        coll_env = prod["WarpCollisionEnv"]("cuda:0")
        coll_env.load(obj_sample["col_plane"], obj_sample["col_mesh"])
        matcher = prod["HandObjMatcher"](cfg.op.matcher, "cuda:0", coll_env)
        reference_oracle = prod["InitFilter"](cfg.op.filter, "cuda:0", coll_env)
        candidate_oracle = prod["InitFilter"](cfg.op.filter, "cuda:0", coll_env)
        bank = FixedShapeQPBank(use_cuda_graph=True)
        candidate_oracle._qp_filter = CachedQPFilterMethod(candidate_oracle, bank)
        reference_filter = LazyIndexInitFilter(reference_oracle, valid_index_padding)
        candidate_filter = LazyIndexInitFilter(candidate_oracle, valid_index_padding)

        with _variant_telemetry("matcher_once", output_root) as matcher_telemetry:
            matcher_book = StageBook()
            with matcher_book.measure("matcher_100step", synchronize=True):
                matched = matcher.forward(tmpl_sample, obj_sample)
        matcher_telemetry["stages"] = matcher_book.summary()
        report["variants"]["matcher_once"] = matcher_telemetry
        matched = {key: value.detach() for key, value in matched.items()}
        matched_before = _tensor_dict_contract(matched)
        filter_seed = prod["stable_seed"](
            int(cfg.tmpl_snapshot_seed), "filter", sample_key
        )

        # Exact oracle, including every 25-step convergence flag.
        with _reference_qp_trace(patch_init_global=True) as reference_trace:
            ref_exact_t, ref_exact_f, ref_exact_p = _run_filter_variant(
                name="reference_exact",
                output_root=output_root,
                matched=matched,
                filter_seed=filter_seed,
                lazy_filter=reference_filter,
                cfg=cfg,
                family=args.family,
                tmpl_sample=tmpl_sample,
                obj_sample=obj_sample,
                prod=prod,
            )
        report["variants"]["reference_exact"] = ref_exact_t

        # First candidate performs capture; report it but exclude its time.
        bank.trace_enabled = True
        bank.trace_records.clear()
        cold_t, cold_f, cold_p = _run_filter_variant(
            name="candidate_cold_capture",
            output_root=output_root,
            matched=matched,
            filter_seed=filter_seed,
            lazy_filter=candidate_filter,
            cfg=cfg,
            family=args.family,
            tmpl_sample=tmpl_sample,
            obj_sample=obj_sample,
            prod=prod,
        )
        cold_trace = list(bank.trace_records)
        cold_t["qp_cache"] = bank.stats()
        report["variants"]["candidate_cold_capture"] = cold_t

        bank.trace_records.clear()
        exact_t, exact_f, exact_p = _run_filter_variant(
            name="candidate_exact_reuse",
            output_root=output_root,
            matched=matched,
            filter_seed=filter_seed,
            lazy_filter=candidate_filter,
            cfg=cfg,
            family=args.family,
            tmpl_sample=tmpl_sample,
            obj_sample=obj_sample,
            prod=prod,
        )
        exact_trace = list(bank.trace_records)
        exact_t["qp_cache"] = bank.stats()
        report["variants"]["candidate_exact_reuse"] = exact_t
        bank.trace_enabled = False

        exact_gate = {
            "cold_filter_payload": _variant_exact(
                ref_exact_f, ref_exact_p, cold_f, cold_p
            ),
            "reuse_filter_payload": _variant_exact(
                ref_exact_f, ref_exact_p, exact_f, exact_p
            ),
            "cold_qp_trace": _compare_qp_traces(reference_trace, cold_trace),
            "reuse_qp_trace": _compare_qp_traces(reference_trace, exact_trace),
        }
        exact_gate["passed"] = all(
            bool(value["passed"]) for value in exact_gate.values()
        )
        report["gates"]["exact"] = exact_gate

        require(reference_trace, "real B10 gate produced no QP calls")
        require(
            all(int(record["shape_key"][1]) == expected_contacts for record in reference_trace),
            "reference QP contact count differs from template",
        )
        dynamic_reuse = _dynamic_reuse_all_real_shapes_gate(bank, reference_trace)
        report["gates"]["dynamic_cache_a_b_a_exact"] = dynamic_reuse

        # Paired ABBA blocks control warm drift while keeping one real B10
        # sample. No trace clones or graph capture are allowed in this interval.
        timing_outputs = {}
        filter_blocks: list[dict[str, object]] = []
        filter_speedups: list[float] = []
        timing_order: list[str] = []
        for block_index in range(args.abba_blocks):
            sequence = (
                (f"reference_{block_index}_before", reference_filter),
                (f"candidate_{block_index}_first", candidate_filter),
                (f"candidate_{block_index}_second", candidate_filter),
                (f"reference_{block_index}_after", reference_filter),
            )
            block_times: dict[str, float] = {}
            for name, lazy_filter in sequence:
                telemetry, filtered, payload = _run_filter_variant(
                    name=name,
                    output_root=output_root,
                    matched=matched,
                    filter_seed=filter_seed,
                    lazy_filter=lazy_filter,
                    cfg=cfg,
                    family=args.family,
                    tmpl_sample=tmpl_sample,
                    obj_sample=obj_sample,
                    prod=prod,
                )
                report["variants"][name] = telemetry
                timing_outputs[name] = (filtered, payload)
                block_times[name] = float(telemetry["filter_elapsed_s"])
                timing_order.append(name)
            reference_bracket = statistics.mean(
                (
                    block_times[f"reference_{block_index}_before"],
                    block_times[f"reference_{block_index}_after"],
                )
            )
            candidate_times = [
                block_times[f"candidate_{block_index}_first"],
                block_times[f"candidate_{block_index}_second"],
            ]
            block_speedups = [reference_bracket / value for value in candidate_times]
            filter_speedups.extend(block_speedups)
            filter_blocks.append(
                {
                    "order": [name for name, _ in sequence],
                    "reference_seconds": [
                        block_times[f"reference_{block_index}_before"],
                        block_times[f"reference_{block_index}_after"],
                    ],
                    "candidate_seconds": candidate_times,
                    "reference_bracket_mean_seconds": reference_bracket,
                    "candidate_speedups": block_speedups,
                }
            )

        timing_exact = {
            name: _variant_exact(ref_exact_f, ref_exact_p, *values)
            for name, values in timing_outputs.items()
        }
        timing_exact["passed"] = all(
            bool(value["passed"])
            for name, value in timing_exact.items()
            if name != "passed"
        )
        report["gates"]["timing_payload_exact"] = timing_exact
        filter_median_speedup = statistics.median(filter_speedups)
        qp_only_timing = _qp_only_paired_abba_timing(
            bank,
            reference_trace,
            abba_blocks=args.abba_blocks,
        )
        report["gates"]["qp_only_performance"] = qp_only_timing
        report["timings"] = {
            "cold_capture_excluded": True,
            "paired_abba_blocks": args.abba_blocks,
            "order": timing_order,
            "filter_blocks": filter_blocks,
            "filter_candidate_speedups": filter_speedups,
            "filter_median_bracket_speedup": filter_median_speedup,
            "qp_only": qp_only_timing,
        }

        shape_keys = bank.stats()["shape_keys"]
        expected_shape_keys = sorted(
            {
                (
                    int(record["shape_key"][0]),
                    int(record["shape_key"][1]),
                    str(record["shape_key"][2]),
                )
                for record in reference_trace
            }
        )
        capacity = int(cfg.op.filter.qp.batch_size) // expected_contacts
        shape_gate = (
            shape_keys == [list(key) for key in expected_shape_keys]
            and all(key[1] == expected_contacts for key in expected_shape_keys)
            and all(0 < key[0] <= capacity for key in expected_shape_keys)
            and (
                args.family != DEFAULT_FAMILY
                or expected_shape_keys
                == [(EXPECTED_REAL_QP_BATCH, OFFICIAL_CONTACTS, "cuda:0")]
            )
        )
        candidate_peak = int(cold_t.get("torch_peak_allocated_bytes", 0))
        reference_peak = int(ref_exact_t.get("torch_peak_allocated_bytes", 0))
        memory_overhead = max(0, candidate_peak - reference_peak)
        memory_gate = (
            candidate_peak > 0
            and memory_overhead <= MAX_GRAPH_MEMORY_OVERHEAD_BYTES
            and candidate_peak < int(gpu["total_memory_bytes"])
        )
        graph_stats = bank.stats()
        graph_capture_count = sum(
            int(value["graph_captures"])
            for value in graph_stats["segments"].values()
        )
        graph_segment_replays = sum(
            int(value["segment_replays"])
            for value in graph_stats["segments"].values()
        )
        eager_segment_calls = sum(
            int(value["eager_segment_calls"])
            for value in graph_stats["segments"].values()
        )
        graph_gate = (
            graph_capture_count == len(expected_shape_keys)
            and graph_segment_replays > 0
            and eager_segment_calls == 0
        )
        report["gates"]["shape_and_graph"] = {
            "passed": bool(shape_gate and graph_gate),
            "real_qp_shapes_match_reference": shape_gate,
            "shape_keys": shape_keys,
            "expected_shape_keys": [list(key) for key in expected_shape_keys],
            "one_cold_capture_per_shape": graph_capture_count
            == len(expected_shape_keys),
            "graph_replay_exercised": graph_segment_replays > 0,
            "no_eager_segment_calls": eager_segment_calls == 0,
            "graph_capture_count": graph_capture_count,
            "graph_segment_replays": graph_segment_replays,
            "eager_segment_calls": eager_segment_calls,
            "cache": graph_stats,
        }
        report["gates"]["memory"] = {
            "passed": memory_gate,
            "reference_peak_allocated_bytes": reference_peak,
            "candidate_cold_peak_allocated_bytes": candidate_peak,
            "candidate_overhead_bytes": memory_overhead,
            "maximum_overhead_bytes": MAX_GRAPH_MEMORY_OVERHEAD_BYTES,
        }
        report["gates"]["performance"] = {
            "passed": bool(
                filter_median_speedup > 1.0 and qp_only_timing["passed"]
            ),
            "both_filter_and_qp_only_medians_must_exceed_one": True,
            "filter_median_bracket_speedup": filter_median_speedup,
            "qp_only_median_bracket_speedup": qp_only_timing[
                "median_bracket_speedup"
            ],
        }

        invariants = {
            "matched_source_no_inplace_change": (
                _tensor_dict_contract(matched) == matched_before
            ),
            "object_block_immutable": _object_block_fingerprint(block) == object_before,
            "template_sample_immutable": (
                _mapping_fingerprint(tmpl_sample) == template_before
            ),
            "production_and_original_template_immutable": (
                {str(path): _sha256_file(path) for path in protected}
                == protected_before
            ),
            "gpu_uuid_still_expected": (
                _normal_uuid(torch.cuda.get_device_properties(0).uuid)
                == _normal_uuid(args.expected_gpu_uuid)
            ),
        }
        report["gates"]["invariants"] = {
            "passed": all(invariants.values()),
            **invariants,
        }
        report["sample"] = {
            "sample_key": sample_key,
            "object_fingerprint": object_before,
            "template_fingerprint": template_before,
            "matched_contract": matched_before,
        }
        report["protected_sha256"] = protected_before
        all_passed = all(
            bool(report["gates"][name]["passed"])
            for name in (
                "exact",
                "dynamic_cache_a_b_a_exact",
                "timing_payload_exact",
                "shape_and_graph",
                "memory",
                "qp_only_performance",
                "performance",
                "invariants",
            )
        )
        report["status"] = "go_exact_positive_gain" if all_passed else "no_go"
        return 0 if all_passed else 3
    except BaseException as exc:
        report["status"] = "error"
        report["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        raise
    finally:
        _write_json_create(output_root / "report.json", report)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--family", default=DEFAULT_FAMILY)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--expected-gpu-uuid", default=DEFAULT_GPU_UUID)
    parser.add_argument("--object-block-cache", type=Path)
    parser.add_argument("--abba-blocks", type=int, default=ABBA_BLOCKS)
    return parser


def main() -> int:
    args = _parser().parse_args()
    args.output_root = args.output_root.resolve()
    if args.object_block_cache is not None:
        args.object_block_cache = args.object_block_cache.resolve()
    if args.static_only:
        return _run_static(args)
    return _run_gpu(args)


if __name__ == "__main__":
    raise SystemExit(main())
