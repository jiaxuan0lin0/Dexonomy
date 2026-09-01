"""Exact fixed-B=2 CUDA-Graph QP candidate for lockstep Sharpa ADMM.

This module is deliberately not selected by :class:`ContactQPTorch` or the
grasp worker yet.  It is the narrow numerical boundary needed by a future
two-sample ADMM state machine:

* the two Torch preprocess islands are unrolled at capture time, so every
  sample retains the rank, kernels, and reduction order of the production
  single-sample implementation;
* the mandatory D2H synchronization happens once for the pair;
* the two unchanged Clarabel calls still execute serially in sample order;
* the residual/backward island is likewise a fixed unroll of the original
  single-sample operation; and
* a normal ``None`` solution or ordinary solver exception remains a
  per-sample outcome; and
* a B=2 capture/replay/deferred-backward failure rolls the transaction back so
  the ADMM owner can run the two established single-sample solve/backward
  lifecycles in order.  Only a hard failure from that established path (for
  example a shadow-validation mismatch) escapes the worker.

Worker scheduling remains separate from this numerical boundary: it owns
same-NC pairing, odd tails, MuJoCo state, output order, and the exact fallback
transaction.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np
import torch

import dexonomy.qp.qp_single as qp_single_module
from dexonomy.qp.qp_batch_residual_oracle import ExactUnrolledBatchedResidual
from dexonomy.qp.qp_cuda_graph_prototype import GraspMatrixModule
from dexonomy.qp.qp_single import (
    ContactQPTorch,
    QPExactCudaGraphFailure,
    QPShadowMismatch,
    solve_qp_numpy_interface,
    solve_qp_reference_numpy_interface,
)


BATCH_SIZE = 2


class ExactUnrolledBatch2GraspMatrix(torch.nn.Module):
    """Capture-time unroll of two literal production preprocess islands."""

    def __init__(self):
        super().__init__()
        self.single = GraspMatrixModule()

    def forward(
        self,
        position: torch.Tensor,
        normal: torch.Tensor,
        gravity_center: torch.Tensor,
    ) -> torch.Tensor:
        if position.shape[0] != BATCH_SIZE:
            raise ValueError(f"Expected fixed batch {BATCH_SIZE}")
        return torch.stack(
            [
                self.single(position[index], normal[index], gravity_center[index])
                for index in range(BATCH_SIZE)
            ]
        )


def make_graphed_exact_batch2_qp_modules(
    num_contacts: int,
    device: torch.device | str,
    *,
    warmup_iterations: int = 3,
):
    """Capture independent preprocess and residual/backward B=2 islands."""

    if not torch.cuda.is_available():
        raise RuntimeError("Exact batch-2 QP requires CUDA")
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("Exact batch-2 QP requires a CUDA device")
    if num_contacts < 1:
        raise ValueError("num_contacts must be positive")
    if warmup_iterations < 1:
        raise ValueError("warmup_iterations must be positive")

    preprocess = ExactUnrolledBatch2GraspMatrix().to(device)
    residual = ExactUnrolledBatchedResidual(BATCH_SIZE).to(device)

    position = torch.zeros(
        (BATCH_SIZE, num_contacts, 3),
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )
    # Construct this as a non-grad leaf, populate it, then enable gradients.
    # Being explicit avoids an in-place write through a grad-tracked capture
    # input if PyTorch ever changes ``zeros_like``'s default grad policy.
    normal = torch.zeros(
        (BATCH_SIZE, num_contacts, 3),
        dtype=torch.float64,
        device=device,
    )
    normal[..., 0] = 1.0
    normal.requires_grad_(True)
    gravity_center = torch.zeros(
        (BATCH_SIZE, 3), dtype=torch.float32, device=device
    )

    grasp_matrix = torch.zeros(
        (BATCH_SIZE, num_contacts, 6, 6),
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    solution = torch.zeros(
        (BATCH_SIZE, num_contacts, 6), dtype=torch.float32, device=device
    )
    e_matrix = torch.zeros(
        (num_contacts, 6, 6), dtype=torch.float32, device=device
    )
    gravity = torch.zeros(
        (BATCH_SIZE, 6), dtype=torch.float32, device=device
    )

    # Clarabel legitimately returns None, so residual replay may be skipped.
    # As in the production single-sample glue, separate graph pools avoid an
    # invalid preprocess/residual replay-order contract on the next call.
    graphed_preprocess = torch.cuda.make_graphed_callables(
        preprocess,
        (position, normal, gravity_center),
        num_warmup_iters=warmup_iterations,
    )
    graphed_residual = torch.cuda.make_graphed_callables(
        residual,
        (grasp_matrix, solution, e_matrix, gravity),
        num_warmup_iters=warmup_iterations,
    )
    return graphed_preprocess, graphed_residual


@dataclass(frozen=True)
class Batch2QPSampleOutcome:
    """One sample's exact QP result before the caller applies fallback."""

    wrench_error: torch.Tensor | None
    solver_error: Exception | None = None

    def __post_init__(self) -> None:
        if self.wrench_error is not None and self.solver_error is not None:
            raise ValueError("A QP outcome cannot contain both a value and an error")

    @property
    def solution_is_none(self) -> bool:
        return self.wrench_error is None and self.solver_error is None


class Batch2SingleFallbackRequired(RuntimeError):
    """Internal signal requesting ordered single-sample QP execution.

    This exception is consumed by the private ADMM state machine.  It must
    never escape the grasp worker: the caller first completes sample 0's
    solve/backward/object update, then starts sample 1.  Keeping that ordering
    is essential because the two ordinary ``ContactQPTorch`` instances share
    process-owned CUDA-Graph static buffers.
    """

    def __init__(self, stage: str):
        super().__init__(f"Batch-2 QP requires ordered single fallback: {stage}")
        self.stage = str(stage)


@dataclass(frozen=True)
class _SolverStateSnapshot:
    num_contact: int
    g_matrix: object
    h_matrix: object
    e_matrix: object
    constraint_cache: dict
    device_cache: dict
    direct_constraint_cache: dict
    qp_gpu_glue: object


class _ConstraintMetricCapture:
    """Capture set_num_contact counters until the B=2 transaction commits."""

    def __init__(self):
        self.counts: dict[str, int] = {}

    def increment(self, name: str, amount: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + int(amount)


class _GraphMetricCapture:
    """Capture one physical single-graph cache interaction transactionally."""

    def __init__(self):
        self.counts: dict[str, int] = {}
        self.times: dict[str, float] = {}
        self.histograms: dict[str, dict[int, int]] = {}

    def increment(self, name: str, amount: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + int(amount)

    def add_time(self, name: str, seconds: float) -> None:
        self.times[name] = self.times.get(name, 0.0) + float(seconds)

    def observe_int(self, name: str, value: int) -> None:
        histogram = self.histograms.setdefault(name, {})
        integer = int(value)
        histogram[integer] = histogram.get(integer, 0) + 1


def _snapshot_solver(solver: ContactQPTorch) -> _SolverStateSnapshot:
    return _SolverStateSnapshot(
        num_contact=solver.num_contact,
        g_matrix=solver.G_matrix,
        h_matrix=solver.h_matrix,
        e_matrix=solver.E_matrix,
        constraint_cache=dict(solver._constraint_cache),
        device_cache=dict(solver._device_cache),
        direct_constraint_cache=dict(solver._direct_constraint_cache),
        qp_gpu_glue=solver._qp_gpu_glue,
    )


def _restore_solver(
    solver: ContactQPTorch, snapshot: _SolverStateSnapshot
) -> None:
    solver.num_contact = snapshot.num_contact
    solver.G_matrix = snapshot.g_matrix
    solver.h_matrix = snapshot.h_matrix
    solver.E_matrix = snapshot.e_matrix
    solver._constraint_cache = dict(snapshot.constraint_cache)
    solver._device_cache = dict(snapshot.device_cache)
    solver._direct_constraint_cache = dict(snapshot.direct_constraint_cache)
    solver._qp_gpu_glue = snapshot.qp_gpu_glue


def _unique_runtimes(solvers) -> tuple[object, ...]:
    runtimes = []
    for solver in solvers:
        runtime = solver.runtime
        if runtime is not None and all(runtime is not item for item in runtimes):
            runtimes.append(runtime)
    return tuple(runtimes)


class Batch2QPTransaction:
    """A B=2 result whose metrics/caches commit only after backward succeeds."""

    def __init__(
        self,
        *,
        owner,
        count: int,
        solvers,
        outcomes,
        solver_snapshots,
        process_constraint_snapshot,
        constraint_metrics,
        metrics,
    ):
        self.owner = owner
        self.count = int(count)
        self.solvers = tuple(solvers)
        self.outcomes = tuple(outcomes)
        self.solver_snapshots = tuple(solver_snapshots)
        self.process_constraint_snapshot = dict(process_constraint_snapshot)
        self.constraint_metrics = tuple(constraint_metrics)
        self.metrics = dict(metrics)
        self._closed = False

    def __iter__(self):
        return iter(self.outcomes)

    def __len__(self):
        return len(self.outcomes)

    def __getitem__(self, index):
        return self.outcomes[index]

    def commit(self) -> None:
        if self._closed:
            return
        self.owner._commit_runtime_metrics(self)
        self._closed = True

    def rollback(self, stage: str) -> None:
        if self._closed:
            raise RuntimeError("Batch-2 QP transaction is already closed")
        rollback_started = time.perf_counter()
        for solver, snapshot in zip(self.solvers, self.solver_snapshots):
            _restore_solver(solver, snapshot)
        qp_single_module._PROCESS_CONSTRAINT_CACHE.clear()
        qp_single_module._PROCESS_CONSTRAINT_CACHE.update(
            self.process_constraint_snapshot
        )
        self.owner._cache.pop(self.count, None)
        from dexonomy.qp.qp_cuda_graph_exact import (
            reset_process_exact_cuda_graph_qp_glue_cache,
        )

        reset_process_exact_cuda_graph_qp_glue_cache()
        for solver in self.solvers:
            solver._qp_gpu_glue = None
        pair_seconds = float(self.metrics["pair_solve_seconds"])
        deferred_wasted_seconds = max(
            0.0,
            rollback_started
            - float(self.metrics["pair_started"])
            - pair_seconds,
        )
        self.owner._record_fallback_metrics(
            self.solvers,
            stage,
            pair_seconds,
            deferred_wasted_seconds=deferred_wasted_seconds,
            metrics=self.metrics,
        )
        self._closed = True


def _solve_cpu_one(
    solver: ContactQPTorch,
    grasp_matrix: np.ndarray,
    gravity: np.ndarray,
):
    """Run one unchanged solver backend; kept separate for order/failure tests."""

    count = grasp_matrix.shape[0]
    solve_kwargs = (
        grasp_matrix,
        gravity,
        solver.G_matrix,
        solver.E_matrix,
        solver.h_matrix,
        solver.solver_type,
    )
    if solver.backend == "clarabel_shadow":
        solution = solve_qp_reference_numpy_interface(*solve_kwargs)
        direct_solution = solve_qp_numpy_interface(
            *solve_kwargs,
            backend="clarabel_cpu",
            G_matrix_sparse=solver._direct_constraint_cache.get(count),
        )
        if (solution is None) != (direct_solution is None):
            raise QPShadowMismatch(
                "Clarabel direct/reference solver-status mismatch"
            )
        if solution is not None and not np.array_equal(solution, direct_solution):
            max_error = float(np.max(np.abs(solution - direct_solution)))
            raise QPShadowMismatch(
                f"Clarabel direct/reference solution mismatch: {max_error}"
            )
        return solution
    return solve_qp_numpy_interface(
        *solve_kwargs,
        backend=solver.backend,
        G_matrix_sparse=solver._direct_constraint_cache.get(count),
    )


class ExactBatch2QPGlue:
    """Process/device-owned cache of exact B=2 graph pairs keyed by NC."""

    def __init__(
        self,
        device: torch.device | str,
        *,
        warmup_iterations: int = 3,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("ExactBatch2QPGlue requires CUDA")
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("ExactBatch2QPGlue requires a CUDA device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError("Current CUDA device does not match batch-2 owner")
        if warmup_iterations < 1:
            raise ValueError("warmup_iterations must be positive")
        self.warmup_iterations = int(warmup_iterations)
        self._pid = os.getpid()
        self._cache: dict[int, tuple[object, object]] = {}

    def _assert_owner(self) -> None:
        if os.getpid() != self._pid:
            raise RuntimeError("Exact batch-2 graph cache crossed a process boundary")
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError("CUDA device changed after batch-2 graph capture")

    def _pair(self, num_contacts: int):
        self._assert_owner()
        num_contacts = int(num_contacts)
        pair = self._cache.get(num_contacts)
        if pair is None:
            pair = make_graphed_exact_batch2_qp_modules(
                num_contacts,
                self.device,
                warmup_iterations=self.warmup_iterations,
            )
            self._cache[num_contacts] = pair
        return pair

    @staticmethod
    def _record_partial_single_graph_metrics(solvers, captures) -> None:
        """Commit physical B=1 residual-cache work used by a partial B=2 pair."""

        prefix = "qp_batch2_partial_single_graph_"
        source_prefix = "qp_cuda_graph_"
        for solver, captured in zip(solvers, captures):
            runtime = solver.runtime
            if runtime is None or captured is None:
                continue
            for name, amount in captured.counts.items():
                if not name.startswith(source_prefix):
                    raise RuntimeError(
                        f"Unexpected partial single-graph counter: {name}"
                    )
                runtime.increment(prefix + name[len(source_prefix) :], amount)
            for name, seconds in captured.times.items():
                if not name.startswith(source_prefix):
                    raise RuntimeError(
                        f"Unexpected partial single-graph timer: {name}"
                    )
                runtime.add_time(prefix + name[len(source_prefix) :], seconds)
            for name, histogram in captured.histograms.items():
                if not name.startswith(source_prefix):
                    raise RuntimeError(
                        f"Unexpected partial single-graph histogram: {name}"
                    )
                target = prefix + name[len(source_prefix) :]
                for value, amount in histogram.items():
                    for _ in range(amount):
                        runtime.observe_int(target, value)

    @staticmethod
    def _record_fallback_metrics(
        solvers,
        stage: str,
        elapsed: float,
        *,
        deferred_wasted_seconds: float = 0.0,
        metrics=None,
    ) -> None:
        if metrics is not None:
            ExactBatch2QPGlue._record_partial_single_graph_metrics(
                solvers,
                metrics["partial_single_graph_metrics"],
            )
        for runtime in _unique_runtimes(solvers):
            runtime.increment("qp_batch2_pair_count")
            runtime.increment("qp_batch2_graph_fallback_count")
            runtime.increment(f"qp_batch2_{stage}_fallback_count")
            runtime.add_time("qp_batch2_pair_seconds", elapsed)
            if deferred_wasted_seconds > 0.0:
                runtime.add_time(
                    "qp_batch2_deferred_wasted_seconds",
                    deferred_wasted_seconds,
                )

    @staticmethod
    def _commit_runtime_metrics(transaction: Batch2QPTransaction) -> None:
        metrics = transaction.metrics
        count = transaction.count
        valid_count = sum(
            outcome.wrench_error is not None
            and outcome.solver_error is None
            for outcome in transaction.outcomes
        )
        ExactBatch2QPGlue._record_partial_single_graph_metrics(
            transaction.solvers,
            metrics["partial_single_graph_metrics"],
        )
        for index, (solver, outcome, captured) in enumerate(zip(
            transaction.solvers,
            transaction.outcomes,
            transaction.constraint_metrics,
        )):
            runtime = solver.runtime
            if runtime is None:
                continue
            for name, amount in captured.counts.items():
                runtime.increment(name, amount)
            runtime.increment("qp_call_count")
            runtime.observe_int("qp_nc", count)
            runtime.observe_int("qp_variable_count", count * 6)
            runtime.observe_int("qp_constraint_count", count * 7 + 1)
            runtime.increment("qp_cuda_graph_preprocess_count")
            runtime.increment("qp_grasp_matrix_d2h_count")
            runtime.increment("qp_grasp_matrix_d2h_bytes", count * 6 * 6 * 4)
            runtime.increment("qp_cuda_sync_count")
            if metrics["center_misses"][index]:
                runtime.increment("qp_gravity_center_h2d_count")
                runtime.increment("qp_gravity_center_h2d_bytes", 3 * 4)
            if solver.backend == "clarabel_shadow" and outcome.solver_error is None:
                runtime.increment("qp_shadow_match_count")
            if outcome.solution_is_none:
                runtime.increment("qp_solution_none_count")
            elif outcome.solver_error is None:
                runtime.increment("qp_solution_h2d_count")
                runtime.increment("qp_solution_h2d_bytes", count * 6 * 4)
                runtime.increment("qp_cuda_graph_residual_count")
                if metrics["downstream_misses"][index]:
                    runtime.increment("qp_e_gravity_h2d_count", 2)
                    runtime.increment(
                        "qp_e_gravity_h2d_bytes",
                        count * 6 * 6 * 4 + 6 * 4,
                    )
            runtime.record_dtype("qp_G", solver.G_matrix)
            runtime.record_dtype("qp_h", solver.h_matrix)

        runtimes = _unique_runtimes(transaction.solvers)
        for runtime in runtimes:
            runtime.add_time(
                "qp_gravity_center_h2d_seconds", metrics["center_seconds"]
            )
            runtime.add_time(
                "qp_cuda_graph_preprocess_seconds", metrics["preprocess_seconds"]
            )
            runtime.add_time(
                "qp_grasp_matrix_d2h_seconds", metrics["d2h_seconds"]
            )
            for solver, seconds, completed in zip(
                transaction.solvers,
                metrics["solver_seconds"],
                metrics["solver_completed"],
            ):
                if not completed:
                    continue
                runtime.add_time(
                    (
                        "qp_clarabel_shadow_seconds"
                        if solver.backend == "clarabel_shadow"
                        else "qp_clarabel_direct_seconds"
                    ),
                    seconds,
                )
            runtime.add_time(
                "qp_solution_h2d_seconds", metrics["solution_h2d_seconds"]
            )
            runtime.add_time(
                "qp_e_gravity_h2d_seconds", metrics["downstream_seconds"]
            )
            runtime.add_time(
                "qp_cuda_graph_residual_seconds", metrics["residual_seconds"]
            )
            runtime.add_time("qp_total_seconds", metrics["pair_solve_seconds"])
            # Preserve the established B=1 cache-counter meaning: every logical
            # sample performs one preprocess lookup, while only samples with a
            # solution perform a residual lookup.  The B=2 physical cache still
            # records its single lookup separately below.
            logical_graph_replays = BATCH_SIZE + valid_count
            if metrics["graph_cache_hit"]:
                runtime.increment(
                    "qp_cuda_graph_cache_hit_count", logical_graph_replays
                )
            else:
                runtime.increment("qp_cuda_graph_cache_miss_count")
                if logical_graph_replays > 1:
                    runtime.increment(
                        "qp_cuda_graph_cache_hit_count",
                        logical_graph_replays - 1,
                    )
                runtime.observe_int("qp_cuda_graph_cache_miss_nc", count)
            for _ in range(logical_graph_replays):
                runtime.observe_int(
                    "qp_cuda_graph_cache_entries", metrics["graph_cache_entries"]
                )
            runtime.add_time(
                "qp_cuda_graph_capture_seconds", metrics["graph_capture_seconds"]
            )
            runtime.increment("qp_batch2_pair_count")
            runtime.increment("qp_batch2_graph_preprocess_replay_count")
            runtime.increment("qp_batch2_grasp_matrix_d2h_count")
            runtime.increment(
                "qp_batch2_grasp_matrix_d2h_bytes", 2 * count * 6 * 6 * 4
            )
            runtime.increment("qp_batch2_cuda_sync_count")
            if valid_count == 2:
                runtime.increment("qp_batch2_residual_pair_count")
            elif valid_count == 1:
                runtime.increment("qp_batch2_residual_single_count")
            runtime.increment(
                "qp_batch2_graph_cache_hit_count"
                if metrics["graph_cache_hit"]
                else "qp_batch2_graph_cache_miss_count"
            )
            runtime.add_time(
                "qp_batch2_graph_capture_seconds", metrics["graph_capture_seconds"]
            )
            runtime.add_time(
                "qp_batch2_pair_seconds", metrics["pair_solve_seconds"]
            )

    @staticmethod
    def _validate_pair(
        solvers: tuple[ContactQPTorch, ContactQPTorch],
        positions: tuple[torch.Tensor, torch.Tensor],
        normals: tuple[torch.Tensor, torch.Tensor],
        gravities: tuple[np.ndarray, np.ndarray],
        gravity_centers: tuple[np.ndarray, np.ndarray],
    ) -> int:
        sequences = (solvers, positions, normals, gravities, gravity_centers)
        if any(len(values) != BATCH_SIZE for values in sequences):
            raise ValueError(
                "Exact batch-2 QP requires exactly two values for every input"
            )
        if not all(isinstance(solver, ContactQPTorch) for solver in solvers):
            raise TypeError("solvers must be ContactQPTorch instances")
        reference = solvers[0]
        compatibility = (
            reference.backend,
            reference.solver_type,
            reference.runtime_backend,
            tuple(float(value) for value in reference.miu_coef),
        )
        for solver in solvers[1:]:
            current = (
                solver.backend,
                solver.solver_type,
                solver.runtime_backend,
                tuple(float(value) for value in solver.miu_coef),
            )
            if current != compatibility:
                raise ValueError("Batch-2 QP solvers must have identical semantics")

        count = int(positions[0].shape[0])
        if count < 1:
            raise ValueError("Exact batch-2 QP requires at least one contact")
        device = positions[0].device
        for position, normal in zip(positions, normals):
            if (
                position.shape != (count, 3)
                or normal.shape != position.shape
                or position.device != device
                or normal.device != device
                or position.dtype != torch.float64
                or normal.dtype != torch.float64
                or not position.requires_grad
                or not normal.requires_grad
            ):
                raise ValueError(
                    "Each batch-2 position/normal must be FP64 grad tensors "
                    "with the same CUDA [N,3] shape"
                )
        if device.type != "cuda":
            raise ValueError("Exact batch-2 QP requires CUDA inputs")
        for gravity, center in zip(gravities, gravity_centers):
            if np.asarray(gravity).shape != (6,):
                raise ValueError("Each gravity must have shape [6]")
            if np.asarray(center).shape != (3,):
                raise ValueError("Each gravity center must have shape [3]")
        return count

    @staticmethod
    def _center_tensor(
        solver: ContactQPTorch,
        center: np.ndarray,
        device: torch.device,
    ) -> tuple[torch.Tensor, bool]:
        center_array = np.asarray(center)
        key = ("gravity_center", str(device), center_array.tobytes())
        if solver._cache_cuda_static() and key in solver._device_cache:
            return solver._device_cache[key], False
        value = torch.from_numpy(center_array).to(
            dtype=torch.float32, device=device
        )
        if solver._cache_cuda_static():
            solver._device_cache[key] = value
        return value, True

    @staticmethod
    def _downstream_tensors(
        solver: ContactQPTorch,
        gravity: np.ndarray,
        device: torch.device,
        count: int,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], bool]:
        gravity_array = np.asarray(gravity)
        key = ("downstream32", str(device), count, gravity_array.tobytes())
        if solver._cache_cuda_static() and key in solver._device_cache:
            return solver._device_cache[key], False
        values = (
            torch.from_numpy(solver.E_matrix).to(
                dtype=torch.float32, device=device
            ),
            torch.from_numpy(gravity_array).to(
                dtype=torch.float32, device=device
            ),
        )
        if solver._cache_cuda_static():
            solver._device_cache[key] = values
        return values, True

    def solve_pair(
        self,
        solvers: tuple[ContactQPTorch, ContactQPTorch],
        positions: tuple[torch.Tensor, torch.Tensor],
        normals: tuple[torch.Tensor, torch.Tensor],
        gravities: tuple[np.ndarray, np.ndarray],
        gravity_centers: tuple[np.ndarray, np.ndarray],
    ) -> Batch2QPTransaction:
        """Solve a same-NC pair, retaining serial Clarabel/failure semantics.

        If both outcomes contain values, their backward passes share the two
        captured graphs and therefore must be launched together, for example
        ``torch.autograd.backward((out0.wrench_error**2,
        out1.wrench_error**2))``.  A future ADMM state machine owns that call;
        this numerical boundary intentionally does not mutate either sample's
        contact-point state.
        """

        count = self._validate_pair(
            solvers, positions, normals, gravities, gravity_centers
        )
        device = positions[0].device
        if device != self.device:
            raise ValueError("Batch-2 inputs are not on the graph-owner device")

        solver_snapshots = tuple(_snapshot_solver(solver) for solver in solvers)
        process_constraint_snapshot = dict(
            qp_single_module._PROCESS_CONSTRAINT_CACHE
        )
        constraint_metrics: list[_ConstraintMetricCapture] = []
        metrics = {
            "pair_started": time.perf_counter(),
            "center_seconds": 0.0,
            "center_misses": [False, False],
            "graph_cache_hit": False,
            "graph_cache_entries": 0,
            "graph_capture_seconds": 0.0,
            "preprocess_seconds": 0.0,
            "d2h_seconds": 0.0,
            "solver_seconds": [0.0, 0.0],
            "solver_completed": [False, False],
            "solution_h2d_seconds": 0.0,
            "downstream_seconds": 0.0,
            "downstream_misses": [False, False],
            "residual_seconds": 0.0,
            "pair_solve_seconds": 0.0,
            "partial_single_graph_metrics": [None, None],
        }

        def restore_attempt() -> None:
            for solver, snapshot in zip(solvers, solver_snapshots):
                _restore_solver(solver, snapshot)
            qp_single_module._PROCESS_CONSTRAINT_CACHE.clear()
            qp_single_module._PROCESS_CONSTRAINT_CACHE.update(
                process_constraint_snapshot
            )
            self._cache.pop(count, None)
            from dexonomy.qp.qp_cuda_graph_exact import (
                reset_process_exact_cuda_graph_qp_glue_cache,
            )

            reset_process_exact_cuda_graph_qp_glue_cache()
            for solver in solvers:
                solver._qp_gpu_glue = None

        def require_single(stage: str, error: Exception):
            restore_attempt()
            self._record_fallback_metrics(
                solvers,
                stage,
                time.perf_counter() - metrics["pair_started"],
                metrics=metrics,
            )
            raise Batch2SingleFallbackRequired(stage) from error

        # Defer the constraint-cache counters until backward commits.  A failed
        # B=2 graph attempt is rolled back before the unchanged single-sample
        # solvers run, so it must not appear as extra logical QP calls.
        for solver in solvers:
            captured = _ConstraintMetricCapture()
            runtime = solver.runtime
            solver.runtime = captured
            try:
                solver.set_num_contact(count)
            except Exception as error:
                solver.runtime = runtime
                require_single("constraint_setup", error)
            finally:
                solver.runtime = runtime
            constraint_metrics.append(captured)
        if not np.array_equal(solvers[0].E_matrix, solvers[1].E_matrix):
            restore_attempt()
            raise ValueError("Batch-2 solvers produced different E matrices")

        center_start = time.perf_counter()
        try:
            center_values = [
                self._center_tensor(solver, center, device)
                for solver, center in zip(solvers, gravity_centers)
            ]
            centers = torch.stack([value for value, _miss in center_values])
            metrics["center_misses"] = [miss for _value, miss in center_values]
            position_batch = torch.stack(positions)
            normal_batch = torch.stack(normals)
        except Exception as error:
            require_single("preprocess_setup", error)
        finally:
            metrics["center_seconds"] = time.perf_counter() - center_start

        metrics["graph_cache_hit"] = count in self._cache
        capture_start = time.perf_counter()
        try:
            preprocess, residual = self._pair(count)
        except Exception as error:
            require_single("capture", error)
        finally:
            if not metrics["graph_cache_hit"]:
                metrics["graph_capture_seconds"] = (
                    time.perf_counter() - capture_start
                )
        metrics["graph_cache_entries"] = len(self._cache)

        preprocess_start = time.perf_counter()
        try:
            grasp_batch = preprocess(position_batch, normal_batch, centers)
        except Exception as error:
            require_single("preprocess", error)
        finally:
            metrics["preprocess_seconds"] = (
                time.perf_counter() - preprocess_start
            )

        d2h_start = time.perf_counter()
        try:
            # This is the pair's single mandatory preprocess synchronization.
            grasp_numpy = grasp_batch.detach().cpu().numpy()
        except Exception as error:
            require_single("preprocess_sync", error)
        finally:
            metrics["d2h_seconds"] = time.perf_counter() - d2h_start

        solutions: list[np.ndarray | None] = [None, None]
        ordinary_errors: list[Exception | None] = [None, None]
        # Do not parallelize or vectorize this loop.  Its order is part of the
        # production candidate's exact solver/failure contract.
        for index in range(BATCH_SIZE):
            solver_start = time.perf_counter()
            try:
                solutions[index] = _solve_cpu_one(
                    solvers[index], grasp_numpy[index], np.asarray(gravities[index])
                )
                metrics["solver_completed"][index] = True
            except (QPShadowMismatch, QPExactCudaGraphFailure):
                restore_attempt()
                raise
            except Exception as error:
                ordinary_errors[index] = error
            finally:
                metrics["solver_seconds"][index] = (
                    time.perf_counter() - solver_start
                )

        valid = [
            index
            for index in range(BATCH_SIZE)
            if solutions[index] is not None and ordinary_errors[index] is None
        ]
        wrench_errors: list[torch.Tensor | None] = [None, None]
        solution_start = time.perf_counter()
        try:
            if len(valid) == BATCH_SIZE:
                solution_batch = torch.from_numpy(
                    np.stack(
                        [
                            np.asarray(solution).reshape(-1, 6)
                            for solution in solutions
                        ]
                    )
                ).to(dtype=torch.float32, device=device).detach()
            elif len(valid) == 1:
                index = valid[0]
                solution_batch = torch.from_numpy(
                    np.asarray(solutions[index]).reshape(-1, 6)
                ).to(dtype=torch.float32, device=device).detach()
        except Exception as error:
            require_single("solution_h2d", error)
        finally:
            metrics["solution_h2d_seconds"] = (
                time.perf_counter() - solution_start
            )

        downstream_values = {}
        downstream_start = time.perf_counter()
        try:
            for index in valid:
                values, miss = self._downstream_tensors(
                    solvers[index], gravities[index], device, count
                )
                downstream_values[index] = values
                metrics["downstream_misses"][index] = miss
        except Exception as error:
            require_single("residual_setup", error)
        finally:
            metrics["downstream_seconds"] = (
                time.perf_counter() - downstream_start
            )

        residual_start = time.perf_counter()
        try:
            if len(valid) == BATCH_SIZE:
                e_matrix = downstream_values[0][0]
                gravity_batch = torch.stack(
                    [downstream_values[index][1] for index in range(BATCH_SIZE)]
                )
                error_batch = residual(
                    grasp_batch, solution_batch, e_matrix, gravity_batch
                )
                wrench_errors = [error_batch[0], error_batch[1]]
            elif len(valid) == 1:
                # Preserve the validated single-sample graph for the survivor;
                # the other sample immediately enters its original fallback.
                index = valid[0]
                e_matrix, gravity = downstream_values[index]
                solver_runtime = solvers[index].runtime
                graph_metrics = _GraphMetricCapture()
                metrics["partial_single_graph_metrics"][index] = graph_metrics
                solvers[index].runtime = graph_metrics
                try:
                    wrench_errors[index] = solvers[index]._graph_residual(
                        grasp_batch[index], solution_batch, e_matrix, gravity
                    )
                finally:
                    solvers[index].runtime = solver_runtime
        except Exception as error:
            require_single("residual", error)
        finally:
            metrics["residual_seconds"] = time.perf_counter() - residual_start

        outcomes = tuple(
            Batch2QPSampleOutcome(wrench_errors[index], ordinary_errors[index])
            for index in range(BATCH_SIZE)
        )
        metrics["pair_solve_seconds"] = (
            time.perf_counter() - metrics["pair_started"]
        )
        return Batch2QPTransaction(
            owner=self,
            count=count,
            solvers=solvers,
            outcomes=outcomes,
            solver_snapshots=solver_snapshots,
            process_constraint_snapshot=process_constraint_snapshot,
            constraint_metrics=constraint_metrics,
            metrics=metrics,
        )


_PROCESS_PID = os.getpid()
_PROCESS_GLUE: dict[tuple[torch.device, int], ExactBatch2QPGlue] = {}


def reset_process_exact_batch2_qp_glue_cache() -> None:
    """Drop every batch-2 graph owner in the current interpreted process."""

    global _PROCESS_PID
    _PROCESS_GLUE.clear()
    _PROCESS_PID = os.getpid()


def get_process_exact_batch2_qp_glue(
    device: torch.device | str,
    *,
    warmup_iterations: int = 3,
) -> ExactBatch2QPGlue:
    """Return the fixed-B=2 graph owner for this PID/device/configuration."""

    global _PROCESS_PID
    pid = os.getpid()
    if pid != _PROCESS_PID:
        _PROCESS_GLUE.clear()
        _PROCESS_PID = pid
    canonical = torch.device(device)
    if canonical.type != "cuda":
        raise ValueError("Exact batch-2 process cache requires CUDA")
    if canonical.index is None:
        canonical = torch.device("cuda", torch.cuda.current_device())
    key = (canonical, int(warmup_iterations))
    glue = _PROCESS_GLUE.get(key)
    if glue is None:
        glue = ExactBatch2QPGlue(
            canonical, warmup_iterations=warmup_iterations
        )
        _PROCESS_GLUE[key] = glue
    return glue
