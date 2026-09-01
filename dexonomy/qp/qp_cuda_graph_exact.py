"""Process-local cache for the validated production CUDA-Graph QP islands.

CUDA ``ContactQPTorch`` selects this path automatically.  It contains no solver
logic: Clarabel and construction of its P/q/G/h inputs remain in
``ContactQPTorch``.  The two methods replace only the existing Torch operations
immediately before and after that unchanged CPU boundary.
"""

from __future__ import annotations

import os
import time
from collections import OrderedDict
from dataclasses import dataclass

import torch

from dexonomy.qp.qp_cuda_graph_prototype import make_graphed_qp_modules


_PROCESS_GLUE_PID = os.getpid()
_PROCESS_GLUE_CACHE: dict[
    tuple[torch.device, int | None, int], "ExactCudaGraphQPGlue"
] = {}


@dataclass(frozen=True)
class CudaGraphQPStats:
    graph_pairs: int
    contact_counts: tuple[int, ...]
    cache_hits: int
    cache_misses: int
    evictions: int
    capture_seconds: float


class ExactCudaGraphQPGlue:
    """Process-local, lazy graph cache keyed by Sharpa contact count.

    A worker must construct this after pinning its CUDA device.  Calls are
    sequential within one ADMM sample/worker: preprocess, unchanged CPU solve,
    residual, then backward.  The class intentionally rejects FP32 projected
    positions/normals because the validated production path supplies FP64 at
    this boundary.
    """

    def __init__(
        self,
        device: torch.device | str,
        *,
        max_contact_graphs: int | None = None,
        warmup_iterations: int = 3,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("ExactCudaGraphQPGlue requires CUDA")
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("ExactCudaGraphQPGlue requires a CUDA device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if max_contact_graphs is not None and max_contact_graphs < 1:
            raise ValueError("max_contact_graphs must be positive or None")
        if warmup_iterations < 1:
            raise ValueError("warmup_iterations must be positive")
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError(
                f"Current CUDA device {torch.cuda.current_device()} does not "
                f"match graph device {self.device.index}"
            )
        self.max_contact_graphs = max_contact_graphs
        self.warmup_iterations = int(warmup_iterations)
        self._pid = os.getpid()
        self._cache = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0
        self._evictions = 0
        self._capture_seconds = 0.0

    def _assert_process_and_device(self) -> None:
        if os.getpid() != self._pid:
            raise RuntimeError(
                "CUDA Graph cache crossed a process boundary; construct it "
                "inside each spawned, device-pinned worker"
            )
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError("CUDA device changed after graph-cache construction")

    def _pair(self, num_contacts: int):
        self._assert_process_and_device()
        num_contacts = int(num_contacts)
        pair = self._cache.get(num_contacts)
        if pair is not None:
            self._cache.move_to_end(num_contacts)
            self._cache_hits += 1
            return pair
        self._cache_misses += 1
        capture_start = time.perf_counter()
        try:
            pair = make_graphed_qp_modules(
                num_contacts,
                self.device,
                position_dtype=torch.float64,
                warmup_iterations=self.warmup_iterations,
            )
        finally:
            # Include failed attempts: strict workers flush their cumulative
            # runtime in ``finally``, so a capture failure remains diagnosable.
            self._capture_seconds += time.perf_counter() - capture_start
        self._cache[num_contacts] = pair
        if (
            self.max_contact_graphs is not None
            and len(self._cache) > self.max_contact_graphs
        ):
            self._cache.popitem(last=False)
            self._evictions += 1
        return pair

    def preprocess(
        self,
        position: torch.Tensor,
        normal: torch.Tensor,
        gravity_center: torch.Tensor,
    ) -> torch.Tensor:
        """Return the validated bitwise-identical FP32 grasp matrix."""
        if (
            position.device != self.device
            or normal.device != self.device
            or gravity_center.device != self.device
        ):
            raise ValueError("QP tensors are not on the graph-cache device")
        if position.dtype != torch.float64 or normal.dtype != torch.float64:
            raise TypeError("Validated CUDA Graph QP inputs must be FP64")
        if (
            position.shape != normal.shape
            or position.ndim != 2
            or position.shape[0] < 1
            or position.shape[1] != 3
        ):
            raise ValueError("position/normal must share shape [N, 3]")
        if gravity_center.dtype != torch.float32 or gravity_center.shape != (3,):
            raise TypeError("gravity_center must be FP32 [3]")
        if not position.requires_grad or not normal.requires_grad:
            raise ValueError("position/normal must require gradients")
        preprocess, _ = self._pair(position.shape[0])
        return preprocess(position, normal, gravity_center)

    def residual(
        self,
        grasp_matrix: torch.Tensor,
        solution: torch.Tensor,
        e_matrix: torch.Tensor,
        gravity: torch.Tensor,
    ) -> torch.Tensor:
        """Return the validated bitwise-identical scalar wrench error."""
        if any(
            value.device != self.device
            for value in (grasp_matrix, solution, e_matrix, gravity)
        ):
            raise ValueError("Residual tensors are not on the graph-cache device")
        if (
            grasp_matrix.dtype != torch.float32
            or grasp_matrix.ndim != 3
            or grasp_matrix.shape[0] < 1
            or grasp_matrix.shape[1:] != (6, 6)
        ):
            raise TypeError("grasp_matrix must be FP32 [N, 6, 6]")
        count = grasp_matrix.shape[0]
        if solution.dtype != torch.float32 or solution.shape != (count, 6):
            raise TypeError("solution must be FP32 [N, 6]")
        if e_matrix.dtype != torch.float32 or e_matrix.shape != (count, 6, 6):
            raise TypeError("e_matrix must be FP32 [N, 6, 6]")
        if gravity.dtype != torch.float32 or gravity.shape != (6,):
            raise TypeError("gravity must be FP32 [6]")
        if not grasp_matrix.requires_grad:
            raise ValueError("grasp_matrix must require gradients")
        _, residual = self._pair(grasp_matrix.shape[0])
        return residual(grasp_matrix, solution, e_matrix, gravity)

    def stats(self) -> CudaGraphQPStats:
        return CudaGraphQPStats(
            graph_pairs=len(self._cache),
            contact_counts=tuple(sorted(self._cache)),
            cache_hits=self._cache_hits,
            cache_misses=self._cache_misses,
            evictions=self._evictions,
            capture_seconds=self._capture_seconds,
        )

    def metric_snapshot(self) -> tuple[int, int, int, float, int]:
        """Cheap counters for hot-path runtime aggregation (no key sorting)."""

        return (
            self._cache_hits,
            self._cache_misses,
            self._evictions,
            self._capture_seconds,
            len(self._cache),
        )


def _canonical_cuda_device(device: torch.device | str) -> torch.device:
    canonical = torch.device(device)
    if canonical.type != "cuda":
        raise ValueError("Exact CUDA Graph QP process cache requires CUDA")
    if canonical.index is None:
        canonical = torch.device("cuda", torch.cuda.current_device())
    return canonical


def reset_process_exact_cuda_graph_qp_glue_cache() -> None:
    """Drop graphs owned by the current/interpreted process.

    Worker initializers call this before pinning a CUDA device.  The PID marker
    also makes a forked child discard inherited Python references rather than
    ever replaying a graph captured by its parent.
    """

    global _PROCESS_GLUE_PID
    _PROCESS_GLUE_CACHE.clear()
    _PROCESS_GLUE_PID = os.getpid()


def get_process_exact_cuda_graph_qp_glue(
    device: torch.device | str,
    *,
    max_contact_graphs: int | None = None,
    warmup_iterations: int = 3,
) -> ExactCudaGraphQPGlue:
    """Return one sequential graph owner for this PID/device/configuration."""

    global _PROCESS_GLUE_PID
    current_pid = os.getpid()
    if current_pid != _PROCESS_GLUE_PID:
        # A CUDA graph is never valid across fork.  Do not call methods on the
        # inherited owners; merely release the child-side Python references.
        _PROCESS_GLUE_CACHE.clear()
        _PROCESS_GLUE_PID = current_pid
    canonical_device = _canonical_cuda_device(device)
    key = (
        canonical_device,
        max_contact_graphs,
        int(warmup_iterations),
    )
    glue = _PROCESS_GLUE_CACHE.get(key)
    if glue is None:
        glue = ExactCudaGraphQPGlue(
            canonical_device,
            max_contact_graphs=max_contact_graphs,
            warmup_iterations=warmup_iterations,
        )
        _PROCESS_GLUE_CACHE[key] = glue
    return glue
