#!/usr/bin/env python3
"""Lab-only real-H100 gate for four independent scalar Sharpa lanes.

This module is deliberately located below ``tools/accel_lab/tests``.  It is
not imported by a production entry point and it never edits production source,
the original templates, or an existing output tree.

The candidate is *not* a numerical batch.  Four host lanes retain the scalar
operation order and each owns a distinct Torch stream, CUDA-Graph glue/static
buffers, and Warp output scratch.  A lane blocks on its own D2H/Clarabel and
MuJoCo work while peer host lanes may submit their independent GPU islands.

There are two separate runtime gates:

``exact``
    Runs a normal four-lane candidate and a fault-injected candidate for all
    100 ADMM steps.  Every r4 boundary is raw-byte compared with the frozen
    ``persistent_owner_exact_nc16_w8_job62495_r4`` authority.  A failed lane
    publishes no partial trace; after peers finish it is rebuilt from its
    immutable input and scalar-replayed for all 100 steps.  This conservative
    restart is the lane-local fallback and avoids pretending that a partial
    MuJoCo snapshot is complete.

``timing``
    Is admitted only by a passing, source-matching ``exact`` artifact.  It
    measures current four-process MPS, the event candidate, and current MPS
    again on the same inputs/allocation.  Trace/shadow overhead is disabled,
    every output is compared with the exact authority, and promotion requires
    ``min(A1, A2) / B >= 1.08`` with no candidate fallback.

No GPU or Slurm command is run by import, static audit, or unit tests.  The
``exact`` and ``timing`` commands are intended for a later allocation-owned
launcher after the parent has verified the Slurm step and GPU UUID.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
import traceback
from typing import Any, Iterable, Sequence


REPOSITORY = Path(__file__).resolve().parents[3]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

LANES = 4
ADMM_STEPS = 100
NC = 16
MINIMUM_SPEEDUP = 1.08
MAX_BASELINE_RELATIVE_SPREAD = 0.10
FAULT = {"lane": 1, "step": 2, "stage": "fresh_clarabel"}
SAMPLED_TIMELINE_STEPS = frozenset((10, 50, 90))
MODE_ORDER = ("current_mps_before", "event_pipeline", "current_mps_after")

R4_ROOT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/"
    "persistent_owner_exact_nc16_w8_job62495_r4"
)
R4_REPORT = R4_ROOT / "report.json"
R4_SCALAR_SPEC = R4_ROOT / "scalar_spec.json"
R4_TRACE = R4_ROOT / "scalar/owner_trace.json"
R4_SCIENTIFIC_ROOT = R4_ROOT / "scalar"
CPU_ADMISSION_REPORT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_event_pipeline/"
    "cpu_static_20260827_r1/report.json"
)
CPU_STATIC_REPORT = CPU_ADMISSION_REPORT.with_name("static_gate.json")
BREAKDOWN_REPORT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/"
    "persistent_owner_breakdown_nc16_w8_job62495_r1/report.json"
)
TEMPLATE_ROOT = REPOSITORY / "assets/hand/sharpa/init_tmpl"

PRODUCTION_DEPENDENCIES = (
    REPOSITORY / "dexonomy/op/gen_grasp_admm.py",
    REPOSITORY / "dexonomy/qp/qp_single.py",
    REPOSITORY / "dexonomy/qp/qp_cuda_graph_exact.py",
    REPOSITORY / "dexonomy/util/admm_mesh_query.py",
    REPOSITORY / "dexonomy/util/warp_util.py",
)

R4_PHASES = (
    "projection",
    "backward",
    "object_commit",
    "hand_dual_commit",
)


class GateError(RuntimeError):
    """The event-pipeline gate cannot make a safe promotion decision."""


class InjectedLaneFault(RuntimeError):
    """One-shot lab fault proving that only one lane is replayed."""


@contextmanager
def _temporary_torch_default_device(torch_module, target: Any):
    """Set and restore one host thread's Torch default device fail-closed."""

    target = torch_module.device(target)
    previous = torch_module.device(torch_module.get_default_device())
    audit = {
        "before": str(previous),
        "target": str(target),
        "during": None,
        "probe_device": None,
        "after": None,
    }
    torch_module.set_default_device(target)
    try:
        observed = torch_module.device(torch_module.get_default_device())
        probe = torch_module.empty((0,))
        audit["during"] = str(observed)
        audit["probe_device"] = str(probe.device)
        if observed != target or probe.device != target:
            raise GateError(
                "thread-local Torch default device did not take effect: "
                f"target={target}, observed={observed}, probe={probe.device}"
            )
        yield audit
    finally:
        torch_module.set_default_device(previous)
        restored = torch_module.device(torch_module.get_default_device())
        audit["after"] = str(restored)
        if restored != previous:
            raise GateError(
                "thread-local Torch default device was not restored: "
                f"expected={previous}, observed={restored}"
            )


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _write_json_fresh(path: Path, value: Any) -> None:
    if path.exists() or path.is_symlink():
        raise GateError(f"refusing to overwrite existing path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def _snapshot_files(root: Path, pattern: str = "**/*") -> dict[str, str]:
    if not root.exists():
        return {}
    return {
        path.relative_to(root).as_posix(): _sha256_file(path)
        for path in sorted(root.glob(pattern))
        if path.is_file()
    }


def _scientific_manifest(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for name in ("grasp_data", "debug"):
        base = root / name
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file():
                result[f"{name}/{path.relative_to(base).as_posix()}"] = (
                    _sha256_file(path)
                )
    return result


def _raw_leaf(value: Any) -> dict[str, Any]:
    import numpy as np

    try:
        import torch
    except ImportError:  # pragma: no cover - GPU child always has Torch.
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


def _raw_array_diagnostic(actual: Any, expected: Any) -> dict[str, Any]:
    """Describe the first raw mismatch without introducing a tolerance."""

    import numpy as np

    try:
        import torch
    except ImportError:  # pragma: no cover - GPU child always has Torch.
        torch = None

    def as_array(value: Any) -> np.ndarray:
        if torch is not None and isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        return np.ascontiguousarray(np.asarray(value))

    left = as_array(actual)
    right = as_array(expected)
    same_dtype = left.dtype == right.dtype
    same_shape = left.shape == right.shape
    left_bytes = left.tobytes(order="C")
    right_bytes = right.tobytes(order="C")
    raw_equal = bool(same_dtype and same_shape and left_bytes == right_bytes)
    first_byte = None
    first_element = None
    if not raw_equal and same_dtype and same_shape:
        limit = min(len(left_bytes), len(right_bytes))
        byte_index = next(
            (index for index in range(limit) if left_bytes[index] != right_bytes[index]),
            limit if len(left_bytes) != len(right_bytes) else None,
        )
        if byte_index is not None:
            first_byte = {
                "offset": int(byte_index),
                "actual": (
                    int(left_bytes[byte_index]) if byte_index < len(left_bytes) else None
                ),
                "expected": (
                    int(right_bytes[byte_index])
                    if byte_index < len(right_bytes)
                    else None
                ),
            }
            if byte_index < limit and left.dtype.itemsize:
                flat_index = int(byte_index // left.dtype.itemsize)
                first_element = {
                    "flat_index": flat_index,
                    "index": list(np.unravel_index(flat_index, left.shape)),
                    "actual": repr(left.reshape(-1)[flat_index].item()),
                    "expected": repr(right.reshape(-1)[flat_index].item()),
                    "actual_element_hex": left.reshape(-1)[flat_index : flat_index + 1]
                    .tobytes()
                    .hex(),
                    "expected_element_hex": right.reshape(-1)[flat_index : flat_index + 1]
                    .tobytes()
                    .hex(),
                }
    return {
        "raw_equal": raw_equal,
        "same_dtype": bool(same_dtype),
        "same_shape": bool(same_shape),
        "actual": {
            "dtype": str(left.dtype),
            "shape": list(left.shape),
            "nbytes": len(left_bytes),
            "sha256": _sha256_bytes(left_bytes),
        },
        "expected": {
            "dtype": str(right.dtype),
            "shape": list(right.shape),
            "nbytes": len(right_bytes),
            "sha256": _sha256_bytes(right_bytes),
        },
        "first_different_byte": first_byte,
        "first_different_element": first_element,
    }


class _TraceBook:
    """Lane-local trace; no lock or cross-lane mutable value is required."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self._rows: dict[tuple[int, int, str], dict[str, Any]] = {}

    def add(self, lane: int, step: int, phase: str, **fields: Any) -> None:
        if not self.enabled:
            return
        key = (int(lane), int(step), str(phase))
        if key in self._rows:
            raise GateError(f"duplicate trace row: {key}")
        self._rows[key] = {
            name: _raw_leaf(value) for name, value in sorted(fields.items())
        }

    def payload(self) -> list[dict[str, Any]]:
        return [
            {
                "lane": lane,
                "iteration": step,
                "phase": phase,
                "fields": self._rows[(lane, step, phase)],
            }
            for lane, step, phase in sorted(self._rows)
        ]


@dataclass(frozen=True)
class Authority:
    report: dict[str, Any]
    scalar_spec: dict[str, Any]
    input_paths: tuple[str, ...]
    input_sha256: dict[str, str]
    trace: tuple[dict[str, Any], ...]
    scientific_manifest: dict[str, str]
    scene_key: tuple[str, ...]


def load_authority() -> Authority:
    for path in (
        R4_REPORT,
        R4_SCALAR_SPEC,
        R4_TRACE,
        CPU_ADMISSION_REPORT,
        CPU_STATIC_REPORT,
        BREAKDOWN_REPORT,
    ):
        if not path.is_file():
            raise GateError(f"required frozen evidence is missing: {path}")
    report = _load_json(R4_REPORT)
    scalar_spec = _load_json(R4_SCALAR_SPEC)
    if not report.get("passed"):
        raise GateError("r4 exactness authority did not pass")
    if int(report["scope"]["admm_steps"]) != ADMM_STEPS:
        raise GateError("r4 authority is not a 100-step run")
    if int(report["scope"]["nc"]) != NC:
        raise GateError("r4 authority is not NC=16")
    paths = tuple(str(Path(path).resolve()) for path in scalar_spec["input_paths"][:LANES])
    if len(paths) != LANES or len(set(paths)) != LANES:
        raise GateError("r4 authority does not expose four unique leading inputs")
    expected_input_hashes = report["gates"]["selected_inputs_immutable"]["sha256"]
    input_hashes = {path: _sha256_file(Path(path)) for path in paths}
    if any(expected_input_hashes.get(path) != digest for path, digest in input_hashes.items()):
        raise GateError("selected input bytes differ from r4 authority")

    trace_payload = _load_json(R4_TRACE)
    trace = tuple(row for row in trace_payload if int(row["lane"]) < LANES)
    expected_rows = LANES * ADMM_STEPS * len(R4_PHASES)
    if len(trace) != expected_rows:
        raise GateError(f"r4 trace rows {len(trace)} != {expected_rows}")
    if {row["phase"] for row in trace} != set(R4_PHASES):
        raise GateError("r4 trace phase inventory drifted")

    relative_inputs = {
        Path(path).relative_to(Path(scalar_spec["config"]["init_dir"])).as_posix()
        for path in paths
    }
    full_manifest = _scientific_manifest(R4_SCIENTIFIC_ROOT)
    selected_manifest = {
        key: value
        for key, value in full_manifest.items()
        if key.split("/", 1)[1] in relative_inputs
    }
    return Authority(
        report=report,
        scalar_spec=scalar_spec,
        input_paths=paths,
        input_sha256=input_hashes,
        trace=trace,
        scientific_manifest=selected_manifest,
        scene_key=tuple(report["scope"]["scene_key"]),
    )


def rebase_config(authority: Authority, output_root: Path, gpu: int) -> dict[str, Any]:
    config = copy.deepcopy(authority.scalar_spec["config"])
    config["grasp_dir"] = str(output_root / "grasp_data")
    config["debug_dir"] = str(output_root / "debug")
    config["n_worker"] = LANES
    config["strict_worker_errors"] = True
    config["legacy_api"] = False
    config["hand_name"] = "sharpa"
    grasp = config["op"]["grasp"]
    grasp.update(
        {
            "device": "cuda",
            "gpus": [int(gpu)],
            "process_per_gpu": LANES,
            "worker_pool_mode": "isolated_per_gpu",
            "mesh_task_schedule": "scene_local",
            "mesh_query_backend": "warp_raw",
            "mujoco_model_backend": "scene_cache",
            "mujoco_model_cache_size": max(LANES, 8),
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
            "runtime_metrics_dir": str(output_root / "runtime_metrics"),
        }
    )
    return config


def performance_decision(a1: float, b: float, a2: float) -> dict[str, Any]:
    walls = tuple(float(value) for value in (a1, b, a2))
    if any(not math.isfinite(value) or value <= 0 for value in walls):
        raise GateError(f"invalid A/B/A walls: {walls}")
    speedup = min(walls[0], walls[2]) / walls[1]
    baseline_mean = statistics.fmean((walls[0], walls[2]))
    spread = abs(walls[0] - walls[2]) / baseline_mean
    return {
        "sequence": list(MODE_ORDER),
        "walls_seconds": dict(zip(MODE_ORDER, walls)),
        "comparison_uses_faster_a_bracket": True,
        "conservative_speedup": speedup,
        "minimum_speedup": MINIMUM_SPEEDUP,
        "baseline_relative_spread": spread,
        "maximum_baseline_relative_spread": MAX_BASELINE_RELATIVE_SPREAD,
        "stable_bracket": spread <= MAX_BASELINE_RELATIVE_SPREAD,
        "passed": bool(
            speedup >= MINIMUM_SPEEDUP
            and spread <= MAX_BASELINE_RELATIVE_SPREAD
        ),
    }


def static_audit() -> dict[str, Any]:
    authority = load_authority()
    cpu = _load_json(CPU_ADMISSION_REPORT)
    static = _load_json(CPU_STATIC_REPORT)
    breakdown = _load_json(BREAKDOWN_REPORT)
    source_hashes = {str(path): _sha256_file(path) for path in PRODUCTION_DEPENDENCIES}
    r4_hashes = authority.report["gates"]["production_dependencies_immutable"][
        "sha256"
    ]
    r4_overlap = {
        path: digest for path, digest in source_hashes.items() if path in r4_hashes
    }
    r4_sources_unchanged = all(r4_hashes[path] == digest for path, digest in r4_overlap.items())
    templates = _snapshot_files(TEMPLATE_ROOT, "*.npy")
    checks = {
        "cpu_admission_passed": bool(cpu.get("passed")),
        "cpu_static_passed": bool(static.get("passed")),
        "r4_exact_authority_passed": bool(authority.report.get("passed")),
        "r4_source_overlap_unchanged": r4_sources_unchanged,
        "r4_trace_has_all_4x100x4_rows": len(authority.trace)
        == LANES * ADMM_STEPS * len(R4_PHASES),
        "original_template_inventory_is_33": len(templates) == 33,
        "breakdown_was_100_steps": int(breakdown["scope"]["admm_steps"])
        == ADMM_STEPS,
        "breakdown_rejects_shared_mutable_state": bool(
            breakdown["state_ownership_and_ipc_audit"]["passed"]
        ),
    }
    return {
        "schema": "dexonomy-real-event-pipeline-static-v1",
        "scope": "static/CPU only; no Torch, Warp, CUDA or Slurm initialization",
        "candidate": {
            "lanes": LANES,
            "admm_steps": ADMM_STEPS,
            "numerical_batching": False,
            "per_lane_operation_order": [
                "warp_projection",
                "qp_preprocess_d2h",
                "fresh_clarabel",
                "residual_backward",
                "warp_object_commit",
                "sharpa_mujoco_dual",
            ],
            "mutable_owners_per_lane": [
                "torch.cuda.Stream",
                "ExactCudaGraphQPGlue and graph static buffers",
                "Warp output tensors and persistent external-stream wrapper",
                "MuJoCo cloned env/data",
                "ContactQPTorch caches",
            ],
            "shared_read_only": [
                "Warp mesh/BVH handle",
                "object vertices/normals/faces",
                "MuJoCo compiled model metadata",
            ],
            "fallback": (
                "discard only the failed lane, publish no partial trace, then "
                "rebuild that input and scalar-replay all 100 steps after peers finish"
            ),
        },
        "authority": {
            "r4_report": str(R4_REPORT),
            "r4_report_sha256": _sha256_file(R4_REPORT),
            "selected_inputs": list(authority.input_paths),
            "selected_scientific_file_count": len(authority.scientific_manifest),
            "breakdown_report": str(BREAKDOWN_REPORT),
            "cpu_admission_report": str(CPU_ADMISSION_REPORT),
        },
        "source_sha256": source_hashes,
        "checks": checks,
        "passed": all(checks.values()),
        "runtime_authorized_by_static_audit": False,
        "runtime_note": (
            "A parent allocation owner must separately verify a free Slurm step, "
            "the exact GPU UUID, MPS v4 pipe, and CPU affinity before exact/timing."
        ),
    }


@dataclass
class _CudaSpan:
    lane: int
    step: int
    stage: str
    start: Any
    end: Any


@dataclass
class _Timeline:
    lane: int
    host_origin: float
    origin_event: Any
    enabled: bool
    host_spans: list[dict[str, Any]] = field(default_factory=list)
    cuda_spans: list[_CudaSpan] = field(default_factory=list)

    def host(self, step: int, stage: str, started: float, ended: float) -> None:
        if self.enabled:
            self.host_spans.append(
                {
                    "lane": self.lane,
                    "step": int(step),
                    "stage": str(stage),
                    "start_ms": (started - self.host_origin) * 1000.0,
                    "end_ms": (ended - self.host_origin) * 1000.0,
                }
            )

    def begin_cuda(self, step: int, stage: str, stream) -> Any | None:
        if not self.enabled or int(step) not in SAMPLED_TIMELINE_STEPS:
            return None
        import torch

        event = torch.cuda.Event(enable_timing=True)
        event.record(stream)
        return event

    def end_cuda(self, step: int, stage: str, stream, started) -> None:
        if started is None:
            return
        import torch

        ended = torch.cuda.Event(enable_timing=True)
        ended.record(stream)
        self.cuda_spans.append(
            _CudaSpan(self.lane, int(step), str(stage), started, ended)
        )

    def payload(self) -> dict[str, Any]:
        cuda = []
        for span in self.cuda_spans:
            cuda.append(
                {
                    "lane": span.lane,
                    "step": span.step,
                    "stage": span.stage,
                    "start_ms": float(self.origin_event.elapsed_time(span.start)),
                    "end_ms": float(self.origin_event.elapsed_time(span.end)),
                }
            )
        return {"host_spans": list(self.host_spans), "cuda_spans": cuda}


class _LaneWarpQuery:
    """Read-only shared Warp mesh with lane-private outputs and stream owner."""

    def __init__(self, source, torch_stream) -> None:
        import torch
        import warp as wp

        self.device = source.device
        self.wp_device = source.wp_device
        self.mesh = source.mesh
        self.vertices = source.vertices
        self.normals = source.normals
        self.faces = source.faces
        self.out_points = torch.empty((0, 3), dtype=torch.float32, device=self.device)
        self.out_distances = torch.empty((0,), dtype=torch.float32, device=self.device)
        self.out_faces = torch.empty((0,), dtype=torch.int32, device=self.device)
        self.out_barycentric = torch.empty(
            (0, 2), dtype=torch.float32, device=self.device
        )
        # Retaining this wrapper avoids Warp 1.8's external-stream registry
        # lifetime bug from a temporary wrapper unregistering a live owner.
        self.wp_stream = wp.stream_from_torch(torch_stream)

    def query(self, points):
        import torch
        import warp as wp

        from dexonomy.util.warp_util import query_mesh_closest_no_sign

        if points.dtype != torch.float32 or points.device != self.device:
            raise ValueError(
                f"Warp mesh query requires FP32 points on {self.device}, "
                f"got {points.dtype} on {points.device}"
            )
        count = points.shape[0]
        if self.out_points.shape[0] != count:
            self.out_points = torch.empty_like(points)
            self.out_distances = torch.empty(
                count, dtype=torch.float32, device=self.device
            )
            self.out_faces = torch.empty(
                count, dtype=torch.int32, device=self.device
            )
            self.out_barycentric = torch.empty(
                (count, 2), dtype=torch.float32, device=self.device
            )
        wp.launch(
            kernel=query_mesh_closest_no_sign,
            dim=count,
            inputs=[
                wp.from_torch(points.contiguous(), dtype=wp.vec3),
                self.mesh.id,
            ],
            outputs=[
                wp.from_torch(self.out_points, dtype=wp.vec3),
                wp.from_torch(self.out_distances, dtype=wp.float32),
                wp.from_torch(self.out_faces, dtype=wp.int32),
                wp.from_torch(self.out_barycentric, dtype=wp.vec2),
            ],
            stream=self.wp_stream,
        )
        face_ids = self.out_faces.to(torch.int64)
        triangles = self.faces[face_ids]
        return (
            self.out_points,
            self.out_distances,
            self.vertices[triangles],
            self.normals[triangles],
            face_ids,
            self.out_barycentric,
        )


@dataclass
class _LaneResources:
    lane: int
    stream: Any
    graph_glue: Any
    warp_query: _LaneWarpQuery


@dataclass
class _LaneResult:
    lane: int
    state: Any | None
    r4_trace: _TraceBook
    boundary_trace: _TraceBook
    timeline: _Timeline
    failure: str | None = None
    failed_step: int | None = None
    failed_stage: str | None = None
    default_device_audit: dict[str, Any] | None = None


def _assert_runtime_environment(expected_uuid: str, required_cpus: int) -> str:
    from tools.accel_lab import grasp_persistent_owner_gate as owner_gate

    mps_pipe = os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
    if not mps_pipe or not Path(mps_pipe).is_dir():
        raise GateError("real event gate requires an allocation-local MPS pipe")
    threads = {
        name: os.environ.get(name)
        for name in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    }
    if any(value != "1" for value in threads.values()):
        raise GateError(f"native CPU thread counts must all be 1: {threads}")
    allocated = int(os.environ.get("SLURM_CPUS_PER_TASK", "0") or 0)
    if allocated < required_cpus:
        raise GateError(f"need at least {required_cpus} allocated CPUs, got {allocated}")
    observed = owner_gate._gpu_uuid(expected_uuid)
    if owner_gate._normal_uuid(observed) != owner_gate._normal_uuid(expected_uuid):
        raise GateError(f"GPU UUID mismatch: expected {expected_uuid}, got {observed}")
    return observed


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
    fields = {
        "cp_o": state.cp_o,
        "cp_h": state.cp_h,
        "lam": state.lam,
        "qpos": state.sim_env.get_hand_qpos(),
        "iteration": [state.iteration],
    }
    if state.prev_diff is not None:
        fields["prev_diff"] = state.prev_diff
    trace.add(lane, step, "hand_dual_commit", **fields)


def _inject(spec: dict[str, Any], lane: int, step: int, stage: str) -> None:
    fault = spec.get("fault")
    if fault is None:
        return
    if (
        int(fault["lane"]) == int(lane)
        and int(fault["step"]) == int(step)
        and str(fault["stage"]) == str(stage)
    ):
        raise InjectedLaneFault(
            f"injected event-pipeline fault lane={lane} step={step} stage={stage}"
        )


def _split_scalar_qp(context, lane: int, step: int, trace: _TraceBook, timeline: _Timeline, stream, spec):
    """Literal scalar ContactQPTorch stages with its CPU boundary exposed."""

    import numpy as np
    import torch

    from dexonomy.qp.qp_batch2_exact import _solve_cpu_one

    state = context.state
    solver = state.qpsolver
    solver.set_num_contact(context.projected.shape[0])
    device = context.projected.device
    count = int(context.projected.shape[0])
    runtime = solver.runtime
    if runtime is not None:
        runtime.increment("qp_call_count")
        runtime.observe_int("qp_nc", count)
        runtime.observe_int("qp_variable_count", count * 6)
        runtime.observe_int("qp_constraint_count", count * 7 + 1)

    center_key = (
        "gravity_center",
        str(device),
        np.asarray(state.grasp_data["ext_center"]).tobytes(),
    )
    if center_key in solver._device_cache:
        gravity_center = solver._device_cache[center_key]
    else:
        gravity_center = torch.from_numpy(state.grasp_data["ext_center"]).to(
            dtype=torch.float32, device=device
        )
        solver._device_cache[center_key] = gravity_center

    _inject(spec, lane, step, "qp_preprocess_d2h")
    host_started = time.perf_counter()
    cuda_started = timeline.begin_cuda(step, "qp_preprocess", stream)
    grasp_matrix = solver._graph_preprocess(
        context.projected, context.normal, gravity_center
    )
    timeline.end_cuda(step, "qp_preprocess", stream, cuda_started)
    grasp_numpy = grasp_matrix.detach().cpu().numpy()
    host_ended = time.perf_counter()
    timeline.host(step, "qp_preprocess_d2h", host_started, host_ended)
    trace.add(lane, step, "qp_preprocess_d2h", grasp_matrix=grasp_matrix)

    _inject(spec, lane, step, "fresh_clarabel")
    host_started = time.perf_counter()
    solution_numpy = _solve_cpu_one(
        solver,
        grasp_numpy,
        np.asarray(state.grasp_data["ext_wrench"]),
    )
    host_ended = time.perf_counter()
    timeline.host(step, "fresh_clarabel", host_started, host_ended)
    if solution_numpy is None:
        raise GateError(f"Clarabel returned None at lane={lane}, step={step}")
    trace.add(lane, step, "fresh_clarabel", clarabel_x=solution_numpy)

    solution = torch.from_numpy(solution_numpy.reshape(-1, 6)).to(
        dtype=torch.float32, device=device
    ).detach()
    downstream_key = (
        "downstream32",
        str(device),
        count,
        np.asarray(state.grasp_data["ext_wrench"]).tobytes(),
    )
    if downstream_key in solver._device_cache:
        e_matrix, gravity = solver._device_cache[downstream_key]
    else:
        e_matrix = torch.from_numpy(solver.E_matrix).to(
            dtype=torch.float32, device=device
        )
        gravity = torch.from_numpy(state.grasp_data["ext_wrench"]).to(
            dtype=torch.float32, device=device
        )
        solver._device_cache[downstream_key] = (e_matrix, gravity)

    _inject(spec, lane, step, "residual_backward")
    host_started = time.perf_counter()
    cuda_started = timeline.begin_cuda(step, "residual_backward", stream)
    wrench_error = solver._graph_residual(
        grasp_matrix, solution, e_matrix, gravity
    )
    loss = (
        wrench_error**2
        if state.grasp_cfg.square_res or str(state.cfg.hand_name) == "shadow"
        else wrench_error
    )
    loss.backward()
    timeline.end_cuda(step, "residual_backward", stream, cuda_started)
    host_ended = time.perf_counter()
    timeline.host(step, "residual_backward_submit", host_started, host_ended)
    trace.add(lane, step, "residual_backward", residual=wrench_error)
    if runtime is not None:
        runtime.increment("h2d_transfer_count", 3)
    return wrench_error


def _run_fast_lane(
    lane: int,
    state,
    resources: _LaneResources,
    barrier: threading.Barrier,
    origin_event,
    host_origin: float,
    spec: dict[str, Any],
) -> _LaneResult:
    import torch

    from dexonomy.op import gen_grasp_admm as grasp

    r4_trace = _TraceBook(bool(spec["trace_enabled"]))
    boundary = _TraceBook(bool(spec["trace_enabled"]))
    timeline = _Timeline(
        lane=lane,
        host_origin=host_origin,
        origin_event=origin_event,
        enabled=bool(spec.get("timeline_enabled", False)),
    )
    current_step = -1
    current_stage = "barrier"
    default_device_audit = None
    try:
        torch.cuda.set_device(state.device)
        with _temporary_torch_default_device(
            torch, state.device
        ) as default_device_audit:
            with torch.cuda.stream(resources.stream):
                resources.stream.wait_event(origin_event)
                barrier.wait(timeout=120.0)
                for step in range(ADMM_STEPS):
                    current_step = step
                    current_stage = "warp_projection"
                    _inject(spec, lane, step, current_stage)
                    host_started = time.perf_counter()
                    cuda_started = timeline.begin_cuda(
                        step, current_stage, resources.stream
                    )
                    context = grasp._begin_batch2_object_step(state)
                    grasp._project_batch2_object_step(context)
                    context.projected.retain_grad()
                    context.normal.retain_grad()
                    timeline.end_cuda(
                        step, current_stage, resources.stream, cuda_started
                    )
                    host_ended = time.perf_counter()
                    timeline.host(
                        step,
                        "warp_projection_submit",
                        host_started,
                        host_ended,
                    )
                    _trace_projection(r4_trace, lane, step, context)
                    boundary.add(
                        lane,
                        step,
                        "warp_projection",
                        projected=context.projected,
                        normal=context.normal,
                    )

                    current_stage = "qp_split"
                    _split_scalar_qp(
                        context,
                        lane,
                        step,
                        boundary,
                        timeline,
                        resources.stream,
                        spec,
                    )

                    current_stage = "warp_object_commit"
                    _inject(spec, lane, step, current_stage)
                    host_started = time.perf_counter()
                    cuda_started = timeline.begin_cuda(
                        step, current_stage, resources.stream
                    )
                    grasp._finish_batch2_object_step(context)
                    grasp._finish_batch2_object_timer(context)
                    timeline.end_cuda(
                        step, current_stage, resources.stream, cuda_started
                    )
                    host_ended = time.perf_counter()
                    timeline.host(
                        step,
                        "warp_object_commit_submit",
                        host_started,
                        host_ended,
                    )
                    _trace_backward(r4_trace, lane, step, context)
                    _trace_object(r4_trace, lane, step, state)
                    boundary.add(
                        lane, step, "warp_object_commit", cp_o=state.cp_o
                    )

                    current_stage = "sharpa_mujoco_dual"
                    _inject(spec, lane, step, current_stage)
                    host_started = time.perf_counter()
                    grasp._advance_batch2_hand_dual(state)
                    host_ended = time.perf_counter()
                    timeline.host(step, current_stage, host_started, host_ended)
                    _trace_hand(r4_trace, lane, step, state)
                    boundary.add(
                        lane,
                        step,
                        "sharpa_mujoco_dual",
                        cp_o=state.cp_o,
                        cp_h=state.cp_h,
                        lam=state.lam,
                        qpos=state.sim_env.get_hand_qpos(),
                    )
                    if state.terminated or state.iteration != step + 1:
                        raise GateError(
                            f"lane {lane} stopped at iteration {state.iteration}"
                        )
                resources.stream.synchronize()
        return _LaneResult(
            lane,
            state,
            r4_trace,
            boundary,
            timeline,
            default_device_audit=dict(default_device_audit),
        )
    except BaseException as error:
        try:
            resources.stream.synchronize()
        except BaseException:
            pass
        return _LaneResult(
            lane,
            None,
            r4_trace,
            boundary,
            timeline,
            failure=f"{type(error).__name__}: {error}",
            failed_step=current_step,
            failed_stage=current_stage,
            default_device_audit=(
                None
                if default_device_audit is None
                else dict(default_device_audit)
            ),
        )


def _run_scalar_replay(lane: int, param, trace_enabled: bool):
    import torch

    from dexonomy.op import gen_grasp_admm as grasp
    from tools.accel_lab import grasp_persistent_owner_gate as owner_gate

    expected = torch.device(f"cuda:{int(param[2])}")
    observed = torch.device(torch.get_default_device())
    probe = torch.empty((0,))
    default_device_audit = {
        "thread": "event-child-main",
        "expected": str(expected),
        "observed": str(observed),
        "probe_device": str(probe.device),
    }
    if observed != expected or probe.device != expected:
        raise GateError(
            "scalar replay main-thread default device is not the init_worker "
            f"CUDA device: {default_device_audit}"
        )
    state = grasp._prepare_batch2_grasp_state(param)
    trace = owner_gate._TraceBook(enabled=trace_enabled)
    for step in range(ADMM_STEPS):
        owner_gate._scalar_object_step(state, lane, step, trace)
        if state.terminated:
            raise GateError(f"fallback scalar terminated lane={lane}, step={step}")
        grasp._advance_batch2_hand_dual(state)
        owner_gate._trace_hand(trace, lane, step, state)
    if state.iteration != ADMM_STEPS or state.terminated:
        raise GateError(f"fallback lane {lane} did not finish 100 steps")
    return state, trace.payload(), default_device_audit


def _build_lane_resources(states: Sequence[Any]) -> tuple[tuple[_LaneResources, ...], dict[str, Any]]:
    import torch

    from dexonomy.qp.qp_cuda_graph_exact import ExactCudaGraphQPGlue

    streams = tuple(torch.cuda.Stream(device=state.device) for state in states)
    if len({int(stream.cuda_stream) for stream in streams}) != len(streams):
        raise GateError("lane CUDA stream handles are not pairwise distinct")

    resources = []
    graph_pairs = []
    source_warp_ids = []
    for lane, (state, stream) in enumerate(zip(states, streams)):
        # Build each lane's immutable constraint/CSC scaffolding in canonical
        # order.  The hot threads then only hit their private solver cache and
        # never race on the process-level first-insert path.
        state.qpsolver.set_num_contact(int(state.nc))
        source = state.mesh_query.warp_query
        source_warp_ids.append(id(source))
        lane_warp = _LaneWarpQuery(source, stream)
        state.mesh_query.warp_query = lane_warp
        glue = ExactCudaGraphQPGlue(state.device, max_contact_graphs=None)
        state.qpsolver._qp_gpu_glue = glue
        # CUDA Graph capture is serialized by construction.  Concurrent graph
        # capture across lane threads is explicitly forbidden.
        with torch.cuda.stream(stream):
            pair = glue._pair(int(state.nc))
            stream.synchronize()
        graph_pairs.append(pair)
        resources.append(_LaneResources(lane, stream, glue, lane_warp))

    checks = {
        "stream_handles_pairwise_distinct": len(
            {int(item.stream.cuda_stream) for item in resources}
        )
        == LANES,
        "graph_glue_pairwise_distinct": len(
            {id(item.graph_glue) for item in resources}
        )
        == LANES,
        "graph_pair_pairwise_distinct": len({id(pair) for pair in graph_pairs})
        == LANES,
        "warp_wrapper_pairwise_distinct": len(
            {id(item.warp_query) for item in resources}
        )
        == LANES,
        "warp_points_pairwise_distinct": len(
            {id(item.warp_query.out_points) for item in resources}
        )
        == LANES,
        "source_cache_was_shared_read_only": len(set(source_warp_ids)) == 1,
        "mujoco_env_pairwise_distinct": len({id(state.sim_env) for state in states})
        == LANES,
        "qpsolver_pairwise_distinct": len({id(state.qpsolver) for state in states})
        == LANES,
    }
    return tuple(resources), {"checks": checks, "passed": all(checks.values())}


def _alias_preflight(states, resources) -> dict[str, Any]:
    """Two-lane poison/replay proving no mutable graph/Warp output alias."""

    import torch

    from dexonomy.qp.qp_cuda_graph_prototype import GraspMatrixModule

    if len(states) < 2:
        raise GateError("alias preflight needs two lanes")
    graph_outputs = []
    graph_initial_snapshots = []
    eager_initial_snapshots = []
    warp_snapshots = []
    for lane in (0, 1):
        state = states[lane]
        resource = resources[lane]
        with torch.cuda.stream(resource.stream):
            position = state.cp_o.detach().to(dtype=torch.float64).clone()
            position.requires_grad_(True)
            normal = torch.zeros_like(position)
            normal[:, lane % 3] = 1.0
            normal.requires_grad_(True)
            center = torch.from_numpy(state.grasp_data["ext_center"]).to(
                dtype=torch.float32, device=state.device
            )
            graph = resource.graph_glue.preprocess(position, normal, center)
            eager = GraspMatrixModule().to(state.device)(position, normal, center)
            graph_outputs.append(graph)
            # A graphed callable returns its reusable static output.  Snapshot
            # the initial oracle result now: a later replay on the same lane is
            # expected to overwrite ``graph`` in place.
            graph_initial_snapshots.append(graph.detach().clone())
            eager_initial_snapshots.append(eager.detach().clone())
            resource.warp_query.query(state.cp_o.detach())
            resource.stream.synchronize()
            warp_snapshots.append(
                (
                    resource.warp_query.out_points.detach().clone(),
                    resource.warp_query.out_distances.detach().clone(),
                    resource.warp_query.out_faces.detach().clone(),
                    resource.warp_query.out_barycentric.detach().clone(),
                )
            )
    initial_graph_diagnostics = [
        _raw_array_diagnostic(graph_snapshot, eager_snapshot)
        for graph_snapshot, eager_snapshot in zip(
            graph_initial_snapshots, eager_initial_snapshots
        )
    ]
    lane0_graph_before_peer_replay = graph_outputs[0].detach().clone()
    lane0_warp_before_peer_replay = tuple(value.clone() for value in warp_snapshots[0])
    # Replay only lane 1 with poison values.  Lane 0's static graph output and
    # Warp scratch must remain unchanged.
    state = states[1]
    resource = resources[1]
    with torch.cuda.stream(resource.stream):
        poison_position = (state.cp_o.detach().to(torch.float64) + 0.03125).clone()
        poison_position.requires_grad_(True)
        poison_normal = torch.zeros_like(poison_position)
        poison_normal[:, 2] = 1.0
        poison_normal.requires_grad_(True)
        center = torch.from_numpy(state.grasp_data["ext_center"]).to(
            dtype=torch.float32, device=state.device
        )
        resource.graph_glue.preprocess(poison_position, poison_normal, center)
        resource.warp_query.query(state.cp_o.detach() + 0.015625)
        resource.stream.synchronize()
    checks = {
        "both_initial_graph_snapshots_equal_literal_eager": all(
            item["raw_equal"] for item in initial_graph_diagnostics
        ),
        "graph_output_storage_pairwise_distinct": (
            graph_outputs[0].data_ptr() != graph_outputs[1].data_ptr()
        ),
        "warp_output_storage_pairwise_distinct": all(
            left.data_ptr() != right.data_ptr()
            for left, right in zip(
                (
                    resources[0].warp_query.out_points,
                    resources[0].warp_query.out_distances,
                    resources[0].warp_query.out_faces,
                    resources[0].warp_query.out_barycentric,
                ),
                (
                    resources[1].warp_query.out_points,
                    resources[1].warp_query.out_distances,
                    resources[1].warp_query.out_faces,
                    resources[1].warp_query.out_barycentric,
                ),
            )
        ),
        "lane0_graph_output_unchanged_after_lane1_poison": torch.equal(
            graph_outputs[0], lane0_graph_before_peer_replay
        ),
        "lane0_warp_scratch_unchanged_after_lane1_poison": all(
            torch.equal(current, frozen)
            for current, frozen in zip(
                (
                    resources[0].warp_query.out_points,
                    resources[0].warp_query.out_distances,
                    resources[0].warp_query.out_faces,
                    resources[0].warp_query.out_barycentric,
                ),
                lane0_warp_before_peer_replay,
            )
        ),
    }
    graph_stats = []
    for lane in (0, 1):
        stats = resources[lane].graph_glue.stats()
        graph_stats.append(
            {
                "lane": lane,
                "graph_pairs": stats.graph_pairs,
                "contact_counts": list(stats.contact_counts),
                "cache_hits": stats.cache_hits,
                "cache_misses": stats.cache_misses,
                "evictions": stats.evictions,
            }
        )
    return {
        "lanes": 2,
        "checks": checks,
        "diagnostics": {
            "graph_initial_snapshot_vs_literal_eager_by_lane": (
                initial_graph_diagnostics
            ),
            "lane0_graph_before_vs_after_lane1_poison": _raw_array_diagnostic(
                graph_outputs[0], lane0_graph_before_peer_replay
            ),
            "comparison_order": [
                "initial graph replay",
                "immediate immutable graph snapshot",
                "literal eager oracle",
                "stream synchronize",
                "initial raw comparison",
                "lane1 poison replay",
                "lane0 isolation raw comparison",
            ],
            "synchronization": (
                "each lane stream is synchronized before any host raw comparison"
            ),
            "static_output_semantics": (
                "graph_outputs[lane] is reusable static storage and is expected "
                "to change after another replay on that same lane; only the "
                "immediate clone is a valid initial-oracle value"
            ),
            "nc16_glue_stats_after_preflight": graph_stats,
        },
        "passed": all(checks.values()),
    }


def _timeline_summary(lane_payloads: Sequence[dict[str, Any]]) -> dict[str, Any]:
    host = [span for payload in lane_payloads for span in payload["host_spans"]]
    cuda = [span for payload in lane_payloads for span in payload["cuda_spans"]]
    cpu = [
        span
        for span in host
        if span["stage"] in ("fresh_clarabel", "sharpa_mujoco_dual")
    ]
    overlaps = []
    for cpu_span in cpu:
        for gpu_span in cuda:
            if int(cpu_span["lane"]) == int(gpu_span["lane"]):
                continue
            overlap = min(cpu_span["end_ms"], gpu_span["end_ms"]) - max(
                cpu_span["start_ms"], gpu_span["start_ms"]
            )
            if overlap > 0:
                overlaps.append(
                    {
                        "cpu_lane": cpu_span["lane"],
                        "cpu_stage": cpu_span["stage"],
                        "gpu_lane": gpu_span["lane"],
                        "gpu_stage": gpu_span["stage"],
                        "overlap_ms": overlap,
                    }
                )
    return {
        "sampled_steps": sorted(SAMPLED_TIMELINE_STEPS),
        "host_span_count": len(host),
        "cuda_span_count": len(cuda),
        "peer_cpu_gpu_overlap_count": len(overlaps),
        "peer_cpu_gpu_overlap_ms_sum_non_union": sum(
            item["overlap_ms"] for item in overlaps
        ),
        "peer_cpu_gpu_overlap_observed": bool(overlaps),
        "first_overlaps": overlaps[:20],
    }


def _event_child(spec_path: Path) -> dict[str, Any]:
    import torch
    from omegaconf import OmegaConf

    from dexonomy.op import gen_grasp_admm as grasp
    from tools.accel_lab import grasp_persistent_owner_gate as owner_gate

    spec = _load_json(spec_path)
    observed_uuid = _assert_runtime_environment(spec["expected_gpu_uuid"], LANES)
    gpu = int(spec["gpu"])
    grasp.init_worker(gpu, True)
    owner_gate._assert_current_torch_uuid(spec["expected_gpu_uuid"])
    config = OmegaConf.create(spec["config"])
    params = tuple((path, config, gpu) for path in spec["input_paths"])
    states = tuple(grasp._prepare_batch2_grasp_state(param) for param in params)
    if len(states) != LANES:
        raise GateError(f"expected {LANES} states")
    if {int(state.nc) for state in states} != {NC}:
        raise GateError("candidate states are not homogeneous NC=16")
    if any(str(state.cfg.hand_name) != "sharpa" for state in states):
        raise GateError("event pipeline is restricted to Sharpa")
    if any(int(state.grasp_cfg.step) != ADMM_STEPS for state in states):
        raise GateError("every lane must request exactly 100 ADMM steps")

    resources, ownership = _build_lane_resources(states)
    if not ownership["passed"]:
        raise GateError(f"mutable lane ownership failed: {ownership}")
    preflight = _alias_preflight(states, resources)
    if not preflight["passed"]:
        raise GateError(f"two-lane alias preflight failed: {preflight}")

    # Establish one device/host origin only after graph capture and preflight,
    # so setup cannot masquerade as useful event-pipeline overlap.
    origin = torch.cuda.Event(enable_timing=True)
    origin.record(torch.cuda.default_stream(states[0].device))
    origin.synchronize()
    host_origin = time.perf_counter()
    barrier = threading.Barrier(LANES)
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=LANES, thread_name_prefix="event-scalar-lane"
    ) as pool:
        futures = tuple(
            pool.submit(
                _run_fast_lane,
                lane,
                state,
                resource,
                barrier,
                origin,
                host_origin,
                spec,
            )
            for lane, (state, resource) in enumerate(zip(states, resources))
        )
        lane_results = [future.result() for future in futures]

    fallback_counts = [0] * LANES
    fallback_reasons: list[str | None] = [None] * LANES
    fallback_default_device_audits: list[dict[str, Any] | None] = [None] * LANES
    final_states: list[Any | None] = [None] * LANES
    r4_payloads: list[list[dict[str, Any]]] = [[] for _ in range(LANES)]
    boundary_payloads: list[list[dict[str, Any]]] = [[] for _ in range(LANES)]
    for result in lane_results:
        if result.failure is None:
            final_states[result.lane] = result.state
            r4_payloads[result.lane] = result.r4_trace.payload()
            boundary_payloads[result.lane] = result.boundary_trace.payload()
            continue
        fallback_counts[result.lane] += 1
        fallback_reasons[result.lane] = result.failure
        # Peers have completed before any reinitialization.  This keeps global
        # MuJoCo/mesh caches out of a concurrent mutation path.
        state, payload, fallback_device_audit = _run_scalar_replay(
            result.lane, params[result.lane], bool(spec["trace_enabled"])
        )
        final_states[result.lane] = state
        r4_payloads[result.lane] = payload
        boundary_payloads[result.lane] = []
        fallback_default_device_audits[result.lane] = fallback_device_audit

    if any(state is None for state in final_states):
        raise GateError("one lane has no final state")
    if any(
        state.terminated or state.iteration != ADMM_STEPS
        for state in final_states
    ):
        raise GateError("one lane did not finish all 100 steps")
    result_paths = [
        grasp._finalize_batch2_grasp_state(state) for state in final_states
    ]
    wall = time.perf_counter() - started

    r4_trace = [row for payload in r4_payloads for row in payload]
    r4_trace.sort(key=lambda row: (row["lane"], row["iteration"], row["phase"]))
    boundary_trace = [row for payload in boundary_payloads for row in payload]
    boundary_trace.sort(
        key=lambda row: (row["lane"], row["iteration"], row["phase"])
    )
    output_root = Path(spec["output_root"])
    _write_json_fresh(output_root / "r4_trace.json", r4_trace)
    _write_json_fresh(output_root / "boundary_trace.json", boundary_trace)

    timeline_payloads = [result.timeline.payload() for result in lane_results]
    timeline = _timeline_summary(timeline_payloads)
    graph_stats = []
    for resource in resources:
        stats = resource.graph_glue.stats()
        graph_stats.append(
            {
                "lane": resource.lane,
                "graph_pairs": stats.graph_pairs,
                "contact_counts": list(stats.contact_counts),
                "cache_hits": stats.cache_hits,
                "cache_misses": stats.cache_misses,
                "evictions": stats.evictions,
                "capture_seconds": stats.capture_seconds,
            }
        )
    lane_device_audits = [result.default_device_audit for result in lane_results]
    thread_default_device_contract = all(
        audit is not None
        and audit["during"] == audit["target"]
        and audit["probe_device"] == audit["target"]
        and audit["after"] == audit["before"]
        for audit in lane_device_audits
    )
    report = {
        "schema": "dexonomy-real-event-pipeline-child-v1",
        "mode": "event_pipeline",
        "gpu_uuid": observed_uuid,
        "input_count": LANES,
        "result_count": len(result_paths),
        "result_paths": result_paths,
        "wall_seconds_inside_child": wall,
        "all_100_steps": True,
        "no_early_stop": True,
        "trace_enabled": bool(spec["trace_enabled"]),
        "ownership": ownership,
        "alias_preflight": preflight,
        "lane_fallback_counts": fallback_counts,
        "lane_fallback_reasons": fallback_reasons,
        "lane_thread_default_device_audits": lane_device_audits,
        "thread_default_device_contract_passed": (
            thread_default_device_contract
        ),
        "fallback_main_thread_default_device_audits": (
            fallback_default_device_audits
        ),
        "fault_requested": spec.get("fault") is not None,
        "fault": spec.get("fault"),
        "fault_used": bool(
            spec.get("fault") is not None
            and fallback_counts[int(spec["fault"]["lane"])] == 1
        ),
        "other_lanes_unaffected": sum(fallback_counts)
        == (1 if spec.get("fault") is not None else 0),
        "r4_trace": {
            "path": str(output_root / "r4_trace.json"),
            "rows": len(r4_trace),
            "sha256": _sha256_file(output_root / "r4_trace.json"),
        },
        "boundary_trace": {
            "path": str(output_root / "boundary_trace.json"),
            "rows": len(boundary_trace),
            "sha256": _sha256_file(output_root / "boundary_trace.json"),
        },
        "timeline": timeline,
        "graph_stats": graph_stats,
        "scientific_manifest": _scientific_manifest(output_root),
    }
    _write_json_fresh(output_root / "child_report.json", report)
    return report


def _run_event_subprocess(spec_path: Path) -> dict[str, Any]:
    started = time.perf_counter()
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "child", str(spec_path)],
        cwd=str(REPOSITORY),
        text=True,
        capture_output=True,
        check=False,
    )
    outer = time.perf_counter() - started
    if completed.returncode:
        raise GateError(
            f"event child failed ({spec_path})\nSTDOUT:\n{completed.stdout}\n"
            f"STDERR:\n{completed.stderr}"
        )
    spec = _load_json(spec_path)
    report = _load_json(Path(spec["output_root"]) / "child_report.json")
    report["wall_seconds_subprocess"] = outer
    return report


def _immutable_snapshots(authority: Authority) -> dict[str, Any]:
    return {
        "inputs": {path: _sha256_file(Path(path)) for path in authority.input_paths},
        "templates": _snapshot_files(TEMPLATE_ROOT, "*.npy"),
        "production": {
            str(path): _sha256_file(path) for path in PRODUCTION_DEPENDENCIES
        },
    }


def _assert_snapshots(before: dict[str, Any], authority: Authority) -> None:
    after = _immutable_snapshots(authority)
    if after != before:
        raise GateError("input/template/production bytes changed during gate")


def _event_spec(
    authority: Authority,
    output_root: Path,
    gpu: int,
    expected_uuid: str,
    *,
    trace_enabled: bool,
    timeline_enabled: bool,
    fault: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "output_root": str(output_root),
        "config": rebase_config(authority, output_root, gpu),
        "input_paths": list(authority.input_paths),
        "gpu": int(gpu),
        "expected_gpu_uuid": str(expected_uuid),
        "lanes": LANES,
        "nc": NC,
        "admm_steps": ADMM_STEPS,
        "trace_enabled": bool(trace_enabled),
        "timeline_enabled": bool(timeline_enabled),
        "fault": fault,
    }


def _run_exact(args: argparse.Namespace) -> dict[str, Any]:
    artifact = args.artifact_root.resolve()
    if artifact.exists() or artifact.is_symlink():
        raise GateError(f"refusing to overwrite artifact root: {artifact}")
    artifact.mkdir(parents=True)
    authority = load_authority()
    before = _immutable_snapshots(authority)
    if len(before["templates"]) != 33:
        raise GateError("original Sharpa template inventory is not 33")
    modes = {}
    for label, fault in (("normal", None), ("fault", dict(FAULT))):
        output = artifact / label
        output.mkdir()
        spec = _event_spec(
            authority,
            output,
            args.gpu,
            args.expected_gpu_uuid,
            trace_enabled=True,
            timeline_enabled=True,
            fault=fault,
        )
        spec_path = artifact / f"{label}_spec.json"
        _write_json_fresh(spec_path, spec)
        modes[label] = _run_event_subprocess(spec_path)
        _assert_snapshots(before, authority)

    expected_trace = list(authority.trace)
    observed_traces = {
        label: _load_json(Path(mode["r4_trace"]["path"]))
        for label, mode in modes.items()
    }
    observed_boundaries = {
        label: _load_json(Path(mode["boundary_trace"]["path"]))
        for label, mode in modes.items()
    }
    trace_exact = {
        label: payload == expected_trace
        for label, payload in observed_traces.items()
    }
    peers_unchanged = (
        [row for row in observed_traces["normal"] if row["lane"] != FAULT["lane"]]
        == [row for row in observed_traces["fault"] if row["lane"] != FAULT["lane"]]
    )
    peer_internal_boundaries_unchanged = (
        [
            row
            for row in observed_boundaries["normal"]
            if row["lane"] != FAULT["lane"]
        ]
        == observed_boundaries["fault"]
    )
    normal_boundary_contract = all(
        (
            len(observed_boundaries["normal"]) == LANES * ADMM_STEPS * 6,
            {row["lane"] for row in observed_boundaries["normal"]}
            == set(range(LANES)),
            {row["iteration"] for row in observed_boundaries["normal"]}
            == set(range(ADMM_STEPS)),
            {row["phase"] for row in observed_boundaries["normal"]}
            == {
                "warp_projection",
                "qp_preprocess_d2h",
                "fresh_clarabel",
                "residual_backward",
                "warp_object_commit",
                "sharpa_mujoco_dual",
            },
        )
    )
    scientific_exact = {
        label: mode["scientific_manifest"] == authority.scientific_manifest
        for label, mode in modes.items()
    }
    normal_fast = (
        modes["normal"]["lane_fallback_counts"] == [0] * LANES
        and modes["normal"]["thread_default_device_contract_passed"]
        and all(
            int(item["graph_pairs"]) == 1
            and item["contact_counts"] == [NC]
            for item in modes["normal"]["graph_stats"]
        )
    )
    fault_contract = all(
        (
            modes["fault"]["fault_used"],
            modes["fault"]["thread_default_device_contract_passed"],
            modes["fault"]["lane_fallback_counts"]
            == [0, 1, 0, 0],
            modes["fault"]["other_lanes_unaffected"],
            modes["fault"]["fallback_main_thread_default_device_audits"][
                FAULT["lane"]
            ]
            is not None,
            all(
                audit is None
                or (
                    audit["expected"] == audit["observed"]
                    and audit["expected"] == audit["probe_device"]
                )
                for audit in modes["fault"][
                    "fallback_main_thread_default_device_audits"
                ]
            ),
            peers_unchanged,
            peer_internal_boundaries_unchanged,
        )
    )
    passed = all(
        (
            all(trace_exact.values()),
            all(scientific_exact.values()),
            normal_fast,
            fault_contract,
            normal_boundary_contract,
            all(mode["all_100_steps"] and mode["no_early_stop"] for mode in modes.values()),
            all(mode["ownership"]["passed"] for mode in modes.values()),
            all(mode["alias_preflight"]["passed"] for mode in modes.values()),
        )
    )
    report = {
        "schema": "dexonomy-real-event-pipeline-exact-v1",
        "passed": passed,
        "performance_claim_allowed": False,
        "artifact_root": str(artifact),
        "gate_source_sha256": _sha256_file(Path(__file__).resolve()),
        "authority": {
            "r4_report": str(R4_REPORT),
            "r4_report_sha256": _sha256_file(R4_REPORT),
            "r4_trace": str(R4_TRACE),
            "r4_trace_sha256": _sha256_file(R4_TRACE),
        },
        "scope": {
            "lanes": LANES,
            "nc": NC,
            "admm_steps": ADMM_STEPS,
            "early_stop_allowed": False,
            "gpu": args.gpu,
            "expected_gpu_uuid": args.expected_gpu_uuid,
            "fault": FAULT,
        },
        "modes": modes,
        "gates": {
            "normal_and_fault_r4_trace_raw_exact": trace_exact,
            "normal_and_fault_scientific_exact": scientific_exact,
            "normal_fast_path_no_fallback": normal_fast,
            "normal_all_six_internal_boundaries_present": normal_boundary_contract,
            "lane_local_restart_replay_exact": fault_contract,
            "fault_peer_lanes_unchanged": peers_unchanged,
            "fault_peer_internal_boundaries_unchanged": (
                peer_internal_boundaries_unchanged
            ),
            "all_100_steps_no_early_stop": True,
            "selected_inputs_immutable": before["inputs"],
            "original_33_templates_immutable": {
                "file_count": len(before["templates"]),
                "snapshot_sha256": _sha256_bytes(
                    json.dumps(before["templates"], sort_keys=True).encode()
                ),
            },
            "production_dependencies_immutable": before["production"],
        },
        "decision": (
            "eligible_for_clean_aba_timing"
            if passed
            else "reject_or_debug_first_raw_divergence"
        ),
    }
    _write_json_fresh(artifact / "report.json", report)
    return report


def _run_current_mps(
    authority: Authority,
    output_root: Path,
    gpu: int,
    expected_uuid: str,
    spec_path: Path,
) -> dict[str, Any]:
    from tools.accel_lab import grasp_persistent_owner_gate as owner_gate

    config = rebase_config(authority, output_root, gpu)
    spec = {
        "mode": "production",
        "scene_key": list(authority.scene_key),
        "input_paths": list(authority.input_paths),
        "output_root": str(output_root),
        "config": config,
        "gpu": int(gpu),
        "expected_gpu_uuid": expected_uuid,
        "width": LANES,
        "nc": NC,
        "cpu_solver_workers": LANES,
        "sequential_clarabel_shadow": False,
        "trace_enabled": False,
        "fault_stage": "none",
        "fault_step": -1,
    }
    _write_json_fresh(spec_path, spec)
    return owner_gate._run_child(spec_path)


def _run_timing(args: argparse.Namespace) -> dict[str, Any]:
    exact_root = args.exact_artifact_root.resolve()
    exact_report_path = exact_root / "report.json"
    exact = _load_json(exact_report_path)
    if not exact.get("passed"):
        raise GateError("timing requires a passing exactness report")
    current_source = _sha256_file(Path(__file__).resolve())
    if exact.get("gate_source_sha256") != current_source:
        raise GateError("gate source changed since exactness proof")
    if exact["authority"]["r4_report_sha256"] != _sha256_file(R4_REPORT):
        raise GateError("r4 authority changed since exactness proof")

    artifact = args.artifact_root.resolve()
    if artifact.exists() or artifact.is_symlink():
        raise GateError(f"refusing to overwrite artifact root: {artifact}")
    artifact.mkdir(parents=True)
    authority = load_authority()
    before = _immutable_snapshots(authority)
    if before["inputs"] != exact["gates"]["selected_inputs_immutable"]:
        raise GateError("selected input bytes differ from exactness proof")
    if (
        before["production"]
        != exact["gates"]["production_dependencies_immutable"]
    ):
        raise GateError("production dependencies differ from exactness proof")
    template_snapshot = _sha256_bytes(
        json.dumps(before["templates"], sort_keys=True).encode()
    )
    if (
        len(before["templates"])
        != int(exact["gates"]["original_33_templates_immutable"]["file_count"])
        or template_snapshot
        != exact["gates"]["original_33_templates_immutable"]["snapshot_sha256"]
    ):
        raise GateError("original templates differ from exactness proof")
    modes: dict[str, Any] = {}

    for label in MODE_ORDER:
        output = artifact / label
        output.mkdir()
        if label == "event_pipeline":
            spec = _event_spec(
                authority,
                output,
                args.gpu,
                args.expected_gpu_uuid,
                trace_enabled=False,
                timeline_enabled=True,
                fault=None,
            )
            spec_path = artifact / f"{label}_spec.json"
            _write_json_fresh(spec_path, spec)
            mode = _run_event_subprocess(spec_path)
        else:
            mode = _run_current_mps(
                authority,
                output,
                args.gpu,
                args.expected_gpu_uuid,
                artifact / f"{label}_spec.json",
            )
            mode["scientific_manifest"] = _scientific_manifest(output)
        mode["scientific_exact_to_r4"] = (
            mode["scientific_manifest"] == authority.scientific_manifest
        )
        modes[label] = mode
        _assert_snapshots(before, authority)

    walls = [
        float(modes[label]["wall_seconds_subprocess"]) for label in MODE_ORDER
    ]
    performance = performance_decision(*walls)
    candidate = modes["event_pipeline"]
    fast_path = all(
        (
            candidate["lane_fallback_counts"] == [0] * LANES,
            candidate["thread_default_device_contract_passed"],
            candidate["ownership"]["passed"],
            candidate["alias_preflight"]["passed"],
            all(
                int(item["graph_pairs"]) == 1
                and item["contact_counts"] == [NC]
                for item in candidate["graph_stats"]
            ),
        )
    )
    exact_outputs = all(mode["scientific_exact_to_r4"] for mode in modes.values())
    all_steps = all(
        bool(mode.get("all_100_steps"))
        and bool(mode.get("no_early_stop", mode.get("no_termination", False)))
        for mode in modes.values()
    )
    overlap = bool(candidate["timeline"]["peer_cpu_gpu_overlap_observed"])
    passed = bool(
        performance["passed"]
        and fast_path
        and exact_outputs
        and all_steps
        and overlap
    )
    report = {
        "schema": "dexonomy-real-event-pipeline-timing-v1",
        "passed": passed,
        "artifact_root": str(artifact),
        "gate_source_sha256": current_source,
        "exactness_authority": {
            "report": str(exact_report_path),
            "sha256": _sha256_file(exact_report_path),
        },
        "scope": {
            "sequence": list(MODE_ORDER),
            "lanes": LANES,
            "nc": NC,
            "admm_steps": ADMM_STEPS,
            "early_stop_allowed": False,
            "baseline": "current four-process MPS/original worker topology",
            "candidate": "one process, four independent scalar event lanes",
            "same_input_paths_cpu_affinity_and_gpu_uuid": True,
        },
        "modes": modes,
        "performance": performance,
        "gates": {
            "candidate_fast_path_no_fallback": fast_path,
            "all_outputs_exact_to_r4": exact_outputs,
            "all_modes_100_steps_no_early_stop": all_steps,
            "peer_cpu_gpu_overlap_observed": overlap,
            "minimum_speedup": MINIMUM_SPEEDUP,
            "selected_inputs_immutable": True,
            "original_33_templates_immutable": True,
            "production_dependencies_immutable": True,
        },
        "decision": (
            "promote_to_broader_all_nc_lab_gate"
            if passed
            else "reject_or_debug_before_any_production_change"
        ),
    }
    _write_json_fresh(artifact / "report.json", report)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("static-audit")
    audit.add_argument("--output", type=Path)
    exact = commands.add_parser("exact")
    exact.add_argument("artifact_root", type=Path)
    exact.add_argument("--gpu", type=int, default=0)
    exact.add_argument("--expected-gpu-uuid", required=True)
    timing = commands.add_parser("timing")
    timing.add_argument("exact_artifact_root", type=Path)
    timing.add_argument("artifact_root", type=Path)
    timing.add_argument("--gpu", type=int, default=0)
    timing.add_argument("--expected-gpu-uuid", required=True)
    child = commands.add_parser("child", help=argparse.SUPPRESS)
    child.add_argument("spec", type=Path)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.command == "static-audit":
        report = static_audit()
        if args.output is not None:
            _write_json_fresh(args.output.resolve(), report)
    elif args.command == "exact":
        report = _run_exact(args)
    elif args.command == "timing":
        report = _run_timing(args)
    else:
        try:
            report = _event_child(args.spec.resolve())
        except BaseException as error:
            traceback.print_exc()
            raise SystemExit(2) from error
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
