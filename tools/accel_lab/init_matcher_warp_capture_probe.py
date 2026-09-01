#!/usr/bin/env python3
"""Layered, lab-only probe for Torch-owned capture of Dexonomy Warp work.

This probe is intentionally separate from the production matcher and from the
existing CUDA-graph gate.  Each invocation runs exactly one layer in a fresh
process so an intentionally reproduced capture failure cannot poison a later
test.  The layers are:

* ``minimal``: the installed Warp 1.8.1 Torch external-capture recipe;
* ``dex_forward``: Dexonomy's real ``MeshQueryPoint`` forward kernel;
* ``dex_autograd``: the same forward plus its generated adjoint launch;
* ``matcher``: one real official B=10/H=8192 Sharpa matcher block, all 100
  loss evaluations and 99 backward/Adam updates.

``reuse_active`` is a narrowly scoped candidate repair.  When Warp and Torch
already point at the same CUDA stream handle, it returns Warp's existing
active ``Stream`` object instead of creating a second non-owning wrapper for
the same handle.  Otherwise it delegates to the installed implementation.
No production module is edited or persisted.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import inspect
import json
import os
import socket
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import torch
import trimesh
import warp as wp


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

LAB_ROOT = (
    REPOSITORY / "output" / "optimization" / "crane5_accel_lab"
).resolve()
PROBE_PREFIX = "init_matcher_warp_capture_probe"
EXPECTED_JOB_ID = "62495"
EXPECTED_GPU_UUID = "72c40760-0a8c-35d5-450a-de42413b0031"
KNOWN_STREAM_ERRORS = ("Warp error: unknown stream", "Warp error: unknown capture stream")
LAYERS = ("minimal", "dex_forward", "dex_autograd", "matcher")
VARIANTS_BY_LAYER = {
    "minimal": ("official", "duplicate_wrapper"),
    "dex_forward": ("original", "reuse_active"),
    "dex_autograd": ("reuse_active",),
    "matcher": ("reuse_active",),
}
CAPTURE_RECORDING_GPU_EXECUTIONS = 0
WARMUP_GPU_EXECUTIONS = 1
FIRST_REPLAY_GPU_EXECUTIONS = 1
MINIMAL_BODY_DELTA = 2.0

WARP_ROOT = Path(wp.__file__).resolve().parent
WARP_CONTEXT = WARP_ROOT / "context.py"
WARP_TORCH = WARP_ROOT / "torch.py"
WARP_NATIVE = WARP_ROOT / "native" / "warp.cu"
WARP_TORCH_TEST = WARP_ROOT / "tests" / "interop" / "test_torch.py"
TORCH_AUTOGRAD_ROOT = (
    Path(torch.__file__).resolve().parent / "include" / "torch" / "csrc" / "autograd"
)
TORCH_GRAPH_TASK = TORCH_AUTOGRAD_ROOT / "graph_task.h"
TORCH_FUNCTION = TORCH_AUTOGRAD_ROOT / "function.h"
TORCH_INPUT_METADATA = TORCH_AUTOGRAD_ROOT / "input_metadata.h"
PRODUCTION_WARP_UTIL = REPOSITORY / "dexonomy" / "util" / "warp_util.py"
EXISTING_GATE = REPOSITORY / "tools" / "accel_lab" / "init_matcher_cuda_graph_gate.py"
PROBE_SOURCE = Path(__file__).resolve()
FAILURE_REPORTS = tuple(
    LAB_ROOT / f"init_matcher_cuda_graph_lazy_job62495_r{index}" / "report.json"
    for index in (1, 2, 3)
)
R3_AUTOGRAD_REPORT = (
    LAB_ROOT
    / "init_matcher_warp_capture_probe_job62495_r3__dex_autograd_reuse_active"
    / "report.json"
)


class ProbeError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ProbeError(message)


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _file_evidence(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    return {"path": str(path), "sha256": _sha256(raw), "bytes": len(raw)}


def validate_output_root(path: Path) -> Path:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(LAB_ROOT)
    except ValueError as exc:
        raise ProbeError(f"output must remain below {LAB_ROOT}") from exc
    require(relative.parts, "output cannot be the lab root")
    require(
        relative.parts[0].startswith(PROBE_PREFIX),
        f"fresh output name must begin with {PROBE_PREFIX}",
    )
    require(not resolved.exists(), f"refusing to overwrite {resolved}")
    return resolved


def write_json_create(path: Path, value: object) -> None:
    raw = (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(descriptor, raw)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def static_source_audit() -> dict[str, object]:
    """Explain r1-r3 from installed sources without touching CUDA."""

    context_text = WARP_CONTEXT.read_text()
    torch_text = WARP_TORCH.read_text()
    native_text = WARP_NATIVE.read_text()
    test_text = WARP_TORCH_TEST.read_text()
    graph_task_text = TORCH_GRAPH_TASK.read_text()
    function_text = TORCH_FUNCTION.read_text()
    input_metadata_text = TORCH_INPUT_METADATA.read_text()
    production_text = PRODUCTION_WARP_UTIL.read_text()
    gate_text = EXISTING_GATE.read_text()
    probe_text = PROBE_SOURCE.read_text()
    run_fragment = probe_text[
        probe_text.rindex("\ndef run(") : probe_text.rindex("\ndef parse_args(")
    ]
    bootstrap_position = run_fragment.index("initialize_warp_runtime()")
    validation_position = run_fragment.index("validate_runtime(args)")
    science_position = run_fragment.index("active_stream_reuse(reuse)")

    reports = []
    for path in FAILURE_REPORTS:
        payload = json.loads(path.read_text())
        reports.append(
            {
                "path": str(path),
                "sha256": _sha256(path.read_bytes()),
                "status": payload.get("status"),
                "error": payload.get("error"),
                "traceback_tail": payload.get("traceback", [])[-7:],
            }
        )

    errors = [str(item["error"]) for item in reports]
    r3_autograd = json.loads(R3_AUTOGRAD_REPORT.read_text())
    r3_autograd_traceback = "\n".join(r3_autograd.get("traceback", []))
    capture_contract = capture_execution_contract()
    capture_modes = []
    for node in ast.walk(ast.parse(probe_text)):
        if not isinstance(node, ast.Call):
            continue
        for keyword in node.keywords:
            if (
                keyword.arg == "capture_error_mode"
                and isinstance(keyword.value, ast.Constant)
                and isinstance(keyword.value.value, str)
            ):
                capture_modes.append(keyword.value.value)
    checks = {
        "installed_warp_is_1_8_1": wp.__version__ == "1.8.1",
        "installed_torch_is_2_7": torch.__version__.startswith("2.7."),
        "official_test_uses_one_persistent_wrapper": all(
            token in test_text
            for token in (
                "warp_stream = wp.stream_from_torch(torch_stream)",
                "with wp.ScopedStream(warp_stream), torch.cuda.graph",
                "wp.capture_begin(force_module_load=False, external=True)",
                "wp.capture_end()",
            )
        ),
        "official_test_does_not_count_capture_recording_as_execution": (
            "passed = (t == num_iters * 4.0).all()" in test_text
        ),
        "external_wrapper_registers_native_handle": (
            "cuda_stream_register(device.context, self.cuda_stream)" in context_text
        ),
        "wrapper_destructor_unconditionally_unregisters": (
            "cuda_stream_unregister(self.device.context, self.cuda_stream)" in context_text
        ),
        "native_registry_is_handle_keyed": (
            "static std::unordered_map<CUstream, StreamInfo> g_streams" in native_text
        ),
        "native_register_has_no_reference_count": all(
            token in native_text
            for token in (
                "StreamInfo& stream_info = g_streams[static_cast<CUstream>(stream)]",
                "g_streams.erase(cuda_stream)",
            )
        )
        and "stream_info.ref" not in native_text,
        "torch_adapter_constructs_a_new_wrapper_per_call": (
            "warp_stream = warp.Stream(device, cuda_stream=stream.cuda_stream)" in torch_text
        ),
        "dex_forward_constructs_temporary_wrapper": (
            production_text.count("stream=wp.stream_from_torch(points.device)") >= 1
        ),
        "dex_adjoint_constructs_temporary_wrapper": (
            production_text.count("stream=wp.stream_from_torch(points.device)") >= 2
            and "adjoint=True" in production_text
        ),
        "r1_begin_unknown_stream": errors[0].endswith("Warp error: unknown stream"),
        "r2_begin_unknown_stream": errors[1].endswith("Warp error: unknown stream"),
        "r3_end_unknown_capture_stream": errors[2].endswith(
            "Warp error: unknown capture stream"
        ),
        "r3_added_fresh_capture_stream": all(
            token in gate_text
            for token in (
                "self.stream = torch.cuda.Stream(device=self.device)",
                "self.warp_stream = wp.stream_from_torch(self.stream)",
                "wp.capture_begin(force_module_load=False, external=True)",
            )
        ),
        "probe_explicitly_calls_wp_init": "wp.init()" in probe_text,
        "probe_bootstrap_precedes_runtime_validation_and_science": (
            bootstrap_position < validation_position < science_position
        ),
        "science_context_requires_initialized_runtime": (
            "require_warp_runtime_initialized()" in probe_text
        ),
        "probe_models_capture_recording_as_zero_gpu_executions": (
            capture_contract["capture_recording_gpu_executions"] == 0
        ),
        "minimal_warm_plus_one_replay_expected_is_four": (
            minimal_expected_value() == 4.0
        ),
        "r3_autograd_failed_on_legacy_capture_dependency": (
            "operation would make the legacy stream depend on a capturing blocking stream"
            in r3_autograd_traceback
        ),
        "torch_nodes_store_first_input_stream": (
            "A function's stream" in function_text
            and "stream of the first" in function_text
            and "element of its input buffer" in function_text
        ),
        "torch_input_metadata_records_operation_stream": (
            "the stream the" in input_metadata_text
            and "corresponding operation took place on" in input_metadata_text
            and "c10::Stream stream_" in input_metadata_text
        ),
        "torch_graph_task_syncs_caller_and_leaf_streams": (
            "leaf_streams" in graph_task_text
            and "These will be synced with leaf_streams" in graph_task_text
            and "caller_current_streams_" in graph_task_text
        ),
        "strict_global_capture_remains_enabled": (
            bool(capture_modes) and set(capture_modes) == {"global"}
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "installed": {"warp": wp.__version__, "torch": torch.__version__},
        "evidence": {
            "warp_context": _file_evidence(WARP_CONTEXT),
            "warp_torch": _file_evidence(WARP_TORCH),
            "warp_native": _file_evidence(WARP_NATIVE),
            "warp_official_test": _file_evidence(WARP_TORCH_TEST),
            "torch_graph_task": _file_evidence(TORCH_GRAPH_TASK),
            "torch_function": _file_evidence(TORCH_FUNCTION),
            "torch_input_metadata": _file_evidence(TORCH_INPUT_METADATA),
            "production_warp_util": _file_evidence(PRODUCTION_WARP_UTIL),
            "existing_gate": _file_evidence(EXISTING_GATE),
            "probe_source": _file_evidence(PROBE_SOURCE),
            "failure_reports": reports,
            "r3_autograd_report": {
                "path": str(R3_AUTOGRAD_REPORT),
                "sha256": _sha256(R3_AUTOGRAD_REPORT.read_bytes()),
                "status": r3_autograd.get("status"),
                "error": r3_autograd.get("error"),
            },
        },
        "causal_chain": [
            "A persistent wp.Stream wrapper registers Torch's capture-stream handle.",
            "Dexonomy creates another non-owning wp.Stream for that same handle on every forward/adjoint launch.",
            "Warp 1.8.1 has one native registry entry per handle and no wrapper reference count.",
            "CPython destroys the temporary wrapper after wp.launch returns; its destructor erases the shared handle entry.",
            "Warm-up therefore explains r1/r2 begin failures; the first captured Dexonomy launch explains r3 end failure.",
        ],
        "minimal_fix": (
            "If Torch current_stream and Warp device.stream have the same raw handle, "
            "reuse the active Warp Stream object; delegate to installed stream_from_torch "
            "only when the handles differ."
        ),
        "capture_execution_contract": capture_contract,
        "capture_error_modes": capture_modes,
        "autograd_stream_diagnosis": {
            "cause": (
                "the candidate leaf's AccumulateGrad stream was established by an "
                "earlier reference/warm backward on a different stream"
            ),
            "forbidden_edge": (
                "legacy or warmup leaf stream waiting on the active capture stream"
            ),
            "exact_fix": (
                "use separate reference leaves and perform candidate warmup plus capture "
                "on one persistent dedicated Torch/Warp stream"
            ),
            "relaxed_capture": False,
        },
    }


def initialize_warp_runtime() -> dict[str, object]:
    """Perform the initialization supplied implicitly by Warp's test harness."""

    initialized_before = wp.context.runtime is not None
    wp.init()
    require(wp.context.runtime is not None, "wp.init() did not create warp.context.runtime")
    return {
        "initialized_before": initialized_before,
        "initialized_after": True,
        "warp": wp.__version__,
    }


def require_warp_runtime_initialized() -> None:
    require(
        wp.context.runtime is not None,
        "Warp runtime is uninitialized; initialize_warp_runtime() must precede science",
    )


def capture_execution_contract() -> dict[str, object]:
    """CPU-only statement of Torch CUDA graph recording/replay semantics."""

    return {
        "warmup_gpu_executions": WARMUP_GPU_EXECUTIONS,
        "capture_recording_gpu_executions": CAPTURE_RECORDING_GPU_EXECUTIONS,
        "first_replay_gpu_executions": FIRST_REPLAY_GPU_EXECUTIONS,
        "capture_body_result": (
            "static tensor/buffer references only; values are consumed after replay sync"
        ),
    }


def minimal_expected_value() -> float:
    executed_bodies = (
        WARMUP_GPU_EXECUTIONS
        + CAPTURE_RECORDING_GPU_EXECUTIONS
        + FIRST_REPLAY_GPU_EXECUTIONS
    )
    return MINIMAL_BODY_DELTA * executed_bodies


def _stream_handle(stream: Any) -> int | None:
    value = getattr(stream, "cuda_stream", None)
    return None if value is None else int(value)


def select_active_or_delegate(
    torch_stream: Any,
    active_warp_stream: Any,
    delegate: Callable[[Any], Any],
) -> tuple[Any, str]:
    """Pure selection rule used by the lab-only interposition and CPU tests."""

    torch_handle = _stream_handle(torch_stream)
    active_handle = _stream_handle(active_warp_stream)
    if torch_handle is not None and torch_handle == active_handle:
        return active_warp_stream, "reused_active"
    return delegate(torch_stream), "delegated"


@dataclass
class ReuseStats:
    calls: int = 0
    reused_active: int = 0
    delegated: int = 0

    def report(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "reused_active": self.reused_active,
            "delegated": self.delegated,
        }


@contextlib.contextmanager
def active_stream_reuse(enabled: bool) -> Iterator[ReuseStats]:
    """Temporarily interpose the minimal candidate; never mutate source files."""

    require_warp_runtime_initialized()
    stats = ReuseStats()
    if not enabled:
        yield stats
        return

    installed = wp.stream_from_torch

    def resolver(stream_or_device: Any = None):
        if isinstance(stream_or_device, torch.cuda.Stream):
            torch_stream = stream_or_device
        else:
            torch_stream = torch.cuda.current_stream(stream_or_device)
        warp_device = wp.device_from_torch(torch_stream.device)
        active = warp_device.stream
        selected, route = select_active_or_delegate(torch_stream, active, installed)
        stats.calls += 1
        if route == "reused_active":
            stats.reused_active += 1
        else:
            stats.delegated += 1
        return selected

    wp.stream_from_torch = resolver
    try:
        yield stats
    finally:
        wp.stream_from_torch = installed


@wp.kernel
def _probe_increment(values: wp.array(dtype=wp.float32)):
    index = wp.tid()
    values[index] = values[index] + 1.0


def _capture_after_warmup(
    *,
    device: torch.device,
    warm_body: Callable[[], Any],
    capture_body: Callable[[], Any],
    capture_on_warm_stream: bool,
    after_warmup: Callable[[], dict[str, object]] | None = None,
) -> tuple[Any, torch.cuda.CUDAGraph, dict[str, object]]:
    """Warm, then capture with an explicit and reportable stream policy.

    Autograd candidates must keep one stream for warmup and capture.  Torch
    records a Node's stream in its input metadata, and backward post-processing
    synchronizes caller and leaf streams.  Switching streams between warmup and
    capture can therefore request a forbidden wait from a noncapturing/legacy
    stream onto the active capture stream.

    The negative controls deliberately retain the old fresh-stream policy so
    they continue to isolate Warp 1.8.1's duplicate-wrapper unregister bug.
    """

    parent = torch.cuda.current_stream(device)
    warm_torch_stream = torch.cuda.Stream(device=device)
    warm_torch_stream.wait_stream(parent)
    warm_warp_stream = wp.stream_from_torch(warm_torch_stream)
    with torch.cuda.stream(warm_torch_stream), wp.ScopedStream(warm_warp_stream):
        warm_body()
    warm_torch_stream.synchronize()
    warmup_state = after_warmup() if after_warmup is not None else {}

    if capture_on_warm_stream:
        capture_torch_stream = warm_torch_stream
        capture_warp_stream = warm_warp_stream
        stream_policy = "same_persistent_stream_for_warmup_and_capture"
    else:
        # This fresh stream reproduces r3: capture_begin is healthy before the
        # first original Dexonomy launch destroys a duplicate wrapper.
        capture_torch_stream = torch.cuda.Stream(device=device)
        capture_torch_stream.wait_stream(parent)
        capture_warp_stream = wp.stream_from_torch(capture_torch_stream)
        stream_policy = "fresh_capture_stream_negative_control"
    graph = torch.cuda.CUDAGraph()
    before = {
        "torch_handle": _stream_handle(capture_torch_stream),
        "warp_handle": _stream_handle(capture_warp_stream),
        "same_handle": (
            _stream_handle(capture_torch_stream) == _stream_handle(capture_warp_stream)
        ),
        "stream_policy": stream_policy,
        "warm_and_capture_torch_handle_equal": (
            _stream_handle(warm_torch_stream) == _stream_handle(capture_torch_stream)
        ),
        "warm_and_capture_warp_object_identical": (
            warm_warp_stream is capture_warp_stream
        ),
        "parent_torch_handle": _stream_handle(parent),
        "capture_is_parent_stream": (
            _stream_handle(parent) == _stream_handle(capture_torch_stream)
        ),
        "capture_is_nonlegacy_handle": _stream_handle(capture_torch_stream) not in (None, 0),
        "warmup_state": warmup_state,
    }
    started = time.perf_counter()
    # Python executes capture_body to build the graph and returns stable tensor
    # references, but captured GPU work does not execute during recording.
    recorded_result_refs = None
    with wp.ScopedStream(capture_warp_stream), torch.cuda.graph(
        graph, stream=capture_torch_stream, capture_error_mode="global"
    ):
        wp.capture_begin(force_module_load=False, external=True)
        try:
            recorded_result_refs = capture_body()
        finally:
            wp.capture_end()
    capture_torch_stream.synchronize()
    capture_seconds = time.perf_counter() - started
    graph.replay()
    capture_torch_stream.synchronize()
    return recorded_result_refs, graph, {
        **before,
        "capture_seconds": capture_seconds,
        "execution_contract": capture_execution_contract(),
        "result_buffers_ready_after_first_replay_sync": True,
    }


def _tensor_raw_report(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, object]:
    reference_cpu = reference.detach().cpu().contiguous()
    candidate_cpu = candidate.detach().cpu().contiguous()
    reference_raw = reference_cpu.numpy().tobytes(order="C")
    candidate_raw = candidate_cpu.numpy().tobytes(order="C")
    return {
        "passed": (
            reference_cpu.shape == candidate_cpu.shape
            and reference_cpu.dtype == candidate_cpu.dtype
            and reference_raw == candidate_raw
        ),
        "shape": list(reference_cpu.shape),
        "dtype": str(reference_cpu.dtype),
        "reference_sha256": _sha256(reference_raw),
        "candidate_sha256": _sha256(candidate_raw),
    }


def _run_minimal(device: torch.device, variant: str) -> dict[str, object]:
    require(variant in VARIANTS_BY_LAYER["minimal"], "invalid minimal variant")
    wp.load_module(module=sys.modules[__name__], device=wp.device_from_torch(device))
    values = torch.zeros(64, dtype=torch.float32, device=device)
    wp_values = wp.from_torch(values)

    def body():
        values.add_(1.0)
        stream = wp.stream_from_torch(values.device) if variant == "duplicate_wrapper" else None
        wp.launch(_probe_increment, dim=values.numel(), inputs=[wp_values], stream=stream)
        return values

    result_refs_after_replay, _graph, transport = _capture_after_warmup(
        device=device,
        warm_body=body,
        capture_body=body,
        capture_on_warm_stream=False,
    )
    require(result_refs_after_replay is values, "minimal capture changed the output buffer")
    expected = torch.full_like(values, minimal_expected_value())
    exact = _tensor_raw_report(expected, values)
    require(bool(exact["passed"]), "minimal graph replay value differs")
    return {"transport": transport, "final_values": exact}


def _synthetic_collision_fixture(device: torch.device, *, requires_grad: bool):
    from dexonomy.util.warp_util import WarpCollisionEnv

    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    faces = np.array(
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64
    )
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    environment = WarpCollisionEnv(device)
    environment.load(None, [("capture_probe_tetrahedron", mesh)])
    # Mesh arrays/BVH are built on Warp's then-current stream.  The query is
    # intentionally moved to Torch-owned streams below, so establish this one
    # explicit construction boundary before comparing capture behavior.
    wp.synchronize_device(wp.device_from_torch(device))
    points = torch.tensor(
        [
            [
                [[0.20, 0.20, 0.20], [0.15, 0.15, -0.10], [0.60, 0.20, 0.30]],
                [[-0.10, 0.25, 0.25], [0.25, 0.25, 0.75], [0.45, 0.45, 0.45]],
            ]
        ],
        dtype=torch.float32,
        device=device,
        requires_grad=requires_grad,
    )
    return environment, points


def _run_dex_forward(device: torch.device, variant: str) -> dict[str, object]:
    require(variant in VARIANTS_BY_LAYER["dex_forward"], "invalid forward variant")
    from dexonomy.util import warp_util

    wp.load_module(module=warp_util, device=wp.device_from_torch(device))
    environment, points = _synthetic_collision_fixture(device, requires_grad=False)

    def body():
        return environment.query_point(points)

    reference = tuple(item.detach().clone() for item in body())
    torch.cuda.synchronize(device)
    result_refs_after_replay, _graph, transport = _capture_after_warmup(
        device=device,
        warm_body=body,
        capture_body=body,
        capture_on_warm_stream=variant == "reuse_active",
    )
    require(result_refs_after_replay is not None, "forward capture returned no buffers")
    # _capture_after_warmup returns only after replay + stream synchronization;
    # capture-time Python merely returned these static buffer references.
    candidate = tuple(item.detach().clone() for item in result_refs_after_replay)
    comparisons = {
        "closest_points": _tensor_raw_report(reference[0], candidate[0]),
        "closest_normals": _tensor_raw_report(reference[1], candidate[1]),
    }
    require(all(bool(item["passed"]) for item in comparisons.values()), "forward raw gate failed")
    return {"transport": transport, "raw": comparisons}


def _run_dex_autograd(device: torch.device, variant: str) -> dict[str, object]:
    require(variant in VARIANTS_BY_LAYER["dex_autograd"], "invalid autograd variant")
    from dexonomy.util import warp_util

    wp.load_module(module=warp_util, device=wp.device_from_torch(device))
    reference_environment, reference_points = _synthetic_collision_fixture(
        device, requires_grad=True
    )
    candidate_environment, candidate_points = _synthetic_collision_fixture(
        device, requires_grad=True
    )
    require(reference_environment is not candidate_environment, "autograd environments alias")
    require(reference_points.data_ptr() != candidate_points.data_ptr(), "autograd leaves alias")
    require(candidate_points.grad is None, "candidate grad existed before dedicated-stream warmup")
    cp_weight = torch.tensor([0.75, -0.50, 1.25], dtype=torch.float32, device=device)
    cn_weight = torch.tensor([-0.20, 0.40, 0.60], dtype=torch.float32, device=device)

    def body(environment: Any, points: torch.Tensor):
        require(points.grad is None, "autograd body must enter with grad=None")
        closest, normals = environment.query_point(points)
        loss = (closest * cp_weight).sum() + (normals * cn_weight).sum()
        loss.backward()
        require(points.grad is not None, "Dexonomy adjoint produced no point gradient")
        return closest, normals, points.grad, loss

    eager = body(reference_environment, reference_points)
    torch.cuda.synchronize(device)
    reference = tuple(item.detach().clone() for item in eager)

    def candidate_body():
        return body(candidate_environment, candidate_points)

    def candidate_warmup_state() -> dict[str, object]:
        require(
            candidate_points.grad is not None,
            "dedicated-stream warmup did not materialize candidate grad",
        )
        state = {
            "candidate_grad_materialized": True,
            "candidate_grad_data_ptr": int(candidate_points.grad.data_ptr()),
            "candidate_grad_reset_to_none_before_capture": True,
        }
        # Match optimizer.zero_grad(set_to_none=True): the recorded backward
        # takes the same first-accumulation path as eager, while warmup's graph
        # and AccumulateGrad can be reclaimed before capture begins.
        candidate_points.grad = None
        return state

    result_refs_after_replay, _graph, transport = _capture_after_warmup(
        device=device,
        warm_body=candidate_body,
        capture_body=candidate_body,
        capture_on_warm_stream=True,
        after_warmup=candidate_warmup_state,
    )
    require(result_refs_after_replay is not None, "autograd capture returned no buffers")
    # Forward/adjoint outputs are cloned only after the first replay completed.
    candidate = tuple(item.detach().clone() for item in result_refs_after_replay)
    names = ("closest_points", "closest_normals", "point_gradient", "loss")
    comparisons = {
        name: _tensor_raw_report(left, right)
        for name, left, right in zip(names, reference, candidate)
    }
    require(all(bool(item["passed"]) for item in comparisons.values()), "autograd raw gate failed")
    return {
        "transport": transport,
        "leaf_isolation": {
            "reference_and_candidate_environments_distinct": True,
            "reference_and_candidate_storage_distinct": True,
            "candidate_grad_absent_before_warmup": True,
            "candidate_grad_materialized_by_warmup": bool(
                transport["warmup_state"]["candidate_grad_materialized"]  # type: ignore[index]
            ),
        },
        "raw": comparisons,
    }


def _validated_r3_oracle_evidence(first_fingerprint: str) -> dict[str, object]:
    path = FAILURE_REPORTS[2]
    payload = json.loads(path.read_text())
    lab_gate = payload.get("gates", {}).get("lab_copy_vs_production", {})
    fingerprints = payload.get("inputs", {}).get("object_fingerprints", [])
    require(payload.get("status") == "failed_closed", "r3 status drifted")
    require(bool(lab_gate.get("passed")), "r3 did not prove lab matcher equals production")
    require(bool(fingerprints), "r3 object fingerprints are missing")
    require(fingerprints[0] == first_fingerprint, "real matcher first block drifted from r3")
    return {
        "path": str(path),
        "sha256": _sha256(path.read_bytes()),
        "first_object_fingerprint": first_fingerprint,
        "lab_copy_vs_production_raw_exact": True,
    }


def _capture_matcher_on_warm_stream(
    *,
    gate: Any,
    candidate: Any,
    tmpl_sample: dict[str, Any],
    obj_sample: dict[str, Any],
) -> dict[str, object]:
    """Exact copy of the lab matcher capture with one stream-lifetime fix.

    The existing lab gate changed to a fresh stream after warmup to work around
    the now-diagnosed temporary Warp-wrapper unregister.  With active-wrapper
    reuse in force, retaining the original stream is both sufficient for Warp
    and necessary for Torch autograd's Node/AccumulateGrad stream metadata.
    """

    gate.require(not candidate.captured, "graph capture attempted twice")
    import dexonomy.util.warp_util as warp_util

    wp.load_module(module=warp_util, device=wp.device_from_torch(candidate.device))
    torch.cuda.synchronize(candidate.device)
    parent = torch.cuda.current_stream(candidate.device)
    candidate.stream.wait_stream(parent)
    torch_handle = _stream_handle(candidate.stream)
    warp_handle = _stream_handle(candidate.warp_stream)
    gate.require(torch_handle == warp_handle, "matcher Torch/Warp stream handles differ")

    # Candidate-owned leaves encounter their first backward on this stream.
    # The same stream is retained for capture, so AccumulateGrad never needs a
    # cross-stream event edge into an active capture.
    with torch.cuda.stream(candidate.stream), wp.ScopedStream(candidate.warp_stream):
        candidate.stage_loaded_inputs(tmpl_sample, obj_sample)
        gate.optimization_loop(
            cfg=candidate.cfg,
            coll_env=candidate.coll_env,
            opt_q=candidate.opt_q,
            opt_t=candidate.opt_t,
            optimizer=candidate.optimizer,
            h_cpn_c=candidate.h_cpn_c,
            obj_scale=candidate.obj_scale,
            checkpoints=None,
        )
    candidate.stream.synchronize()
    warm_terminal_grads_none = (
        candidate.opt_q.grad is None and candidate.opt_t.grad is None
    )
    gate.require(
        warm_terminal_grads_none,
        "official matcher warmup did not end with zero_grad(set_to_none=True)",
    )

    with torch.cuda.stream(candidate.stream):
        candidate.stage_loaded_inputs(tmpl_sample, obj_sample)
    candidate.stream.synchronize()

    torch.cuda.reset_peak_memory_stats(candidate.device)
    before_allocated = int(torch.cuda.memory_allocated(candidate.device))
    before_reserved = int(torch.cuda.memory_reserved(candidate.device))
    started = time.perf_counter()
    with wp.ScopedStream(candidate.warp_stream), torch.cuda.graph(
        candidate.graph, stream=candidate.stream, capture_error_mode="global"
    ):
        wp.capture_begin(force_module_load=False, external=True)
        try:
            candidate.terminal = gate.optimization_loop(
                cfg=candidate.cfg,
                coll_env=candidate.coll_env,
                opt_q=candidate.opt_q,
                opt_t=candidate.opt_t,
                optimizer=candidate.optimizer,
                h_cpn_c=candidate.h_cpn_c,
                obj_scale=candidate.obj_scale,
                checkpoints=candidate.checkpoints,
            )
        finally:
            wp.capture_end()
    candidate.stream.synchronize()
    candidate.capture_seconds = time.perf_counter() - started
    candidate.capture_memory = {
        "allocated_before": before_allocated,
        "reserved_before": before_reserved,
        "peak_allocated": int(torch.cuda.max_memory_allocated(candidate.device)),
        "peak_reserved": int(torch.cuda.max_memory_reserved(candidate.device)),
    }
    gate.require(candidate.terminal is not None, "graph terminal tensors were not retained")
    for state in (
        candidate.optimizer.state[candidate.opt_q],
        candidate.optimizer.state[candidate.opt_t],
    ):
        gate.require(
            int(state["step"].item()) == gate.SEMANTIC_UPDATES,
            "capture Adam host step count differs",
        )
    candidate.captured = True
    return {
        "stream_policy": "same_persistent_stream_for_warmup_and_capture",
        "warm_and_capture_torch_handle_equal": True,
        "warm_and_capture_warp_object_identical": True,
        "torch_handle": torch_handle,
        "warp_handle": warp_handle,
        "parent_torch_handle": _stream_handle(parent),
        "capture_is_parent_stream": _stream_handle(parent) == torch_handle,
        "capture_is_nonlegacy_handle": torch_handle not in (None, 0),
        "official_warm_terminal_grads_none": warm_terminal_grads_none,
        "capture_error_mode": "global",
    }


def _run_matcher(device: torch.device, variant: str, output_root: Path) -> dict[str, object]:
    require(variant in VARIANTS_BY_LAYER["matcher"], "invalid matcher variant")
    from tools.accel_lab import init_matcher_cuda_graph_gate as gate

    args = argparse.Namespace(
        scenes=gate.SEMANTIC_B,
        workers=8,
        seed=12,
        family=gate.DEFAULT_FAMILY,
    )
    production = gate.exact_lab._import_production()
    cfg, blocks, templates, input_report = gate.prepare_real_inputs(
        args=args, output_root=output_root, prod=production
    )
    block, template = blocks[0], templates[0]
    oracle_evidence = _validated_r3_oracle_evidence(
        str(input_report["object_fingerprints"][0])
    )
    reference_environment = production["WarpCollisionEnv"]("cuda:0")
    reference_environment.load(block["col_plane"], block["col_mesh"])
    candidate_environment = production["WarpCollisionEnv"]("cuda:0")
    candidate_environment.load(block["col_plane"], block["col_mesh"])
    wp.synchronize_device(wp.device_from_torch(device))

    eager_checkpoints = gate.empty_eager_checkpoints()
    eager_output, _optimizer = gate.run_lab_eager_matcher(
        cfg=cfg.op.matcher,
        device=device,
        coll_env=reference_environment,
        tmpl_sample=template,
        obj_sample=gate.clone_object_sample(block),
        checkpoints=eager_checkpoints,
    )
    eager_output = gate.clone_tensor_tree(eager_output)

    candidate = gate.ExactMatcherGraph(
        cfg=cfg.op.matcher,
        device=device,
        coll_env=candidate_environment,
        tmpl_sample=template,
        obj_sample=block,
        checkpoints=True,
    )
    capture_transport = _capture_matcher_on_warm_stream(
        gate=gate,
        candidate=candidate,
        tmpl_sample=template,
        obj_sample=block,
    )
    graph_output = candidate.replay(template, block)
    candidate.synchronize()
    graph_output = gate.clone_tensor_tree(graph_output)
    checkpoint_gate = gate.compare_checkpoints(
        eager_checkpoints, candidate.checkpoints  # type: ignore[arg-type]
    )
    leaves_gate = gate.compare_tensor_trees(eager_output, graph_output)
    require(bool(checkpoint_gate["passed"]), "100-step matcher checkpoint gate failed")
    require(bool(leaves_gate["passed"]), "complete matcher raw-leaf gate failed")
    return {
        "contract": {
            "real_scene_block": gate.SEMANTIC_B,
            "H": gate.SEMANTIC_H,
            "loss_evaluations": gate.SEMANTIC_STEPS,
            "backward_and_adam_updates": gate.SEMANTIC_UPDATES,
            "early_stop": False,
        },
        "inputs": input_report,
        "production_oracle_evidence": oracle_evidence,
        "capture": {
            "seconds_excluded_from_any_speed_claim": candidate.capture_seconds,
            "memory": candidate.capture_memory,
            "transport": capture_transport,
        },
        "all_iteration_checkpoints_raw_exact": checkpoint_gate,
        "complete_matcher_leaves_raw_exact": leaves_gate,
    }


def validate_runtime(args: argparse.Namespace) -> dict[str, object]:
    job_id = os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOBID")
    require(job_id == args.expected_job_id, f"expected Slurm job {args.expected_job_id}, got {job_id}")
    step_id = os.environ.get("SLURM_STEP_ID")
    require(step_id not in (None, "", "batch", "extern"), "a Slurm child step is required")
    require(socket.gethostname().split(".")[0] == "crane5", "probe is pinned to crane5")
    visible = [item for item in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if item]
    step_gpus = [item for item in os.environ.get("SLURM_STEP_GPUS", "").split(",") if item]
    require(len(visible) == 1, f"expected one visible GPU, got {visible}")
    require(len(step_gpus) == 1, f"expected one Slurm step GPU, got {step_gpus}")
    require(torch.cuda.is_available(), "CUDA is unavailable")
    require(torch.cuda.device_count() == 1, "exactly one logical CUDA device is required")
    actual_uuid = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
    require(
        actual_uuid == args.expected_gpu_uuid.lower().removeprefix("gpu-"),
        f"GPU UUID mismatch: {actual_uuid} != {args.expected_gpu_uuid}",
    )
    return {
        "host": socket.gethostname(),
        "job_id": job_id,
        "step_id": step_id,
        "slurm_step_gpus": step_gpus,
        "cuda_visible_devices": visible,
        "gpu_uuid": actual_uuid,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "warp": wp.__version__,
    }


def _error_is_known_stream_failure(error: BaseException) -> bool:
    rendered = f"{type(error).__name__}: {error}"
    return any(token in rendered for token in KNOWN_STREAM_ERRORS)


def run(args: argparse.Namespace) -> int:
    output_root = validate_output_root(args.output_root)
    require(args.variant in VARIANTS_BY_LAYER[args.layer], "variant is invalid for layer")
    output_root.mkdir(parents=True, exist_ok=False)
    report: dict[str, object] = {
        "status": "running",
        "layer": args.layer,
        "variant": args.variant,
        "expected_outcome": args.expect,
        "static_source_audit": static_source_audit(),
    }
    exit_code = 2
    started = time.perf_counter()
    try:
        require(bool(report["static_source_audit"]["passed"]), "static source audit failed")  # type: ignore[index]
        report["warp_runtime_bootstrap"] = initialize_warp_runtime()
        report["environment"] = validate_runtime(args)
        device = torch.device("cuda:0")
        reuse = args.variant == "reuse_active"
        with active_stream_reuse(reuse) as stats:
            try:
                if args.layer == "minimal":
                    result = _run_minimal(device, args.variant)
                elif args.layer == "dex_forward":
                    result = _run_dex_forward(device, args.variant)
                elif args.layer == "dex_autograd":
                    result = _run_dex_autograd(device, args.variant)
                else:
                    result = _run_matcher(device, args.variant, output_root)
            finally:
                report["stream_reuse_stats"] = stats.report()
        report["result"] = result
        if args.expect == "known_stream_failure":
            raise ProbeError("expected a Warp stream-registry failure, but the layer passed")
        report["status"] = "passed"
        exit_code = 0
    except Exception as exc:  # fail closed, but preserve expected negative controls
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc().splitlines()
        known = _error_is_known_stream_failure(exc)
        report["known_stream_registry_failure"] = known
        if args.expect == "known_stream_failure" and known:
            report["status"] = "expected_stream_registry_failure_observed"
            exit_code = 0
        else:
            report["status"] = "failed_closed"
            exit_code = 2
    finally:
        report["wall_seconds"] = time.perf_counter() - started
        write_json_create(output_root / "report.json", report)
    return exit_code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--layer", choices=LAYERS, required=True)
    parser.add_argument(
        "--variant",
        choices=sorted({item for values in VARIANTS_BY_LAYER.values() for item in values}),
        required=True,
    )
    parser.add_argument("--expect", choices=("pass", "known_stream_failure"), default="pass")
    parser.add_argument("--expected-job-id", default=EXPECTED_JOB_ID)
    parser.add_argument("--expected-gpu-uuid", default=EXPECTED_GPU_UUID)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
