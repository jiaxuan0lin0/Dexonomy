#!/usr/bin/env python3
"""Static and CPU-exact audit for the Sharpa init CUDA-graph candidate.

This program never initializes a CUDA device.  It answers the two questions
that must be settled before spending a crane5 GPU slot:

* can Warp 1.8.1 launches participate in a Torch-owned external CUDA graph;
* can the production Adam trajectory be reset/reused without changing a byte.

The companion GPU gate is intentionally version-locked to the source files
fingerprinted here.  Reports are create-only below the acceleration lab root.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
import warp as wp


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))
LAB_ROOT = (
    REPOSITORY / "output" / "optimization" / "crane5_accel_lab"
).resolve()
GEN_INIT = REPOSITORY / "dexonomy" / "op" / "gen_init.py"
WARP_UTIL = REPOSITORY / "dexonomy" / "util" / "warp_util.py"


class StaticGateError(RuntimeError):
    pass


class CaptureHealthOnlyBypassAdam(torch.optim.Adam):
    """Adam with only the CUDA-capture policy check removed.

    ``Adam.step`` and the functional implementation are inherited unchanged.
    The GPU gate additionally verifies that every production option remains
    at its original value (capturable=False, foreach=None, fused=None).
    """

    def _cuda_graph_capture_health_check(self) -> None:
        return None


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise StaticGateError(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_create(path: Path, value: object) -> None:
    raw = (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(descriptor, raw)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _line_of(source: str, needle: str) -> int:
    for number, line in enumerate(source.splitlines(), 1):
        if needle in line:
            return number
    raise StaticGateError(f"source marker not found: {needle}")


def _raw(tensor: torch.Tensor) -> bytes:
    return tensor.detach().contiguous().numpy().tobytes(order="C")


def _initialize_adam_state(optimizer: torch.optim.Adam) -> None:
    """Invoke Adam's own lazy-state initializer without taking an update."""

    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    _require(parameters, "optimizer has no parameters")
    _require(all(parameter.grad is None for parameter in parameters), "unexpected pre-existing gradient")
    for parameter in parameters:
        parameter.grad = torch.zeros_like(parameter)
    try:
        for group in optimizer.param_groups:
            params_with_grad: list[torch.Tensor] = []
            grads: list[torch.Tensor] = []
            exp_avgs: list[torch.Tensor] = []
            exp_avg_sqs: list[torch.Tensor] = []
            max_exp_avg_sqs: list[torch.Tensor] = []
            state_steps: list[torch.Tensor] = []
            optimizer._init_group(  # type: ignore[attr-defined]
                group,
                params_with_grad,
                grads,
                exp_avgs,
                exp_avg_sqs,
                max_exp_avg_sqs,
                state_steps,
            )
    finally:
        for parameter in parameters:
            parameter.grad = None


def _reset_adam(
    optimizer: torch.optim.Adam,
    q: torch.Tensor,
    t: torch.Tensor,
    initial_q: torch.Tensor,
    initial_t: torch.Tensor,
) -> None:
    with torch.no_grad():
        q.copy_(initial_q)
        t.copy_(initial_t)
        for parameter in (q, t):
            state = optimizer.state[parameter]
            _require(
                set(state) == {"step", "exp_avg", "exp_avg_sq"},
                f"unexpected Adam state fields: {sorted(state)}",
            )
            state["step"].zero_()
            state["exp_avg"].zero_()
            state["exp_avg_sq"].zero_()
            parameter.grad = None


def _cpu_loss(q: torch.Tensor, t: torch.Tensor, step: int) -> torch.Tensor:
    # Fixed non-linear FP32 work makes each Adam step distinct while keeping
    # this CPU-only audit quick.  It tests optimizer state/reset semantics, not
    # the Warp numerical kernel (the GPU gate uses the real matcher for that).
    phase = torch.tensor((step + 1) / 101.0, dtype=q.dtype)
    q_term = ((q.sin() + phase * q.square()) * 0.731).sum()
    t_term = ((t.cos() - phase * t.square()) * 1.137).sum()
    return q_term + t_term


def _trajectory(
    optimizer: torch.optim.Adam,
    q: torch.Tensor,
    t: torch.Tensor,
    *,
    steps: int = 100,
) -> dict[str, list[bytes]]:
    trace = {"q": [], "t": [], "loss": [], "grad_q": [], "grad_t": []}
    for step in range(steps):
        optimizer.zero_grad()
        loss = _cpu_loss(q, t, step)
        trace["q"].append(_raw(q))
        trace["t"].append(_raw(t))
        trace["loss"].append(_raw(loss.reshape(1)))
        if step == steps - 1:
            break
        loss.backward()
        _require(q.grad is not None and t.grad is not None, "missing Adam input gradient")
        trace["grad_q"].append(_raw(q.grad))
        trace["grad_t"].append(_raw(t.grad))
        optimizer.step()
    return trace


def _new_parameters() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(12032026)
    q = torch.randn((3, 17, 4), generator=generator, dtype=torch.float32)
    t = torch.randn((3, 17, 3), generator=generator, dtype=torch.float32)
    q.requires_grad_()
    t.requires_grad_()
    return q, t


def _trace_compare(reference: dict[str, list[bytes]], candidate: dict[str, list[bytes]]) -> dict[str, Any]:
    fields: dict[str, object] = {}
    passed = True
    first_mismatch = None
    for key in reference:
        left = reference[key]
        right = candidate[key]
        exact = len(left) == len(right) and all(a == b for a, b in zip(left, right))
        mismatch_index = next(
            (index for index, (a, b) in enumerate(zip(left, right)) if a != b),
            None,
        )
        if len(left) != len(right) and mismatch_index is None:
            mismatch_index = min(len(left), len(right))
        fields[key] = {
            "reference_count": len(left),
            "candidate_count": len(right),
            "raw_exact": exact,
            "first_mismatch": mismatch_index,
        }
        if not exact and first_mismatch is None:
            first_mismatch = {"field": key, "index": mismatch_index}
        passed &= exact
    return {"passed": passed, "fields": fields, "first_mismatch": first_mismatch}


def _cpu_adam_gate() -> dict[str, object]:
    q_ref, t_ref = _new_parameters()
    ref_optimizer = torch.optim.Adam(
        [{"params": q_ref, "lr": 1e-2}, {"params": t_ref, "lr": 1e-2}]
    )
    reference = _trajectory(ref_optimizer, q_ref, t_ref)

    q_bypass, t_bypass = _new_parameters()
    bypass_optimizer = CaptureHealthOnlyBypassAdam(
        [{"params": q_bypass, "lr": 1e-2}, {"params": t_bypass, "lr": 1e-2}]
    )
    bypass = _trajectory(bypass_optimizer, q_bypass, t_bypass)

    q_pre, t_pre = _new_parameters()
    initial_q_pre = q_pre.detach().clone()
    initial_t_pre = t_pre.detach().clone()
    pre_optimizer = CaptureHealthOnlyBypassAdam(
        [{"params": q_pre, "lr": 1e-2}, {"params": t_pre, "lr": 1e-2}]
    )
    _initialize_adam_state(pre_optimizer)
    _reset_adam(pre_optimizer, q_pre, t_pre, initial_q_pre, initial_t_pre)
    preinitialized = _trajectory(pre_optimizer, q_pre, t_pre)

    q_warm, t_warm = _new_parameters()
    initial_q_warm = q_warm.detach().clone()
    initial_t_warm = t_warm.detach().clone()
    warm_optimizer = CaptureHealthOnlyBypassAdam(
        [{"params": q_warm, "lr": 1e-2}, {"params": t_warm, "lr": 1e-2}]
    )
    _initialize_adam_state(warm_optimizer)
    _trajectory(warm_optimizer, q_warm, t_warm)
    _reset_adam(warm_optimizer, q_warm, t_warm, initial_q_warm, initial_t_warm)
    warm_reset = _trajectory(warm_optimizer, q_warm, t_warm)

    gates = {
        "health_check_override_only": _trace_compare(reference, bypass),
        "preinitialized_state": _trace_compare(reference, preinitialized),
        "warm_then_reset": _trace_compare(reference, warm_reset),
    }
    return {
        "passed": all(bool(gate["passed"]) for gate in gates.values()),
        "shape": {"q": list(q_ref.shape), "t": list(t_ref.shape)},
        "semantic_steps": 100,
        "adam_updates": 99,
        "checkpoint_counts": {key: len(value) for key, value in reference.items()},
        "gates": gates,
    }


def _source_gate() -> dict[str, object]:
    gen_source = GEN_INIT.read_text(encoding="utf-8")
    warp_source = WARP_UTIL.read_text(encoding="utf-8")
    adam_path = Path(inspect.getsourcefile(torch.optim.Adam) or "").resolve()
    optimizer_path = Path(inspect.getsourcefile(torch.optim.Optimizer) or "").resolve()
    warp_context_path = Path(inspect.getsourcefile(wp.capture_begin) or "").resolve()
    warp_torch_path = Path(inspect.getsourcefile(wp.stream_from_torch) or "").resolve()
    warp_root = Path(wp.__file__).resolve().parent
    warp_interop_test = warp_root / "tests" / "interop" / "test_torch.py"

    adam_source = adam_path.read_text(encoding="utf-8")
    optimizer_source = optimizer_path.read_text(encoding="utf-8")
    warp_context_source = warp_context_path.read_text(encoding="utf-8")
    warp_test_source = warp_interop_test.read_text(encoding="utf-8")

    required_gen = (
        "optimizer = torch.optim.Adam(",
        "for i in range(self.cfg.opt_step):",
        "if i == self.cfg.opt_step - 1:",
        "loss.backward()",
        "optimizer.step()",
    )
    required_warp = (
        "class MeshQueryPoint(torch.autograd.Function):",
        "stream=wp.stream_from_torch(points.device)",
        "adjoint=True",
    )
    required_optimizer = (
        "capturing and not all(",
        'group["capturable"] for group in self.param_groups',
        "Attempting CUDA graph capture of step()",
    )
    required_adam = (
        "capturable: bool = False",
        "foreach: Optional[bool] = None",
        "fused: Optional[bool] = None",
        'device=p.device,',
        'if group["capturable"] or group["fused"]',
        "step = _get_value(step_t)",
        "if capturable or differentiable:",
    )
    required_warp_external = (
        "def test_torch_graph_torch_stream",
        "torch.cuda.graph(g, stream=torch_stream)",
        "wp.capture_begin(force_module_load=False, external=True)",
        "wp.capture_end()",
    )

    for marker in required_gen:
        _require(marker in gen_source, f"production matcher marker vanished: {marker}")
    for marker in required_warp:
        _require(marker in warp_source, f"Warp matcher marker vanished: {marker}")
    for marker in required_optimizer:
        _require(marker in optimizer_source, f"optimizer capture marker vanished: {marker}")
    for marker in required_adam:
        _require(marker in adam_source, f"Adam route marker vanished: {marker}")
    for marker in required_warp_external:
        _require(marker in warp_test_source, f"Warp external-capture test marker vanished: {marker}")
    _require("external: Whether the capture was already started externally" in warp_context_source,
             "Warp external-capture API documentation vanished")

    adam_signature = inspect.signature(torch.optim.Adam)
    _require(adam_signature.parameters["capturable"].default is False, "Adam capturable default changed")
    _require(adam_signature.parameters["foreach"].default is None, "Adam foreach default changed")
    _require(adam_signature.parameters["fused"].default is None, "Adam fused default changed")

    files = (GEN_INIT, WARP_UTIL, adam_path, optimizer_path, warp_context_path, warp_torch_path, warp_interop_test)
    return {
        "passed": True,
        "versions": {
            "python": os.sys.version,
            "torch": torch.__version__,
            "torch_cuda_build": torch.version.cuda,
            "warp": wp.__version__,
        },
        "source_fingerprints": {str(path): _sha256(path) for path in files},
        "production_contract": {
            "batch_b": 10,
            "hypotheses_h": 8192,
            "semantic_steps": 100,
            "adam_updates": 99,
            "final_iteration_has_no_backward": True,
            "adam_constructor": "two parameter groups, lr=1e-2, all optional flags default",
            "markers": {marker: _line_of(gen_source, marker) for marker in required_gen},
        },
        "warp_external_capture": {
            "supported_by_installed_api": True,
            "installed_interop_test": str(warp_interop_test),
            "test_function_line": _line_of(warp_test_source, "def test_torch_graph_torch_stream"),
            "required_recipe": [
                "preload dexonomy.util.warp_util on the target device",
                "use one non-default Torch stream",
                "make Warp use the identical stream",
                "inside torch.cuda.graph call wp.capture_begin(external=True)",
                "always pair it with wp.capture_end before Torch ends capture",
            ],
        },
        "adam_capture": {
            "production_direct_capture_blocked": True,
            "block_reason": "Optimizer._cuda_graph_capture_health_check rejects capturable=False during capture",
            "capturable_true_is_not_exact_substitution": {
                "reason": (
                    "it moves step state from CPU to the parameter device and changes host scalar "
                    "bias-correction pow/sqrt into tensor-device operations"
                ),
                "foreach_or_fused_must_not_be_forced": True,
            },
            "exact_candidate": (
                "override only the policy health check; inherit Adam.step and leave "
                "capturable=False, foreach=None, fused=None; capture the fixed 1..99 "
                "default-Adam coefficients once and reset parameter/moment buffers for each batch"
            ),
        },
    }


def run(output: Path) -> int:
    resolved = output.resolve()
    try:
        relative = resolved.relative_to(LAB_ROOT)
    except ValueError as exc:
        raise StaticGateError(f"report must stay below {LAB_ROOT}") from exc
    _require(relative.parts and relative.parts[0].startswith("init_matcher_cuda_graph"),
             "report directory must begin with init_matcher_cuda_graph")
    _require(not resolved.exists(), f"refusing to overwrite existing report directory: {resolved}")

    report: dict[str, object] = {"status": "running"}
    try:
        report["source_gate"] = _source_gate()
        report["cpu_adam_gate"] = _cpu_adam_gate()
        _require(bool(report["cpu_adam_gate"]["passed"]), "CPU Adam reset gate failed")  # type: ignore[index]
        gpu_gate = REPOSITORY / "tools" / "accel_lab" / "init_matcher_cuda_graph_gate.py"
        launcher = REPOSITORY / "tools" / "accel_lab" / "run_init_matcher_cuda_graph_gate.sh"
        unit_test = REPOSITORY / "tools" / "accel_lab" / "test_init_matcher_cuda_graph_gate.py"
        lazy_filter_gate = REPOSITORY / "tools" / "accel_lab" / "init_filter_lazy_index_gate.py"
        lazy_evidence = (
            LAB_ROOT / "init_filter_lazy_b10_job62495_runtime_r2" / "report.json"
        )
        for prepared in (gpu_gate, launcher, unit_test, lazy_filter_gate, lazy_evidence):
            _require(prepared.is_file(), f"prepared gate file is missing: {prepared}")
        gpu_source = gpu_gate.read_text(encoding="utf-8")
        for marker in (
            "SEMANTIC_B = 10",
            "SEMANTIC_H = 8192",
            "SEMANTIC_STEPS = 100",
            "HIGHLIGHT_STEPS = (0, 1, 49, 98)",
            "wp.capture_begin(",
            "external=True",
            '"capturable_true": False',
            "LazyIndexInitFilter",
            '"reference_and_candidate_both_use_lazy_filter": True',
            '"timed_scope": "matcher + verified LazyIndexInitFilter + complete in-memory .npy payload"',
        ):
            _require(marker in gpu_source, f"GPU gate contract marker vanished: {marker}")
        from tools.accel_lab.init_filter_lazy_index_gate import (
            _cpu_smoke as lazy_cpu_smoke,
            _static_source_audit as lazy_source_audit,
        )

        lazy_source_result = lazy_source_audit()
        lazy_cpu_result = lazy_cpu_smoke()
        _require(bool(lazy_source_result["passed"]), "lazy-filter source audit failed")
        _require(bool(lazy_cpu_result["passed"]), "lazy-filter CPU smoke failed")
        lazy_evidence_raw = lazy_evidence.read_bytes()
        lazy_evidence_report = json.loads(lazy_evidence_raw)
        _require(
            lazy_evidence_report.get("status") == "go_exact_timing",
            "lazy-filter real B10 evidence did not pass",
        )
        _require(
            bool(lazy_evidence_report.get("gates", {}).get("exact", {}).get("passed")),
            "lazy-filter real payload/tensor raw gate failed",
        )
        _require(
            bool(lazy_evidence_report.get("gates", {}).get("invariants", {}).get("passed")),
            "lazy-filter real invariant gate failed",
        )
        lazy_timings = lazy_evidence_report.get("timings", {})
        _require(float(lazy_timings.get("filter_speedup", 0.0)) > 1.0, "lazy filter had no gain")
        report["cumulative_lazy_filter"] = {
            "source_audit": lazy_source_result,
            "cpu_smoke": lazy_cpu_result,
            "real_B10_evidence": {
                "path": str(lazy_evidence),
                "sha256": hashlib.sha256(lazy_evidence_raw).hexdigest(),
                "status": lazy_evidence_report["status"],
                "family": lazy_evidence_report.get("family"),
                "B": lazy_evidence_report.get("scenes"),
                "H": lazy_evidence_report.get("h"),
                "filter_speedup": float(lazy_timings["filter_speedup"]),
                "filter_plus_payload_speedup": float(
                    lazy_timings["filter_plus_payload_speedup"]
                ),
                "filtered_and_complete_payload_raw_exact": True,
            },
            "composition": (
                "eager reference and CUDA-graph candidate both run LazyIndexInitFilter; "
                "warm A/B/A includes matcher, lazy filter, and complete in-memory payload"
            ),
            "passed": True,
        }
        report["prepared_lab_files"] = {
            str(path): _sha256(path)
            for path in (gpu_gate, launcher, unit_test, lazy_filter_gate)
        }
        report["prepared_launch"] = {
            "inside_one_gpu_child_step": (
                "tools/accel_lab/run_init_matcher_cuda_graph_gate.sh "
                "output/optimization/crane5_accel_lab/"
                "init_matcher_cuda_graph_lazy_job62495_r1 20"
            ),
            "real_scene_count": 20,
            "real_B10_blocks": 2,
            "purpose_of_second_block": "prove dynamic tensor and mesh-handle A/B/A reuse",
            "estimated_wall_minutes": [8, 15],
            "gpu_or_slurm_launched_by_static_audit": False,
        }
        report["gpu_gate_contract"] = {
            "shape": {"B": 10, "H": 8192},
            "iterations": {"loss": 100, "backward": 99, "adam": 99},
            "input_safety": "copy dynamic tensors and mesh-id values into stable graph-owned buffers",
            "capture_excluded_from_timing": True,
            "timing_order": ["eager_A1", "graph_B", "eager_A2"],
            "science": [
                "raw exact q/t/loss for all 100 iterations",
                "raw exact q/t gradients for all 99 update iterations",
                "raw exact complete matcher tensor tree",
                "raw exact deterministic filter output and serialized init payloads",
            ],
            "memory": (
                "report eager/capture/replay allocated and reserved peaks; fail if replay "
                "exceeds max(1.5x eager, eager+2GiB), reserves >70% device memory, "
                "or leaves <10GiB free"
            ),
            "fail_closed": True,
        }
        report["fallback_if_full_capture_fails"] = [
            {
                "candidate": "99 per-step graphs using the same default Adam coefficients",
                "semantics": "unchanged",
                "cost": "retains 99 Python graph-replay calls but removes thousands of individual launches",
            },
            {
                "candidate": "pure-Torch islands around eager Warp forward/adjoint",
                "semantics": "unchanged only if no compile/fusion is used",
                "cost": "dependency crosses Warp twice per update, so expected gain is modest",
            },
        ]
        report["status"] = "static_ready_for_one_gpu_gate"
        code = 0
    except Exception as exc:
        report["status"] = "blocked"
        report["error"] = f"{type(exc).__name__}: {exc}"
        code = 2
    _write_create(resolved / "report.json", report)
    return code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    return run(args.output)


if __name__ == "__main__":
    raise SystemExit(main())
