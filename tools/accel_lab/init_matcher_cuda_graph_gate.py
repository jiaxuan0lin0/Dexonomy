#!/usr/bin/env python3
"""One-real-batch exact gate for graphing Sharpa HandObjMatcher's 100 steps.

The experiment is lab-only and deliberately keeps the production numerical
shape and launch sequence: B=10, H=8192, 100 loss evaluations, 99 backward
passes, default Adam, and the original Warp mesh query/adjoint kernels.  The
only candidate change is replaying those already-recorded launches as one
Torch-owned CUDA graph.

Cold eager warm-up and graph capture are reported but excluded from the warm
A/B/A comparison.  Any source drift, shape drift, byte mismatch, unexpected
optimizer route, capture failure, or memory-bound violation fails closed.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import io
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Sequence

import numpy as np
import torch
import warp as wp
from torch.optim.optimizer import _default_to_fused_or_foreach


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from dexonomy.util.torch_util import (  # noqa: E402
    torch_matrix_to_quaternion,
    torch_multiply_pose,
    torch_normalize_vector,
    torch_quaternion_to_matrix,
    torch_transform_points,
)
from tools.accel_lab import init_exact_lab as exact_lab  # noqa: E402
from tools.accel_lab.init_filter_lazy_index_gate import (  # noqa: E402
    LazyIndexInitFilter,
)
from tools.accel_lab.init_matcher_cuda_graph_static import (  # noqa: E402
    CaptureHealthOnlyBypassAdam,
    _initialize_adam_state,
    _source_gate,
)


LAB_ROOT = (
    REPOSITORY / "output" / "optimization" / "crane5_accel_lab"
).resolve()
DEFAULT_FAMILY = "26_Sphere_4_Finger"
SEMANTIC_B = 10
SEMANTIC_H = 8192
SEMANTIC_STEPS = 100
SEMANTIC_UPDATES = 99
HIGHLIGHT_STEPS = (0, 1, 49, 98)
EXPECTED_GPU_UUID = "72c40760-0a8c-35d5-450a-de42413b0031"
LAZY_FILTER_EVIDENCE = (
    LAB_ROOT / "init_filter_lazy_b10_job62495_runtime_r2" / "report.json"
)


class GateError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise GateError(message)


def write_json_create(path: Path, value: object) -> None:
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


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    return sha256_bytes(array.tobytes(order="C"))


def validated_lazy_filter_evidence() -> dict[str, object]:
    require(LAZY_FILTER_EVIDENCE.is_file(), "verified lazy-filter evidence is missing")
    raw = LAZY_FILTER_EVIDENCE.read_bytes()
    evidence = json.loads(raw)
    require(evidence.get("status") == "go_exact_timing", "lazy-filter evidence did not pass")
    gates = evidence.get("gates", {})
    require(bool(gates.get("exact", {}).get("passed")), "lazy-filter raw gate did not pass")
    require(bool(gates.get("invariants", {}).get("passed")), "lazy-filter invariant gate did not pass")
    timings = evidence.get("timings", {})
    speedup = float(timings.get("filter_speedup", 0.0))
    require(speedup > 1.0, "lazy filter had no measured positive gain")
    return {
        "path": str(LAZY_FILTER_EVIDENCE),
        "report_sha256": sha256_bytes(raw),
        "status": evidence["status"],
        "family": evidence.get("family"),
        "B": evidence.get("scenes"),
        "H": evidence.get("h"),
        "filter_speedup": speedup,
        "filter_plus_payload_speedup": float(
            timings.get("filter_plus_payload_speedup", 0.0)
        ),
        "complete_payload_raw_exact": True,
    }


def validate_output_root(path: Path) -> Path:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(LAB_ROOT)
    except ValueError as exc:
        raise GateError(f"output must stay below {LAB_ROOT}") from exc
    require(relative.parts, "output cannot be the lab root itself")
    require(
        relative.parts[0].startswith("init_matcher_cuda_graph"),
        "fresh output directory name must begin with init_matcher_cuda_graph",
    )
    require(not resolved.exists(), f"refusing to overwrite existing output: {resolved}")
    return resolved


def clone_tensor_tree(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: clone_tensor_tree(child) for key, child in value.items()}
    if isinstance(value, list):
        return [clone_tensor_tree(child) for child in value]
    if isinstance(value, tuple):
        return tuple(clone_tensor_tree(child) for child in value)
    return value


def clone_object_sample(sample: dict[str, Any]) -> dict[str, Any]:
    # Mesh objects and descriptive metadata are immutable.  Tensor cloning is
    # mandatory because production HandObjMatcher aliases and mutates trans.
    return {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in sample.items()
    }


def bitwise_equal(reference: torch.Tensor, candidate: torch.Tensor) -> bool:
    if (
        reference.shape != candidate.shape
        or reference.dtype != candidate.dtype
        or reference.device != candidate.device
        or reference.layout != candidate.layout
    ):
        return False
    # PyTorch 2.7 rejects dtype-reinterpreting ``view`` directly on a
    # zero-dimensional tensor (``self.dim() cannot be 0``).  Flattening first
    # preserves the exact contiguous byte sequence for scalars and every
    # higher-rank tensor, so the gate remains a raw-byte comparison rather
    # than falling back to numerical equality.
    left = reference.detach().contiguous().reshape(-1).view(torch.uint8)
    right = candidate.detach().contiguous().reshape(-1).view(torch.uint8)
    return bool(torch.equal(left, right))


def tensor_difference(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, object]:
    exact = bitwise_equal(reference, candidate)
    result: dict[str, object] = {
        "raw_exact": exact,
        "shape": list(reference.shape),
        "dtype": str(reference.dtype),
    }
    if not exact and reference.shape == candidate.shape:
        if reference.is_floating_point() and candidate.is_floating_point():
            finite = torch.isfinite(reference) & torch.isfinite(candidate)
            if bool(finite.any()):
                delta = (reference[finite] - candidate[finite]).abs()
                result["max_abs"] = float(delta.max().item())
                result["mean_abs"] = float(delta.mean().item())
            result["nan_reference"] = int(torch.isnan(reference).sum().item())
            result["nan_candidate"] = int(torch.isnan(candidate).sum().item())
        left = reference.detach().contiguous().view(torch.uint8).reshape(-1)
        right = candidate.detach().contiguous().view(torch.uint8).reshape(-1)
        mismatches = torch.nonzero(left != right, as_tuple=False)
        result["first_byte_mismatch"] = (
            int(mismatches[0].item()) if mismatches.numel() else None
        )
    return result


def compare_tensor_trees(
    reference: dict[str, torch.Tensor], candidate: dict[str, torch.Tensor]
) -> dict[str, object]:
    reference_keys = list(reference)
    candidate_keys = list(candidate)
    fields: dict[str, object] = {}
    passed = reference_keys == candidate_keys
    for key in sorted(set(reference) | set(candidate)):
        if key not in reference or key not in candidate:
            fields[key] = {"raw_exact": False, "reason": "missing field"}
            passed = False
            continue
        fields[key] = tensor_difference(reference[key], candidate[key])
        passed &= bool(fields[key]["raw_exact"])  # type: ignore[index]
    return {
        "passed": passed,
        "reference_key_order": reference_keys,
        "candidate_key_order": candidate_keys,
        "fields": fields,
    }


def _checkpoint_write(
    store: dict[str, Any] | None,
    key: str,
    index: int,
    tensor: torch.Tensor,
) -> None:
    if store is None:
        return
    target = store[key]
    if isinstance(target, list):
        target.append(tensor.detach().clone())
    else:
        target[index].copy_(tensor.detach())


def allocate_graph_checkpoints(q: torch.Tensor, t: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "q": torch.empty((SEMANTIC_STEPS, *q.shape), dtype=q.dtype, device=q.device),
        "t": torch.empty((SEMANTIC_STEPS, *t.shape), dtype=t.dtype, device=t.device),
        "loss": torch.empty((SEMANTIC_STEPS,), dtype=q.dtype, device=q.device),
        "grad_q": torch.empty((SEMANTIC_UPDATES, *q.shape), dtype=q.dtype, device=q.device),
        "grad_t": torch.empty((SEMANTIC_UPDATES, *t.shape), dtype=t.dtype, device=t.device),
    }


def empty_eager_checkpoints() -> dict[str, list[torch.Tensor]]:
    return {"q": [], "t": [], "loss": [], "grad_q": [], "grad_t": []}


def optimization_loop(
    *,
    cfg: Any,
    coll_env: Any,
    opt_q: torch.Tensor,
    opt_t: torch.Tensor,
    optimizer: torch.optim.Adam,
    h_cpn_c: torch.Tensor,
    obj_scale: torch.Tensor,
    checkpoints: dict[str, Any] | None,
) -> dict[str, torch.Tensor]:
    b, h = opt_t.shape[:-1]
    require(int(cfg.opt_step) == SEMANTIC_STEPS, f"opt_step changed: {cfg.opt_step}")
    require((b, h) == (SEMANTIC_B, SEMANTIC_H), f"matcher shape changed: B={b}, H={h}")

    h_cpn_o = o_cp_o = o_cn_o = loss_dist = loss_normal = None
    for step in range(int(cfg.opt_step)):
        optimizer.zero_grad()
        opt_r = torch_quaternion_to_matrix(opt_q)
        h_cpn_o = torch_transform_points(
            h_cpn_c, opt_r, opt_t.view(b, h, 1, 3), 1 / obj_scale
        )
        o_cp_o, o_cn_o = coll_env.query_point(h_cpn_o[..., :3])
        loss_dist = ((obj_scale * (o_cp_o - h_cpn_o[..., :3])) ** 2).sum(dim=-1)
        loss_normal = ((o_cn_o - h_cpn_o[..., 3:]) ** 2).sum(dim=-1)
        loss = (1000 * loss_dist + loss_normal).mean(dim=-1).mean(dim=-1).sum()
        _checkpoint_write(checkpoints, "q", step, opt_q)
        _checkpoint_write(checkpoints, "t", step, opt_t)
        _checkpoint_write(checkpoints, "loss", step, loss)
        if step == int(cfg.opt_step) - 1:
            break
        loss.backward()
        require(opt_q.grad is not None and opt_t.grad is not None, "matcher gradient missing")
        _checkpoint_write(checkpoints, "grad_q", step, opt_q.grad)
        _checkpoint_write(checkpoints, "grad_t", step, opt_t.grad)
        optimizer.step()

    require(
        all(value is not None for value in (h_cpn_o, o_cp_o, o_cn_o, loss_dist, loss_normal)),
        "matcher loop produced no terminal tensors",
    )
    return {
        "h_cpn_o": h_cpn_o,  # type: ignore[dict-item]
        "o_cp_o": o_cp_o,  # type: ignore[dict-item]
        "o_cn_o": o_cn_o,  # type: ignore[dict-item]
        "loss_dist": loss_dist,  # type: ignore[dict-item]
        "loss_normal": loss_normal,  # type: ignore[dict-item]
    }


def postprocess_matcher(
    *,
    device: torch.device | str,
    opt_q: torch.Tensor,
    opt_t: torch.Tensor,
    obj_scale: torch.Tensor,
    terminal: dict[str, torch.Tensor],
    tmpl_sample: dict[str, Any],
    obj_sample: dict[str, Any],
) -> dict[str, torch.Tensor]:
    b, h = opt_t.shape[:-1]
    h_cpn_o = terminal["h_cpn_o"]
    o_cp_o = terminal["o_cp_o"]
    o_cn_o = terminal["o_cn_o"]
    loss_dist = terminal["loss_dist"]
    loss_normal = terminal["loss_normal"]

    quat_so2c = torch_normalize_vector(opt_q)
    rot_so2c = torch_quaternion_to_matrix(quat_so2c)
    trans_so2c = opt_t.view(b, h, 1, 3) * obj_scale

    pose_w2so = obj_sample["pose_w2so"]
    rot_w2so = torch_quaternion_to_matrix(pose_w2so[..., 3:]).view(b, 1, 3, 3)
    trans_w2so = pose_w2so[..., :3].view(b, 1, 1, 3)
    rot_w2c, trans_w2c = torch_multiply_pose(
        rot_w2so, trans_w2so, rot_so2c, trans_so2c
    )

    h_cpn_w = torch_transform_points(h_cpn_o, rot_w2so, trans_w2so, obj_scale)
    o_cp_w = torch_transform_points(o_cp_o, rot_w2so, trans_w2so, obj_scale)
    o_cn_w = torch_transform_points(o_cn_o, rot_w2so)

    rot_c2h = tmpl_sample["rot_c2h"]
    trans_c2h = tmpl_sample["trans_c2h"].unsqueeze(-2)
    rot_w2h, trans_w2h = torch_multiply_pose(
        rot_w2c, trans_w2c, rot_c2h, trans_c2h
    )
    quat_w2h = torch_matrix_to_quaternion(rot_w2h)
    trans_w2h = trans_w2h.squeeze(-2)

    return {
        "loss_normal": loss_normal.view(b * h, -1),
        "loss_dist": loss_dist.view(b * h, -1),
        "grasp_pose": torch.cat([trans_w2h, quat_w2h], dim=-1).view(b * h, 7),
        "hand_cpn_w": h_cpn_w.view(b * h, -1, 6),
        "hand_skt_h": tmpl_sample["hand_skt_h"].view(b * h, -1, 3),
        "grasp_qpos": tmpl_sample["grasp_qpos"][..., 7:].view(b * h, -1),
        "n_evo": tmpl_sample["n_evo"].view(b * h),
        "obj_cp_w": o_cp_w.view(b * h, -1, 3),
        "obj_cn_w": o_cn_w.view(b * h, -1, 3),
        "obj_scale": obj_scale.repeat(1, h, 1, 1).view(b * h, 3),
        "obj_id": torch.arange(b * h, device=device) // h,
        "obj_pose": pose_w2so.repeat_interleave(h, dim=0),
        "ext_center": obj_sample["ext_center"].repeat_interleave(h, dim=0),
        "ext_wrench": obj_sample["ext_wrench"].repeat_interleave(h, dim=0),
    }


def run_lab_eager_matcher(
    *,
    cfg: Any,
    device: torch.device | str,
    coll_env: Any,
    tmpl_sample: dict[str, Any],
    obj_sample: dict[str, Any],
    checkpoints: dict[str, Any] | None,
    optimizer_type: type[torch.optim.Adam] = torch.optim.Adam,
) -> tuple[dict[str, torch.Tensor], torch.optim.Adam]:
    opt_q = torch_matrix_to_quaternion(obj_sample["rot_o2c_init"])
    opt_t = obj_sample["trans_o2c_init"]
    opt_q.requires_grad_()
    opt_t.requires_grad_()
    optimizer = optimizer_type(
        [{"params": opt_q, "lr": 1e-2}, {"params": opt_t, "lr": 1e-2}]
    )
    b, h = opt_t.shape[:-1]
    obj_scale = obj_sample["obj_scale"].view(b, 1, 1, 3)
    terminal = optimization_loop(
        cfg=cfg,
        coll_env=coll_env,
        opt_q=opt_q,
        opt_t=opt_t,
        optimizer=optimizer,
        h_cpn_c=tmpl_sample["hand_cpn_c"],
        obj_scale=obj_scale,
        checkpoints=checkpoints,
    )
    return (
        postprocess_matcher(
            device=device,
            opt_q=opt_q,
            opt_t=opt_t,
            obj_scale=obj_scale,
            terminal=terminal,
            tmpl_sample=tmpl_sample,
            obj_sample=obj_sample,
        ),
        optimizer,
    )


def reset_graph_adam(
    optimizer: torch.optim.Adam,
    q: torch.Tensor,
    t: torch.Tensor,
) -> None:
    with torch.no_grad():
        for parameter in (q, t):
            state = optimizer.state[parameter]
            require(
                set(state) == {"step", "exp_avg", "exp_avg_sq"},
                f"unexpected graph Adam state: {sorted(state)}",
            )
            require(state["step"].device.type == "cpu", "default Adam step left CPU")
            state["step"].zero_()
            state["exp_avg"].zero_()
            state["exp_avg_sq"].zero_()
            parameter.grad = None


class ExactMatcherGraph:
    """Static B10/H8192 buffers plus one externally registered CUDA graph."""

    def __init__(
        self,
        *,
        cfg: Any,
        device: torch.device,
        coll_env: Any,
        tmpl_sample: dict[str, Any],
        obj_sample: dict[str, Any],
        checkpoints: bool,
    ):
        self.cfg = cfg
        self.device = device
        self.coll_env = coll_env
        self.stream = torch.cuda.Stream(device=device)
        self.warp_stream = wp.stream_from_torch(self.stream)
        self.graph = torch.cuda.CUDAGraph()
        self.captured = False
        self.capture_seconds = None
        self.capture_memory = None

        initial_q = torch_matrix_to_quaternion(obj_sample["rot_o2c_init"])
        self.opt_q = initial_q.detach().clone().requires_grad_()
        self.opt_t = obj_sample["trans_o2c_init"].detach().clone().requires_grad_()
        b, h = self.opt_t.shape[:-1]
        require((b, h) == (SEMANTIC_B, SEMANTIC_H), "graph was not built at B10/H8192")
        self.h_cpn_c = tmpl_sample["hand_cpn_c"].detach().clone()
        self.obj_scale = obj_sample["obj_scale"].view(b, 1, 1, 3).detach().clone()
        self.static_mesh_idx = coll_env._col_mesh
        require(tuple(self.static_mesh_idx.shape) == (SEMANTIC_B,), "mesh-id shape is not B10")

        self.optimizer = CaptureHealthOnlyBypassAdam(
            [
                {"params": self.opt_q, "lr": 1e-2},
                {"params": self.opt_t, "lr": 1e-2},
            ]
        )
        for group in self.optimizer.param_groups:
            require(group["capturable"] is False, "candidate changed capturable")
            require(group["foreach"] is None, "candidate forced foreach")
            require(group["fused"] is None, "candidate forced fused")
        _initialize_adam_state(self.optimizer)
        reset_graph_adam(self.optimizer, self.opt_q, self.opt_t)

        fused, foreach = _default_to_fused_or_foreach(
            [self.opt_q], differentiable=False, use_fused=False
        )
        self.default_route = {
            "fused": bool(fused),
            "foreach": bool(foreach),
            "capturable": False,
            "step_device": self.optimizer.state[self.opt_q]["step"].device.type,
        }
        self.checkpoints = (
            allocate_graph_checkpoints(self.opt_q, self.opt_t) if checkpoints else None
        )
        self.terminal: dict[str, torch.Tensor] | None = None
        self.current_tmpl = tmpl_sample
        self.current_obj = obj_sample

    def stage_loaded_inputs(
        self, tmpl_sample: dict[str, Any], obj_sample: dict[str, Any]
    ) -> None:
        """Copy values only; caller must have loaded this batch's meshes."""

        incoming_q = torch_matrix_to_quaternion(obj_sample["rot_o2c_init"])
        incoming_t = obj_sample["trans_o2c_init"]
        incoming_h = tmpl_sample["hand_cpn_c"]
        incoming_scale = obj_sample["obj_scale"].view(SEMANTIC_B, 1, 1, 3)
        require(incoming_q.shape == self.opt_q.shape, "dynamic q shape differs")
        require(incoming_t.shape == self.opt_t.shape, "dynamic t shape differs")
        require(incoming_h.shape == self.h_cpn_c.shape, "dynamic contact shape differs")
        require(incoming_scale.shape == self.obj_scale.shape, "dynamic scale shape differs")
        incoming_mesh_idx = self.coll_env._col_mesh
        require(incoming_mesh_idx.shape == self.static_mesh_idx.shape, "dynamic mesh-id shape differs")

        with torch.no_grad():
            self.opt_q.copy_(incoming_q)
            self.opt_t.copy_(incoming_t)
            self.h_cpn_c.copy_(incoming_h)
            self.obj_scale.copy_(incoming_scale)
            if incoming_mesh_idx.data_ptr() != self.static_mesh_idx.data_ptr():
                self.static_mesh_idx.copy_(incoming_mesh_idx)
            self.coll_env._col_mesh = self.static_mesh_idx
            reset_graph_adam(self.optimizer, self.opt_q, self.opt_t)
        self.current_tmpl = tmpl_sample
        self.current_obj = obj_sample

    def capture(self, tmpl_sample: dict[str, Any], obj_sample: dict[str, Any]) -> None:
        require(not self.captured, "graph capture attempted twice")
        import dexonomy.util.warp_util as warp_util

        wp.load_module(module=warp_util, device=wp.device_from_torch(self.device))
        torch.cuda.synchronize(self.device)
        parent = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(parent)

        # One full original eager trajectory warms Torch autograd, Adam, Warp
        # forward and Warp adjoint before capture.  It is excluded from timing.
        with torch.cuda.stream(self.stream), wp.ScopedStream(self.warp_stream):
            self.stage_loaded_inputs(tmpl_sample, obj_sample)
            optimization_loop(
                cfg=self.cfg,
                coll_env=self.coll_env,
                opt_q=self.opt_q,
                opt_t=self.opt_t,
                optimizer=self.optimizer,
                h_cpn_c=self.h_cpn_c,
                obj_scale=self.obj_scale,
                checkpoints=None,
            )
        self.stream.synchronize()

        # The installed Warp/Torch minimal interop test captures on a fresh
        # Torch stream.  Reusing the stream that just ran Warp autograd makes
        # Warp 1.8.1's external registration fail with ``unknown stream`` on
        # this host even after synchronization.  Move only the capture/replay
        # transport to a fresh stream; graph-owned tensors and launch order are
        # unchanged.
        self.stream = torch.cuda.Stream(device=self.device)
        self.warp_stream = wp.stream_from_torch(self.stream)
        self.stream.wait_stream(torch.cuda.current_stream(self.device))

        with torch.cuda.stream(self.stream):
            self.stage_loaded_inputs(tmpl_sample, obj_sample)
        self.stream.synchronize()

        torch.cuda.reset_peak_memory_stats(self.device)
        before_allocated = int(torch.cuda.memory_allocated(self.device))
        before_reserved = int(torch.cuda.memory_reserved(self.device))
        started = time.perf_counter()
        with wp.ScopedStream(self.warp_stream), torch.cuda.graph(
            self.graph, stream=self.stream, capture_error_mode="global"
        ):
            # Follow Warp 1.8.1's installed Torch interop recipe exactly.  In
            # external mode the active ScopedStream supplies the stream;
            # passing it explicitly is rejected as ``unknown stream``.
            wp.capture_begin(force_module_load=False, external=True)
            try:
                self.terminal = optimization_loop(
                    cfg=self.cfg,
                    coll_env=self.coll_env,
                    opt_q=self.opt_q,
                    opt_t=self.opt_t,
                    optimizer=self.optimizer,
                    h_cpn_c=self.h_cpn_c,
                    obj_scale=self.obj_scale,
                    checkpoints=self.checkpoints,
                )
            finally:
                wp.capture_end()
        self.stream.synchronize()
        self.capture_seconds = time.perf_counter() - started
        self.capture_memory = {
            "allocated_before": before_allocated,
            "reserved_before": before_reserved,
            "peak_allocated": int(torch.cuda.max_memory_allocated(self.device)),
            "peak_reserved": int(torch.cuda.max_memory_reserved(self.device)),
        }
        require(self.terminal is not None, "graph terminal tensors were not retained")
        for state in (self.optimizer.state[self.opt_q], self.optimizer.state[self.opt_t]):
            require(int(state["step"].item()) == SEMANTIC_UPDATES, "capture Adam step count differs")
        self.captured = True

    def replay(
        self, tmpl_sample: dict[str, Any], obj_sample: dict[str, Any]
    ) -> dict[str, torch.Tensor]:
        require(self.captured and self.terminal is not None, "graph was not captured")
        with torch.cuda.stream(self.stream), wp.ScopedStream(self.warp_stream):
            self.stage_loaded_inputs(tmpl_sample, obj_sample)
            self.graph.replay()
            result = postprocess_matcher(
                device=self.device,
                opt_q=self.opt_q,
                opt_t=self.opt_t,
                obj_scale=self.obj_scale,
                terminal=self.terminal,
                tmpl_sample=tmpl_sample,
                obj_sample=obj_sample,
            )
        return result

    def synchronize(self) -> None:
        self.stream.synchronize()


def compare_checkpoints(
    reference: dict[str, Sequence[torch.Tensor]],
    candidate: dict[str, torch.Tensor],
) -> dict[str, object]:
    expected_counts = {
        "q": SEMANTIC_STEPS,
        "t": SEMANTIC_STEPS,
        "loss": SEMANTIC_STEPS,
        "grad_q": SEMANTIC_UPDATES,
        "grad_t": SEMANTIC_UPDATES,
    }
    fields: dict[str, object] = {}
    passed = True
    first_mismatch = None
    highlights: dict[str, object] = {}
    for key, count in expected_counts.items():
        require(len(reference[key]) == count, f"reference {key} checkpoint count differs")
        require(candidate[key].shape[0] == count, f"candidate {key} checkpoint count differs")
        exact_count = 0
        mismatch_index = None
        for index in range(count):
            if bitwise_equal(reference[key][index], candidate[key][index]):
                exact_count += 1
            elif mismatch_index is None:
                mismatch_index = index
        exact = exact_count == count
        fields[key] = {
            "count": count,
            "raw_exact_count": exact_count,
            "raw_exact": exact,
            "first_mismatch": mismatch_index,
        }
        if not exact and first_mismatch is None:
            first_mismatch = {"field": key, "step": mismatch_index}
        passed &= exact

    for step in HIGHLIGHT_STEPS:
        row: dict[str, object] = {}
        for key in ("q", "t", "loss", "grad_q", "grad_t"):
            if step >= expected_counts[key]:
                continue
            row[key] = {
                "raw_exact": bitwise_equal(reference[key][step], candidate[key][step]),
                "shape": list(reference[key][step].shape),
                "reference_raw_sha256": tensor_sha256(reference[key][step]),
                "candidate_raw_sha256": tensor_sha256(candidate[key][step]),
            }
        highlights[str(step)] = row
    return {
        "passed": passed,
        "fields": fields,
        "first_mismatch": first_mismatch,
        "highlight_steps": highlights,
    }


def clone_filtered_input(tree: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.detach().clone() for key, value in tree.items()}


def serialize_init_payloads(
    *,
    cfg: Any,
    family: str,
    extra: dict[str, Any],
    filtered: dict[str, torch.Tensor],
    obj_sample: dict[str, Any],
    np_array32: Callable[[Any], np.ndarray],
) -> list[tuple[str, bytes]]:
    host = {key: value.detach().cpu().numpy() for key, value in filtered.items()}
    records: list[tuple[str, bytes]] = []
    epoch_id = int(cfg.op.epoch_offset)
    for count, raw_object_id in enumerate(host["obj_id"]):
        object_id = int(raw_object_id)
        scene_cfg = obj_sample["scene_cfg"][object_id]
        logical_path = (
            PurePosixPath(family)
            / PurePosixPath(str(scene_cfg["scene_id"]))
            / f"{epoch_id}_{count}_grasp.npy"
        ).as_posix()
        payload = {
            "hand_name": cfg.hand_name,
            "tmpl_name": family,
            "hand_cbody": extra["hand_cbody"],
            "required_cbody": extra["required_cbody"],
            "grasp_qpos": np.concatenate(
                [host["grasp_pose"][count], host["grasp_qpos"][count]]
            )[None],
            "obj_cpn_w": np.concatenate(
                [host["obj_cp_w"][count], -host["obj_cn_w"][count]], axis=-1
            ),
            "hand_cpn_w": host["hand_cpn_w"][count],
            "ext_center": host["ext_center"][count],
            "ext_wrench": host["ext_wrench"][count],
            "scene_path": obj_sample["scene_path"][object_id],
            "n_evo": np_array32([host["n_evo"][count]]),
            "obj_pose": host["obj_pose"][count],
            "obj_scale": host["obj_scale"][count],
        }
        stream = io.BytesIO()
        np.save(stream, payload)
        records.append((logical_path, stream.getvalue()))
    return records


def run_lazy_postmatcher_endpoint(
    *,
    matched: dict[str, torch.Tensor],
    lazy_filter: LazyIndexInitFilter,
    filter_seed: int,
    cfg: Any,
    family: str,
    tmpl_sample: dict[str, Any],
    obj_sample: dict[str, Any],
    np_array32: Callable[[Any], np.ndarray],
) -> dict[str, object]:
    """Cumulative post-matcher path used by both A and B variants."""

    # The verified lazy-filter gate freezes the matcher boundary this same way:
    # production does not need matcher autograd state after the 100th loss.
    detached = {key: value.detach() for key, value in matched.items()}
    filtered, lazy_detail = lazy_filter.forward(
        detached, deterministic_seed=filter_seed
    )
    payloads = serialize_init_payloads(
        cfg=cfg,
        family=family,
        extra=tmpl_sample,
        filtered=filtered,
        obj_sample=obj_sample,
        np_array32=np_array32,
    )
    return {
        "matched": detached,
        "filtered": filtered,
        "payloads": payloads,
        "lazy_detail": lazy_detail,
    }


def compare_complete_endpoints(
    reference: dict[str, object], candidate: dict[str, object]
) -> dict[str, object]:
    matcher_gate = compare_tensor_trees(
        reference["matched"], candidate["matched"]  # type: ignore[arg-type]
    )
    filter_gate = compare_tensor_trees(
        reference["filtered"], candidate["filtered"]  # type: ignore[arg-type]
    )
    payload_gate = compare_payloads(
        reference["payloads"], candidate["payloads"]  # type: ignore[arg-type]
    )
    return {
        "passed": bool(
            matcher_gate["passed"]
            and filter_gate["passed"]
            and payload_gate["passed"]
        ),
        "matcher": matcher_gate,
        "lazy_filter": filter_gate,
        "complete_payload": payload_gate,
    }


def compare_payloads(
    reference: list[tuple[str, bytes]], candidate: list[tuple[str, bytes]]
) -> dict[str, object]:
    path_order_exact = [path for path, _ in reference] == [path for path, _ in candidate]
    raw_exact_count = sum(
        left_path == right_path and left == right
        for (left_path, left), (right_path, right) in zip(reference, candidate)
    )
    passed = (
        path_order_exact
        and len(reference) == len(candidate)
        and raw_exact_count == len(reference)
    )
    first_mismatch = None
    for index in range(max(len(reference), len(candidate))):
        if index >= len(reference) or index >= len(candidate) or reference[index] != candidate[index]:
            first_mismatch = index
            break
    digest_ref = hashlib.sha256()
    digest_candidate = hashlib.sha256()
    for path, raw in reference:
        digest_ref.update(path.encode("utf-8") + b"\0" + raw)
    for path, raw in candidate:
        digest_candidate.update(path.encode("utf-8") + b"\0" + raw)
    return {
        "passed": passed,
        "reference_count": len(reference),
        "candidate_count": len(candidate),
        "raw_exact_count": raw_exact_count,
        "path_order_exact": path_order_exact,
        "first_mismatch": first_mismatch,
        "reference_sha256": digest_ref.hexdigest(),
        "candidate_sha256": digest_candidate.hexdigest(),
    }


def memory_and_time(
    name: str,
    device: torch.device,
    stream: torch.cuda.Stream,
    function: Callable[[], Any],
) -> tuple[dict[str, object], Any]:
    gc.collect()
    torch.cuda.synchronize(device)
    base_allocated = int(torch.cuda.memory_allocated(device))
    base_reserved = int(torch.cuda.memory_reserved(device))
    torch.cuda.reset_peak_memory_stats(device)
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    wall_started = time.perf_counter()
    with torch.cuda.stream(stream):
        begin.record(stream)
        result = function()
        end.record(stream)
    end.synchronize()
    wall_seconds = time.perf_counter() - wall_started
    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return (
        {
            "name": name,
            "wall_seconds": wall_seconds,
            "cuda_seconds": float(begin.elapsed_time(end) / 1000.0),
            "base_allocated": base_allocated,
            "base_reserved": base_reserved,
            "peak_allocated": peak_allocated,
            "peak_reserved": peak_reserved,
            "incremental_peak_allocated": max(0, peak_allocated - base_allocated),
            "incremental_peak_reserved": max(0, peak_reserved - base_reserved),
            "free_after": int(free_bytes),
            "total": int(total_bytes),
        },
        result,
    )


def prepare_real_inputs(
    *,
    args: argparse.Namespace,
    output_root: Path,
    prod: dict[str, Any],
) -> tuple[Any, list[dict[str, Any]], list[dict[str, Any]], Any]:
    cfg = exact_lab._base_cfg(
        scenes=args.scenes,
        workers=args.workers,
        seed=args.seed,
        output_root=output_root,
    )
    cfg = exact_lab._cfg_for_family(cfg, args.family, output_root / "unused_init")
    require(int(cfg.op.matcher.opt_step) == SEMANTIC_STEPS, "official matcher is not 100 steps")
    require(int(cfg.op.object.batch_size) == SEMANTIC_B, "official object batch is not 10")
    book = exact_lab.StageBook()
    blocks_cpu, fingerprints = exact_lab._load_object_cache(cfg, prod, book)
    require(len(blocks_cpu) == args.scenes // SEMANTIC_B, "unexpected real object block count")
    blocks = [exact_lab._to_device(block, "cuda:0") for block in blocks_cpu]

    loader = exact_lab._new_template_loader(cfg, args.family, prod)
    templates = []
    try:
        for block in blocks:
            key = exact_lab._family_sample_key(cfg, args.family, block, prod)
            sample = loader.get_batched_data(
                block["rot_o2c_init"].shape[:2], "cuda:0", sample_key=key
            )
            b, h = sample["hand_cpn_c"].shape[:2]
            require((b, h) == (SEMANTIC_B, SEMANTIC_H), f"template sample is B={b}, H={h}")
            templates.append(sample)
    finally:
        loader.stop()
    return cfg, blocks, templates, {
        "object_fingerprints": fingerprints,
        "object_cache_stages": book.summary(),
    }


def environment_report(args: argparse.Namespace) -> dict[str, object]:
    return {
        "pid": os.getpid(),
        "cwd": os.getcwd(),
        "python": sys.version,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "warp": wp.__version__,
        "cuda_visible_device_count": torch.cuda.device_count(),
        "cuda_name": torch.cuda.get_device_name(0),
        "cuda_capability": list(torch.cuda.get_device_capability(0)),
        "argv": {
            "output_root": str(args.output_root),
            "family": args.family,
            "scenes": args.scenes,
            "workers": args.workers,
            "seed": args.seed,
        },
        "slurm": {
            key: os.environ.get(key)
            for key in (
                "SLURM_JOB_ID",
                "SLURM_STEP_ID",
                "SLURM_JOB_GPUS",
                "SLURM_STEP_GPUS",
                "CUDA_VISIBLE_DEVICES",
            )
        },
    }


def run(args: argparse.Namespace) -> int:
    output_root = validate_output_root(args.output_root)
    output_root.mkdir(parents=True, exist_ok=False)
    report: dict[str, object] = {
        "status": "running",
        "contract": {
            "hand": "sharpa",
            "B": SEMANTIC_B,
            "H": SEMANTIC_H,
            "loss_iterations": SEMANTIC_STEPS,
            "backward_iterations": SEMANTIC_UPDATES,
            "adam_iterations": SEMANTIC_UPDATES,
            "early_stop": False,
            "shape_change": False,
            "compile_or_fusion": False,
            "capturable_true": False,
            "capture_excluded_from_warm_timing": True,
            "cumulative_postmatcher": "verified LazyIndexInitFilter + complete in-memory .npy payload",
            "reference_and_candidate_both_use_lazy_filter": True,
            "B10_shape_lock_reason": (
                "larger-B evidence diverges first in step-0 q_grad at the object-8 "
                "byte boundary; the prime suspect is the broadcast batched-matmul "
                "backward in torch_transform_points selecting a different tail tile"
            ),
        },
        "gates": {},
        "timing": {},
    }
    code = 2
    try:
        require(torch.cuda.is_available(), "one GPU is required")
        require(torch.cuda.device_count() == 1, "gate requires exactly one visible GPU")
        actual_uuid = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
        require(
            actual_uuid == EXPECTED_GPU_UUID,
            f"unexpected physical GPU UUID: {actual_uuid} != {EXPECTED_GPU_UUID}",
        )
        require(args.scenes in (10, 20), "--scenes must be 10 or 20")
        require(args.scenes % SEMANTIC_B == 0, "scene count must preserve complete B10 blocks")
        device = torch.device("cuda:0")
        report["environment"] = environment_report(args)
        report["static_source_gate"] = _source_gate()
        report["cumulative_lazy_filter_evidence"] = validated_lazy_filter_evidence()
        prod = exact_lab._import_production()
        from dexonomy.op.gen_init import valid_index_padding

        cfg, blocks, templates, input_report = prepare_real_inputs(
            args=args, output_root=output_root, prod=prod
        )
        report["inputs"] = input_report
        block_a, template_a = blocks[0], templates[0]
        sample_key_a = exact_lab._family_sample_key(cfg, args.family, block_a, prod)

        # One environment guarantees identical mesh handles/BVH construction
        # across the production oracle, traced lab copy and science graph.
        science_env = prod["WarpCollisionEnv"]("cuda:0")
        science_env.load(block_a["col_plane"], block_a["col_mesh"])

        oracle_obj = clone_object_sample(block_a)
        oracle_matcher = prod["HandObjMatcher"](cfg.op.matcher, "cuda:0", science_env)
        oracle_output = clone_tensor_tree(oracle_matcher.forward(template_a, oracle_obj))

        trace_checkpoints = empty_eager_checkpoints()
        science_env.load(block_a["col_plane"], block_a["col_mesh"])
        traced_output, traced_optimizer = run_lab_eager_matcher(
            cfg=cfg.op.matcher,
            device="cuda:0",
            coll_env=science_env,
            tmpl_sample=template_a,
            obj_sample=clone_object_sample(block_a),
            checkpoints=trace_checkpoints,
        )
        traced_output = clone_tensor_tree(traced_output)
        lab_copy_gate = compare_tensor_trees(oracle_output, traced_output)
        report["gates"]["lab_copy_vs_production"] = lab_copy_gate
        require(bool(lab_copy_gate["passed"]), "traced lab matcher differs from production")
        del traced_optimizer

        science_env.load(block_a["col_plane"], block_a["col_mesh"])
        science_graph = ExactMatcherGraph(
            cfg=cfg.op.matcher,
            device=device,
            coll_env=science_env,
            tmpl_sample=template_a,
            obj_sample=block_a,
            checkpoints=True,
        )
        science_graph.capture(template_a, block_a)
        report["science_capture"] = {
            "cold_capture_seconds_excluded": science_graph.capture_seconds,
            "memory": science_graph.capture_memory,
            "default_adam_route": science_graph.default_route,
        }
        graph_output = science_graph.replay(template_a, block_a)
        science_graph.synchronize()
        graph_output = clone_tensor_tree(graph_output)

        checkpoint_gate = compare_checkpoints(
            trace_checkpoints, science_graph.checkpoints  # type: ignore[arg-type]
        )
        matcher_gate = compare_tensor_trees(oracle_output, graph_output)
        report["gates"]["all_iteration_checkpoints"] = checkpoint_gate
        report["gates"]["complete_matcher_tree"] = matcher_gate
        require(bool(checkpoint_gate["passed"]), "graph iteration checkpoint differs")
        require(bool(matcher_gate["passed"]), "graph complete matcher output differs")

        dynamic_gate: dict[str, object] = {"attempted": args.scenes == 20}
        if args.scenes == 20:
            block_b, template_b = blocks[1], templates[1]
            science_env.load(block_b["col_plane"], block_b["col_mesh"])
            oracle_b = prod["HandObjMatcher"](
                cfg.op.matcher, "cuda:0", science_env
            ).forward(template_b, clone_object_sample(block_b))
            oracle_b = clone_tensor_tree(oracle_b)
            science_env.load(block_b["col_plane"], block_b["col_mesh"])
            graph_b = science_graph.replay(template_b, block_b)
            science_graph.synchronize()
            b_gate = compare_tensor_trees(oracle_b, graph_b)

            science_env.load(block_a["col_plane"], block_a["col_mesh"])
            graph_a_after_b = science_graph.replay(template_a, block_a)
            science_graph.synchronize()
            a_after_b_gate = compare_tensor_trees(oracle_output, graph_a_after_b)
            dynamic_gate.update(
                {
                    "order": ["capture_A", "replay_A", "replay_B", "replay_A"],
                    "B_raw_exact": b_gate,
                    "A_after_B_raw_exact": a_after_b_gate,
                    "passed": bool(b_gate["passed"] and a_after_b_gate["passed"]),
                }
            )
            require(bool(dynamic_gate["passed"]), "dynamic tensor/mesh A-B-A gate differs")
        else:
            dynamic_gate.update(
                {
                    "passed": True,
                    "scope": "single real B10 block; no second mesh batch requested",
                }
            )
        report["gates"]["dynamic_inputs_mesh_handles"] = dynamic_gate

        # Cumulative science boundary: both reference and candidate use the
        # already-proven lazy filter, then serialize every complete init record.
        # The original eager filter is retained only as an out-of-band guard for
        # this N=15 family; it is not the reference or performance baseline.
        science_env.load(block_a["col_plane"], block_a["col_mesh"])
        filter_seed = prod["stable_seed"](
            int(cfg.tmpl_snapshot_seed), "filter", sample_key_a
        )
        oracle_lazy_filter = LazyIndexInitFilter(
            prod["InitFilter"](cfg.op.filter, "cuda:0", science_env),
            valid_index_padding,
        )
        oracle_endpoint = run_lazy_postmatcher_endpoint(
            matched=clone_filtered_input(oracle_output),
            lazy_filter=oracle_lazy_filter,
            filter_seed=filter_seed,
            cfg=cfg,
            family=args.family,
            tmpl_sample=template_a,
            obj_sample=block_a,
            np_array32=prod["np_array32"],
        )
        science_env.load(block_a["col_plane"], block_a["col_mesh"])
        graph_lazy_filter = LazyIndexInitFilter(
            prod["InitFilter"](cfg.op.filter, "cuda:0", science_env),
            valid_index_padding,
        )
        graph_endpoint = run_lazy_postmatcher_endpoint(
            matched=clone_filtered_input(graph_output),
            lazy_filter=graph_lazy_filter,
            filter_seed=filter_seed,
            cfg=cfg,
            family=args.family,
            tmpl_sample=template_a,
            obj_sample=block_a,
            np_array32=prod["np_array32"],
        )
        cumulative_endpoint_gate = compare_complete_endpoints(
            oracle_endpoint, graph_endpoint
        )
        filter_gate = cumulative_endpoint_gate["lazy_filter"]
        payload_gate = cumulative_endpoint_gate["complete_payload"]

        science_env.load(block_a["col_plane"], block_a["col_mesh"])
        eager_guard_filtered = prod["InitFilter"](
            cfg.op.filter, "cuda:0", science_env
        ).forward(clone_filtered_input(oracle_output), deterministic_seed=filter_seed)
        lazy_vs_original_guard = compare_tensor_trees(
            eager_guard_filtered,
            oracle_endpoint["filtered"],  # type: ignore[arg-type]
        )
        report["gates"]["deterministic_filter"] = filter_gate
        report["gates"]["serialized_complete_init"] = payload_gate
        report["gates"]["cumulative_lazy_endpoint"] = cumulative_endpoint_gate
        report["gates"]["lazy_vs_original_family_guard"] = lazy_vs_original_guard
        report["lazy_filter_details"] = {
            "reference": oracle_endpoint["lazy_detail"],
            "candidate": graph_endpoint["lazy_detail"],
        }
        require(bool(filter_gate["passed"]), "deterministic filter output differs")
        require(bool(payload_gate["passed"]), "serialized init payload differs")
        require(bool(lazy_vs_original_guard["passed"]), "lazy filter differs from original on family")

        # Release the checkpoint-heavy graph before the uninstrumented timing
        # graph.  Graph capture time remains recorded above and is never mixed
        # into the warm endpoint comparison.
        del science_graph, trace_checkpoints, graph_endpoint, oracle_endpoint
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

        timing_env = prod["WarpCollisionEnv"]("cuda:0")
        timing_env.load(block_a["col_plane"], block_a["col_mesh"])
        timing_oracle = prod["HandObjMatcher"](cfg.op.matcher, "cuda:0", timing_env)
        # Excluded eager warm-up.  Retain its detached tensor tree as the
        # same-environment oracle for both uninstrumented graph checks.
        timing_reference = clone_tensor_tree(
            timing_oracle.forward(template_a, clone_object_sample(block_a))
        )
        torch.cuda.synchronize(device)
        timing_eager_lazy = LazyIndexInitFilter(
            prod["InitFilter"](cfg.op.filter, "cuda:0", timing_env),
            valid_index_padding,
        )
        timing_reference_endpoint = run_lazy_postmatcher_endpoint(
            matched=timing_reference,
            lazy_filter=timing_eager_lazy,
            filter_seed=filter_seed,
            cfg=cfg,
            family=args.family,
            tmpl_sample=template_a,
            obj_sample=block_a,
            np_array32=prod["np_array32"],
        )

        timing_env.load(block_a["col_plane"], block_a["col_mesh"])
        timing_graph = ExactMatcherGraph(
            cfg=cfg.op.matcher,
            device=device,
            coll_env=timing_env,
            tmpl_sample=template_a,
            obj_sample=block_a,
            checkpoints=False,
        )
        timing_graph.capture(template_a, block_a)
        timing_graph_lazy = LazyIndexInitFilter(
            prod["InitFilter"](cfg.op.filter, "cuda:0", timing_env),
            valid_index_padding,
        )
        timing_env.load(block_a["col_plane"], block_a["col_mesh"])
        graph_warm = timing_graph.replay(template_a, block_a)
        with torch.cuda.stream(timing_graph.stream):
            graph_warm_endpoint = run_lazy_postmatcher_endpoint(
                matched=graph_warm,
                lazy_filter=timing_graph_lazy,
                filter_seed=filter_seed,
                cfg=cfg,
                family=args.family,
                tmpl_sample=template_a,
                obj_sample=block_a,
                np_array32=prod["np_array32"],
            )
        timing_graph.synchronize()
        warm_exact = compare_complete_endpoints(
            timing_reference_endpoint, graph_warm_endpoint
        )
        require(bool(warm_exact["passed"]), "uninstrumented cumulative graph warm replay differs")

        default_stream = torch.cuda.current_stream(device)

        def eager_call() -> dict[str, object]:
            matched = timing_oracle.forward(
                template_a, clone_object_sample(block_a)
            )
            return run_lazy_postmatcher_endpoint(
                matched=matched,
                lazy_filter=timing_eager_lazy,
                filter_seed=filter_seed,
                cfg=cfg,
                family=args.family,
                tmpl_sample=template_a,
                obj_sample=block_a,
                np_array32=prod["np_array32"],
            )

        def graph_call() -> dict[str, object]:
            # The surrounding pipeline has already loaded the batch.  Keep the
            # load itself outside matcher timing, as in production.
            matched = timing_graph.replay(template_a, block_a)
            return run_lazy_postmatcher_endpoint(
                matched=matched,
                lazy_filter=timing_graph_lazy,
                filter_seed=filter_seed,
                cfg=cfg,
                family=args.family,
                tmpl_sample=template_a,
                obj_sample=block_a,
                np_array32=prod["np_array32"],
            )

        timing_env.load(block_a["col_plane"], block_a["col_mesh"])
        a1, a1_output = memory_and_time("eager_A1", device, default_stream, eager_call)
        a1_exact = compare_complete_endpoints(timing_reference_endpoint, a1_output)
        del a1_output
        timing_env.load(block_a["col_plane"], block_a["col_mesh"])
        b_run, b_output = memory_and_time("graph_B", device, timing_graph.stream, graph_call)
        timing_graph.synchronize()
        b_exact = compare_complete_endpoints(timing_reference_endpoint, b_output)
        del b_output
        timing_env.load(block_a["col_plane"], block_a["col_mesh"])
        a2, a2_output = memory_and_time("eager_A2", device, default_stream, eager_call)
        a2_exact = compare_complete_endpoints(timing_reference_endpoint, a2_output)
        del a2_output

        a_bracket_wall = statistics.mean(
            [float(a1["wall_seconds"]), float(a2["wall_seconds"])]
        )
        a_bracket_cuda = statistics.mean(
            [float(a1["cuda_seconds"]), float(a2["cuda_seconds"])]
        )
        speedup_wall = a_bracket_wall / float(b_run["wall_seconds"])
        speedup_cuda = a_bracket_cuda / float(b_run["cuda_seconds"])
        a_drift = abs(float(a2["wall_seconds"]) - float(a1["wall_seconds"])) / a_bracket_wall

        eager_peak = max(int(a1["peak_allocated"]), int(a2["peak_allocated"]))
        candidate_peak = int(b_run["peak_allocated"])
        memory_limit = max(int(1.5 * eager_peak), eager_peak + 2 * 1024**3)
        total_memory = int(b_run["total"])
        memory_gate = {
            "passed": (
                candidate_peak <= memory_limit
                and int(b_run["peak_reserved"]) <= int(0.70 * total_memory)
                and int(b_run["free_after"]) >= 10 * 1024**3
            ),
            "candidate_peak_allocated": candidate_peak,
            "allowed_peak_allocated": memory_limit,
            "candidate_peak_reserved_fraction": int(b_run["peak_reserved"]) / total_memory,
            "free_after_gib": int(b_run["free_after"]) / 1024**3,
        }
        timing_gate = {
            "order": ["eager_A1", "graph_B", "eager_A2"],
            "timed_scope": "matcher + verified LazyIndexInitFilter + complete in-memory .npy payload",
            "both_variants_keep_lazy_filter": True,
            "runs": {"eager_A1": a1, "graph_B": b_run, "eager_A2": a2},
            "cold_graph_capture_seconds_excluded": timing_graph.capture_seconds,
            "cold_graph_capture_memory": timing_graph.capture_memory,
            "uninstrumented_warm_cumulative_raw_exact": warm_exact,
            "eager_A1_cumulative_raw_exact": a1_exact,
            "timed_graph_cumulative_raw_exact": b_exact,
            "eager_A2_cumulative_raw_exact": a2_exact,
            "eager_bracket_wall_seconds": a_bracket_wall,
            "eager_bracket_cuda_seconds": a_bracket_cuda,
            "wall_speedup": speedup_wall,
            "cuda_speedup": speedup_cuda,
            "eager_bracket_relative_drift": a_drift,
            "stable_bracket": a_drift <= 0.15,
            "promotion_speed_threshold": 1.05,
            "performance_passed": (
                speedup_wall >= 1.05
                and a_drift <= 0.15
                and bool(a1_exact["passed"])
                and bool(b_exact["passed"])
                and bool(a2_exact["passed"])
            ),
        }
        report["gates"]["memory"] = memory_gate
        report["timing"] = timing_gate
        require(bool(a1_exact["passed"]), "timed eager A1 cumulative endpoint differs")
        require(bool(b_exact["passed"]), "timed graph cumulative endpoint differs")
        require(bool(a2_exact["passed"]), "timed eager A2 cumulative endpoint differs")
        require(bool(memory_gate["passed"]), "graph replay memory gate failed")

        science_passed = all(
            bool(report["gates"][name]["passed"])  # type: ignore[index]
            for name in (
                "lab_copy_vs_production",
                "all_iteration_checkpoints",
                "complete_matcher_tree",
                "dynamic_inputs_mesh_handles",
                "deterministic_filter",
                "serialized_complete_init",
                "cumulative_lazy_endpoint",
                "lazy_vs_original_family_guard",
                "memory",
            )
        )
        require(science_passed, "one or more strict science gates failed")
        if bool(timing_gate["performance_passed"]):
            report["status"] = "go_exact_cuda_graph"
            report["decision"] = (
                "eligible for a cumulative production gate; this lab did not edit production"
            )
            code = 0
        else:
            report["status"] = "science_pass_performance_no_go"
            report["decision"] = (
                "raw exact but below the 1.05x stable warm endpoint threshold; do not integrate"
            )
            code = 3
    except Exception as exc:
        report["status"] = "failed_closed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc().splitlines()
        code = 2
    finally:
        write_json_create(output_root / "report.json", report)
    return code


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--output-root", required=True, type=Path)
    result.add_argument("--family", default=DEFAULT_FAMILY)
    result.add_argument(
        "--scenes",
        type=int,
        choices=(10, 20),
        default=20,
        help="20 additionally proves dynamic mesh/tensor A-B-A reuse; 10 is the minimum gate",
    )
    result.add_argument("--workers", type=int, default=8)
    result.add_argument("--seed", type=int, default=12)
    return result


def main() -> int:
    args = parser().parse_args()
    args.output_root = args.output_root.resolve()
    require(0 <= args.workers <= 30, "workers must fit the planned crane5 step")
    template = REPOSITORY / "assets" / "hand" / "sharpa" / "init_tmpl" / f"{args.family}.npy"
    require(template.is_file(), f"unknown Sharpa template: {args.family}")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
