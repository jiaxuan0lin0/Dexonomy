#!/usr/bin/env python3
"""Two-input full Sharpa ADMM gate for aligned H2 versus CPU Clarabel.

This is a lab-only driver.  It runs the existing private B=2 full-pipeline
state machine twice in fresh spawned processes: first with its production CPU
Clarabel QP boundary, then with only that boundary replaced by one aligned H2
B=2 request.  Object mesh queries, triangle projection, Sharpa projection,
MuJoCo hand steps, filters, fallback, debug output, and output serialization
remain the existing implementation.

The sample count is deliberately frozen at two real, same-scene NC=16 inputs.
No template is read or written by this driver.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import queue as queue_module
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
SANDBOX = REPO / "output/optimization/crane5_62438/cupiqp_sandbox"
BRIDGE = SANDBOX / "h2_runtime_bridge"
ALLOWED_OUTPUT_PARENT = REPO / "output/optimization/crane5_accel_lab"
INPUT_ROOT = (
    REPO
    / "output/optimization/crane6_62357/scene_local_init_n64_e1_r1/init_data"
)
PROFILE = (
    REPO
    / "output/optimization/crane6_62357/"
    "c3_scene_local_cache1_p12_split4_benchmark_n64_21120/"
    "log/grasp/.hydra/config.yaml"
)
FROZEN_RELATIVE_INPUTS = (
    Path(
        "1_Large_Diameter/"
        "core_bottle_5cbf1e8f31bae4cd67d1cb27b1ca00d7/"
        "floating/scale017/0_86_grasp.npy"
    ),
    Path(
        "1_Large_Diameter/"
        "core_bottle_5cbf1e8f31bae4cd67d1cb27b1ca00d7/"
        "floating/scale017/0_83_grasp.npy"
    ),
)
CHECKPOINT_STEPS = (0, 1, 9, 49, 99)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--socket",
        type=Path,
        default=BRIDGE / "static-only.sock",
        help="absolute sidecar socket; ignored by --static-only",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--steps", type=int, choices=(1, 100), default=100)
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--ping-only", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(repr(value.shape).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def output_boundary(path: Path) -> Path:
    path = path.resolve()
    allowed = ALLOWED_OUTPUT_PARENT.resolve()
    if path == allowed or allowed not in path.parents:
        raise ValueError(f"output must be a child of {allowed}: {path}")
    return path


def frozen_inputs() -> tuple[Path, Path]:
    return tuple((INPUT_ROOT / item).resolve() for item in FROZEN_RELATIVE_INPUTS)


def pq_order_fixture() -> dict[str, Any]:
    """Prove the lab boundary reproduces frozen production FP64 P/q bytes."""

    from omegaconf import OmegaConf

    cfg = OmegaConf.load(PROFILE)
    miu = tuple(float(value) for value in cfg.op.grasp.opt_miu_coef)
    nc = 16
    fixture = SANDBOX / "cuclarabel_h2_official_nc_gate/inputs/nc16"
    E = np.zeros((nc, 6, 6), dtype=np.float64)
    E[:, 0, :] = 1.0
    E[:, 1, 0] = E[:, 2, 2] = miu[0]
    E[:, 1, 1] = E[:, 2, 3] = -miu[0]
    E[:, 3, 4] = miu[1]
    E[:, 3, 5] = -miu[1]
    stored_E = np.loadtxt(fixture / "E.csv", delimiter=",").reshape(E.shape)
    lanes = []
    for lane in (0, 1):
        grasp = np.loadtxt(fixture / f"grasp{lane}.csv", delimiter=",").reshape(
            nc, 6, 6
        )
        gravity = np.loadtxt(
            fixture / f"gravity{lane}.csv", delimiter=","
        ).reshape(6)
        flattened = np.transpose(grasp @ E, (1, 0, 2)).reshape(6, -1)
        P = flattened.T @ flattened
        q = gravity @ flattened
        stored_P = np.loadtxt(
            fixture / f"P{lane}.csv", delimiter=","
        ).reshape(P.shape)
        stored_q = np.loadtxt(
            fixture / f"q{lane}.csv", delimiter=","
        ).reshape(q.shape)
        lanes.append(
            {
                "lane": lane,
                "P_bitwise": bool(np.array_equal(P, stored_P)),
                "q_bitwise": bool(np.array_equal(q, stored_q)),
                "P_sha256": array_sha256(P),
                "q_sha256": array_sha256(q),
            }
        )
    passed = bool(np.array_equal(E, stored_E)) and all(
        item["P_bitwise"] and item["q_bitwise"] for item in lanes
    )
    if not passed:
        raise RuntimeError("frozen per-sample P/q order fixture failed")
    return {
        "passed": passed,
        "profile_miu": miu,
        "E_bitwise": bool(np.array_equal(E, stored_E)),
        "fixture_dir": str(fixture),
        "lanes": lanes,
    }


def static_audit(
    output: Path, socket_path: Path, requested_steps: int
) -> dict[str, Any]:
    inputs = frozen_inputs()
    checks: list[dict[str, Any]] = []
    records = []
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
        data = np.load(path, allow_pickle=True).item()
        records.append(data)
        checks.append(
            {
                "path": str(path),
                "sha256": sha256(path),
                "hand_name": data.get("hand_name"),
                "contact_count": len(data["hand_cbody"]),
                "scene_path": str(data.get("scene_path")),
            }
        )
    if len(inputs) != 2 or inputs[0] == inputs[1]:
        raise ValueError("gate requires two distinct frozen inputs")
    if inputs[0].parent != inputs[1].parent:
        raise ValueError("frozen inputs must belong to one exact scene")
    if any(item["hand_name"] != "sharpa" for item in checks):
        raise ValueError("frozen inputs must be Sharpa")
    if [item["contact_count"] for item in checks] != [16, 16]:
        raise ValueError("frozen gate must remain NC16 + NC16")
    if checks[0]["scene_path"] != checks[1]["scene_path"]:
        raise ValueError("frozen inputs do not name the same scene")
    if not PROFILE.is_file():
        raise FileNotFoundError(PROFILE)
    if socket_path.is_absolute():
        resolved_socket = socket_path.resolve()
    else:
        if not socket_path.name.endswith(".sock"):
            raise ValueError("relative sidecar socket must end in .sock")
        resolved_socket = (Path.cwd() / socket_path).resolve()
    if resolved_socket.parent != BRIDGE.resolve():
        raise ValueError("sidecar socket must stay inside the frozen bridge")
    if len(os.fsencode(str(socket_path))) >= 100:
        raise ValueError("sidecar transport is too long for the bounded AF_UNIX contract")
    sources = {
        "driver": sha256(Path(__file__)),
        "production_admm": sha256(REPO / "dexonomy/op/gen_grasp_admm.py"),
        "production_qp": sha256(REPO / "dexonomy/qp/qp_single.py"),
        "production_batch2_owner": sha256(
            REPO / "dexonomy/qp/qp_batch2_exact.py"
        ),
        "full_tree_config_helper": sha256(
            REPO / "tools/check_grasp_batch2_full_tree_exact.py"
        ),
        "literal_grasp_module": sha256(
            REPO / "dexonomy/qp/qp_cuda_graph_prototype.py"
        ),
        "sidecar_client": sha256(BRIDGE / "h2_sidecar_client.py"),
        "frozen_sidecar": sha256(BRIDGE / "h2_sidecar_server.jl"),
        "aligned_wrapper": sha256(
            REPO / "tools/accel_lab/h2_sidecar_server_python_aligned.jl"
        ),
        "launcher": sha256(
            REPO / "tools/accel_lab/run_h2_full_grasp_gate.sh"
        ),
        "single_gpu_probe": sha256(
            REPO / "tools/accel_lab/probe_h2_full_grasp_gpu.sh"
        ),
        "profile": sha256(PROFILE),
    }
    return {
        "schema": "h2-full-grasp-static-v1",
        "passed": True,
        "output_dir": str(output),
        "socket": {
            "transport": str(socket_path),
            "resolved": str(resolved_socket),
            "unix_transport_bytes": len(os.fsencode(str(socket_path))),
        },
        "inputs": checks,
        "sources": sources,
        "frozen_sample_count": 2,
        "frozen_contact_count": 16,
        "steps": requested_steps,
        "per_sample_pq_order_fixture": pq_order_fixture(),
        "scope": {
            "included": [
                "production object mesh query",
                "production triangle projection",
                "production Sharpa projection",
                "production MuJoCo hand step",
                "production dual update",
                "production grasp/pregrasp filters",
                "production fallback/debug/output serialization",
            ],
            "candidate_replacement": (
                "only the pair QP preprocess/solve/residual boundary; FP64 P/q "
                "are built in original per-sample NumPy reduction order"
            ),
            "templates": "not read or written",
        },
    }


@dataclass
class H2Telemetry:
    calls: int = 0
    solved_lanes: int = 0
    statuses: dict[int, int] = field(default_factory=dict)
    iterations: list[int] = field(default_factory=list)
    round_trip_ms: list[float] = field(default_factory=list)
    server_total_ms: list[float] = field(default_factory=list)
    metrics: dict[str, list[float]] = field(default_factory=dict)
    checkpoints: dict[int, dict[str, Any]] = field(default_factory=dict)

    def record(self, result: Any, states: tuple[Any, Any]) -> None:
        step = self.calls
        self.calls += 1
        self.solved_lanes += int(np.asarray(result.solved).sum())
        for status in result.statuses:
            key = int(status)
            self.statuses[key] = self.statuses.get(key, 0) + 1
        self.iterations.extend(int(value) for value in result.iterations)
        self.round_trip_ms.append(float(result.round_trip_ms))
        self.server_total_ms.append(float(result.server_total_ms))
        for name, value in result.metrics_ms.items():
            self.metrics.setdefault(name, []).append(float(value))
        if step in CHECKPOINT_STEPS:
            self.checkpoints[step] = {
                "solved": np.asarray(result.solved).astype(bool).tolist(),
                "statuses": np.asarray(result.statuses).astype(int).tolist(),
                "iterations": np.asarray(result.iterations).astype(int).tolist(),
                "x_sha256": [array_sha256(row) for row in result.x],
                "z_sha256": [array_sha256(row) for row in result.z],
                "cp_o_sha256_before_update": [
                    array_sha256(state.cp_o.detach().cpu().numpy())
                    for state in states
                ],
            }

    @staticmethod
    def _summary(values: list[float]) -> dict[str, float] | None:
        if not values:
            return None
        array = np.asarray(values, dtype=np.float64)
        return {
            "sum": float(array.sum()),
            "mean": float(array.mean()),
            "median": float(np.median(array)),
            "min": float(array.min()),
            "max": float(array.max()),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "logical_lanes": self.calls * 2,
            "solved_lanes": self.solved_lanes,
            "statuses": {str(key): value for key, value in sorted(self.statuses.items())},
            "iterations": self._summary([float(value) for value in self.iterations]),
            "round_trip_ms": self._summary(self.round_trip_ms),
            "server_total_ms": self._summary(self.server_total_ms),
            "metrics_ms": {
                name: self._summary(values)
                for name, values in sorted(self.metrics.items())
            },
            "checkpoints": {str(key): value for key, value in self.checkpoints.items()},
        }


class H2FullPairBoundary:
    """Lab-only H2 pair boundary plugged into the unchanged ADMM owner."""

    def __init__(self, client: Any):
        import torch
        from dexonomy.qp.qp_cuda_graph_prototype import (
            ReferenceGraspMatrixModule,
            WrenchResidualModule,
        )

        self.client = client
        self.torch = torch
        self.preprocess = ReferenceGraspMatrixModule()
        self.residual = WrenchResidualModule()
        self.telemetry = H2Telemetry()

    @staticmethod
    def _problem(grasp: np.ndarray, solver: Any, gravity: Any) -> tuple[np.ndarray, np.ndarray]:
        # These statements intentionally duplicate qp_single's per-sample
        # NumPy order; never replace them with a batched matmul/reduction.
        param_to_force = grasp @ solver.E_matrix
        flattened = np.transpose(param_to_force, (1, 0, 2)).reshape(6, -1)
        P = flattened.T @ flattened
        q = np.asarray(gravity) @ flattened
        return np.asarray(P, dtype=np.float64), np.asarray(q, dtype=np.float64)

    def __call__(self, contexts: tuple[Any, ...]) -> None:
        from dexonomy.op import gen_grasp_admm as grasp_module

        if len(contexts) != 2:
            raise ValueError("full H2 gate requires exactly two active contexts")
        for context in contexts:
            if context.projected is None or context.normal is None:
                grasp_module._project_batch2_object_step(context)
        states = tuple(context.state for context in contexts)
        count = states[0].nc
        if count != 16 or any(state.nc != count for state in states):
            raise ValueError("full H2 gate is frozen to two NC16 states")

        started = time.perf_counter()
        for state in states:
            state.qpsolver.set_num_contact(count)
        if not np.array_equal(states[0].qpsolver.G_matrix, states[1].qpsolver.G_matrix):
            raise RuntimeError("pair G matrices differ")
        if not np.array_equal(states[0].qpsolver.h_matrix, states[1].qpsolver.h_matrix):
            raise RuntimeError("pair h vectors differ")
        if not np.array_equal(states[0].qpsolver.E_matrix, states[1].qpsolver.E_matrix):
            raise RuntimeError("pair E matrices differ")

        device = contexts[0].projected.device
        centers = [
            self.torch.from_numpy(np.asarray(state.grasp_data["ext_center"]))
            .to(dtype=self.torch.float32, device=device)
            for state in states
        ]
        # A Python unroll is intentional: both operands retain the original
        # single-sample tensor ranks and reduction dispatch.
        grasps = [
            self.preprocess(context.projected, context.normal, center)
            for context, center in zip(contexts, centers)
        ]
        grasp_numpy = [grasp.detach().cpu().numpy() for grasp in grasps]
        problems = [
            self._problem(grasp, state.qpsolver, state.grasp_data["ext_wrench"])
            for grasp, state in zip(grasp_numpy, states)
        ]
        result = self.client.solve(
            np.stack([problem[0] for problem in problems]),
            np.stack([problem[1] for problem in problems]),
            states[0].qpsolver.G_matrix,
            states[0].qpsolver.h_matrix,
        )
        self.telemetry.record(result, states)

        losses = []
        valid_contexts = []
        for index, (context, state, grasp) in enumerate(zip(contexts, states, grasps)):
            if not bool(result.solved[index]):
                grasp_module._mark_batch2_qp_failure(
                    state,
                    RuntimeError(
                        f"H2 unsolved status={int(result.statuses[index])} "
                        f"iterations={int(result.iterations[index])}"
                    ),
                )
                continue
            solution = self.torch.from_numpy(result.x[index].reshape(-1, 6)).to(
                dtype=self.torch.float32, device=device
            ).detach()
            e_matrix = self.torch.from_numpy(state.qpsolver.E_matrix).to(
                dtype=self.torch.float32, device=device
            )
            gravity = self.torch.from_numpy(
                np.asarray(state.grasp_data["ext_wrench"])
            ).to(dtype=self.torch.float32, device=device)
            loss = self.residual(grasp, solution, e_matrix, gravity)
            if state.grasp_cfg.square_res or state.cfg.hand_name == "shadow":
                loss = loss**2
            losses.append(loss)
            valid_contexts.append(context)
            state.runtime.increment("h2d_transfer_count", 3)

        if losses:
            backward_start = time.perf_counter()
            self.torch.autograd.backward(tuple(losses))
            backward_seconds = time.perf_counter() - backward_start
            grasp_module._record_batch2_combined_time(
                tuple(context.state for context in valid_contexts),
                "qp_backward_seconds",
                backward_seconds,
            )
        for context in valid_contexts:
            grasp_module._finish_batch2_object_step(context)
        grasp_module._record_batch2_combined_time(
            states, "qp_seconds", time.perf_counter() - started
        )
        grasp_module._record_batch2_combined_time(
            states,
            "admm_object_step_seconds",
            time.perf_counter() - min(context.started for context in contexts),
        )


def snapshot_state(state: Any) -> dict[str, Any]:
    return {
        "input_path": state.input_path,
        "iteration": int(state.iteration),
        "terminated": bool(state.terminated),
        "cp_o": state.cp_o.detach().cpu().numpy(),
        "cp_h": state.cp_h.detach().cpu().numpy(),
        "lam": state.lam.detach().cpu().numpy(),
        "hand_qpos_before_finalize": np.asarray(state.sim_env.get_hand_qpos()).copy(),
    }


def child_run(
    mode: str,
    cfg: dict,
    inputs: tuple[str, str],
    gpu: int,
    socket_path: str,
    timeout: float,
    queue: Any,
) -> None:
    try:
        from dexonomy.op import gen_grasp_admm as grasp_module

        grasp_module.init_worker(gpu, True)
        snapshots: list[dict[str, Any]] = []
        original_finalize = grasp_module._finalize_batch2_grasp_state

        def recording_finalize(state: Any) -> str:
            snapshots.append(snapshot_state(state))
            return original_finalize(state)

        grasp_module._finalize_batch2_grasp_state = recording_finalize
        boundary = None
        cpu_qp = {"calls": 0, "logical_lanes": 0, "solved_lanes": 0, "checkpoints": {}}
        original_boundary = grasp_module._solve_batch2_object_contexts
        if mode == "cpu":
            def recording_cpu_boundary(contexts: tuple[Any, ...]) -> None:
                step = cpu_qp["calls"]
                original_boundary(contexts)
                cpu_qp["calls"] += 1
                cpu_qp["logical_lanes"] += len(contexts)
                solved = sum(
                    context.cp is not None
                    and context.cp.grad is not None
                    and not context.state.terminated
                    for context in contexts
                )
                cpu_qp["solved_lanes"] += int(solved)
                if step in CHECKPOINT_STEPS:
                    cpu_qp["checkpoints"][str(step)] = {
                        "solved_lanes": int(solved),
                        "cp_o_after_object_sha256": [
                            array_sha256(
                                context.state.cp_o.detach().cpu().numpy()
                            )
                            for context in contexts
                        ],
                    }

            grasp_module._solve_batch2_object_contexts = recording_cpu_boundary
        elif mode == "h2":
            if str(BRIDGE) not in sys.path:
                sys.path.insert(0, str(BRIDGE))
            from h2_sidecar_client import H2SidecarClient

            client = H2SidecarClient(socket_path, timeout_s=timeout)
            client.ping()
            boundary = H2FullPairBoundary(client)
            grasp_module._solve_batch2_object_contexts = boundary
        params = tuple((path, cfg, gpu) for path in inputs)
        started = time.perf_counter()
        try:
            returned = grasp_module._batch2_grasp_impl(params)
        finally:
            grasp_module._solve_batch2_object_contexts = original_boundary
            grasp_module._finalize_batch2_grasp_state = original_finalize
        queue.put(
            {
                "ok": True,
                "mode": mode,
                "returned": returned,
                "seconds": time.perf_counter() - started,
                "final_state": snapshots,
                "cpu_qp": cpu_qp if mode == "cpu" else None,
                "h2": boundary.telemetry.summary() if boundary is not None else None,
            }
        )
    except BaseException:
        queue.put(
            {
                "ok": False,
                "mode": mode,
                "traceback": traceback.format_exc(),
            }
        )
        raise


def spawn_mode(
    mode: str,
    cfg: dict,
    inputs: tuple[Path, Path],
    gpu: int,
    socket_path: Path,
    timeout: float,
) -> dict[str, Any]:
    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(
        target=child_run,
        args=(
            mode,
            cfg,
            tuple(str(path) for path in inputs),
            gpu,
            str(socket_path),
            timeout,
            queue,
        ),
    )
    process.start()
    try:
        result = queue.get(timeout=1800)
    except queue_module.Empty as error:
        process.terminate()
        process.join(timeout=30)
        raise RuntimeError(f"{mode} child exceeded 1800-second gate bound") from error
    process.join()
    if process.exitcode != 0 or not result.get("ok"):
        raise RuntimeError(
            f"{mode} child failed with exit={process.exitcode}\n"
            f"{result.get('traceback', '')}"
        )
    return result


def numeric_difference(reference: Any, candidate: Any) -> dict[str, Any]:
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    base = {
        "reference_dtype": str(reference.dtype),
        "candidate_dtype": str(candidate.dtype),
        "reference_shape": list(reference.shape),
        "candidate_shape": list(candidate.shape),
        "raw_equal": bool(
            reference.dtype == candidate.dtype
            and reference.shape == candidate.shape
            and reference.tobytes() == candidate.tobytes()
        ),
    }
    if reference.shape != candidate.shape:
        return base
    left = reference.astype(np.float64, copy=False).reshape(-1)
    right = candidate.astype(np.float64, copy=False).reshape(-1)
    delta = right - left
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    cosine = None
    if left_norm > 0.0 and right_norm > 0.0:
        cosine = float(np.dot(left, right) / (left_norm * right_norm))
    base.update(
        {
            "max_abs": float(np.max(np.abs(delta), initial=0.0)),
            "l2": float(np.linalg.norm(delta)),
            "relative_l2": float(
                np.linalg.norm(delta) / max(left_norm, np.finfo(np.float64).eps)
            ),
            "cosine_similarity": cosine,
            "reference_l2": left_norm,
        }
    )
    return base


def compare_nested(
    reference: Any,
    candidate: Any,
    path: str,
    leaves: list[dict[str, Any]],
) -> None:
    if isinstance(reference, np.ndarray) and reference.dtype == object:
        reference = reference.tolist()
    if isinstance(candidate, np.ndarray) and candidate.dtype == object:
        candidate = candidate.tolist()
    if isinstance(reference, dict) and isinstance(candidate, dict):
        keys = list(dict.fromkeys([*reference.keys(), *candidate.keys()]))
        for key in keys:
            child = f"{path}.{key}" if path else str(key)
            if key not in reference or key not in candidate:
                leaves.append(
                    {
                        "path": child,
                        "kind": "missing",
                        "reference_present": key in reference,
                        "candidate_present": key in candidate,
                        "raw_equal": False,
                    }
                )
            else:
                compare_nested(reference[key], candidate[key], child, leaves)
        return
    if isinstance(reference, (list, tuple)) and isinstance(candidate, (list, tuple)):
        length = max(len(reference), len(candidate))
        for index in range(length):
            child = f"{path}[{index}]"
            if index >= len(reference) or index >= len(candidate):
                leaves.append(
                    {
                        "path": child,
                        "kind": "missing",
                        "reference_present": index < len(reference),
                        "candidate_present": index < len(candidate),
                        "raw_equal": False,
                    }
                )
            else:
                compare_nested(reference[index], candidate[index], child, leaves)
        return
    numeric = (
        isinstance(reference, (np.ndarray, np.generic, float, int, bool))
        and isinstance(candidate, (np.ndarray, np.generic, float, int, bool))
        and np.issubdtype(np.asarray(reference).dtype, np.number)
        and np.issubdtype(np.asarray(candidate).dtype, np.number)
    )
    if numeric:
        leaves.append({"path": path, "kind": "numeric", **numeric_difference(reference, candidate)})
        return
    equal = type(reference) is type(candidate) and reference == candidate
    leaves.append(
        {
            "path": path,
            "kind": "value",
            "reference_type": type(reference).__name__,
            "candidate_type": type(candidate).__name__,
            "reference": repr(reference),
            "candidate": repr(candidate),
            "raw_equal": bool(equal),
        }
    )


def file_manifest(root: Path) -> dict[str, dict[str, Any]]:
    if not root.exists():
        return {}
    result = {}
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        payload = path.read_bytes()
        result[path.relative_to(root).as_posix()] = {
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    return result


def compare_npy_trees(reference_root: Path, candidate_root: Path) -> dict[str, Any]:
    reference_files = {
        path.relative_to(reference_root).as_posix(): path
        for path in reference_root.rglob("*.npy")
    } if reference_root.exists() else {}
    candidate_files = {
        path.relative_to(candidate_root).as_posix(): path
        for path in candidate_root.rglob("*.npy")
    } if candidate_root.exists() else {}
    details = {}
    for relative in sorted(set(reference_files) | set(candidate_files)):
        if relative not in reference_files or relative not in candidate_files:
            details[relative] = {
                "present_in_cpu": relative in reference_files,
                "present_in_h2": relative in candidate_files,
                "raw_exact": False,
                "leaves": [],
            }
            continue
        left = np.load(reference_files[relative], allow_pickle=True)
        right = np.load(candidate_files[relative], allow_pickle=True)
        if left.shape == () and right.shape == ():
            left = left.item()
            right = right.item()
        leaves: list[dict[str, Any]] = []
        compare_nested(left, right, relative, leaves)
        details[relative] = {
            "present_in_cpu": True,
            "present_in_h2": True,
            "raw_exact": all(item["raw_equal"] for item in leaves),
            "leaves": leaves,
        }
    return {
        "paths_equal": set(reference_files) == set(candidate_files),
        "raw_exact": all(item["raw_exact"] for item in details.values()),
        "files": details,
    }


def summarize_final_state(cpu: list[dict[str, Any]], h2: list[dict[str, Any]]) -> dict[str, Any]:
    lanes = []
    for index, (left, right) in enumerate(zip(cpu, h2)):
        lanes.append(
            {
                "lane": index,
                "input_path_equal": left["input_path"] == right["input_path"],
                "iteration_equal": left["iteration"] == right["iteration"],
                "terminated_equal": left["terminated"] == right["terminated"],
                "cpu_iteration": left["iteration"],
                "h2_iteration": right["iteration"],
                "cpu_terminated": left["terminated"],
                "h2_terminated": right["terminated"],
                "cp_o": numeric_difference(left["cp_o"], right["cp_o"]),
                "cp_h": numeric_difference(left["cp_h"], right["cp_h"]),
                "lam": numeric_difference(left["lam"], right["lam"]),
                "hand_qpos_before_finalize": numeric_difference(
                    left["hand_qpos_before_finalize"],
                    right["hand_qpos_before_finalize"],
                ),
            }
        )
    return {"lanes": lanes, "lane_count_equal": len(cpu) == len(h2) == 2}


def mode_config(output_root: Path, gpu: int, steps: int) -> dict:
    from tools.check_grasp_batch2_full_tree_exact import _config_dict

    cfg = _config_dict(PROFILE, INPUT_ROOT, output_root, gpu)
    cfg["op"]["grasp"]["step"] = int(steps)
    return cfg


def main() -> None:
    args = arguments()
    if args.static_only and args.ping_only:
        raise SystemExit("--static-only and --ping-only are mutually exclusive")
    output = output_boundary(args.output_dir)
    socket_path = args.socket
    audit = static_audit(output, socket_path, args.steps)
    if output.exists() and any(
        (output / name).exists()
        for name in ("cpu", "h2", "report.json", "static_gate.json")
    ):
        raise SystemExit(f"refusing existing gate result: {output}")
    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output / "static_gate.json", audit)
    print(json.dumps({"static_passed": True, "path": str(output / "static_gate.json")}), flush=True)
    if args.static_only:
        return
    if args.ping_only:
        if str(BRIDGE) not in sys.path:
            sys.path.insert(0, str(BRIDGE))
        from h2_sidecar_client import H2SidecarClient

        started = time.perf_counter()
        ping_ms = H2SidecarClient(
            str(socket_path), timeout_s=args.timeout
        ).ping()
        result = {
            "schema": "h2-full-grasp-transport-ping-v1",
            "passed": True,
            "socket_transport": str(socket_path),
            "socket_transport_bytes": len(os.fsencode(str(socket_path))),
            "ping_ms": float(ping_ms),
            "wall_ms": float((time.perf_counter() - started) * 1000.0),
        }
        write_json_atomic(output / "transport_ping.json", result)
        print(json.dumps(result, sort_keys=True), flush=True)
        return

    inputs = frozen_inputs()
    cpu_root = output / "cpu"
    h2_root = output / "h2"
    cpu = spawn_mode(
        "cpu",
        mode_config(cpu_root, args.gpu, args.steps),
        inputs,
        args.gpu,
        socket_path,
        args.timeout,
    )
    h2 = spawn_mode(
        "h2",
        mode_config(h2_root, args.gpu, args.steps),
        inputs,
        args.gpu,
        socket_path,
        args.timeout,
    )

    cpu_grasp_manifest = file_manifest(cpu_root / "grasp_data")
    h2_grasp_manifest = file_manifest(h2_root / "grasp_data")
    cpu_debug_manifest = file_manifest(cpu_root / "debug")
    h2_debug_manifest = file_manifest(h2_root / "debug")
    grasp_values = compare_npy_trees(
        cpu_root / "grasp_data", h2_root / "grasp_data"
    )
    final_state = summarize_final_state(cpu["final_state"], h2["final_state"])
    success = []
    for path in inputs:
        relative = path.relative_to(INPUT_ROOT)
        cpu_path = cpu_root / "grasp_data" / relative
        h2_path = h2_root / "grasp_data" / relative
        success.append(
            {
                "input": str(path),
                "cpu_success": cpu_path.is_file(),
                "h2_success": h2_path.is_file(),
                "equal": cpu_path.is_file() == h2_path.is_file(),
            }
        )
    raw_tree_exact = (
        cpu_grasp_manifest == h2_grasp_manifest
        and cpu_debug_manifest == h2_debug_manifest
    )
    cpu_numerical = cpu["cpu_qp"]
    h2_numerical = h2["h2"]
    numerical_contract = {
        "expected_pair_calls": args.steps,
        "expected_logical_lanes": args.steps * 2,
        "cpu_pair_calls": cpu_numerical["calls"],
        "cpu_logical_lanes": cpu_numerical["logical_lanes"],
        "cpu_solved_lanes": cpu_numerical["solved_lanes"],
        "h2_pair_calls": h2_numerical["calls"],
        "h2_logical_lanes": h2_numerical["logical_lanes"],
        "h2_solved_lanes": h2_numerical["solved_lanes"],
    }
    numerical_contract["passed"] = all(
        (
            numerical_contract["cpu_pair_calls"] == args.steps,
            numerical_contract["cpu_logical_lanes"] == args.steps * 2,
            numerical_contract["cpu_solved_lanes"] == args.steps * 2,
            numerical_contract["h2_pair_calls"] == args.steps,
            numerical_contract["h2_logical_lanes"] == args.steps * 2,
            numerical_contract["h2_solved_lanes"] == args.steps * 2,
            all(item["cpu_iteration"] == args.steps for item in final_state["lanes"]),
            all(item["h2_iteration"] == args.steps for item in final_state["lanes"]),
        )
    )
    success_equal = all(item["equal"] for item in success)
    preflight_passed = bool(
        args.steps != 1
        or (
            numerical_contract["passed"]
            and success_equal
            and cpu["returned"] == h2["returned"]
        )
    )
    report = {
        "schema": "h2-full-grasp-gate-v1",
        "requested_steps": args.steps,
        "scope": audit["scope"],
        "static_gate": audit,
        "cpu": {
            "seconds": cpu["seconds"],
            "returned": cpu["returned"],
            "qp_telemetry": cpu_numerical,
        },
        "h2": {
            "seconds": h2["seconds"],
            "returned": h2["returned"],
            "telemetry": h2["h2"],
        },
        "success": success,
        "success_decisions_equal": success_equal,
        "returned_paths_and_order_equal": cpu["returned"] == h2["returned"],
        "final_state": final_state,
        "grasp_tree": {
            "cpu_manifest": cpu_grasp_manifest,
            "h2_manifest": h2_grasp_manifest,
            "numeric_comparison": grasp_values,
        },
        "debug_tree": {
            "cpu_manifest": cpu_debug_manifest,
            "h2_manifest": h2_debug_manifest,
        },
        "raw_complete_output_trees_exact": raw_tree_exact,
        "numerical_execution_contract": numerical_contract,
        "one_step_preflight_passed": preflight_passed if args.steps == 1 else None,
        "candidate_speed_ratio_cpu_over_h2": cpu["seconds"] / h2["seconds"],
        "interpretation_rule": (
            "Raw exactness and success equality are reported separately.  "
            "No numerical threshold is widened by this driver."
        ),
    }
    write_json_atomic(output / "report.json", report)
    print(
        json.dumps(
            {
                "report": str(output / "report.json"),
                "success_decisions_equal": report["success_decisions_equal"],
                "raw_complete_output_trees_exact": raw_tree_exact,
                "numerical_execution_contract": numerical_contract["passed"],
                "one_step_preflight_passed": (
                    preflight_passed if args.steps == 1 else None
                ),
                "cpu_seconds": cpu["seconds"],
                "h2_seconds": h2["seconds"],
            },
            indent=2,
        ),
        flush=True,
    )
    if not numerical_contract["passed"] or not preflight_passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
