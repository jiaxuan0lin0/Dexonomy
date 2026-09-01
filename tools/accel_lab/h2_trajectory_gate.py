#!/usr/bin/env python3
"""Small, strict CPU-Clarabel vs H2 100-step Sharpa trajectory gate.

This is an isolated diagnostic.  It reads the already frozen two worst real
lanes for each official Sharpa contact count, preserves the production
per-sample FP64 NumPy P/q reduction order, and advances the fixed-real-plane
ADMM recurrence used by the existing 100-step gate.  It never writes a grasp
or template tree and never imports this candidate from production code.

The CPU and H2 branches are recurrent: each branch's QP result drives its own
production-FP32 wrench/backward result, contact-point update, and dual update.
Consequently this gate detects accumulation that a one-QP comparison cannot.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import platform
import socket
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import clarabel
import numpy as np
import scipy
import scipy.sparse
import torch

from dexonomy.qp.qp_cuda_graph_prototype import ReferenceGraspMatrixModule


REPO = Path(__file__).resolve().parents[2]
SANDBOX = REPO / "output/optimization/crane5_62438/cupiqp_sandbox"
FROZEN = SANDBOX / "cuclarabel_h2_official_nc_gate/inputs"
BRIDGE = SANDBOX / "h2_runtime_bridge"
if str(BRIDGE) not in sys.path:
    sys.path.insert(0, str(BRIDGE))
from h2_sidecar_client import H2SidecarClient  # noqa: E402


OFFICIAL_NC = (2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 15, 16)
CHECKPOINTS = (0, 1, 9, 49, 99)
RHO = 1.0e3
ALPHA = 2.0e-4
MIU = (0.1, 0.0)

# Fixed before running the recurrent candidate.  These preserve the existing
# official-NC gate for QP/gradient fields and add explicit recurrent-state
# limits.  The report never relaxes them based on observed results.
LIMITS = {
    "x_relative_l2": 1.0e-6,
    "z_relative_l2": 5.0e-5,
    "wrench_max_abs": 1.0e-6,
    "wrench_relative_l2": 1.0e-5,
    "gradient_max_abs": 1.0e-6,
    "gradient_relative_l2": 1.0e-4,
    "gradient_min_cosine": 0.9999,
    "tiny_reference_gradient_l2": 1.0e-8,
    "state_max_abs": 1.0e-8,
    "state_relative_l2": 1.0e-6,
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument(
        "--contact-count",
        type=int,
        action="append",
        dest="contact_counts",
        help="repeatable; default is all 12 official NC values",
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--candidate-label",
        default="frozen Julia/CuClarabel defaults",
        help="auditable label for the sidecar settings variant",
    )
    parser.add_argument(
        "--static-only",
        action="store_true",
        help="validate immutable inputs and source boundaries without CUDA/H2",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def csv(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    return np.asarray(np.loadtxt(path, delimiter=","), dtype=np.float64).reshape(
        shape
    )


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def difference(reference: Any, candidate: Any) -> dict[str, Any]:
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    if reference.shape != candidate.shape:
        return {
            "shape_equal": False,
            "reference_shape": list(reference.shape),
            "candidate_shape": list(candidate.shape),
            "max_abs": float("inf"),
            "relative_l2": float("inf"),
            "cosine_similarity": None,
            "reference_l2": float(np.linalg.norm(reference.reshape(-1))),
        }
    ref64 = reference.astype(np.float64, copy=False).reshape(-1)
    cand64 = candidate.astype(np.float64, copy=False).reshape(-1)
    delta = cand64 - ref64
    ref_l2 = float(np.linalg.norm(ref64))
    cand_l2 = float(np.linalg.norm(cand64))
    delta_l2 = float(np.linalg.norm(delta))
    cosine = None
    if ref_l2 > 0.0 and cand_l2 > 0.0:
        cosine = float(np.dot(ref64, cand64) / (ref_l2 * cand_l2))
        cosine = max(-1.0, min(1.0, cosine))
    return {
        "shape_equal": True,
        "dtype_equal": reference.dtype == candidate.dtype,
        "bitwise_equal": bool(
            reference.dtype == candidate.dtype
            and np.array_equal(reference, candidate)
        ),
        "values": int(reference.size),
        "different_values": int(np.count_nonzero(reference != candidate)),
        "max_abs": float(np.max(np.abs(delta), initial=0.0)),
        "l2": delta_l2,
        "relative_l2": delta_l2 / max(ref_l2, np.finfo(np.float64).eps),
        "reference_l2": ref_l2,
        "candidate_l2": cand_l2,
        "cosine_similarity": cosine,
    }


@dataclasses.dataclass
class Aggregate:
    observations: int = 0
    values: int = 0
    bitwise: bool = True
    max_abs: float = 0.0
    max_relative_l2: float = 0.0
    min_cosine_similarity: float | None = None
    worst_abs_location: dict[str, int] | None = None
    worst_relative_location: dict[str, int] | None = None

    def observe(self, item: dict[str, Any], *, nc: int, lane: int, step: int) -> None:
        self.observations += 1
        self.values += int(item.get("values", 0))
        self.bitwise = self.bitwise and bool(item.get("bitwise_equal", False))
        location = {"contact_count": nc, "lane": lane, "step": step}
        absolute = float(item["max_abs"])
        relative = float(item["relative_l2"])
        if absolute > self.max_abs:
            self.max_abs = absolute
            self.worst_abs_location = location
        if relative > self.max_relative_l2:
            self.max_relative_l2 = relative
            self.worst_relative_location = location
        cosine = item.get("cosine_similarity")
        if cosine is not None:
            self.min_cosine_similarity = (
                float(cosine)
                if self.min_cosine_similarity is None
                else min(self.min_cosine_similarity, float(cosine))
            )


@dataclasses.dataclass
class State:
    cp_o: torch.Tensor
    cp_h: torch.Tensor
    lam: torch.Tensor
    normal: torch.Tensor
    plane_origin: torch.Tensor

    def leaves(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.cp_o.detach().clone().requires_grad_(True),
            self.normal.detach().clone().requires_grad_(True),
        )


@dataclasses.dataclass
class StaticLane:
    nc: int
    lane: int
    source_path: Path
    source_sha256: str
    center: np.ndarray
    gravity: np.ndarray
    E64: np.ndarray
    E32: torch.Tensor
    gravity32: torch.Tensor
    center32: torch.Tensor
    initial: State


def constraint(nc: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    variables = 6 * nc
    G = np.zeros((7 * nc + 1, variables), dtype=np.float64)
    h = np.zeros(7 * nc + 1, dtype=np.float64)
    G[np.arange(variables), np.arange(variables)] = -1.0
    h[:variables] = -1.0e-2
    for contact in range(nc):
        G[variables + contact, 6 * contact : 6 * contact + 6] = 1.0
    h[variables : variables + nc] = 1.0
    G[-1, :] = -1.0
    h[-1] = -1.0
    E = np.zeros((nc, 6, 6), dtype=np.float64)
    E[:, 0, :] = 1.0
    E[:, 1, 0] = E[:, 2, 2] = MIU[0]
    E[:, 1, 1] = E[:, 2, 3] = -MIU[0]
    E[:, 3, 4] = MIU[1]
    E[:, 3, 5] = -MIU[1]
    return G, h, E


def static_gate(requested: tuple[int, ...]) -> dict[str, Any]:
    root_manifest = json.loads((FROZEN / "manifest.json").read_text())
    checks: dict[str, bool] = {
        "official_set_contract": tuple(
            root_manifest["official_contact_counts"]
        )
        == OFFICIAL_NC,
        "two_lanes_contract": root_manifest["real_lanes_per_contact_count"] == 2,
        "all_worst_lane_contract": bool(
            root_manifest["all_include_recorded_worst_gradient_lane"]
        ),
    }
    records = []
    for nc in requested:
        directory = FROZEN / f"nc{nc}"
        manifest_path = directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        G_expected, h_expected, E_expected = constraint(nc)
        G = csv(directory / "G.csv", G_expected.shape)
        h = csv(directory / "h.csv", h_expected.shape)
        E = csv(directory / "E.csv", E_expected.shape)
        local_checks = {
            "nc_exact": int(manifest["contact_count"]) == nc,
            "batch_exact": int(manifest["batch"]) == 2,
            "lane_count_exact": len(manifest["lanes"]) == 2,
            "G_exact": np.array_equal(G, G_expected),
            "h_exact": np.array_equal(h, h_expected),
            "E_exact": np.array_equal(E, E_expected),
        }
        lanes = []
        for lane_record in manifest["lanes"]:
            lane = int(lane_record["output_lane"])
            source_path = Path(lane_record["source_path"])
            source_hash = sha256(source_path)
            stored_grasp = csv(directory / f"grasp{lane}.csv", (nc, 6, 6)).astype(
                np.float32
            )
            gravity = csv(directory / f"gravity{lane}.csv", (6,)).astype(
                np.float32
            )
            flat = np.transpose(stored_grasp @ E, (1, 0, 2)).reshape(6, -1)
            rebuilt_P = flat.T @ flat
            rebuilt_q = gravity @ flat
            stored_P = csv(directory / f"P{lane}.csv", rebuilt_P.shape)
            stored_q = csv(directory / f"q{lane}.csv", rebuilt_q.shape)
            payload = np.load(source_path, allow_pickle=True).item()
            lane_checks = {
                "source_sha256_exact": source_hash
                == lane_record["source_path_sha256"],
                "source_nc_exact": np.asarray(payload["obj_cpn_w"]).shape
                == (nc, 6),
                "source_has_hand_points": np.asarray(payload["hand_cpn_w"]).shape
                == (nc, 6),
                "stored_position_exact": np.array_equal(
                    csv(directory / f"position{lane}.csv", (nc, 3)),
                    np.asarray(payload["obj_cpn_w"], dtype=np.float64)[:, :3],
                ),
                "stored_normal_exact": np.array_equal(
                    csv(directory / f"normal{lane}.csv", (nc, 3)),
                    np.asarray(payload["obj_cpn_w"], dtype=np.float64)[:, 3:],
                ),
                "P_rebuild_bitwise": np.array_equal(stored_P, rebuilt_P),
                "q_rebuild_bitwise": np.array_equal(stored_q, rebuilt_q),
            }
            local_checks.update(
                {f"lane{lane}_{name}": value for name, value in lane_checks.items()}
            )
            lanes.append(
                {
                    "lane": lane,
                    "source_path": str(source_path),
                    "source_sha256": source_hash,
                    "checks": lane_checks,
                    "P_rebuild": difference(stored_P, rebuilt_P),
                    "q_rebuild": difference(stored_q, rebuilt_q),
                }
            )
        checks[f"nc{nc}"] = all(local_checks.values())
        records.append(
            {
                "contact_count": nc,
                "manifest": str(manifest_path),
                "manifest_sha256": sha256(manifest_path),
                "checks": local_checks,
                "lanes": lanes,
            }
        )
    result = {
        "schema": "dexonomy-h2-trajectory-static-v1",
        "requested_contact_counts": requested,
        "checks": checks,
        "passed": all(checks.values()),
        "records": records,
        "limits_frozen_before_runtime": LIMITS,
        "source_sha256": {
            "this_gate": sha256(Path(__file__).resolve()),
            "sidecar_client": sha256(BRIDGE / "h2_sidecar_client.py"),
            "sidecar_server": sha256(BRIDGE / "h2_sidecar_server.jl"),
            "frozen_input_manifest": sha256(FROZEN / "manifest.json"),
            "existing_cpu_100step_gate": sha256(
                SANDBOX
                / "admm_100step_gate/run_clarabel_direct_100step_gate.py"
            ),
        },
    }
    return result


def load_lanes(nc: int, device: torch.device) -> tuple[list[StaticLane], np.ndarray, np.ndarray]:
    directory = FROZEN / f"nc{nc}"
    manifest = json.loads((directory / "manifest.json").read_text())
    G, h, E = constraint(nc)
    if not np.array_equal(G, csv(directory / "G.csv", G.shape)):
        raise RuntimeError(f"NC={nc} frozen G changed")
    if not np.array_equal(h, csv(directory / "h.csv", h.shape)):
        raise RuntimeError(f"NC={nc} frozen h changed")
    if not np.array_equal(E, csv(directory / "E.csv", E.shape)):
        raise RuntimeError(f"NC={nc} frozen E changed")
    lanes = []
    for record in sorted(manifest["lanes"], key=lambda item: item["output_lane"]):
        lane = int(record["output_lane"])
        source = Path(record["source_path"])
        if sha256(source) != record["source_path_sha256"]:
            raise RuntimeError(f"NC={nc} lane={lane} source hash changed")
        payload = np.load(source, allow_pickle=True).item()
        cp_o = torch.as_tensor(
            np.asarray(payload["obj_cpn_w"][:, :3], dtype=np.float64),
            dtype=torch.float64,
            device=device,
        ).clone()
        cp_h = torch.as_tensor(
            np.asarray(payload["hand_cpn_w"][:, :3], dtype=np.float64),
            dtype=torch.float64,
            device=device,
        ).clone()
        normal = torch.as_tensor(
            np.asarray(payload["obj_cpn_w"][:, 3:], dtype=np.float64),
            dtype=torch.float64,
            device=device,
        ).clone()
        center = np.asarray(payload["ext_center"], dtype=np.float32).reshape(3)
        gravity = np.asarray(payload["ext_wrench"], dtype=np.float32).reshape(6)
        lanes.append(
            StaticLane(
                nc=nc,
                lane=lane,
                source_path=source,
                source_sha256=record["source_path_sha256"],
                center=center,
                gravity=gravity,
                E64=E,
                E32=torch.as_tensor(E, dtype=torch.float32, device=device),
                gravity32=torch.as_tensor(gravity, dtype=torch.float32, device=device),
                center32=torch.as_tensor(center, dtype=torch.float32, device=device),
                initial=State(
                    cp_o=cp_o,
                    cp_h=cp_h,
                    lam=torch.zeros_like(cp_o),
                    normal=normal,
                    plane_origin=cp_o.clone(),
                ),
            )
        )
    if len(lanes) != 2:
        raise RuntimeError(f"NC={nc} expected exactly two frozen lanes")
    return lanes, G, h


def clone_state(state: State) -> State:
    return State(
        cp_o=state.cp_o.detach().clone(),
        cp_h=state.cp_h.detach().clone(),
        lam=state.lam.detach().clone(),
        normal=state.normal.detach().clone(),
        plane_origin=state.plane_origin.detach().clone(),
    )


def prepare_problem(
    state: State,
    lane: StaticLane,
    module: ReferenceGraspMatrixModule,
) -> dict[str, Any]:
    position, normal = state.leaves()
    grasp = module(position, normal, lane.center32)
    # The D2H and each following NumPy operation are intentionally per lane and
    # use the literal production order.  No batched reduction is substituted.
    grasp_np = grasp.detach().cpu().numpy()
    param_to_force = grasp_np @ lane.E64
    flat = np.transpose(param_to_force, (1, 0, 2)).reshape(6, -1)
    P = flat.T @ flat
    q = lane.gravity @ flat
    if P.dtype != np.float64 or q.dtype != np.float64:
        raise RuntimeError(f"NC={lane.nc} production P/q dtype changed")
    return {
        "position": position,
        "normal": normal,
        "grasp": grasp,
        "grasp_np": grasp_np,
        "flat": flat,
        "P": P,
        "q": q,
    }


def cpu_solve(P: np.ndarray, q: np.ndarray, G_sparse: Any, h: np.ndarray) -> dict[str, Any]:
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    started = time.perf_counter()
    result = clarabel.DefaultSolver(
        scipy.sparse.triu(scipy.sparse.csc_matrix(P), format="csc"),
        q,
        G_sparse,
        h,
        [clarabel.NonnegativeConeT(h.size)],
        settings,
    ).solve()
    elapsed = time.perf_counter() - started
    solved = result.status == clarabel.SolverStatus.Solved
    return {
        "solved": solved,
        "status": str(result.status),
        "iterations": int(result.iterations),
        "x": np.asarray(result.x, dtype=np.float64),
        "z": np.asarray(result.z, dtype=np.float64),
        "elapsed_seconds": elapsed,
    }


def residual_and_advance(
    state: State,
    lane: StaticLane,
    prepared: dict[str, Any],
    solution: np.ndarray,
) -> dict[str, Any]:
    position = prepared["position"]
    normal = prepared["normal"]
    grasp = prepared["grasp"]
    x = torch.as_tensor(
        np.asarray(solution, dtype=np.float64).reshape(lane.nc, 6),
        dtype=torch.float32,
        device=position.device,
    ).detach()
    param_to_force = torch.matmul(grasp, lane.E32)
    contact_wrenches = torch.matmul(param_to_force, x.unsqueeze(-1)).squeeze(-1)
    wrench = torch.sum(contact_wrenches, dim=0) + lane.gravity32
    error = torch.norm(wrench)
    loss = error**2
    loss.backward()
    if position.grad is None or normal.grad is None:
        raise RuntimeError("production residual backward did not populate gradients")
    position_qp_grad = position.grad.detach().clone()
    normal_qp_grad = normal.grad.detach().clone()
    with torch.no_grad():
        position.grad += RHO * (position - state.cp_h - state.lam)
        position.grad -= torch.sum(
            position.grad * normal, dim=-1, keepdim=True
        ) * normal
        total_grad = position.grad.detach().clone()
        next_position = position - ALPHA * position.grad
        offset = next_position - state.plane_origin
        next_position -= torch.sum(offset * normal, dim=-1, keepdim=True) * normal
        distance = state.cp_h - next_position
        reset = torch.linalg.norm(state.lam, dim=-1, keepdim=True) > 2.0e-2
        next_lam = torch.where(reset, 0.0, state.lam + distance)
    next_state = State(
        cp_o=next_position.detach().clone(),
        cp_h=state.cp_h,
        lam=next_lam.detach().clone(),
        normal=state.normal,
        plane_origin=state.plane_origin,
    )
    torch.cuda.synchronize(position.device)
    return {
        "state": next_state,
        "wrench": wrench.detach().cpu().numpy(),
        "wrench_error": float(error.detach().cpu()),
        "position_gradient": position_qp_grad.cpu().numpy(),
        "normal_gradient": normal_qp_grad.cpu().numpy(),
        "total_position_gradient": total_grad.cpu().numpy(),
    }


def gradient_pass(item: dict[str, Any]) -> bool:
    tiny = float(item["reference_l2"]) <= LIMITS["tiny_reference_gradient_l2"]
    relative = float(item["relative_l2"]) <= LIMITS["gradient_relative_l2"]
    cosine = item["cosine_similarity"]
    cosine_ok = cosine is None or float(cosine) >= LIMITS["gradient_min_cosine"]
    return bool(
        float(item["max_abs"]) <= LIMITS["gradient_max_abs"]
        and (tiny or relative)
        and (tiny or cosine_ok)
    )


def state_pass(item: dict[str, Any]) -> bool:
    return bool(
        float(item["max_abs"]) <= LIMITS["state_max_abs"]
        and float(item["relative_l2"]) <= LIMITS["state_relative_l2"]
    )


def lane_gate(comparisons: dict[str, Any], status_exact: bool, iterations_exact: bool) -> tuple[bool, list[str]]:
    checks = {
        "status_exact": status_exact,
        "iterations_exact": iterations_exact,
        "x": comparisons["x"]["relative_l2"] <= LIMITS["x_relative_l2"],
        "z": comparisons["z"]["relative_l2"] <= LIMITS["z_relative_l2"],
        "wrench": (
            comparisons["wrench"]["max_abs"] <= LIMITS["wrench_max_abs"]
            and comparisons["wrench"]["relative_l2"]
            <= LIMITS["wrench_relative_l2"]
        ),
        "position_gradient": gradient_pass(comparisons["position_gradient"]),
        "normal_gradient": gradient_pass(comparisons["normal_gradient"]),
        "cp_o": state_pass(comparisons["cp_o"]),
        "lam": state_pass(comparisons["lam"]),
        "cp_h_bitwise": comparisons["cp_h"]["bitwise_equal"],
    }
    failed = [name for name, passed in checks.items() if not passed]
    return not failed, failed


def record_checkpoint(
    arrays: dict[str, np.ndarray],
    nc: int,
    lane: int,
    step: int,
    cpu_state: State,
    h2_state: State,
    cpu_solution: dict[str, Any],
    h2_x: np.ndarray,
    h2_z: np.ndarray,
    cpu_downstream: dict[str, Any],
    h2_downstream: dict[str, Any],
) -> None:
    prefix = f"nc{nc}_lane{lane}_step{step}"
    values = {
        "cp_o": (cpu_state.cp_o, h2_state.cp_o),
        "cp_h": (cpu_state.cp_h, h2_state.cp_h),
        "lam": (cpu_state.lam, h2_state.lam),
        "x": (cpu_solution["x"], h2_x),
        "z": (cpu_solution["z"], h2_z),
        "wrench": (cpu_downstream["wrench"], h2_downstream["wrench"]),
        "position_gradient": (
            cpu_downstream["position_gradient"],
            h2_downstream["position_gradient"],
        ),
        "normal_gradient": (
            cpu_downstream["normal_gradient"],
            h2_downstream["normal_gradient"],
        ),
    }
    for name, (reference, candidate) in values.items():
        if isinstance(reference, torch.Tensor):
            reference = reference.detach().cpu().numpy()
        if isinstance(candidate, torch.Tensor):
            candidate = candidate.detach().cpu().numpy()
        arrays[f"{prefix}_cpu_{name}"] = np.asarray(reference)
        arrays[f"{prefix}_h2_{name}"] = np.asarray(candidate)


def run_nc(
    nc: int,
    steps: int,
    device: torch.device,
    client: H2SidecarClient,
    aggregates: dict[str, Aggregate],
    checkpoint_arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    lanes, G, h = load_lanes(nc, device)
    G_sparse = scipy.sparse.csc_matrix(G)
    module = ReferenceGraspMatrixModule().to(device)
    cpu_states = [clone_state(lane.initial) for lane in lanes]
    h2_states = [clone_state(lane.initial) for lane in lanes]
    step_records = []
    first_divergence = None
    cpu_solve_seconds = []
    h2_round_trip_ms = []
    h2_dynamic_ms = []
    completed_steps = 0
    initial_frozen_checks: list[dict[str, Any]] = []

    for step in range(steps):
        cpu_prepared = [
            prepare_problem(cpu_states[index], lane, module)
            for index, lane in enumerate(lanes)
        ]
        h2_prepared = [
            prepare_problem(h2_states[index], lane, module)
            for index, lane in enumerate(lanes)
        ]
        if step == 0:
            directory = FROZEN / f"nc{nc}"
            for index, lane in enumerate(lanes):
                stored_grasp = csv(
                    directory / f"grasp{index}.csv", (nc, 6, 6)
                ).astype(np.float32)
                stored_P = csv(
                    directory / f"P{index}.csv", (6 * nc, 6 * nc)
                )
                stored_q = csv(directory / f"q{index}.csv", (6 * nc,))
                checks = {
                    "grasp": difference(
                        stored_grasp, cpu_prepared[index]["grasp_np"]
                    ),
                    "P": difference(stored_P, cpu_prepared[index]["P"]),
                    "q": difference(stored_q, cpu_prepared[index]["q"]),
                }
                exact = all(item["bitwise_equal"] for item in checks.values())
                initial_frozen_checks.append(
                    {"lane": index, "bitwise_exact": exact, "comparisons": checks}
                )
                if not exact:
                    raise RuntimeError(
                        f"NC={nc} lane={index} live step-0 input differs from frozen gate"
                    )
        cpu_solutions = [
            cpu_solve(item["P"], item["q"], G_sparse, h)
            for item in cpu_prepared
        ]
        cpu_solve_seconds.extend(item["elapsed_seconds"] for item in cpu_solutions)
        h2_result = client.solve(
            np.stack([item["P"] for item in h2_prepared]),
            np.stack([item["q"] for item in h2_prepared]),
            G,
            h,
        )
        h2_round_trip_ms.append(float(h2_result.round_trip_ms))
        h2_dynamic_ms.append(float(h2_result.metrics_ms["dynamic_batch_total_ms"]))
        lane_records = []
        can_advance = True
        next_cpu_states: list[State] = []
        next_h2_states: list[State] = []
        for index, lane in enumerate(lanes):
            cpu_solution = cpu_solutions[index]
            status_exact = bool(cpu_solution["solved"] == h2_result.solved[index])
            iterations_exact = bool(
                cpu_solution["iterations"] == int(h2_result.iterations[index])
            )
            if not cpu_solution["solved"] or not h2_result.solved[index]:
                can_advance = False
                failed = ["cpu_not_solved"] if not cpu_solution["solved"] else []
                if not h2_result.solved[index]:
                    failed.append("h2_not_solved")
                lane_record = {
                    "lane": index,
                    "source_path": str(lane.source_path),
                    "cpu_status": cpu_solution["status"],
                    "h2_status_code": int(h2_result.statuses[index]),
                    "cpu_iterations": cpu_solution["iterations"],
                    "h2_iterations": int(h2_result.iterations[index]),
                    "gate_passed": False,
                    "failed_gates": failed,
                }
                lane_records.append(lane_record)
                if first_divergence is None:
                    first_divergence = {
                        "contact_count": nc,
                        "lane": index,
                        "step": step,
                        "failed_gates": failed,
                    }
                continue

            cpu_downstream = residual_and_advance(
                cpu_states[index], lane, cpu_prepared[index], cpu_solution["x"]
            )
            h2_downstream = residual_and_advance(
                h2_states[index], lane, h2_prepared[index], h2_result.x[index]
            )
            next_cpu_states.append(cpu_downstream["state"])
            next_h2_states.append(h2_downstream["state"])
            comparisons = {
                "P": difference(cpu_prepared[index]["P"], h2_prepared[index]["P"]),
                "q": difference(cpu_prepared[index]["q"], h2_prepared[index]["q"]),
                "grasp": difference(
                    cpu_prepared[index]["grasp_np"],
                    h2_prepared[index]["grasp_np"],
                ),
                "x": difference(cpu_solution["x"], h2_result.x[index]),
                "z": difference(cpu_solution["z"], h2_result.z[index]),
                "wrench": difference(
                    cpu_downstream["wrench"], h2_downstream["wrench"]
                ),
                "position_gradient": difference(
                    cpu_downstream["position_gradient"],
                    h2_downstream["position_gradient"],
                ),
                "normal_gradient": difference(
                    cpu_downstream["normal_gradient"],
                    h2_downstream["normal_gradient"],
                ),
                "total_position_gradient": difference(
                    cpu_downstream["total_position_gradient"],
                    h2_downstream["total_position_gradient"],
                ),
                "cp_o": difference(
                    cpu_downstream["state"].cp_o.detach().cpu().numpy(),
                    h2_downstream["state"].cp_o.detach().cpu().numpy(),
                ),
                "cp_h": difference(
                    cpu_downstream["state"].cp_h.detach().cpu().numpy(),
                    h2_downstream["state"].cp_h.detach().cpu().numpy(),
                ),
                "lam": difference(
                    cpu_downstream["state"].lam.detach().cpu().numpy(),
                    h2_downstream["state"].lam.detach().cpu().numpy(),
                ),
            }
            for name, item in comparisons.items():
                aggregates.setdefault(name, Aggregate()).observe(
                    item, nc=nc, lane=index, step=step
                )
            gate_passed, failed = lane_gate(
                comparisons, status_exact, iterations_exact
            )
            if not gate_passed and first_divergence is None:
                first_divergence = {
                    "contact_count": nc,
                    "lane": index,
                    "step": step,
                    "failed_gates": failed,
                    "comparisons": {
                        name: comparisons[name]
                        for name in failed
                        if name in comparisons
                    },
                }
            checkpoint = step in CHECKPOINTS or step == steps - 1
            if checkpoint:
                record_checkpoint(
                    checkpoint_arrays,
                    nc,
                    index,
                    step,
                    cpu_downstream["state"],
                    h2_downstream["state"],
                    cpu_solution,
                    h2_result.x[index],
                    h2_result.z[index],
                    cpu_downstream,
                    h2_downstream,
                )
            lane_records.append(
                {
                    "lane": index,
                    "source_path": str(lane.source_path),
                    "cpu_status": cpu_solution["status"],
                    "h2_status_code": int(h2_result.statuses[index]),
                    "status_exact": status_exact,
                    "cpu_iterations": cpu_solution["iterations"],
                    "h2_iterations": int(h2_result.iterations[index]),
                    "iterations_exact": iterations_exact,
                    "cpu_wrench_error": cpu_downstream["wrench_error"],
                    "h2_wrench_error": h2_downstream["wrench_error"],
                    "gate_passed": gate_passed,
                    "failed_gates": failed,
                    "comparisons": comparisons if checkpoint or not gate_passed else {
                        name: {
                            "max_abs": item["max_abs"],
                            "relative_l2": item["relative_l2"],
                            "cosine_similarity": item["cosine_similarity"],
                            "reference_l2": item["reference_l2"],
                        }
                        for name, item in comparisons.items()
                    },
                }
            )
        step_records.append(
            {
                "step": step,
                "h2_round_trip_ms": float(h2_result.round_trip_ms),
                "h2_server_total_ms": float(h2_result.server_total_ms),
                "h2_metrics_ms": h2_result.metrics_ms,
                "lanes": lane_records,
            }
        )
        if not can_advance or len(next_cpu_states) != 2 or len(next_h2_states) != 2:
            break
        cpu_states = next_cpu_states
        h2_states = next_h2_states
        completed_steps += 1
        if step % 10 == 9 or step == 0:
            print(
                f"NC={nc} step={step + 1}/{steps} "
                f"strict={'PASS' if first_divergence is None else 'FAIL'}",
                flush=True,
            )

    return {
        "contact_count": nc,
        "lanes": 2,
        "expected_steps": steps,
        "completed_steps": completed_steps,
        "strict_passed": completed_steps == steps and first_divergence is None,
        "first_divergence": first_divergence,
        "live_step0_matches_frozen_input": (
            len(initial_frozen_checks) == 2
            and all(item["bitwise_exact"] for item in initial_frozen_checks)
        ),
        "initial_frozen_checks": initial_frozen_checks,
        "timing": {
            "cpu_lane_solves": len(cpu_solve_seconds),
            "cpu_total_seconds": float(sum(cpu_solve_seconds)),
            "cpu_median_ms_per_lane": 1000.0 * statistics.median(cpu_solve_seconds),
            "h2_batches": len(h2_round_trip_ms),
            "h2_round_trip_total_seconds": float(sum(h2_round_trip_ms) / 1000.0),
            "h2_round_trip_median_ms_per_B2": float(
                statistics.median(h2_round_trip_ms)
            ),
            "h2_dynamic_median_ms_per_B2": float(statistics.median(h2_dynamic_ms)),
        },
        "steps": step_records,
    }


def main() -> None:
    args = arguments()
    requested = tuple(sorted(set(args.contact_counts or OFFICIAL_NC)))
    invalid = sorted(set(requested) - set(OFFICIAL_NC))
    if invalid:
        raise SystemExit(f"unsupported contact counts: {invalid}")
    if args.steps < 1:
        raise SystemExit("--steps must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    static = static_gate(requested)
    static_path = args.output_dir / "static_gate.json"
    static_path.write_text(json.dumps(json_ready(static), indent=2, sort_keys=True) + "\n")
    print(json.dumps({"static_passed": static["passed"], "path": str(static_path)}))
    if not static["passed"]:
        raise SystemExit("immutable-input static gate failed")
    if args.static_only:
        return
    if args.socket is None:
        raise SystemExit("--socket is required unless --static-only is used")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("runtime gate requires CUDA")
    torch.cuda.set_device(device)
    if torch.cuda.device_count() != 1:
        raise SystemExit(
            f"runtime gate requires exactly one visible GPU, got {torch.cuda.device_count()}"
        )
    client = H2SidecarClient(args.socket, timeout_s=args.timeout)
    pings = [client.ping() for _ in range(3)]
    aggregates: dict[str, Aggregate] = {}
    checkpoint_arrays: dict[str, np.ndarray] = {}
    reports = []
    started = time.perf_counter()
    for nc in requested:
        reports.append(
            run_nc(
                nc,
                args.steps,
                device,
                client,
                aggregates,
                checkpoint_arrays,
            )
        )
    wall_seconds = time.perf_counter() - started
    npz_path = args.output_dir / "trajectory_checkpoints.npz"
    np.savez_compressed(npz_path, **checkpoint_arrays)
    first_divergences = [
        report["first_divergence"]
        for report in reports
        if report["first_divergence"] is not None
    ]
    first_divergence = min(
        first_divergences,
        key=lambda value: (
            value["step"], value["contact_count"], value["lane"]
        ),
    ) if first_divergences else None
    result = {
        "schema": "dexonomy-h2-trajectory-100step-v1",
        "scope": (
            "two worst frozen real lanes for each requested official NC; recurrent "
            "fixed-real-plane production QP/wrench/backward/contact/dual path; excludes "
            "changing mesh query and MuJoCo"
        ),
        "production_semantics": {
            "P_q": "FP64 NumPy, literal independent per-sample reduction order",
            "solver_reference": "fresh Python Clarabel defaults, verbose=false",
            "candidate": (
                "fresh dynamic Julia Clarabel equilibration + H2 FP64 B2; "
                + args.candidate_label
            ),
            "downstream": "production FP32 detached x and original Torch reduction order",
            "state": "FP64 cp_o/cp_h/lam; rho=1000, alpha=0.0002; no early stop",
        },
        "limits_frozen_before_runtime": LIMITS,
        "requested_contact_counts": requested,
        "samples_per_nc": 2,
        "steps": args.steps,
        "total_qp_lanes": len(requested) * 2 * args.steps,
        "strict_passed": (
            len(reports) == len(requested)
            and all(report["strict_passed"] for report in reports)
        ),
        "first_divergence": first_divergence,
        "wall_seconds": wall_seconds,
        "ping_ms": pings,
        "aggregate_differences": {
            name: dataclasses.asdict(value) for name, value in aggregates.items()
        },
        "reports": reports,
        "checkpoint_npz": {
            "path": str(npz_path),
            "sha256": sha256(npz_path),
            "arrays": len(checkpoint_arrays),
            "checkpoints": [
                step for step in CHECKPOINTS if step < args.steps
            ],
        },
        "environment": {
            "host": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "clarabel": clarabel.__version__,
            "gpu": torch.cuda.get_device_name(device),
            "gpu_uuid": str(torch.cuda.get_device_properties(device).uuid),
            "cuda_visible_devices": __import__("os").environ.get(
                "CUDA_VISIBLE_DEVICES", "unset"
            ),
        },
        "static_gate": {
            "path": str(static_path),
            "sha256": sha256(static_path),
            "passed": static["passed"],
        },
    }
    report_path = args.output_dir / "trajectory_report.json"
    report_path.write_text(
        json.dumps(json_ready(result), indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "strict_passed": result["strict_passed"],
                "first_divergence": result["first_divergence"],
                "wall_seconds": wall_seconds,
                "report": str(report_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    if not result["strict_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
