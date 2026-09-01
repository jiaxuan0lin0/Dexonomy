#!/usr/bin/env python3
"""Two-real-lane, two-step NC16 B32 exact dynamic-cache gate.

The candidate trajectory owns one recurrent state per logical lane.  At each
step, fresh CPU Clarabel and H2 receive the candidate's exact same P/q.  Step 0
constructs and solves the persistent H2 cache.  Step 1 first updates/solves the
cache, then sends the bitwise-identical input through a fully fresh H2 build as
an independent control.  Running the control after the cached candidate keeps
throw-away allocation/finalizer pressure out of the candidate timing.

Only two distinct frozen real NC16 lanes are alternated to logical B32.  The
gate never reads or writes a template and never imports the cache into
production.  It preserves the original per-sample FP64 P/q reduction order,
production FP32 wrench/backward order, Clarabel IR, and all frozen thresholds.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import platform
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import scipy
import scipy.sparse
import torch


REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.accel_lab import h2_nc16_width_screen as width_base  # noqa: E402
from tools.accel_lab import h2_trajectory_gate as base  # noqa: E402


SANDBOX = REPO / "output/optimization/crane5_62438/cupiqp_sandbox"
BRIDGE = SANDBOX / "h2_runtime_bridge"
ALLOWED_OUTPUT_PARENT = REPO / "output/optimization/crane5_accel_lab"
SERVER = REPO / "tools/accel_lab/h2_nc16_dynamic_cache_sidecar.jl"
LAUNCHER = REPO / "tools/accel_lab/run_h2_nc16_dynamic_cache_gate.sh"
SYNC_AUDIT = REPO / "tools/accel_lab/h2_nc16_sync_width_static_audit.py"
WIDTH_REPORT = (
    ALLOWED_OUTPUT_PARENT / "h2_nc16_width_screen/runtime_r1/report.json"
)
REUSE_AUDIT = (
    ALLOWED_OUTPUT_PARENT
    / "h2_nc16_width_screen/reuse_static_audit_r1/reuse_static_audit.json"
)
FULL_R4 = (
    ALLOWED_OUTPUT_PARENT
    / "h2_full_grasp_gate/full_nc16_pair_s100_aligned_r4/report.json"
)
NC = 16
WIDTH = 32
STEPS = 2
UNIQUE_REAL_LANES = 2
SOLVE_CALLS = 3
CALL_SCHEDULE = (
    "cache_init_step0",
    "cache_update_step1",
    "fresh_control_step1",
)
REQUEST_IDS = (160320001, 160320002, 160320003)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--socket", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu-workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument(
        "--expected-uuid",
        default=os.environ.get("H2_DYNAMIC_CACHE_EXPECTED_UUID"),
    )
    parser.add_argument("--nvml-interval", type=float, default=0.02)
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument(
        "--cpu-oracle-smoke",
        action="store_true",
        help="exercise the exact three-call/two-step state machine at B2 on CPU",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(json_ready(value), indent=2, sort_keys=True) + "\n"
    )
    os.replace(temporary, path)


def output_boundary(path: Path) -> Path:
    path = path.resolve()
    allowed = ALLOWED_OUTPUT_PARENT.resolve()
    if path == allowed or allowed not in path.parents:
        raise ValueError(f"output must be a child of {allowed}: {path}")
    return path


def static_gate(cpu_workers: int, *, smoke: bool) -> dict[str, Any]:
    frozen = base.static_gate((NC,))
    lanes = frozen["records"][0]["lanes"]
    server_text = SERVER.read_text()
    width_report = json.loads(WIDTH_REPORT.read_text())
    reuse = json.loads(REUSE_AUDIT.read_text())
    full = json.loads(FULL_R4.read_text())
    source_indices = [index % UNIQUE_REAL_LANES for index in range(WIDTH)]
    required_server_fragments = (
        "const CACHE_NC = 16",
        "const CACHE_WIDTH = 32",
        "const CACHE_STEPS = 2",
        "const MAX_SOLVE_REQUESTS = 3",
        "pack_fresh_host_payload",
        "verify_cache_structure",
        "update_full_values!",
        "H2_DEVICE_IR.configure_ir!",
        "numeric_copy_exact_audit",
        "cache_object_ids",
        "fresh_control_step1",
        "thresholds_widened\" => false",
        "ir_disabled\" => false",
    )
    checks = {
        "frozen_nc16_static_passed": bool(frozen["passed"]),
        "exactly_two_distinct_real_lanes": (
            len(lanes) == 2
            and len({item["source_path"] for item in lanes}) == 2
            and len({item["source_sha256"] for item in lanes}) == 2
        ),
        "logical_width_is_32": WIDTH == 32 and len(source_indices) == 32,
        "two_recurrent_steps": STEPS == 2,
        "three_h2_solve_passes_declared": SOLVE_CALLS == 3,
        "cpu_workers_bounded": 1 <= cpu_workers <= 8,
        "server_contract_fragments_present": all(
            fragment in server_text for fragment in required_server_fragments
        ),
        "stock_clarabel_update_not_used": ".update(" not in server_text
        and "update_P!" not in server_text,
        "fresh_equilibration_not_reused": "pack_fresh_host_payload(solvers)"
        in server_text,
        "fresh_control_after_cached_candidate": (
            server_text.index(":cache_update_step1")
            < server_text.index(":fresh_control_step1")
        ),
        "width_screen_was_nc16_b32": any(
            int(record["width"]) == 32 for record in width_report["reports"]
        ),
        "reuse_static_audit_passed": bool(reuse["passed"]),
        "full_real_100step_contract_passed": bool(
            full["numerical_execution_contract"]["passed"]
        ),
        "full_real_gate_was_not_raw_exact": not bool(
            full["raw_complete_output_trees_exact"]
        ),
        "launcher_exists": LAUNCHER.is_file(),
        "sync_audit_exists": SYNC_AUDIT.is_file(),
    }
    return {
        "schema": "dexonomy-h2-nc16-dynamic-cache-static-v1",
        "passed": all(checks.values()),
        "checks": checks,
        "contact_count": NC,
        "logical_width": WIDTH,
        "unique_real_lanes": UNIQUE_REAL_LANES,
        "source_indices": source_indices,
        "recurrent_steps": STEPS,
        "h2_solve_passes": SOLVE_CALLS,
        "call_schedule": CALL_SCHEDULE,
        "independent_fresh_control_reason": (
            "Step 0 cache construction is itself the fully fresh H2 path. "
            "At step 1, a third solve pass is required to compare cached H2 "
            "with independent fresh H2 on bitwise-identical P/q. This adds no "
            "new real lane or recurrent step."
        ),
        "cpu_oracle_smoke_mode": smoke,
        "scope": {
            "included": (
                "two distinct frozen real NC16 lanes, alternated to B32, two "
                "fixed-plane recurrent ADMM steps, fresh Python CPU Clarabel, "
                "cache-init H2, exact numeric-update H2, and independent fresh "
                "H2 control on step 1"
            ),
            "excluded": (
                "changing mesh query, MuJoCo, template IO, production import, "
                "long trajectory, wider batches, IR removal, threshold changes"
            ),
        },
        "frozen_numerical_policy": {
            "ir_enabled": True,
            "thresholds": base.LIMITS,
            "per_sample_reduction_order_preserved": True,
            "candidate_state_is_advanced_only_by_cached_h2": True,
            "fresh_and_cached_step1_inputs_must_be_bitwise_identical": True,
            "cached_must_be_no_worse_than_fresh_without_tolerance_padding": True,
        },
        "sources": {
            "driver": sha256(Path(__file__).resolve()),
            "server": sha256(SERVER),
            "launcher": sha256(LAUNCHER) if LAUNCHER.is_file() else None,
            "sync_audit": sha256(SYNC_AUDIT) if SYNC_AUDIT.is_file() else None,
            "trajectory_gate": sha256(REPO / "tools/accel_lab/h2_trajectory_gate.py"),
            "width_report": sha256(WIDTH_REPORT),
            "reuse_audit": sha256(REUSE_AUDIT),
            "full_real_gate": sha256(FULL_R4),
            "frozen_sidecar": sha256(BRIDGE / "h2_sidecar_server.jl"),
            "backend": sha256(
                SANDBOX / "nc4_sparse_batch_kkt/SparseBatchKKTBackend.jl"
            ),
        },
        "frozen_nc16": frozen,
    }


def clone_states(states: list[base.State]) -> list[base.State]:
    return [base.clone_state(state) for state in states]


def prepare_branch(
    states: list[base.State],
    lanes: list[base.StaticLane],
    module: Any,
) -> list[dict[str, Any]]:
    return [
        base.prepare_problem(state, lane, module)
        for state, lane in zip(states, lanes, strict=True)
    ]


def residual_and_advance(
    state: base.State,
    lane: base.StaticLane,
    prepared: dict[str, Any],
    solution: np.ndarray,
) -> dict[str, Any]:
    """Literal base implementation with a CPU-safe synchronization guard."""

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
        position.grad += base.RHO * (position - state.cp_h - state.lam)
        position.grad -= torch.sum(
            position.grad * normal, dim=-1, keepdim=True
        ) * normal
        total_grad = position.grad.detach().clone()
        next_position = position - base.ALPHA * position.grad
        offset = next_position - state.plane_origin
        next_position -= torch.sum(offset * normal, dim=-1, keepdim=True) * normal
        distance = state.cp_h - next_position
        reset = torch.linalg.norm(state.lam, dim=-1, keepdim=True) > 2.0e-2
        next_lam = torch.where(reset, 0.0, state.lam + distance)
    next_state = base.State(
        cp_o=next_position.detach().clone(),
        cp_h=state.cp_h,
        lam=next_lam.detach().clone(),
        normal=state.normal,
        plane_origin=state.plane_origin,
    )
    if position.device.type == "cuda":
        torch.cuda.synchronize(position.device)
    return {
        "state": next_state,
        "wrench": wrench.detach().cpu().numpy(),
        "wrench_error": float(error.detach().cpu()),
        "position_gradient": position_qp_grad.cpu().numpy(),
        "normal_gradient": normal_qp_grad.cpu().numpy(),
        "total_position_gradient": total_grad.cpu().numpy(),
    }


def assert_branch_inputs_exact(
    prepared: dict[str, list[dict[str, Any]]], step: int
) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for name in ("P", "q", "grasp_np"):
        reference = [item[name] for item in prepared["cached"]]
        checks[name] = {}
        for branch in ("cpu", "fresh"):
            exact = all(
                np.asarray(left).dtype == np.asarray(right).dtype
                and np.asarray(left).shape == np.asarray(right).shape
                and np.array_equal(left, right)
                for left, right in zip(reference, [item[name] for item in prepared[branch]], strict=True)
            )
            checks[name][branch] = exact
    if not all(value for fields in checks.values() for value in fields.values()):
        raise RuntimeError(f"branch input construction diverged at step {step}: {checks}")
    return checks


def input_sha256(P: np.ndarray, q: np.ndarray, G: np.ndarray, h: np.ndarray) -> str:
    digest = hashlib.sha256()
    for value in (P, q, G, h):
        array = np.ascontiguousarray(value, dtype=np.float64)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def downstream_values(item: dict[str, Any]) -> dict[str, np.ndarray]:
    state = item["state"]
    return {
        "wrench": np.asarray(item["wrench"]),
        "position_gradient": np.asarray(item["position_gradient"]),
        "normal_gradient": np.asarray(item["normal_gradient"]),
        "total_position_gradient": np.asarray(item["total_position_gradient"]),
        "cp_o": state.cp_o.detach().cpu().numpy(),
        "cp_h": state.cp_h.detach().cpu().numpy(),
        "lam": state.lam.detach().cpu().numpy(),
    }


def compare_solution_branch(
    lane: base.StaticLane,
    cpu_prepared: dict[str, Any],
    candidate_prepared: dict[str, Any],
    cpu_solution: dict[str, Any],
    candidate_result: Any,
    index: int,
    cpu_downstream: dict[str, Any],
    candidate_downstream: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    return width_base.comparison_record(
        lane,
        cpu_prepared,
        candidate_prepared,
        cpu_solution,
        candidate_result,
        index,
        downstream_values(cpu_downstream),
        candidate_downstream,
    )


def compare_cached_to_fresh(
    cached_result: Any,
    fresh_result: Any,
    index: int,
    cached_downstream: dict[str, Any],
    fresh_downstream: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    cached_values = downstream_values(cached_downstream)
    fresh_values = downstream_values(fresh_downstream)
    comparisons = {
        "x": base.difference(fresh_result.x[index], cached_result.x[index]),
        "z": base.difference(fresh_result.z[index], cached_result.z[index]),
        **{
            name: base.difference(fresh_values[name], cached_values[name])
            for name in cached_values
        },
    }
    status_exact = bool(
        cached_result.solved[index] == fresh_result.solved[index]
        and cached_result.statuses[index] == fresh_result.statuses[index]
    )
    iterations_exact = bool(
        cached_result.iterations[index] == fresh_result.iterations[index]
    )
    passed, failed = base.lane_gate(
        comparisons, status_exact, iterations_exact
    )
    return {
        "logical_lane": index,
        "status_exact": status_exact,
        "iterations_exact": iterations_exact,
        "gate_passed": passed,
        "failed_gates": failed,
        "comparisons": comparisons,
    }, passed


def cached_no_worse_than_fresh(
    cpu_cached: dict[str, Any], cpu_fresh: dict[str, Any]
) -> dict[str, Any]:
    fields = (
        "x",
        "z",
        "wrench",
        "position_gradient",
        "normal_gradient",
        "total_position_gradient",
        "cp_o",
        "cp_h",
        "lam",
    )
    checks = {}
    for name in fields:
        cached = cpu_cached["comparisons"][name]
        fresh = cpu_fresh["comparisons"][name]
        checks[name] = {
            "cached_max_abs": float(cached["max_abs"]),
            "fresh_max_abs": float(fresh["max_abs"]),
            "cached_l2": float(cached["l2"]),
            "fresh_l2": float(fresh["l2"]),
            "max_abs_no_worse": bool(cached["max_abs"] <= fresh["max_abs"]),
            "l2_no_worse": bool(cached["l2"] <= fresh["l2"]),
        }
    passed = all(
        item["max_abs_no_worse"] and item["l2_no_worse"]
        for item in checks.values()
    )
    return {
        "passed_without_tolerance_padding": passed,
        "checks": checks,
    }


class CpuOracleSidecar:
    """No-GPU state-machine smoke; it adds no scientific performance sample."""

    def __init__(self):
        self.calls = 0

    def ping(self) -> float:
        return 0.0

    def solve(
        self,
        P: np.ndarray,
        q: np.ndarray,
        G: np.ndarray,
        h: np.ndarray,
        *,
        request_id: int | None = None,
    ) -> Any:
        del request_id
        self.calls += 1
        started = time.perf_counter_ns()
        G_sparse = scipy.sparse.csc_matrix(G)
        solutions = [
            base.cpu_solve(P[index], q[index], G_sparse, h)
            for index in range(P.shape[0])
        ]
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
        if not all(item["solved"] for item in solutions):
            raise RuntimeError("CPU-oracle fake sidecar failed a lane")
        from h2_sidecar_client import METRIC_NAMES

        metrics = {name: 0.0 for name in METRIC_NAMES}
        metrics["dynamic_batch_total_ms"] = elapsed_ms
        metrics["h2_solve_total_ms"] = elapsed_ms
        metrics["broker_effective_batch"] = float(P.shape[0])
        metrics["broker_request_count"] = 1.0
        return SimpleNamespace(
            solved=np.ones(P.shape[0], dtype=bool),
            iterations=np.asarray(
                [item["iterations"] for item in solutions], dtype=np.int32
            ),
            statuses=np.ones(P.shape[0], dtype=np.int32),
            x=np.stack([item["x"] for item in solutions]),
            z=np.stack([item["z"] for item in solutions]),
            metrics_ms=metrics,
            round_trip_ms=elapsed_ms,
            server_total_ms=elapsed_ms,
            ipc_client_overhead_ms=0.0,
        )


def read_server_audits(output: Path) -> list[dict[str, Any]]:
    records = []
    for index, mode in enumerate(CALL_SCHEDULE, start=1):
        path = output / f"server_call_{index}_{mode}.json"
        if not path.is_file():
            raise RuntimeError(f"missing server audit: {path}")
        record = json.loads(path.read_text())
        records.append({"path": str(path), "sha256": sha256(path), "record": record})
    return records


def run_gate(
    *,
    output: Path,
    device: torch.device,
    cpu_workers: int,
    client: Any,
    fake_cpu_oracle: bool,
    expected_uuid: str | None,
    nvml_interval: float,
) -> dict[str, Any]:
    lanes, G, h = base.load_lanes(NC, device)
    logical_lanes = [lanes[index % 2] for index in range(WIDTH if not fake_cpu_oracle else 2)]
    logical_width = len(logical_lanes)
    candidate_states = [
        base.clone_state(lane.initial) for lane in logical_lanes
    ]
    G_sparse = scipy.sparse.csc_matrix(G)
    module = base.ReferenceGraspMatrixModule().to(device)
    sampler = None
    if not fake_cpu_oracle:
        if expected_uuid is None:
            raise RuntimeError("expected UUID required")
        sampler = width_base.NvmlSampler(expected_uuid, nvml_interval)
        sampler.start()

    steps: list[dict[str, Any]] = []
    call_records: list[dict[str, Any]] = []
    all_cpu_cached_strict = True
    all_cpu_fresh_strict = True
    all_cached_fresh_strict = True
    all_no_worse = True
    first_failure = None
    request_cursor = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=cpu_workers) as pool:
        list(pool.map(lambda value: value, range(cpu_workers)))
        for step in range(STEPS):
            branch_states = {
                name: clone_states(candidate_states)
                for name in ("cpu", "cached", "fresh")
            }
            prepared = {
                name: prepare_branch(branch_states[name], logical_lanes, module)
                for name in branch_states
            }
            input_exact = assert_branch_inputs_exact(prepared, step)
            cpu_solutions, cpu_wall_ms = width_base.fresh_cpu_batch(
                prepared["cpu"], G_sparse, h, pool
            )
            P = np.stack([item["P"] for item in prepared["cached"]])
            q = np.stack([item["q"] for item in prepared["cached"]])
            payload_hash = input_sha256(P, q, G, h)

            request_id = REQUEST_IDS[request_cursor]
            cached_result = client.solve(P, q, G, h, request_id=request_id)
            call_records.append(
                {
                    "schedule_index": request_cursor,
                    "mode": CALL_SCHEDULE[request_cursor],
                    "request_id": request_id,
                    "step": step,
                    "input_sha256": payload_hash,
                    "round_trip_ms": float(cached_result.round_trip_ms),
                    "server_metrics": dict(cached_result.metrics_ms),
                }
            )
            request_cursor += 1
            if step == 0:
                fresh_result = cached_result
                fresh_control_kind = "cache init is the fully fresh H2 path"
            else:
                request_id = REQUEST_IDS[request_cursor]
                fresh_result = client.solve(P, q, G, h, request_id=request_id)
                fresh_hash = input_sha256(P, q, G, h)
                call_records.append(
                    {
                        "schedule_index": request_cursor,
                        "mode": CALL_SCHEDULE[request_cursor],
                        "request_id": request_id,
                        "step": step,
                        "input_sha256": fresh_hash,
                        "round_trip_ms": float(fresh_result.round_trip_ms),
                        "server_metrics": dict(fresh_result.metrics_ms),
                    }
                )
                request_cursor += 1
                if fresh_hash != payload_hash:
                    raise RuntimeError("fresh/cache step1 wire inputs differ")
                fresh_control_kind = "independent fully fresh H2 build"

            downstream = {
                "cpu": [
                    residual_and_advance(state, lane, item, solution["x"])
                    for state, lane, item, solution in zip(
                        branch_states["cpu"],
                        logical_lanes,
                        prepared["cpu"],
                        cpu_solutions,
                        strict=True,
                    )
                ],
                "cached": [
                    residual_and_advance(
                        state, lane, item, cached_result.x[index]
                    )
                    for index, (state, lane, item) in enumerate(
                        zip(
                            branch_states["cached"],
                            logical_lanes,
                            prepared["cached"],
                            strict=True,
                        )
                    )
                ],
                "fresh": [
                    residual_and_advance(
                        state, lane, item, fresh_result.x[index]
                    )
                    for index, (state, lane, item) in enumerate(
                        zip(
                            branch_states["fresh"],
                            logical_lanes,
                            prepared["fresh"],
                            strict=True,
                        )
                    )
                ],
            }

            lane_records = []
            for index, lane in enumerate(logical_lanes):
                cpu_cached, cpu_cached_pass = compare_solution_branch(
                    lane,
                    prepared["cpu"][index],
                    prepared["cached"][index],
                    cpu_solutions[index],
                    cached_result,
                    index,
                    downstream["cpu"][index],
                    downstream["cached"][index],
                )
                cpu_fresh, cpu_fresh_pass = compare_solution_branch(
                    lane,
                    prepared["cpu"][index],
                    prepared["fresh"][index],
                    cpu_solutions[index],
                    fresh_result,
                    index,
                    downstream["cpu"][index],
                    downstream["fresh"][index],
                )
                cached_fresh, cached_fresh_pass = compare_cached_to_fresh(
                    cached_result,
                    fresh_result,
                    index,
                    downstream["cached"][index],
                    downstream["fresh"][index],
                )
                no_worse = cached_no_worse_than_fresh(cpu_cached, cpu_fresh)
                passed = (
                    cpu_cached_pass
                    and cpu_fresh_pass
                    and cached_fresh_pass
                    and no_worse["passed_without_tolerance_padding"]
                )
                record = {
                    "logical_lane": index,
                    "source_lane": int(lane.lane),
                    "source_path": str(lane.source_path),
                    "cpu_vs_cached": cpu_cached,
                    "cpu_vs_fresh": cpu_fresh,
                    "cached_vs_fresh": cached_fresh,
                    "cached_no_worse_than_fresh": no_worse,
                    "complete_gate_passed": passed,
                }
                lane_records.append(record)
                all_cpu_cached_strict &= cpu_cached_pass
                all_cpu_fresh_strict &= cpu_fresh_pass
                all_cached_fresh_strict &= cached_fresh_pass
                all_no_worse &= no_worse["passed_without_tolerance_padding"]
                if not passed and first_failure is None:
                    first_failure = {
                        "step": step,
                        "logical_lane": index,
                        "source_lane": int(lane.lane),
                        "cpu_vs_cached_failed": cpu_cached["failed_gates"],
                        "cpu_vs_fresh_failed": cpu_fresh["failed_gates"],
                        "cached_vs_fresh_failed": cached_fresh["failed_gates"],
                        "cached_no_worse": no_worse[
                            "passed_without_tolerance_padding"
                        ],
                    }
            steps.append(
                {
                    "step": step,
                    "input_exact": input_exact,
                    "wire_input_sha256": payload_hash,
                    "cpu_parallel_batch_wall_ms": cpu_wall_ms,
                    "fresh_control_kind": fresh_control_kind,
                    "cached_round_trip_ms": float(cached_result.round_trip_ms),
                    "fresh_round_trip_ms": float(fresh_result.round_trip_ms),
                    "lane_records": lane_records,
                    "duplicate_consistency": {
                        "cached_x": width_base.duplicate_consistency(
                            [row for row in cached_result.x],
                            [index % 2 for index in range(logical_width)],
                        ),
                        "fresh_x": width_base.duplicate_consistency(
                            [row for row in fresh_result.x],
                            [index % 2 for index in range(logical_width)],
                        ),
                    },
                }
            )
            candidate_states = [item["state"] for item in downstream["cached"]]
            print(
                f"dynamic-cache step={step} width={logical_width} "
                f"cached_strict={all(item['cpu_vs_cached']['gate_passed'] for item in lane_records)} "
                f"cached_roundtrip_ms={cached_result.round_trip_ms:.3f}",
                flush=True,
            )

    if request_cursor != SOLVE_CALLS:
        raise RuntimeError(f"expected {SOLVE_CALLS} solve calls, got {request_cursor}")
    telemetry = sampler.finish() if sampler is not None else None
    server_audits = [] if fake_cpu_oracle else read_server_audits(output)
    if server_audits:
        cache_step1_hash = server_audits[1]["record"]["request_input_sha256"]
        fresh_step1_hash = server_audits[2]["record"]["request_input_sha256"]
        if cache_step1_hash != fresh_step1_hash:
            raise RuntimeError("server reports different step1 control payload")
    server_cache_gate = (
        fake_cpu_oracle
        if not server_audits
        else (
            all(
                record["record"].get("cache_identity_stable", False)
                for record in server_audits
            )
            and bool(
                server_audits[1]["record"]["structure_audit"].get(
                    "passed", False
                )
            )
            and bool(
                server_audits[1]["record"]["numeric_copy_audit"].get(
                    "passed", False
                )
            )
        )
    )
    return {
        "schema": "dexonomy-h2-nc16-dynamic-cache-gate-v1",
        "cpu_oracle_smoke": fake_cpu_oracle,
        "scientific_gpu_sample": not fake_cpu_oracle,
        "contact_count": NC,
        "logical_width": logical_width,
        "runtime_real_unique_lanes": UNIQUE_REAL_LANES,
        "recurrent_steps": STEPS,
        "h2_solve_passes": request_cursor,
        "call_schedule": CALL_SCHEDULE,
        "call_records": call_records,
        "steps": steps,
        "server_audits": server_audits,
        "gpu_telemetry": telemetry,
        "gates": {
            "cpu_vs_cached_strict": all_cpu_cached_strict,
            "cpu_vs_fresh_strict": all_cpu_fresh_strict,
            "cached_vs_fresh_strict": all_cached_fresh_strict,
            "cached_no_worse_than_fresh_without_padding": all_no_worse,
            "server_structure_and_numeric_copy": server_cache_gate,
            "overall": (
                all_cpu_cached_strict
                and all_cpu_fresh_strict
                and all_cached_fresh_strict
                and all_no_worse
                and server_cache_gate
            ),
        },
        "first_failure": first_failure,
        "automatic_long_run": False,
        "automatic_width_expansion": False,
        "ir_disabled": False,
        "thresholds_widened": False,
    }


def runtime_environment(
    device: torch.device, expected_uuid: str | None, *, fake: bool
) -> dict[str, Any]:
    if fake:
        if device.type != "cpu":
            raise RuntimeError("CPU oracle smoke requires --device cpu")
        return {
            "host": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "device": "cpu",
            "fake_sidecar": True,
        }
    if expected_uuid is None:
        raise RuntimeError("expected UUID required")
    return width_base.runtime_environment(device, expected_uuid)


def main() -> None:
    args = arguments()
    output = output_boundary(args.output_dir)
    existing = set(output.iterdir()) if output.exists() else set()
    allowed_existing = {output / "sidecar.log"} if not args.static_only else set()
    unexpected = existing - allowed_existing
    if unexpected:
        raise SystemExit(
            "refusing output directory with existing results: "
            + repr(sorted(str(path) for path in unexpected))
        )
    output.mkdir(parents=True, exist_ok=True)
    static = static_gate(args.cpu_workers, smoke=args.cpu_oracle_smoke)
    write_json_atomic(output / "static_gate.json", static)
    print(
        json.dumps(
            {
                "static_passed": static["passed"],
                "path": str(output / "static_gate.json"),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if not static["passed"]:
        raise SystemExit("dynamic-cache static gate failed")
    if args.static_only:
        return
    if not 1 <= args.cpu_workers <= 8:
        raise SystemExit("--cpu-workers must be in [1,8]")
    allocated_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "0"))
    if allocated_cpus and args.cpu_workers > allocated_cpus:
        raise SystemExit("cpu workers exceed Slurm allocation")

    fake = bool(args.cpu_oracle_smoke)
    if fake:
        if args.socket is not None:
            raise SystemExit("CPU oracle smoke must not receive --socket")
        device = torch.device("cpu")
        client: Any = CpuOracleSidecar()
    else:
        if args.socket is None:
            raise SystemExit("--socket is required for GPU gate")
        if not args.expected_uuid:
            raise SystemExit("--expected-uuid is required for GPU gate")
        from h2_sidecar_client import H2SidecarClient

        device = torch.device(args.device)
        client = H2SidecarClient(args.socket, timeout_s=args.timeout)
        ping_ms = [client.ping() for _ in range(2)]
        write_json_atomic(output / "ping.json", {"ping_ms": ping_ms})

    environment = runtime_environment(device, args.expected_uuid, fake=fake)
    report = run_gate(
        output=output,
        device=device,
        cpu_workers=args.cpu_workers,
        client=client,
        fake_cpu_oracle=fake,
        expected_uuid=args.expected_uuid,
        nvml_interval=args.nvml_interval,
    )
    result = {
        "schema": "dexonomy-h2-nc16-dynamic-cache-run-v1",
        "environment": environment,
        "static_gate": {
            "path": str(output / "static_gate.json"),
            "sha256": sha256(output / "static_gate.json"),
            "passed": static["passed"],
        },
        "report": report,
    }
    write_json_atomic(output / "report.json", result)
    print(
        json.dumps(
            {
                "report": str(output / "report.json"),
                "overall": report["gates"]["overall"],
                "first_failure": report["first_failure"],
                "automatic_long_run": False,
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    if not report["gates"]["overall"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
