#!/usr/bin/env python3
"""Lab-only static/CPU gate for an exact per-lane Sharpa event pipeline.

The proposed runtime topology is deliberately *not* a B-batched numerical
kernel.  Four independent scalar lanes keep their original operation and
reduction order, but own distinct CUDA streams, CUDA-Graph static buffers,
and Warp query scratch.  CPU Clarabel and MuJoCo work from one lane may then
overlap GPU islands from another lane.

This file currently supplies the pre-GPU admission gate:

* a source/evidence audit for the ownership and baseline contracts;
* a two-lane alias model that fails closed on any shared mutable owner;
* a four-lane, five-step discrete-event fixture with every required raw-byte
  boundary;
* lane-local transactional rollback after an injected Clarabel failure; and
* the future A/B/A performance decision (current p15 MPS / candidate / current
  p15 MPS), including the mandatory 1.08 threshold.

No command in this module imports torch, Warp, MuJoCo, or Clarabel.  It never
opens CUDA, starts Slurm, or writes a production/template path.  A real GPU
executor must implement the emitted contract and pass this admission report
before it is allowed to run.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    from tools.accel_lab import grasp_lane_pipeline_model as lane_model
except ModuleNotFoundError as exc:
    # ``python tools/accel_lab/grasp_event_pipeline_gate.py`` places only the
    # script directory on sys.path.  Keep the fresh login-shell launcher
    # usable without installing Dexonomy as a package, but never mask a real
    # nested import failure.
    if exc.name != "tools":
        raise
    import grasp_lane_pipeline_model as lane_model


REPO_ROOT = Path(__file__).resolve().parents[2]
SAFE_OUTPUT_PARENT = (
    REPO_ROOT / "output/optimization/crane5_accel_lab/grasp_event_pipeline"
)
P15_REPORT = (
    REPO_ROOT
    / "output/optimization/crane5_62438/cupiqp_sandbox/"
    "b2_thread_parallel/scene330_p15_nc12_r1/report.json"
)
CLARABEL_SWEEP = (
    REPO_ROOT
    / "output/optimization/crane5_62438/cupiqp_sandbox/"
    "clarabel_direct_sweep/clarabel_b32_final_aggregate.json"
)
MUJOCO_NSTEP_REPORT = (
    REPO_ROOT
    / "output/optimization/crane5_accel_lab/mujoco_nstep_exact/"
    "real_nc16_outer100_timing300_r4/report.json"
)
MUJOCO_FULL_REPORT = (
    REPO_ROOT
    / "output/optimization/crane5_accel_lab/mujoco_transform_full_grasp/"
    "runtime_r1/report.json"
)

ALIAS_LANES = 2
PIPELINE_LANES = 4
ADMM_STEPS = 5
CPU_TOKENS = 4
GPU_SLOTS = 1
PERFORMANCE_SEQUENCE = ("current_mps_before", "event_pipeline", "current_mps_after")
MINIMUM_SPEEDUP = 1.08
FAULT = {"lane": 1, "step": 2, "stage": "fresh_clarabel"}

STAGES = (
    lane_model.Stage("warp_projection", "gpu", 0.20),
    lane_model.Stage("qp_preprocess_d2h", "gpu", 0.15),
    lane_model.Stage("fresh_clarabel", "cpu", 2.80),
    lane_model.Stage("residual_backward", "gpu", 0.35),
    lane_model.Stage("warp_object_commit", "gpu", 0.25),
    lane_model.Stage("sharpa_mujoco", "cpu", 3.00),
    lane_model.Stage("dual_update", "gpu", 0.40),
)

# Every field is a raw dtype/shape/C-order-byte equality gate at every ADMM
# step.  Runtime is not allowed to substitute norms/tolerances for these.
RAW_BOUNDARY_FIELDS = {
    "qp_preprocess_d2h": ("grasp_matrix",),
    "fresh_clarabel": ("clarabel_x",),
    "residual_backward": (
        "residual",
        "position_gradient",
        "normal_gradient",
    ),
    "warp_object_commit": ("cp_o",),
    "sharpa_mujoco": (
        "cp_h",
        "mujoco_qpos",
        "mujoco_contact",
    ),
    "dual_update": ("cp_o", "cp_h", "lam"),
}

MUTABLE_OWNER_FIELDS = (
    "cuda_stream",
    "graph_owner",
    "graph_static_input",
    "graph_static_output",
    "warp_query",
    "warp_out_points",
    "warp_out_distances",
    "warp_out_faces",
    "warp_out_barycentric",
)


class GateError(RuntimeError):
    """The lab fixture or future runtime contract is unsafe."""


class InjectedLaneFailure(RuntimeError):
    """One-shot CPU fixture fault used to prove lane-local rollback."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise GateError(f"expected JSON object: {path}")
    return value


def _write_json_fresh(path: Path, value: Any) -> None:
    if path.exists() or path.is_symlink():
        raise GateError(f"refusing to overwrite existing path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def validate_fresh_lab_root(path: Path) -> Path:
    resolved = path.resolve()
    allowed = SAFE_OUTPUT_PARENT.resolve()
    if resolved == allowed or allowed not in resolved.parents:
        raise GateError(f"artifact root must be a fresh child of {allowed}")
    if path.exists() or path.is_symlink():
        raise GateError(f"refusing to reuse artifact root: {path}")
    return resolved


def _raw_leaf(value: bytes) -> dict[str, Any]:
    if not isinstance(value, bytes):
        raise GateError(f"CPU fixture raw leaf must be bytes, got {type(value)!r}")
    return {
        "kind": "bytes-fixture",
        "dtype": "uint8",
        "shape": [len(value)],
        "nbytes": len(value),
        "sha256": _sha256_bytes(value),
    }


class TraceBook:
    """Transactional per-lane/per-step raw boundary trace."""

    def __init__(self) -> None:
        self._rows: dict[tuple[int, int, str], dict[str, dict[str, Any]]] = {}

    def add(self, lane: int, step: int, phase: str, **fields: bytes) -> None:
        required = RAW_BOUNDARY_FIELDS.get(phase)
        if required is None:
            return
        if tuple(sorted(fields)) != tuple(sorted(required)):
            raise GateError(
                f"{phase} fields {sorted(fields)} != required {sorted(required)}"
            )
        key = (int(lane), int(step), phase)
        if key in self._rows:
            raise GateError(f"duplicate trace row: {key}")
        self._rows[key] = {
            name: _raw_leaf(fields[name]) for name in sorted(fields)
        }

    def merge(self, other: "TraceBook") -> None:
        overlap = set(self._rows).intersection(other._rows)
        if overlap:
            raise GateError(f"trace transaction overlaps committed rows: {overlap}")
        self._rows.update(other._rows)

    def payload(self) -> list[dict[str, Any]]:
        return [
            {
                "lane": lane,
                "step": step,
                "phase": phase,
                "fields": self._rows[(lane, step, phase)],
            }
            for lane, step, phase in sorted(self._rows)
        ]

    def row_count(self) -> int:
        return len(self._rows)


@dataclass(frozen=True)
class LaneOwnership:
    lane: int
    immutable_mesh: str
    cuda_stream: str
    graph_owner: str
    graph_static_input: str
    graph_static_output: str
    warp_query: str
    warp_out_points: str
    warp_out_distances: str
    warp_out_faces: str
    warp_out_barycentric: str


def make_ownership(lane_count: int, *, alias_field: str | None = None) -> tuple[LaneOwnership, ...]:
    owners = []
    for lane in range(lane_count):
        fields = {
            name: f"{name}:lane{lane}" for name in MUTABLE_OWNER_FIELDS
        }
        if alias_field is not None and lane == lane_count - 1:
            if alias_field not in fields:
                raise GateError(f"unknown alias field: {alias_field}")
            fields[alias_field] = f"{alias_field}:lane0"
        owners.append(
            LaneOwnership(
                lane=lane,
                # Sharing the immutable BVH/mesh is permitted.  Only query
                # outputs and graph buffers must be lane-private.
                immutable_mesh="shared-read-only-mesh",
                **fields,
            )
        )
    return tuple(owners)


def validate_ownership(owners: Sequence[LaneOwnership]) -> dict[str, Any]:
    if len(owners) < ALIAS_LANES:
        raise GateError("ownership gate requires at least two lanes")
    if tuple(owner.lane for owner in owners) != tuple(range(len(owners))):
        raise GateError("lane ordinals are not canonical")
    checks: dict[str, bool] = {}
    aliases: dict[str, list[str]] = {}
    for field in MUTABLE_OWNER_FIELDS:
        values = [str(getattr(owner, field)) for owner in owners]
        unique = len(values) == len(set(values))
        checks[f"{field}_pairwise_distinct"] = unique
        if not unique:
            aliases[field] = values
    checks["immutable_mesh_may_be_shared"] = (
        len({owner.immutable_mesh for owner in owners}) == 1
    )
    passed = all(checks.values())
    if aliases:
        raise GateError(f"mutable cross-lane aliases: {aliases}")
    return {
        "lane_count": len(owners),
        "checks": checks,
        "passed": passed,
        "owners": [owner.__dict__ for owner in owners],
    }


def _derive(*parts: bytes | str | int, size: int = 64) -> bytes:
    digest = hashlib.sha256()
    for part in parts:
        if isinstance(part, bytes):
            value = part
        else:
            value = str(part).encode("utf-8")
        digest.update(len(value).to_bytes(8, "little"))
        digest.update(value)
    seed = digest.digest()
    return (seed * ((size + len(seed) - 1) // len(seed)))[:size]


@dataclass(frozen=True)
class LaneState:
    lane: int
    committed_steps: int
    cp_o: bytes
    cp_h: bytes
    lam: bytes
    mujoco_qpos: bytes
    mujoco_contact: bytes


def initial_state(lane: int) -> LaneState:
    return LaneState(
        lane=lane,
        committed_steps=0,
        cp_o=_derive("cp_o", lane),
        cp_h=_derive("cp_h", lane),
        lam=bytes(64),
        mujoco_qpos=_derive("qpos", lane),
        mujoco_contact=_derive("contact", lane),
    )


@dataclass
class StepTransaction:
    lane: int
    step: int
    snapshot: LaneState
    working: LaneState
    trace: TraceBook
    projected: bytes | None = None
    normal: bytes | None = None
    grasp_matrix: bytes | None = None
    clarabel_x: bytes | None = None


def begin_transaction(state: LaneState, step: int) -> StepTransaction:
    if state.committed_steps != step:
        raise GateError(
            f"lane {state.lane} expected step {state.committed_steps}, got {step}"
        )
    return StepTransaction(state.lane, step, state, state, TraceBook())


def transition(transaction: StepTransaction, stage: str) -> None:
    lane = transaction.lane
    step = transaction.step
    state = transaction.working
    if stage == "warp_projection":
        transaction.projected = _derive(state.cp_o, state.cp_h, state.lam, lane, step, "projected")
        transaction.normal = _derive(state.cp_o, lane, step, "normal")
    elif stage == "qp_preprocess_d2h":
        if transaction.projected is None or transaction.normal is None:
            raise GateError("QP preprocess ran before projection")
        transaction.grasp_matrix = _derive(
            transaction.projected, transaction.normal, lane, step, "grasp", size=192
        )
        transaction.trace.add(
            lane,
            step,
            stage,
            grasp_matrix=transaction.grasp_matrix,
        )
    elif stage == "fresh_clarabel":
        if transaction.grasp_matrix is None:
            raise GateError("Clarabel ran before grasp matrix")
        transaction.clarabel_x = _derive(
            transaction.grasp_matrix, lane, step, "fresh-clarabel-x", size=96
        )
        transaction.trace.add(
            lane,
            step,
            stage,
            clarabel_x=transaction.clarabel_x,
        )
    elif stage == "residual_backward":
        if transaction.clarabel_x is None:
            raise GateError("backward ran before Clarabel")
        residual = _derive(transaction.grasp_matrix or b"", transaction.clarabel_x, "residual")
        position_gradient = _derive(residual, transaction.projected or b"", "position-gradient")
        normal_gradient = _derive(residual, transaction.normal or b"", "normal-gradient")
        transaction.trace.add(
            lane,
            step,
            stage,
            residual=residual,
            position_gradient=position_gradient,
            normal_gradient=normal_gradient,
        )
    elif stage == "warp_object_commit":
        next_cp_o = _derive(
            state.cp_o,
            transaction.projected or b"",
            transaction.clarabel_x or b"",
            "object-commit",
        )
        transaction.working = replace(state, cp_o=next_cp_o)
        transaction.trace.add(lane, step, stage, cp_o=next_cp_o)
    elif stage == "sharpa_mujoco":
        qpos = _derive(state.mujoco_qpos, state.cp_o, lane, step, "mujoco-qpos")
        contact = _derive(
            state.mujoco_contact, state.cp_o, qpos, lane, step, "mujoco-contact", size=128
        )
        cp_h = _derive(state.cp_h, qpos, contact, lane, step, "cp-h")
        transaction.working = replace(
            state,
            cp_h=cp_h,
            mujoco_qpos=qpos,
            mujoco_contact=contact,
        )
        transaction.trace.add(
            lane,
            step,
            stage,
            cp_h=cp_h,
            mujoco_qpos=qpos,
            mujoco_contact=contact,
        )
    elif stage == "dual_update":
        lam = _derive(state.lam, state.cp_h, state.cp_o, lane, step, "lam")
        transaction.working = replace(
            state,
            committed_steps=step + 1,
            lam=lam,
        )
        transaction.trace.add(
            lane,
            step,
            stage,
            cp_o=state.cp_o,
            cp_h=state.cp_h,
            lam=lam,
        )
    else:
        raise GateError(f"unknown event stage: {stage}")


def commit(transaction: StepTransaction, trace: TraceBook) -> LaneState:
    if transaction.working.committed_steps != transaction.step + 1:
        raise GateError("transaction committed before dual update")
    trace.merge(transaction.trace)
    return transaction.working


def _execute_full_step(state: LaneState, step: int, trace: TraceBook) -> LaneState:
    transaction = begin_transaction(state, step)
    for stage in STAGES:
        transition(transaction, stage.name)
    return commit(transaction, trace)


def run_scalar_fixture(
    *, lane_count: int = PIPELINE_LANES, step_count: int = ADMM_STEPS
) -> tuple[tuple[LaneState, ...], TraceBook]:
    trace = TraceBook()
    states = [initial_state(lane) for lane in range(lane_count)]
    # A scalar oracle may choose any cross-lane order.  Each lane's original
    # operation order is the numerical contract.
    for lane in range(lane_count):
        for step in range(step_count):
            states[lane] = _execute_full_step(states[lane], step, trace)
    return tuple(states), trace


def run_event_fixture(
    *,
    lane_count: int = PIPELINE_LANES,
    step_count: int = ADMM_STEPS,
    inject_fault: bool = False,
) -> tuple[tuple[LaneState, ...], TraceBook, dict[str, Any]]:
    schedule = lane_model.simulate(
        STAGES,
        lane_count=lane_count,
        step_count=step_count,
        cpu_workers=CPU_TOKENS,
        gpu_slots=GPU_SLOTS,
    )
    states = [initial_state(lane) for lane in range(lane_count)]
    transactions: dict[tuple[int, int], StepTransaction] = {}
    committed_trace = TraceBook()
    skipped_after_fallback: set[tuple[int, int]] = set()
    fault_used = False
    lane_fallback_counts = [0 for _ in range(lane_count)]

    for interval in sorted(
        schedule.intervals,
        key=lambda item: (
            item.start_ms,
            item.task.lane,
            item.task.step,
            item.task.stage_index,
        ),
    ):
        lane = interval.task.lane
        step = interval.task.step
        key = (lane, step)
        if key in skipped_after_fallback:
            continue
        transaction = transactions.get(key)
        if transaction is None:
            transaction = begin_transaction(states[lane], step)
            transactions[key] = transaction
        stage = interval.stage.name
        if (
            inject_fault
            and not fault_used
            and lane == FAULT["lane"]
            and step == FAULT["step"]
            and stage == FAULT["stage"]
        ):
            fault_used = True
            # No partial trace/state is published.  Restore the exact step
            # snapshot and run only this lane through its scalar transaction.
            fallback_trace = TraceBook()
            states[lane] = _execute_full_step(
                transaction.snapshot, step, fallback_trace
            )
            committed_trace.merge(fallback_trace)
            lane_fallback_counts[lane] += 1
            skipped_after_fallback.add(key)
            transactions.pop(key, None)
            continue
        transition(transaction, stage)
        if stage == STAGES[-1].name:
            states[lane] = commit(transaction, committed_trace)
            transactions.pop(key)

    if transactions:
        raise GateError(f"uncommitted event transactions: {sorted(transactions)}")
    if any(state.committed_steps != step_count for state in states):
        raise GateError("an event lane did not finish every step")
    diagnostics = {
        "makespan_ms": schedule.makespan_ms,
        "samples_per_second": schedule.samples_per_second,
        "fault_requested": bool(inject_fault),
        "fault_used": fault_used,
        "fault": dict(FAULT) if inject_fault else None,
        "lane_fallback_counts": lane_fallback_counts,
        "other_lanes_unaffected": (
            lane_fallback_counts[FAULT["lane"]] == (1 if inject_fault else 0)
            and sum(lane_fallback_counts) == (1 if inject_fault else 0)
        ),
    }
    return tuple(states), committed_trace, diagnostics


def raw_fixture_equal(
    reference_states: Sequence[LaneState],
    reference_trace: TraceBook,
    candidate_states: Sequence[LaneState],
    candidate_trace: TraceBook,
) -> bool:
    return bool(
        tuple(reference_states) == tuple(candidate_states)
        and reference_trace.payload() == candidate_trace.payload()
    )


def performance_decision(
    *,
    current_mps_before_seconds: float,
    event_pipeline_seconds: float,
    current_mps_after_seconds: float,
    raw_exact: bool,
    fast_path_exercised: bool,
) -> dict[str, Any]:
    walls = (
        float(current_mps_before_seconds),
        float(event_pipeline_seconds),
        float(current_mps_after_seconds),
    )
    if any(not math.isfinite(value) or value <= 0 for value in walls):
        raise GateError(f"invalid A/B/A wall values: {walls}")
    conservative_speedup = min(walls[0], walls[2]) / walls[1]
    passed = bool(
        raw_exact
        and fast_path_exercised
        and conservative_speedup >= MINIMUM_SPEEDUP
    )
    return {
        "sequence": list(PERFORMANCE_SEQUENCE),
        "walls_seconds": {
            "current_mps_before": walls[0],
            "event_pipeline": walls[1],
            "current_mps_after": walls[2],
        },
        "comparison_uses_faster_current_mps_bracket": True,
        "conservative_speedup": conservative_speedup,
        "minimum_speedup": MINIMUM_SPEEDUP,
        "raw_exact": bool(raw_exact),
        "fast_path_exercised": bool(fast_path_exercised),
        "passed": passed,
        "stop_without_100_steps": not passed,
    }


def _contains_all(path: Path, fragments: Iterable[str]) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    missing = [fragment for fragment in fragments if fragment not in text]
    return {
        "path": str(path),
        "sha256": _sha256_file(path),
        "missing_fragments": missing,
        "passed": not missing,
    }


def source_audit() -> dict[str, Any]:
    sources = {
        "grasp": (
            REPO_ROOT / "dexonomy/op/gen_grasp_admm.py",
            (
                "def _run_scene_local_gpu_pools(",
                "pool_factory(processes=process_per_gpu)",
                "def _begin_batch2_object_step(",
                "def _advance_batch2_hand_dual(",
                "cp.detach().cpu().numpy()",
                "sim_env.step_sim(state.grasp_cfg.substep)",
            ),
        ),
        "qp_single": (
            REPO_ROOT / "dexonomy/qp/qp_single.py",
            (
                "def _solve_qp_clarabel_fresh(",
                "solver = clarabel.DefaultSolver(",
                "grasp_matrix_np = grasp_matrix.detach().cpu().numpy()",
                "solution = torch.from_numpy(solution_np.reshape(-1, 6)).to(",
            ),
        ),
        "graph": (
            REPO_ROOT / "dexonomy/qp/qp_cuda_graph_exact.py",
            (
                "sequential within one ADMM sample/worker",
                "_PROCESS_GLUE_CACHE",
                "Return one sequential graph owner",
            ),
        ),
        "warp": (
            REPO_ROOT / "dexonomy/util/warp_util.py",
            (
                "self.out_points = torch.empty",
                "self.out_distances = torch.empty",
                "self.out_faces = torch.empty",
                "self.out_barycentric = torch.empty",
                "stream=wp.stream_from_torch(points.device)",
            ),
        ),
    }
    reports = {
        name: _contains_all(path, fragments)
        for name, (path, fragments) in sources.items()
    }
    return {
        "sources": reports,
        "passed": all(item["passed"] for item in reports.values()),
        "interpretation": {
            "baseline": (
                "same four inputs, four CPU tokens and current one-Pool-per-GPU "
                "MPS semantics; never a scalar one-lane timing baseline"
            ),
            "graph": (
                "the process cache is explicitly sequential, so a runtime lane "
                "must receive its own ExactCudaGraphQPGlue/static graph pair"
            ),
            "warp": (
                "the mesh may be immutable/shared, but every listed output tensor "
                "and query wrapper is lane-owned; current Torch stream is honored"
            ),
        },
    }


def repeated_cpu_work_audit() -> dict[str, Any]:
    report = _load_json(P15_REPORT)
    baseline = report["baseline"]
    metrics = baseline["runtime_metrics"]
    counts = metrics["counts"]
    timings = metrics["timings_seconds"]
    inputs = int(report["input_count"])
    qp_calls = int(counts["qp_call_count"])
    child_cpu_seconds = float(baseline["child_cpu_seconds"])
    wall_seconds = float(baseline["wall_seconds"])
    cpus = int(report["execution"]["allocated_cpu_count"])

    cold_setup_names = (
        "input_load_seconds",
        "scene_config_seconds",
        "mujoco_init_reset_seconds",
        "mesh_query_init_seconds",
        "hand_projection_init_seconds",
        "qp_init_seconds",
    )
    cold_setup_worker_seconds = sum(float(timings[name]) for name in cold_setup_names)
    direct = _load_json(CLARABEL_SWEEP)["methods"]
    direct_thread4 = float(
        direct["direct_thread_4"]["production_weighted_effective_samples_per_second"]
    )
    wrapper_seq = float(
        direct["wrapper_seq"]["production_weighted_effective_samples_per_second"]
    )
    reuse_thread4 = float(
        direct.get("reuse_thread_4", {}).get(
            "production_weighted_effective_samples_per_second", direct_thread4
        )
    )

    candidates = [
        {
            "rank": 1,
            "name": "fresh_Clarabel_scaffolding_cache_only",
            "allowed_reuse": (
                "DefaultSettings/cone objects and exact CSC index storage keyed by "
                "the observed P sparsity pattern; rebuild fresh P values, fresh "
                "equilibration and a fresh DefaultSolver every call"
            ),
            "must_fail_closed_on": (
                "any P zero-pattern/order change or any raw x/status/iteration mismatch"
            ),
            "evidence": {
                "clarabel_seconds_per_qp": float(timings["qp_clarabel_direct_seconds"])
                / qp_calls,
                "direct_thread4_speedup_vs_wrapper_seq": direct_thread4 / wrapper_seq,
                "identical_problem_reuse_thread4_speedup_vs_fresh_direct_thread4": (
                    reuse_thread4 / direct_thread4
                ),
            },
            "expected_endpoint": "modest; no evidence for 10x",
        },
        {
            "rank": 2,
            "name": "retain_process_cold_caches_across_short_chunks",
            "allowed_reuse": (
                "immutable scene/BVH/Sharpa plans and NC graph captures, with exact "
                "MjData/state reset and full scene/NC/device keys"
            ),
            "evidence": {
                "mujoco_cache_hits": int(counts["mujoco_model_cache_hit_count"]),
                "mujoco_cache_misses": int(counts["mujoco_model_cache_miss_count"]),
                "warp_mesh_builds": int(counts["wp_mesh_build_count"]),
                "qp_graph_cache_hits": int(counts["qp_cuda_graph_cache_hit_count"]),
                "qp_graph_cache_misses": int(counts["qp_cuda_graph_cache_miss_count"]),
                "cold_setup_worker_seconds": cold_setup_worker_seconds,
                "child_cpu_seconds": child_cpu_seconds,
                "impossible_remove_all_listed_setup_cpu_work_speedup": (
                    child_cpu_seconds / (child_cpu_seconds - cold_setup_worker_seconds)
                ),
            },
            "expected_endpoint": "mostly cold-start; current scene-local caches already hit",
        },
        {
            "rank": 3,
            "name": "lane_local_tensor_and_pinned_staging_reuse",
            "allowed_reuse": (
                "allocation/storage only; original dtype, copy, kernel and reduction "
                "sequence remains literal"
            ),
            "evidence": {
                "d2h_count": int(counts["d2h_transfer_count"]),
                "h2d_count": int(counts["h2d_transfer_count"]),
                "qp_d2h_seconds": float(timings["qp_grasp_matrix_d2h_seconds"]),
                "qp_solution_h2d_seconds": float(timings["qp_solution_h2d_seconds"]),
            },
            "expected_endpoint": "small transfer/allocation component",
        },
    ]
    return {
        "source": str(P15_REPORT),
        "source_sha256": _sha256_file(P15_REPORT),
        "official_nc_mix": report["official_nc_mix"],
        "inputs": inputs,
        "qp_calls": qp_calls,
        "wall_seconds": wall_seconds,
        "allocated_cpus": cpus,
        "child_cpu_seconds": child_cpu_seconds,
        "allocated_cpu_utilization_fraction": float(
            baseline["allocated_cpu_utilization_fraction"]
        ),
        "unchanged_cpu_work_speedup_ceiling": (
            1.0 / float(baseline["allocated_cpu_utilization_fraction"])
        ),
        "already_cached": {
            "constraint_hits": int(counts["qp_constraint_cache_hit"]),
            "constraint_misses": int(counts["qp_constraint_cache_miss"]),
            "mujoco_hits": int(counts["mujoco_model_cache_hit_count"]),
            "mujoco_misses": int(counts["mujoco_model_cache_miss_count"]),
            "warp_mesh_builds": int(counts["wp_mesh_build_count"]),
        },
        "candidates": candidates,
        "forbidden_shortcuts": (
            "stock Clarabel solver.update with old equilibration; cross-lane tensor "
            "batching/reductions; shared mutable CUDA-Graph or Warp output buffers; "
            "changed MuJoCo step/integrator"
        ),
    }


def runtime_contract() -> dict[str, Any]:
    return {
        "kind": "future-one-H100-lab-gate",
        "authorized_now": False,
        "preflight": {
            "lanes": ALIAS_LANES,
            "steps": 1,
            "requirements": [
                "pairwise distinct torch.cuda.Stream objects and handles",
                "one ExactCudaGraphQPGlue/static input/static output set per lane",
                "one Warp query wrapper and output scratch set per lane",
                "concurrent poison/replay leaves the peer lane raw bytes unchanged",
                "each lane equals its scalar exact-cache oracle at every boundary",
            ],
        },
        "exactness": {
            "lanes": PIPELINE_LANES,
            "steps": ADMM_STEPS,
            "per_lane_order_unchanged": [stage.name for stage in STAGES],
            "raw_fields_each_step": RAW_BOUNDARY_FIELDS,
            "fault": dict(FAULT),
            "fault_scope": "restore/retry only the injected lane's current step",
            "no_cross_lane_batch_or_reduction": True,
        },
        "performance": {
            "sequence": list(PERFORMANCE_SEQUENCE),
            "baseline": "current p15 MPS semantics",
            "same_input_paths": True,
            "same_cpu_affinity_and_tokens": True,
            "minimum_speedup": MINIMUM_SPEEDUP,
            "comparison": "faster A bracket / B",
            "stop_if_failed": "do not expand to 100 steps",
        },
    }


def static_report() -> dict[str, Any]:
    ownership = validate_ownership(make_ownership(ALIAS_LANES))
    sources = source_audit()
    cpu_work = repeated_cpu_work_audit()
    return {
        "schema": "dexonomy-grasp-event-pipeline-static-v1",
        "scope": "CPU/static lab admission only; no CUDA, Slurm, production or template writes",
        "source_audit": sources,
        "two_lane_ownership": ownership,
        "runtime_contract": runtime_contract(),
        "cpu_work_audit": cpu_work,
        "passed": bool(sources["passed"] and ownership["passed"]),
    }


def cpu_fixture_report() -> tuple[dict[str, Any], dict[str, Any]]:
    reference_states, reference_trace = run_scalar_fixture()
    event_states, event_trace, event_diag = run_event_fixture()
    fault_states, fault_trace, fault_diag = run_event_fixture(inject_fault=True)
    expected_rows = PIPELINE_LANES * ADMM_STEPS * len(RAW_BOUNDARY_FIELDS)
    event_exact = raw_fixture_equal(
        reference_states,
        reference_trace,
        event_states,
        event_trace,
    )
    rollback_exact = raw_fixture_equal(
        reference_states,
        reference_trace,
        fault_states,
        fault_trace,
    )
    report = {
        "schema": "dexonomy-grasp-event-pipeline-cpu-fixture-v1",
        "scope": {
            "lanes": PIPELINE_LANES,
            "steps": ADMM_STEPS,
            "cpu_tokens": CPU_TOKENS,
            "gpu_slots_modeled": GPU_SLOTS,
            "not_a_gpu_measurement": True,
        },
        "raw_boundary_fields": RAW_BOUNDARY_FIELDS,
        "expected_trace_rows": expected_rows,
        "reference_trace_rows": reference_trace.row_count(),
        "event_trace_rows": event_trace.row_count(),
        "fault_trace_rows": fault_trace.row_count(),
        "event_raw_exact_to_scalar": event_exact,
        "rollback_raw_exact_to_scalar": rollback_exact,
        "event_diagnostics": event_diag,
        "fault_diagnostics": fault_diag,
        "performance_gate_examples": {
            "passing": performance_decision(
                current_mps_before_seconds=10.9,
                event_pipeline_seconds=9.9,
                current_mps_after_seconds=10.8,
                raw_exact=True,
                fast_path_exercised=True,
            ),
            "failing_stops_100_steps": performance_decision(
                current_mps_before_seconds=10.2,
                event_pipeline_seconds=10.0,
                current_mps_after_seconds=10.3,
                raw_exact=True,
                fast_path_exercised=True,
            ),
        },
        "passed": bool(
            event_exact
            and rollback_exact
            and reference_trace.row_count() == expected_rows
            and event_trace.row_count() == expected_rows
            and fault_trace.row_count() == expected_rows
            and fault_diag["fault_used"]
            and fault_diag["other_lanes_unaffected"]
        ),
    }
    traces = {
        "schema": "dexonomy-grasp-event-pipeline-fixture-traces-v1",
        "scalar": reference_trace.payload(),
        "event": event_trace.payload(),
        "fault_recovery": fault_trace.payload(),
    }
    return report, traces


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    static = subparsers.add_parser("static-audit")
    static.add_argument("--output", type=Path)
    fixture = subparsers.add_parser("cpu-fixture")
    fixture.add_argument("artifact_root", type=Path)
    subparsers.add_parser("gpu-plan")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.command == "static-audit":
        report = static_report()
        if args.output is not None:
            _write_json_fresh(args.output.resolve(), report)
    elif args.command == "cpu-fixture":
        artifact = validate_fresh_lab_root(args.artifact_root)
        artifact.mkdir(parents=True, exist_ok=False)
        static = static_report()
        fixture, traces = cpu_fixture_report()
        _write_json_fresh(artifact / "static_gate.json", static)
        _write_json_fresh(artifact / "fixture_traces.json", traces)
        _write_json_fresh(artifact / "report.json", fixture)
        report = {
            "artifact_root": str(artifact),
            "static_passed": static["passed"],
            "fixture_passed": fixture["passed"],
            "passed": bool(static["passed"] and fixture["passed"]),
        }
    else:
        report = runtime_contract()
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.command != "gpu-plan" and not report.get("passed", True):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
