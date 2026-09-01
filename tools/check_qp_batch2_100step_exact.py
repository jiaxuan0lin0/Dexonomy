#!/usr/bin/env python3
"""Strict 100-step real-Sharpa oracle for the fixed-B=2 QP candidate.

This is a numerical and lifecycle gate, not a production selector.  For two
real inputs with the same contact count it compares, at every recurrent step:

* two complete calls through today's production ``ContactQPTorch`` graph,
  each immediately followed by its original squared-residual backward;
* one fixed-B=2 preprocess synchronization, the same two serial Clarabel
  calls in sample order, and one joint backward through the unrolled graphs;
* grasp/P/q/solution, residuals, QP gradients, the ADMM penalty/plane gradient,
  and the resulting object/dual state by raw bytes.

The recurrence uses the production rho/lr/squared-residual arithmetic and a
fixed real contact plane.  It deliberately excludes MuJoCo, changing triangle
queries, fallback, filters, and output writing; those require the future
two-sample worker state machine and an output-tree gate.  Nothing here reads
or writes templates or result directories.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import dexonomy.qp.qp_batch2_exact as batch2_module
import dexonomy.qp.qp_single as qp_module
from dexonomy.qp.qp_batch2_exact import (
    get_process_exact_batch2_qp_glue,
    reset_process_exact_batch2_qp_glue_cache,
)
from dexonomy.qp.qp_cuda_graph_exact import (
    reset_process_exact_cuda_graph_qp_glue_cache,
)
from dexonomy.qp.qp_single import ContactQPTorch


STEPS = 100
REAL_CONTACT_COUNTS = (2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 15, 16)
RHO = 1.0e3
ALPHA = 2.0e-4
MIU = (0.1, 0.0)
STAGES = (
    "grasp_matrix",
    "clarabel_P",
    "clarabel_q",
    "clarabel_solution",
    "wrench_error",
    "squared_wrench_error",
    "position_qp_grad",
    "normal_qp_grad",
    "object_total_grad",
    "object_position",
    "dual",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--contact-count",
        type=int,
        action="append",
        dest="contact_counts",
        help="repeat to test a subset; default is every known real Sharpa NC",
    )
    parser.add_argument(
        "--allow-subset",
        action="store_true",
        help="permit missing known NCs or NCs with fewer than two inputs",
    )
    return parser.parse_args()


def _select_layout_diverse_pairs(root: Path) -> dict[int, tuple[str, str]]:
    by_count: dict[int, dict[tuple[str, ...], list[str]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for path in sorted(
        glob.glob(str(root.resolve() / "**" / "*.npy"), recursive=True)
    ):
        data = np.load(path, allow_pickle=True).item()
        if not all(
            key in data
            for key in (
                "hand_cbody",
                "obj_cpn_w",
                "hand_cpn_w",
                "ext_center",
                "ext_wrench",
            )
        ):
            continue
        count = len(data["hand_cbody"])
        if count not in REAL_CONTACT_COUNTS:
            continue
        layout = tuple(str(value) for value in data["hand_cbody"])
        by_count[count][layout].append(path)

    selected = {}
    for count, layouts in by_count.items():
        ordered = [layouts[key] for key in sorted(layouts, key=repr)]
        paths = [bucket[0] for bucket in ordered]
        if len(paths) < 2 and ordered:
            paths.extend(ordered[0][1:2])
        if len(paths) >= 2:
            selected[count] = (paths[0], paths[1])
    return selected


def _solver_record(args, kwargs, solution) -> dict[str, np.ndarray | str | None]:
    grasp, gravity, _g_matrix, e_matrix, _h_matrix = args[:5]
    grasp = np.array(grasp, copy=True)
    gravity = np.asarray(gravity)
    param_to_force = grasp @ e_matrix
    flattened = np.transpose(param_to_force, (1, 0, 2)).reshape(6, -1)
    return {
        "grasp_matrix": grasp,
        "clarabel_P": np.array(flattened.T @ flattened, copy=True),
        "clarabel_q": np.array(gravity @ flattened, copy=True),
        "clarabel_solution": (
            None if solution is None else np.array(solution, copy=True)
        ),
        "backend": str(kwargs.get("backend", "clarabel_cpu")),
    }


def _raw_equal(reference, candidate) -> bool:
    if reference is None or candidate is None:
        return reference is candidate
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    return (
        reference.dtype == candidate.dtype
        and reference.shape == candidate.shape
        and reference.tobytes(order="C") == candidate.tobytes(order="C")
    )


def _maximum_error(reference, candidate) -> float:
    if reference is None or candidate is None:
        return 0.0 if reference is candidate else float("inf")
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    if reference.shape != candidate.shape:
        return float("inf")
    return float(np.max(np.abs(reference - candidate), initial=0.0))


def _number_of_values(value) -> int:
    return 0 if value is None else int(np.asarray(value).size)


@dataclass
class StageTotal:
    bitwise: bool = True
    max_abs_error: float = 0.0
    values: int = 0

    def observe(self, reference, candidate) -> bool:
        equal = _raw_equal(reference, candidate)
        self.bitwise = self.bitwise and equal
        self.max_abs_error = max(
            self.max_abs_error, _maximum_error(reference, candidate)
        )
        self.values += _number_of_values(reference)
        return equal

    def json(self) -> dict:
        return {
            "bitwise": self.bitwise,
            "max_abs_error": self.max_abs_error,
            "values": self.values,
        }


@dataclass
class RecurrentState:
    object_position: torch.Tensor
    hand_position: torch.Tensor
    dual: torch.Tensor
    normal: torch.Tensor
    plane_origin: torch.Tensor

    def leaves(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.object_position.detach().clone().requires_grad_(True),
            self.normal.detach().clone().requires_grad_(True),
        )


def _initial_state(data: dict, device: torch.device) -> RecurrentState:
    object_position = torch.as_tensor(
        np.asarray(data["obj_cpn_w"][:, :3], dtype=np.float64),
        dtype=torch.float64,
        device=device,
    ).clone()
    hand_position = torch.as_tensor(
        np.asarray(data["hand_cpn_w"][:, :3], dtype=np.float64),
        dtype=torch.float64,
        device=device,
    ).clone()
    normal = torch.as_tensor(
        np.asarray(data["obj_cpn_w"][:, 3:], dtype=np.float64),
        dtype=torch.float64,
        device=device,
    ).clone()
    return RecurrentState(
        object_position=object_position,
        hand_position=hand_position,
        dual=torch.zeros_like(object_position),
        normal=normal,
        plane_origin=object_position.clone(),
    )


def _advance(
    state: RecurrentState,
    position: torch.Tensor,
    normal: torch.Tensor,
) -> tuple[RecurrentState, torch.Tensor]:
    """Literal production object/dual arithmetic on a fixed real plane."""

    if position.grad is None:
        raise RuntimeError("QP backward did not populate the object gradient")
    with torch.no_grad():
        # Match gen_grasp_admm's in-place penalty and tangent projection.
        position.grad += RHO * (
            position - state.hand_position - state.dual
        )
        position.grad -= (
            torch.sum(position.grad * normal, dim=-1, keepdim=True) * normal
        )
        total_grad = position.grad.detach().clone()
        next_position = position - ALPHA * position.grad

        # The real worker calls the mesh closest-point query here.  A fixed
        # plane gives the recurrence the same projection role without mixing
        # a second optimization into this QP-only gate.
        offset = next_position - state.plane_origin
        next_position -= (
            torch.sum(offset * normal, dim=-1, keepdim=True) * normal
        )

        distance = state.hand_position - next_position
        condition = torch.linalg.norm(
            state.dual, dim=-1, keepdim=True
        ) > 2.0e-2
        next_dual = state.dual + distance
        next_dual = torch.where(condition, 0.0, next_dual)
    return (
        RecurrentState(
            object_position=next_position.detach().clone(),
            hand_position=state.hand_position,
            dual=next_dual.detach().clone(),
            normal=state.normal,
            plane_origin=state.plane_origin,
        ),
        total_grad,
    )


def _cpu(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _new_solvers() -> tuple[ContactQPTorch, ContactQPTorch]:
    return tuple(
        ContactQPTorch(
            list(MIU),
            backend="clarabel_cpu",
            runtime_backend="exact_cache",
        )
        for _ in range(2)
    )


def _run_count(
    count: int,
    paths: tuple[str, str],
    device: torch.device,
    original_solver,
) -> dict:
    data = tuple(np.load(path, allow_pickle=True).item() for path in paths)
    reference_states = tuple(_initial_state(item, device) for item in data)
    candidate_states = tuple(_initial_state(item, device) for item in data)
    reference_solvers = _new_solvers()
    candidate_solvers = _new_solvers()
    gravities = tuple(np.asarray(item["ext_wrench"]) for item in data)
    centers = tuple(np.asarray(item["ext_center"]) for item in data)
    glue = get_process_exact_batch2_qp_glue(device)
    totals = {stage: StageTotal() for stage in STAGES}
    first_mismatch = None
    reference_seconds = 0.0
    candidate_seconds = 0.0
    reference_seconds_after_capture = 0.0
    candidate_seconds_after_capture = 0.0
    active_records = None

    def recording_solver(*args, **kwargs):
        solution = original_solver(*args, **kwargs)
        if active_records is None:
            raise RuntimeError("Solver ran outside an oracle phase")
        active_records.append(_solver_record(args, kwargs, solution))
        return solution

    qp_module.solve_qp_numpy_interface = recording_solver
    batch2_module.solve_qp_numpy_interface = recording_solver
    completed_steps = 0
    solution_none = None
    try:
        for step in range(STEPS):
            reference_records = []
            active_records = reference_records
            reference_positions = []
            reference_normals = []
            reference_errors = []
            reference_squared = []
            reference_position_qp_grads = []
            reference_normal_qp_grads = []
            reference_total_grads = []
            next_reference_states = []
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            for index in range(2):
                position, normal = reference_states[index].leaves()
                error = reference_solvers[index].solve(
                    position, normal, gravities[index], centers[index]
                )
                if error is None:
                    solution_none = {"step": step, "sample": index, "path": paths[index]}
                    break
                squared = error**2
                squared.backward()
                reference_position_qp_grads.append(
                    position.grad.detach().clone()
                )
                reference_normal_qp_grads.append(
                    normal.grad.detach().clone()
                )
                next_state, total_grad = _advance(
                    reference_states[index], position, normal
                )
                reference_positions.append(position)
                reference_normals.append(normal)
                reference_errors.append(error.detach().clone())
                reference_squared.append(squared.detach().clone())
                reference_total_grads.append(total_grad)
                next_reference_states.append(next_state)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            reference_seconds += elapsed
            if step:
                reference_seconds_after_capture += elapsed
            if solution_none is not None:
                break
            if len(reference_records) != 2:
                raise RuntimeError(
                    f"Expected two reference Clarabel calls, got {len(reference_records)}"
                )

            candidate_records = []
            active_records = candidate_records
            candidate_leaves = tuple(state.leaves() for state in candidate_states)
            candidate_positions = tuple(item[0] for item in candidate_leaves)
            candidate_normals = tuple(item[1] for item in candidate_leaves)
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            outcomes = glue.solve_pair(
                candidate_solvers,
                candidate_positions,
                candidate_normals,
                gravities,
                centers,
            )
            if any(outcome.solver_error is not None for outcome in outcomes):
                errors = [
                    None
                    if outcome.solver_error is None
                    else repr(outcome.solver_error)
                    for outcome in outcomes
                ]
                raise RuntimeError(f"Candidate ordinary solver errors: {errors}")
            if any(outcome.solution_is_none for outcome in outcomes):
                index = next(
                    i for i, outcome in enumerate(outcomes) if outcome.solution_is_none
                )
                solution_none = {"step": step, "sample": index, "path": paths[index]}
                break
            candidate_errors = tuple(
                outcome.wrench_error for outcome in outcomes
            )
            candidate_squared = tuple(error**2 for error in candidate_errors)
            # No cross-sample scalar reduction: these are the same two roots
            # that the serial worker backpropagates independently.
            torch.autograd.backward(candidate_squared)
            candidate_position_qp_grads = tuple(
                position.grad.detach().clone()
                for position in candidate_positions
            )
            candidate_normal_qp_grads = tuple(
                normal.grad.detach().clone()
                for normal in candidate_normals
            )
            next_candidate_states = []
            candidate_total_grads = []
            for index in range(2):
                next_state, total_grad = _advance(
                    candidate_states[index],
                    candidate_positions[index],
                    candidate_normals[index],
                )
                next_candidate_states.append(next_state)
                candidate_total_grads.append(total_grad)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            candidate_seconds += elapsed
            if step:
                candidate_seconds_after_capture += elapsed
            if solution_none is not None:
                break
            if len(candidate_records) != 2:
                raise RuntimeError(
                    f"Expected two candidate Clarabel calls, got {len(candidate_records)}"
                )

            for index in range(2):
                stage_values = {
                    "grasp_matrix": (
                        reference_records[index]["grasp_matrix"],
                        candidate_records[index]["grasp_matrix"],
                    ),
                    "clarabel_P": (
                        reference_records[index]["clarabel_P"],
                        candidate_records[index]["clarabel_P"],
                    ),
                    "clarabel_q": (
                        reference_records[index]["clarabel_q"],
                        candidate_records[index]["clarabel_q"],
                    ),
                    "clarabel_solution": (
                        reference_records[index]["clarabel_solution"],
                        candidate_records[index]["clarabel_solution"],
                    ),
                    "wrench_error": (
                        _cpu(reference_errors[index]),
                        _cpu(candidate_errors[index]),
                    ),
                    "squared_wrench_error": (
                        _cpu(reference_squared[index]),
                        _cpu(candidate_squared[index]),
                    ),
                    "position_qp_grad": (
                        _cpu(reference_position_qp_grads[index]),
                        _cpu(candidate_position_qp_grads[index]),
                    ),
                    "normal_qp_grad": (
                        _cpu(reference_normal_qp_grads[index]),
                        _cpu(candidate_normal_qp_grads[index]),
                    ),
                    "object_total_grad": (
                        _cpu(reference_total_grads[index]),
                        _cpu(candidate_total_grads[index]),
                    ),
                    "object_position": (
                        _cpu(next_reference_states[index].object_position),
                        _cpu(next_candidate_states[index].object_position),
                    ),
                    "dual": (
                        _cpu(next_reference_states[index].dual),
                        _cpu(next_candidate_states[index].dual),
                    ),
                }
                for stage, (reference, candidate) in stage_values.items():
                    equal = totals[stage].observe(reference, candidate)
                    if not equal and first_mismatch is None:
                        first_mismatch = {
                            "step": step,
                            "sample": index,
                            "path": paths[index],
                            "stage": stage,
                            "max_abs_error": _maximum_error(reference, candidate),
                        }
            if first_mismatch is not None:
                break
            reference_states = tuple(next_reference_states)
            candidate_states = tuple(next_candidate_states)
            completed_steps += 1
    finally:
        qp_module.solve_qp_numpy_interface = original_solver
        batch2_module.solve_qp_numpy_interface = original_solver

    all_bitwise = (
        completed_steps == STEPS
        and solution_none is None
        and first_mismatch is None
        and all(total.bitwise for total in totals.values())
    )
    return {
        "contact_count": count,
        "paths": paths,
        "completed_steps": completed_steps,
        "expected_steps": STEPS,
        "all_bitwise": all_bitwise,
        "solution_none": solution_none,
        "first_mismatch": first_mismatch,
        "stages": {name: total.json() for name, total in totals.items()},
        "timing": {
            "reference_seconds": reference_seconds,
            "candidate_seconds": candidate_seconds,
            "speedup": (
                reference_seconds / candidate_seconds
                if candidate_seconds
                else None
            ),
            "reference_seconds_excluding_capture_step": reference_seconds_after_capture,
            "candidate_seconds_excluding_capture_step": candidate_seconds_after_capture,
            "speedup_excluding_capture_step": (
                reference_seconds_after_capture / candidate_seconds_after_capture
                if candidate_seconds_after_capture
                else None
            ),
        },
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise SystemExit("--device must be CUDA")
    torch.cuda.set_device(device)
    reset_process_exact_cuda_graph_qp_glue_cache()
    reset_process_exact_batch2_qp_glue_cache()

    selected = _select_layout_diverse_pairs(args.input_root)
    requested = tuple(
        sorted(
            set(args.contact_counts)
            if args.contact_counts is not None
            else set(REAL_CONTACT_COUNTS)
        )
    )
    invalid = sorted(set(requested) - set(REAL_CONTACT_COUNTS))
    if invalid:
        raise SystemExit(f"Unsupported Sharpa contact counts: {invalid}")
    missing = sorted(set(requested) - set(selected))
    if missing and not args.allow_subset:
        raise SystemExit(f"Missing two real inputs for contact counts: {missing}")

    original_solver = qp_module.solve_qp_numpy_interface
    reports = []
    for count in requested:
        paths = selected.get(count)
        if paths is None:
            continue
        report = _run_count(count, paths, device, original_solver)
        reports.append(report)
        if not report["all_bitwise"]:
            break

    result = {
        "device": str(device),
        "steps": STEPS,
        "rho": RHO,
        "alpha": ALPHA,
        "miu": MIU,
        "requested_contact_counts": requested,
        "tested_contact_counts": [report["contact_count"] for report in reports],
        "missing_contact_counts": missing,
        "all_bitwise": (
            len(reports) == len(requested) - len(missing)
            and all(report["all_bitwise"] for report in reports)
            and (args.allow_subset or not missing)
        ),
        "reports": reports,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["all_bitwise"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
