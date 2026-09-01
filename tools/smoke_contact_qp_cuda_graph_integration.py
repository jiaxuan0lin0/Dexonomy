#!/usr/bin/env python3
"""Strict H100 smoke for the automatic ContactQPTorch FP64 graph path.

This is intentionally read-only: it samples one real input for every observed
Sharpa contact layout, runs the low-level eager oracle and the production
CUDA-Graph ContactQPTorch path, and fails on the first non-bitwise stage.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

import dexonomy.qp.qp_single as qp_module
from dexonomy.qp.qp_cuda_graph_exact import (
    reset_process_exact_cuda_graph_qp_glue_cache,
)
from dexonomy.qp.qp_cuda_graph_prototype import (
    ReferenceGraspMatrixModule,
    WrenchResidualModule,
)
from dexonomy.qp.qp_single import ContactQPTorch


REAL_CONTACT_COUNTS = (2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 15, 16)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--allow-subset",
        action="store_true",
        help="do not require every known Sharpa contact count",
    )
    return parser.parse_args()


def _one_input_per_contact_count(root: Path) -> dict[int, str]:
    selected: dict[int, str] = {}
    for path in sorted(
        glob.glob(str(root.resolve() / "**" / "*.npy"), recursive=True)
    ):
        data = np.load(path, allow_pickle=True).item()
        count = len(data["hand_cbody"])
        if count in REAL_CONTACT_COUNTS:
            selected.setdefault(count, path)
        if len(selected) == len(REAL_CONTACT_COUNTS):
            break
    return selected


def _solver_stages(args, kwargs, solution) -> dict[str, np.ndarray | None]:
    grasp, gravity, g_matrix, e_matrix, h_matrix = args[:5]
    param_to_force = grasp @ e_matrix
    flattened = np.transpose(param_to_force, (1, 0, 2)).reshape(6, -1)
    return {
        "grasp": np.array(grasp, copy=True),
        "P": np.array(flattened.T @ flattened, copy=True),
        "q": np.array(gravity @ flattened, copy=True),
        "G": np.array(g_matrix, copy=True),
        "h": np.array(h_matrix, copy=True),
        "solution": (
            None if solution is None else np.array(solution, copy=True)
        ),
        "backend": np.asarray(str(kwargs.get("backend"))),
    }


def _bitwise(reference, candidate) -> tuple[bool, float, int]:
    if reference is None or candidate is None:
        return reference is candidate, float("inf"), 0
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    equal = bool(np.array_equal(reference, candidate))
    if not (
        np.issubdtype(reference.dtype, np.number)
        and np.issubdtype(candidate.dtype, np.number)
    ):
        return equal, 0.0 if equal else float("inf"), int(reference.size)
    return (
        equal,
        float(np.max(np.abs(reference - candidate), initial=0.0)),
        int(reference.size),
    )


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    reset_process_exact_cuda_graph_qp_glue_cache()
    selected = _one_input_per_contact_count(args.input_root)
    missing = sorted(set(REAL_CONTACT_COUNTS) - set(selected))
    if missing and not args.allow_subset:
        raise RuntimeError(f"Missing real Sharpa contact counts: {missing}")
    if not selected:
        raise RuntimeError("No compatible real inputs found")

    original_solver = qp_module.solve_qp_numpy_interface
    solver_records: list[dict[str, np.ndarray | None]] = []

    def recording_solver(*solver_args, **solver_kwargs):
        solution = original_solver(*solver_args, **solver_kwargs)
        solver_records.append(
            _solver_stages(solver_args, solver_kwargs, solution)
        )
        return solution

    qp_module.solve_qp_numpy_interface = recording_solver
    reports = []
    glue = None
    reference_preprocess = ReferenceGraspMatrixModule().to(device)
    reference_residual = WrenchResidualModule().to(device)
    try:
        for count, path in sorted(selected.items()):
            data = np.load(path, allow_pickle=True).item()
            position_np = np.asarray(data["obj_cpn_w"][:, :3], dtype=np.float64)
            normal_np = np.asarray(data["obj_cpn_w"][:, 3:], dtype=np.float64)
            gravity = np.asarray(data["ext_wrench"])
            center = np.asarray(data["ext_center"])
            eager_position = torch.tensor(
                position_np,
                dtype=torch.float64,
                device=device,
                requires_grad=True,
            )
            eager_normal = torch.tensor(
                normal_np,
                dtype=torch.float64,
                device=device,
                requires_grad=True,
            )
            graph_position = eager_position.detach().clone().requires_grad_(True)
            graph_normal = eager_normal.detach().clone().requires_grad_(True)

            eager_qp = ContactQPTorch([0.1, 0.0], runtime_backend="exact_cache")
            eager_qp.set_num_contact(count)
            graph_qp = ContactQPTorch(
                [0.1, 0.0],
                runtime_backend="exact_cache",
            )
            center_tensor = torch.as_tensor(
                center, dtype=torch.float32, device=device
            )
            gravity_tensor = torch.as_tensor(
                gravity, dtype=torch.float32, device=device
            )
            e_matrix_tensor = torch.as_tensor(
                eager_qp.E_matrix, dtype=torch.float32, device=device
            )
            record_start = len(solver_records)
            eager_grasp = reference_preprocess(
                eager_position, eager_normal, center_tensor
            )
            eager_solution_np = qp_module.solve_qp_numpy_interface(
                eager_grasp.detach().cpu().numpy(),
                gravity,
                eager_qp.G_matrix,
                eager_qp.E_matrix,
                eager_qp.h_matrix,
                eager_qp.solver_type,
                backend=eager_qp.backend,
                G_matrix_sparse=None,
            )
            if eager_solution_np is None:
                raise RuntimeError(f"Reference Clarabel returned None: {path}")
            eager_solution = torch.as_tensor(
                eager_solution_np.reshape(-1, 6),
                dtype=torch.float32,
                device=device,
            ).detach()
            eager_error = reference_residual(
                eager_grasp,
                eager_solution,
                e_matrix_tensor,
                gravity_tensor,
            )
            graph_error = graph_qp.solve(
                graph_position, graph_normal, gravity, center
            )
            case_records = solver_records[record_start:]
            if eager_error is None or graph_error is None:
                raise RuntimeError(
                    f"Expected solved QPs for integration smoke, got None: {path}"
                )
            if len(case_records) != 2:
                raise RuntimeError("Unexpected solver call count")

            eager_error.square().backward()
            graph_error.square().backward()
            torch.cuda.synchronize(device)
            stages = {}
            for name in ("grasp", "P", "q", "G", "h", "solution", "backend"):
                equal, maximum, values = _bitwise(
                    case_records[0][name], case_records[1][name]
                )
                stages[name] = {
                    "bitwise": equal,
                    "max_abs_error": maximum,
                    "values": values,
                }
            tensor_stages = {
                "wrench_error": (eager_error, graph_error),
                "position_grad": (eager_position.grad, graph_position.grad),
                "normal_grad": (eager_normal.grad, graph_normal.grad),
            }
            for name, (reference, candidate) in tensor_stages.items():
                stages[name] = {
                    "bitwise": bool(torch.equal(reference, candidate)),
                    "max_abs_error": float(
                        torch.max(torch.abs(reference - candidate)).item()
                    ),
                    "values": reference.numel(),
                }
            all_bitwise = all(stage["bitwise"] for stage in stages.values())
            reports.append(
                {
                    "contact_count": count,
                    "path": path,
                    "all_bitwise": all_bitwise,
                    "stages": stages,
                }
            )
            if not all_bitwise:
                break
            glue = graph_qp._qp_gpu_glue
    finally:
        qp_module.solve_qp_numpy_interface = original_solver

    stats = None if glue is None else glue.stats()
    result = {
        "device": str(device),
        "contact_counts": sorted(selected),
        "missing_contact_counts": missing,
        "all_bitwise": bool(reports) and all(
            report["all_bitwise"] for report in reports
        ),
        "reports": reports,
        "cache": (
            None
            if stats is None
            else {
                "graph_pairs": stats.graph_pairs,
                "contact_counts": stats.contact_counts,
                "hits": stats.cache_hits,
                "misses": stats.cache_misses,
                "evictions": stats.evictions,
                "capture_seconds": stats.capture_seconds,
            }
        ),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["all_bitwise"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
