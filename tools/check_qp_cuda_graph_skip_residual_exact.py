#!/usr/bin/env python3
"""Strict H100 oracle for preprocess -> skipped residual -> next full QP glue.

The first residual call is deliberately omitted, matching the CUDA-Graph call
sequence after Clarabel returns ``None`` without replacing or mocking Clarabel.
The following sample uses an actual successful Clarabel solution, then checks
the next preprocess, residual, and backward against the eager implementation
bit for bit.  Two distinct real Sharpa inputs are used for every contact count.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
from pathlib import Path

import numpy as np
import torch

from dexonomy.qp.qp_cuda_graph_exact import ExactCudaGraphQPGlue
from dexonomy.qp.qp_cuda_graph_prototype import (
    ReferenceGraspMatrixModule,
    WrenchResidualModule,
)
from dexonomy.qp.qp_single import ContactQPTorch, solve_qp_numpy_interface


REAL_CONTACT_COUNTS = (2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 15, 16)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup-iterations", type=int, default=3)
    parser.add_argument(
        "--search-per-contact",
        type=int,
        default=256,
        help="maximum real inputs searched for one successful normal solve",
    )
    parser.add_argument(
        "--allow-subset",
        action="store_true",
        help="do not require all known Sharpa contact counts",
    )
    return parser.parse_args()


def _group_real_inputs(root: Path) -> dict[int, list[str]]:
    groups: dict[int, list[str]] = {}
    pattern = str(root.resolve() / "**" / "*.npy")
    for path in sorted(glob.glob(pattern, recursive=True)):
        data = np.load(path, allow_pickle=True).item()
        count = len(data["hand_cbody"])
        if count in REAL_CONTACT_COUNTS:
            groups.setdefault(count, []).append(path)
    return groups


def _arrays(data: dict) -> tuple[np.ndarray, ...]:
    return (
        np.asarray(data["obj_cpn_w"][:, :3], dtype=np.float64),
        np.asarray(data["obj_cpn_w"][:, 3:], dtype=np.float64),
        np.asarray(data["ext_center"], dtype=np.float32),
        np.asarray(data["ext_wrench"], dtype=np.float32),
    )


def _position_normal(
    data: dict, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    position_np, normal_np, _, _ = _arrays(data)
    return (
        torch.tensor(
            position_np,
            dtype=torch.float64,
            device=device,
            requires_grad=True,
        ),
        torch.tensor(
            normal_np,
            dtype=torch.float64,
            device=device,
            requires_grad=True,
        ),
    )


def _report(reference, candidate) -> dict:
    if isinstance(reference, torch.Tensor):
        reference = reference.detach().cpu().numpy()
    if isinstance(candidate, torch.Tensor):
        candidate = candidate.detach().cpu().numpy()
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    equal = bool(np.array_equal(reference, candidate))
    return {
        "bitwise": equal,
        "max_abs_error": float(
            np.max(np.abs(reference - candidate), initial=0.0)
        ),
        "values": int(reference.size),
        "dtype": str(reference.dtype),
        "shape": list(reference.shape),
    }


def _solver_terms(
    grasp_matrix: np.ndarray,
    e_matrix: np.ndarray,
    gravity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    param_to_force = grasp_matrix @ e_matrix
    flattened = np.transpose(param_to_force, (1, 0, 2)).reshape(6, -1)
    return flattened.T @ flattened, gravity @ flattened


def _find_solved_path(
    paths: list[str],
    *,
    search_limit: int,
    qp: ContactQPTorch,
    reference_preprocess: ReferenceGraspMatrixModule,
    device: torch.device,
) -> tuple[str, np.ndarray] | None:
    for path in paths[:search_limit]:
        data = np.load(path, allow_pickle=True).item()
        position_np, normal_np, center_np, gravity_np = _arrays(data)
        with torch.no_grad():
            position = torch.as_tensor(
                position_np, dtype=torch.float64, device=device
            )
            normal = torch.as_tensor(
                normal_np, dtype=torch.float64, device=device
            )
            center = torch.as_tensor(
                center_np, dtype=torch.float32, device=device
            )
            grasp = reference_preprocess(position, normal, center)
            grasp_np = grasp.cpu().numpy()
        solution = solve_qp_numpy_interface(
            grasp_np,
            gravity_np,
            qp.G_matrix,
            qp.E_matrix,
            qp.h_matrix,
            qp.solver_type,
            backend="clarabel_cpu",
        )
        if solution is not None:
            return path, solution
    return None


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    if args.search_per_contact < 1:
        raise ValueError("--search-per-contact must be positive")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("--device must select CUDA")
    torch.cuda.set_device(device)

    groups = _group_real_inputs(args.input_root)
    missing = sorted(set(REAL_CONTACT_COUNTS) - set(groups))
    if missing and not args.allow_subset:
        raise RuntimeError(f"Missing real Sharpa contact counts: {missing}")
    if not groups:
        raise RuntimeError("No real Sharpa inputs found")

    reference_preprocess = ReferenceGraspMatrixModule().to(device)
    reference_residual = WrenchResidualModule().to(device)
    glue = ExactCudaGraphQPGlue(
        device,
        max_contact_graphs=len(REAL_CONTACT_COUNTS),
        warmup_iterations=args.warmup_iterations,
    )
    cases = []
    first_mismatch = None

    for count in sorted(groups):
        paths = groups[count]
        qp = ContactQPTorch([0.1, 0.0], runtime_backend="exact_cache")
        qp.set_num_contact(count)
        solved = _find_solved_path(
            paths,
            search_limit=args.search_per_contact,
            qp=qp,
            reference_preprocess=reference_preprocess,
            device=device,
        )
        if solved is None:
            raise RuntimeError(
                f"No successful Clarabel solve found for NC={count} in "
                f"the first {min(len(paths), args.search_per_contact)} inputs"
            )
        normal_path, solution_np = solved
        skip_path = next((path for path in paths if path != normal_path), None)
        if skip_path is None:
            raise RuntimeError(
                f"Need two distinct real inputs for NC={count}"
            )

        skip_data = np.load(skip_path, allow_pickle=True).item()
        normal_data = np.load(normal_path, allow_pickle=True).item()
        _, _, skip_center_np, _ = _arrays(skip_data)
        _, _, center_np, gravity_np = _arrays(normal_data)
        skip_center = torch.as_tensor(
            skip_center_np, dtype=torch.float32, device=device
        )
        center = torch.as_tensor(
            center_np, dtype=torch.float32, device=device
        )
        gravity = torch.as_tensor(
            gravity_np, dtype=torch.float32, device=device
        )
        e_matrix = torch.as_tensor(
            qp.E_matrix, dtype=torch.float32, device=device
        )
        solution = torch.as_tensor(
            solution_np.reshape(-1, 6),
            dtype=torch.float32,
            device=device,
        ).detach()

        # Eager reference for the intentionally skipped first preprocess.
        skip_ref_position, skip_ref_normal = _position_normal(skip_data, device)
        skip_reference = reference_preprocess(
            skip_ref_position, skip_ref_normal, skip_center
        )

        # Eager reference for the following ordinary solved sample.
        eager_position, eager_normal = _position_normal(normal_data, device)
        eager_grasp = reference_preprocess(
            eager_position, eager_normal, center
        )
        eager_error = reference_residual(
            eager_grasp, solution, e_matrix, gravity
        )
        eager_error.square().backward()
        eager_position_grad = eager_position.grad.detach().clone()
        eager_normal_grad = eager_normal.grad.detach().clone()

        # Reproduce the relevant control flow directly: preprocess succeeds,
        # the CPU-side QP path decides there is no solution, and residual is
        # therefore not invoked.  No substitute solver or fabricated solution
        # participates in this first call.
        skip_position, skip_normal = _position_normal(skip_data, device)
        skipped_grasp = glue.preprocess(
            skip_position, skip_normal, skip_center
        )
        skipped_grasp_np = skipped_grasp.detach().cpu().numpy().copy()
        skip_reference_np = skip_reference.detach().cpu().numpy().copy()
        del skipped_grasp, skip_position, skip_normal
        gc.collect()

        # The next sample follows the normal preprocess -> actual Clarabel
        # solution -> residual -> backward sequence.
        graph_position, graph_normal = _position_normal(normal_data, device)
        graph_grasp = glue.preprocess(graph_position, graph_normal, center)
        graph_grasp_np = graph_grasp.detach().cpu().numpy().copy()
        graph_error = glue.residual(
            graph_grasp, solution, e_matrix, gravity
        )
        graph_error.square().backward()
        torch.cuda.synchronize(device)

        eager_grasp_np = eager_grasp.detach().cpu().numpy()
        eager_p, eager_q = _solver_terms(
            eager_grasp_np, qp.E_matrix, gravity_np
        )
        graph_p, graph_q = _solver_terms(
            graph_grasp_np, qp.E_matrix, gravity_np
        )
        stages = {
            "skipped_preprocess_grasp": _report(
                skip_reference_np, skipped_grasp_np
            ),
            "next_preprocess_grasp": _report(
                eager_grasp_np, graph_grasp_np
            ),
            "next_clarabel_P": _report(eager_p, graph_p),
            "next_clarabel_q": _report(eager_q, graph_q),
            "next_wrench_error": _report(eager_error, graph_error),
            "next_position_grad": _report(
                eager_position_grad, graph_position.grad
            ),
            "next_normal_grad": _report(
                eager_normal_grad, graph_normal.grad
            ),
        }
        all_bitwise = all(stage["bitwise"] for stage in stages.values())
        case = {
            "contact_count": count,
            "skipped_residual_input": skip_path,
            "normal_solved_input": normal_path,
            "clarabel_solution_values": int(solution_np.size),
            "all_bitwise": all_bitwise,
            "stages": stages,
        }
        cases.append(case)
        if not all_bitwise and first_mismatch is None:
            first_mismatch = case

    stats = glue.stats()
    result = {
        "device": str(device),
        "sequence": "preprocess -> skip residual -> preprocess -> residual -> backward",
        "contact_counts": sorted(groups),
        "missing_contact_counts": missing,
        "cases": cases,
        "all_bitwise": bool(cases) and all(
            case["all_bitwise"] for case in cases
        ),
        "first_mismatch": first_mismatch,
        "cache": {
            "graph_pairs": stats.graph_pairs,
            "contact_counts": stats.contact_counts,
            "hits": stats.cache_hits,
            "misses": stats.cache_misses,
            "evictions": stats.evictions,
            "capture_seconds": stats.capture_seconds,
        },
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["all_bitwise"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
