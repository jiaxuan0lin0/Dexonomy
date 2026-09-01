#!/usr/bin/env python3
"""Strict real-input A/B for the unintegrated QP CUDA-Graph prototype."""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch

from dexonomy.qp.qp_cuda_graph_prototype import (
    GraspMatrixModule,
    ReferenceGraspMatrixModule,
    WrenchResidualModule,
    make_graphed_qp_modules,
)
from dexonomy.qp.qp_single import ContactQPTorch, solve_qp_numpy_interface


def _solver_matrices(grasp_matrix, e_matrix, gravity):
    param_to_force = grasp_matrix @ e_matrix
    flat = np.transpose(param_to_force, (1, 0, 2)).reshape(6, -1)
    return flat.T @ flat, gravity @ flat


def _array_report(reference: np.ndarray, candidate: np.ndarray) -> dict:
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    return {
        "bitwise_equal": bool(np.array_equal(reference, candidate)),
        "max_abs_error": float(
            np.max(np.abs(reference - candidate), initial=0.0)
        ),
        "values": reference.size,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--timing-repeats", type=int, default=100)
    return parser.parse_args()


def _stratified_paths(root: Path, limit: int) -> list[str]:
    all_paths = sorted(glob.glob(str(root.resolve() / "**" / "*.npy"), recursive=True))
    buckets = {}
    for path in all_paths:
        data = np.load(path, allow_pickle=True).item()
        buckets.setdefault(len(data["hand_cbody"]), []).append(path)
    selected = []
    depth = 0
    ordered = [buckets[key] for key in sorted(buckets)]
    while len(selected) < limit:
        made_progress = False
        for bucket in ordered:
            if depth < len(bucket):
                selected.append(bucket[depth])
                made_progress = True
                if len(selected) == limit:
                    break
        if not made_progress:
            break
        depth += 1
    return selected


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    paths = _stratified_paths(args.input_root, args.limit)
    if not paths:
        raise SystemExit("No inputs found")

    eager_preprocess = ReferenceGraspMatrixModule().to(device)
    eager_residual = WrenchResidualModule().to(device)
    graph_cache = {}
    aggregate = {
        name: {"bitwise_equal": True, "max_abs_error": 0.0, "values": 0}
        for name in (
            "grasp_matrix_fp32",
            "clarabel_P_fp64",
            "clarabel_q_fp64",
            "wrench_error_fp32",
            "position_grad",
            "normal_grad",
        )
    }
    first_mismatch = None
    solved_cases = 0
    none_cases = 0
    timing_case = None

    for path in paths:
        data = np.load(path, allow_pickle=True).item()
        count = len(data["hand_cbody"])
        if count not in graph_cache:
            graph_cache[count] = make_graphed_qp_modules(count, device)
        graph_preprocess, graph_residual = graph_cache[count]

        # ADMM's triangle projection promotes these tensors to FP64 before QP
        # preprocessing.  Use real contact values but the actual runtime dtype.
        position_np = np.asarray(data["obj_cpn_w"][:, :3], dtype=np.float64)
        normal_np = np.asarray(data["obj_cpn_w"][:, 3:], dtype=np.float64)
        center_np = np.asarray(data["ext_center"], dtype=np.float32)
        gravity_np = np.asarray(data["ext_wrench"], dtype=np.float32)
        qp = ContactQPTorch([0.1, 0.0], runtime_backend="exact_cache")
        qp.set_num_contact(count)
        e_np = qp.E_matrix

        position = torch.tensor(
            position_np, dtype=torch.float64, device=device, requires_grad=True
        )
        normal = torch.tensor(
            normal_np, dtype=torch.float64, device=device, requires_grad=True
        )
        center = torch.tensor(center_np, dtype=torch.float32, device=device)
        gravity = torch.tensor(gravity_np, dtype=torch.float32, device=device)
        e_matrix = torch.tensor(e_np, dtype=torch.float32, device=device)

        eager_grasp = eager_preprocess(position, normal, center)
        eager_grasp_np = eager_grasp.detach().cpu().numpy()
        solution_np = solve_qp_numpy_interface(
            eager_grasp_np,
            gravity_np,
            qp.G_matrix,
            e_np,
            qp.h_matrix,
            "clarabel",
            backend="clarabel_cpu",
        )
        if solution_np is None:
            none_cases += 1
            continue
        solution = torch.tensor(
            solution_np.reshape(-1, 6), dtype=torch.float32, device=device
        )
        eager_error = eager_residual(eager_grasp, solution, e_matrix, gravity)
        eager_error.square().backward()
        eager_position_grad = position.grad.detach().clone()
        eager_normal_grad = normal.grad.detach().clone()

        graph_position = torch.tensor(
            position_np, dtype=torch.float64, device=device, requires_grad=True
        )
        graph_normal = torch.tensor(
            normal_np, dtype=torch.float64, device=device, requires_grad=True
        )
        graph_grasp = graph_preprocess(graph_position, graph_normal, center)
        graph_grasp_np = graph_grasp.detach().cpu().numpy()
        graph_error = graph_residual(graph_grasp, solution, e_matrix, gravity)
        graph_error.square().backward()
        torch.cuda.synchronize(device)

        eager_p, eager_q = _solver_matrices(eager_grasp_np, e_np, gravity_np)
        graph_p, graph_q = _solver_matrices(graph_grasp_np, e_np, gravity_np)
        reports = {
            "grasp_matrix_fp32": _array_report(eager_grasp_np, graph_grasp_np),
            "clarabel_P_fp64": _array_report(eager_p, graph_p),
            "clarabel_q_fp64": _array_report(eager_q, graph_q),
            "wrench_error_fp32": _array_report(
                eager_error.detach().cpu().numpy(),
                graph_error.detach().cpu().numpy(),
            ),
            "position_grad": _array_report(
                eager_position_grad.cpu().numpy(),
                graph_position.grad.detach().cpu().numpy(),
            ),
            "normal_grad": _array_report(
                eager_normal_grad.cpu().numpy(),
                graph_normal.grad.detach().cpu().numpy(),
            ),
        }
        for name, report in reports.items():
            target = aggregate[name]
            target["bitwise_equal"] &= report["bitwise_equal"]
            target["max_abs_error"] = max(
                target["max_abs_error"], report["max_abs_error"]
            )
            target["values"] += report["values"]
            if not report["bitwise_equal"] and first_mismatch is None:
                first_mismatch = {"path": path, "stage": name, **report}
        solved_cases += 1
        if timing_case is None:
            timing_case = (
                position_np,
                normal_np,
                center,
                gravity,
                e_matrix,
                solution,
                graph_preprocess,
                graph_residual,
            )

    timing = None
    if timing_case is not None and args.timing_repeats > 0:
        (
            position_np,
            normal_np,
            center,
            gravity,
            e_matrix,
            solution,
            graph_preprocess,
            graph_residual,
        ) = timing_case

        def run_pair(preprocess, residual):
            position = torch.tensor(
                position_np, dtype=torch.float64, device=device, requires_grad=True
            )
            normal = torch.tensor(
                normal_np, dtype=torch.float64, device=device, requires_grad=True
            )
            grasp = preprocess(position, normal, center)
            # Include the synchronization required by the real CPU solver
            # boundary, but not Clarabel itself (identical between candidates).
            grasp.detach().cpu().numpy()
            error = residual(grasp, solution, e_matrix, gravity)
            error.square().backward()

        for _ in range(5):
            run_pair(eager_preprocess, eager_residual)
            run_pair(graph_preprocess, graph_residual)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(args.timing_repeats):
            run_pair(eager_preprocess, eager_residual)
        torch.cuda.synchronize(device)
        eager_seconds = time.perf_counter() - start
        start = time.perf_counter()
        for _ in range(args.timing_repeats):
            run_pair(graph_preprocess, graph_residual)
        torch.cuda.synchronize(device)
        graph_seconds = time.perf_counter() - start
        timing = {
            "repeats": args.timing_repeats,
            "eager_seconds": eager_seconds,
            "cuda_graph_seconds": graph_seconds,
            "speedup": eager_seconds / graph_seconds,
        }

    all_equal = all(item["bitwise_equal"] for item in aggregate.values())
    print(
        json.dumps(
            {
                "device": str(device),
                "inputs": len(paths),
                "solved_cases": solved_cases,
                "solution_none_cases": none_cases,
                "captured_contact_counts": sorted(graph_cache),
                "all_stages_bitwise_equal": all_equal,
                "first_mismatch": first_mismatch,
                "stages": aggregate,
                "timing": timing,
            },
            indent=2,
            sort_keys=True,
        )
    )
    if not all_equal:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
