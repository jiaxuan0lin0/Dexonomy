#!/usr/bin/env python3
"""Strict real-input A/B for cross-sample QP GPU batching."""

from __future__ import annotations

import argparse
import collections
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch

from dexonomy.qp.qp_batched_exact_prototype import (
    BatchedGraspMatrixModule,
    BatchedWrenchResidualModule,
)
from dexonomy.qp.qp_cuda_graph_prototype import (
    ReferenceGraspMatrixModule,
    WrenchResidualModule,
)
from dexonomy.qp.qp_single import ContactQPTorch, solve_qp_numpy_interface


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--contact-count", type=int, default=None)
    parser.add_argument("--timing-repeats", type=int, default=100)
    return parser.parse_args()


def report(reference, candidate):
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    return {
        "bitwise_equal": bool(np.array_equal(reference, candidate)),
        "max_abs_error": float(
            np.max(np.abs(reference - candidate), initial=0.0)
        ),
        "values": reference.size,
    }


def solver_matrices(grasp, e_matrix, gravity):
    param_to_force = grasp @ e_matrix
    flat = np.transpose(param_to_force, (0, 2, 1, 3)).reshape(
        grasp.shape[0], 6, -1
    )
    p = np.matmul(np.swapaxes(flat, -1, -2), flat)
    q = np.matmul(gravity[:, None, :], flat).squeeze(1)
    return p, q


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    all_paths = sorted(
        glob.glob(str(args.input_root.resolve() / "**" / "*.npy"), recursive=True)
    )
    by_count = collections.defaultdict(list)
    loaded = {}
    for path in all_paths:
        data = np.load(path, allow_pickle=True).item()
        loaded[path] = data
        by_count[len(data["hand_cbody"])].append(path)
    if args.contact_count is None:
        contact_count = max(
            by_count, key=lambda count: (len(by_count[count]), -count)
        )
    else:
        contact_count = args.contact_count
    paths = by_count[contact_count][: args.batch_size]
    if len(paths) < args.batch_size:
        raise SystemExit(
            f"Only {len(paths)} samples have contact_count={contact_count}"
        )
    data_batch = [loaded[path] for path in paths]
    position_np = np.stack(
        [np.asarray(data["obj_cpn_w"][:, :3], dtype=np.float64) for data in data_batch]
    )
    normal_np = np.stack(
        [np.asarray(data["obj_cpn_w"][:, 3:], dtype=np.float64) for data in data_batch]
    )
    center_np = np.stack(
        [np.asarray(data["ext_center"], dtype=np.float32) for data in data_batch]
    )
    gravity_np = np.stack(
        [np.asarray(data["ext_wrench"], dtype=np.float32) for data in data_batch]
    )

    qp = ContactQPTorch([0.1, 0.0], runtime_backend="exact_cache")
    qp.set_num_contact(contact_count)
    e_np = qp.E_matrix
    eager_preprocess = ReferenceGraspMatrixModule().to(device)
    eager_residual = WrenchResidualModule().to(device)
    batched_preprocess = BatchedGraspMatrixModule().to(device)
    batched_residual = BatchedWrenchResidualModule().to(device)

    reference_position = torch.tensor(
        position_np, dtype=torch.float64, device=device, requires_grad=True
    )
    reference_normal = torch.tensor(
        normal_np, dtype=torch.float64, device=device, requires_grad=True
    )
    centers = torch.tensor(center_np, dtype=torch.float32, device=device)
    gravities = torch.tensor(gravity_np, dtype=torch.float32, device=device)
    e_matrix = torch.tensor(e_np, dtype=torch.float32, device=device)
    reference_grasps = torch.stack(
        [
            eager_preprocess(reference_position[i], reference_normal[i], centers[i])
            for i in range(args.batch_size)
        ]
    )
    reference_grasps_np = reference_grasps.detach().cpu().numpy()
    solutions = []
    for index in range(args.batch_size):
        solution = solve_qp_numpy_interface(
            reference_grasps_np[index],
            gravity_np[index],
            qp.G_matrix,
            e_np,
            qp.h_matrix,
            "clarabel",
            backend="clarabel_cpu",
        )
        if solution is None:
            raise RuntimeError(f"Reference solution is None for {paths[index]}")
        solutions.append(solution.reshape(-1, 6))
    solutions_np = np.stack(solutions)
    solution_t = torch.tensor(solutions_np, dtype=torch.float32, device=device)
    reference_errors = torch.stack(
        [
            eager_residual(
                reference_grasps[i], solution_t[i], e_matrix, gravities[i]
            )
            for i in range(args.batch_size)
        ]
    )
    reference_errors.square().sum().backward()
    reference_position_grad = reference_position.grad.detach().clone()
    reference_normal_grad = reference_normal.grad.detach().clone()

    batched_position = torch.tensor(
        position_np, dtype=torch.float64, device=device, requires_grad=True
    )
    batched_normal = torch.tensor(
        normal_np, dtype=torch.float64, device=device, requires_grad=True
    )
    batched_grasps = batched_preprocess(
        batched_position, batched_normal, centers
    )
    batched_grasps_np = batched_grasps.detach().cpu().numpy()
    batched_errors = batched_residual(
        batched_grasps, solution_t, e_matrix, gravities
    )
    batched_errors.square().sum().backward()
    torch.cuda.synchronize(device)

    reference_p, reference_q = solver_matrices(
        reference_grasps_np, e_np, gravity_np
    )
    batched_p, batched_q = solver_matrices(
        batched_grasps_np, e_np, gravity_np
    )
    stages = {
        "grasp_matrix_fp32": report(reference_grasps_np, batched_grasps_np),
        "clarabel_P_fp64": report(reference_p, batched_p),
        "clarabel_q_fp64": report(reference_q, batched_q),
        "wrench_error_fp32": report(
            reference_errors.detach().cpu().numpy(),
            batched_errors.detach().cpu().numpy(),
        ),
        "position_grad_fp64": report(
            reference_position_grad.cpu().numpy(),
            batched_position.grad.detach().cpu().numpy(),
        ),
        "normal_grad_fp64": report(
            reference_normal_grad.cpu().numpy(),
            batched_normal.grad.detach().cpu().numpy(),
        ),
    }

    def run_reference():
        position = torch.tensor(
            position_np, dtype=torch.float64, device=device, requires_grad=True
        )
        normal = torch.tensor(
            normal_np, dtype=torch.float64, device=device, requires_grad=True
        )
        for index in range(args.batch_size):
            grasp = eager_preprocess(position[index], normal[index], centers[index])
            # Preserve the per-sample CPU-solver synchronization boundary.
            grasp.detach().cpu().numpy()
            solution = torch.from_numpy(solutions_np[index]).to(
                dtype=torch.float32, device=device
            )
            error = eager_residual(grasp, solution, e_matrix, gravities[index])
            error.square().backward()

    def run_batched():
        position = torch.tensor(
            position_np, dtype=torch.float64, device=device, requires_grad=True
        )
        normal = torch.tensor(
            normal_np, dtype=torch.float64, device=device, requires_grad=True
        )
        grasp = batched_preprocess(position, normal, centers)
        # One batch crosses the CPU-solver boundary.  Actual Clarabel work is
        # identical and deliberately excluded from both timings.
        grasp.detach().cpu().numpy()
        solution = torch.from_numpy(solutions_np).to(
            dtype=torch.float32, device=device
        )
        errors = batched_residual(grasp, solution, e_matrix, gravities)
        errors.square().sum().backward()

    for _ in range(3):
        run_reference()
        run_batched()
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(args.timing_repeats):
        run_reference()
    torch.cuda.synchronize(device)
    reference_seconds = time.perf_counter() - start
    start = time.perf_counter()
    for _ in range(args.timing_repeats):
        run_batched()
    torch.cuda.synchronize(device)
    batched_seconds = time.perf_counter() - start

    all_equal = all(stage["bitwise_equal"] for stage in stages.values())
    print(
        json.dumps(
            {
                "device": str(device),
                "batch_size": args.batch_size,
                "contact_count": contact_count,
                "all_stages_bitwise_equal": all_equal,
                "stages": stages,
                "timing": {
                    "repeats": args.timing_repeats,
                    "reference_seconds": reference_seconds,
                    "batched_seconds": batched_seconds,
                    "speedup": reference_seconds / batched_seconds,
                    "reference_samples_per_second": (
                        args.batch_size * args.timing_repeats / reference_seconds
                    ),
                    "batched_samples_per_second": (
                        args.batch_size * args.timing_repeats / batched_seconds
                    ),
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    if not all_equal:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
