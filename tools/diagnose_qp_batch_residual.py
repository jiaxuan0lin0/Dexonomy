#!/usr/bin/env python3
"""FP32/FP64 stage oracle for the cross-sample QP residual divergence."""

from __future__ import annotations

import argparse
import collections
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch

from dexonomy.qp.qp_batch_residual_oracle import (
    ExactUnrolledBatchedResidual,
    fully_batched_residual_stages,
    hybrid_exact_reduction_stages,
    loop_reference_residual_stages,
    make_graphed_exact_unrolled_residual,
)
from dexonomy.qp.qp_cuda_graph_prototype import ReferenceGraspMatrixModule
from dexonomy.qp.qp_single import ContactQPTorch, solve_qp_numpy_interface


def _array_report(reference, candidate):
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    return {
        "bitwise_equal": bool(np.array_equal(reference, candidate)),
        "max_abs_error": float(
            np.max(np.abs(reference - candidate), initial=0.0)
        ),
        "reference_dtype": str(reference.dtype),
        "candidate_dtype": str(candidate.dtype),
    }


def _select_layout_round_robin(root: Path, count: int, batch_size: int):
    buckets = collections.defaultdict(list)
    for path in sorted(glob.glob(str(root.resolve() / "**" / "*.npy"), recursive=True)):
        data = np.load(path, allow_pickle=True).item()
        if len(data["hand_cbody"]) == count:
            buckets[tuple(data["hand_cbody"])].append((path, data))
    selected = []
    depth = 0
    ordered = [buckets[key] for key in sorted(buckets, key=repr)]
    while len(selected) < batch_size:
        for bucket in ordered:
            if depth < len(bucket):
                selected.append(bucket[depth])
                if len(selected) == batch_size:
                    break
        else:
            depth += 1
            continue
        if len(selected) == batch_size:
            break
    if len(selected) < batch_size:
        raise RuntimeError(f"Only found {len(selected)} NC={count} samples")
    return selected, len(buckets)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--contact-count", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--timing-repeats", type=int, default=100)
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    selected, layout_count = _select_layout_round_robin(
        args.input_root, args.contact_count, args.batch_size
    )
    data_batch = [data for _, data in selected]
    position_np = np.stack(
        [data["obj_cpn_w"][:, :3].astype(np.float64) for data in data_batch]
    )
    normal_np = np.stack(
        [data["obj_cpn_w"][:, 3:].astype(np.float64) for data in data_batch]
    )
    center_np = np.stack([data["ext_center"] for data in data_batch]).astype(np.float32)
    gravity_np = np.stack([data["ext_wrench"] for data in data_batch]).astype(np.float32)

    position = torch.tensor(position_np, dtype=torch.float64, device=device)
    normal = torch.tensor(normal_np, dtype=torch.float64, device=device)
    center = torch.tensor(center_np, dtype=torch.float32, device=device)
    gravity = torch.tensor(gravity_np, dtype=torch.float32, device=device)
    reference_grasp = ReferenceGraspMatrixModule().to(device)
    grasp = torch.stack(
        [
            reference_grasp(position[index], normal[index], center[index])
            for index in range(args.batch_size)
        ]
    ).detach()

    qp = ContactQPTorch([0.1, 0.0], runtime_backend="exact_cache")
    qp.set_num_contact(args.contact_count)
    e_matrix = torch.tensor(qp.E_matrix, dtype=torch.float32, device=device)
    solutions = []
    grasp_np = grasp.cpu().numpy()
    for index in range(args.batch_size):
        solution = solve_qp_numpy_interface(
            grasp_np[index],
            gravity_np[index],
            qp.G_matrix,
            qp.E_matrix,
            qp.h_matrix,
            "clarabel",
            backend="clarabel_cpu",
        )
        if solution is None:
            raise RuntimeError(f"Clarabel returned None for {selected[index][0]}")
        solutions.append(solution.reshape(-1, 6))
    solution = torch.tensor(
        np.stack(solutions), dtype=torch.float32, device=device
    )

    reference_input = grasp.detach().clone().requires_grad_(True)
    reference = loop_reference_residual_stages(
        reference_input, solution, e_matrix, gravity
    )
    reference["error"].square().sum().backward()
    reference_grad = reference_input.grad.detach().cpu().numpy()

    reports = {}
    for name, stage_function in (
        ("fully_batched", fully_batched_residual_stages),
        ("hybrid_exact_reduction", hybrid_exact_reduction_stages),
    ):
        candidate_input = grasp.detach().clone().requires_grad_(True)
        candidate = stage_function(candidate_input, solution, e_matrix, gravity)
        candidate["error"].square().sum().backward()
        stage_reports = {
            stage: _array_report(
                reference[stage].detach().cpu().numpy(),
                candidate[stage].detach().cpu().numpy(),
            )
            for stage in reference
        }
        stage_reports["grasp_grad"] = _array_report(
            reference_grad, candidate_input.grad.detach().cpu().numpy()
        )
        reports[name] = stage_reports

    unrolled_input = grasp.detach().clone().requires_grad_(True)
    unrolled = ExactUnrolledBatchedResidual(args.batch_size).to(device)(
        unrolled_input, solution, e_matrix, gravity
    )
    unrolled.square().sum().backward()
    reports["unrolled_eager"] = {
        "error": _array_report(
            reference["error"].detach().cpu().numpy(),
            unrolled.detach().cpu().numpy(),
        ),
        "grasp_grad": _array_report(
            reference_grad, unrolled_input.grad.detach().cpu().numpy()
        ),
    }

    graphed_module = make_graphed_exact_unrolled_residual(
        args.batch_size, args.contact_count, device
    )
    graphed_input = grasp.detach().clone().requires_grad_(True)
    graphed = graphed_module(graphed_input, solution, e_matrix, gravity)
    graphed.square().sum().backward()
    torch.cuda.synchronize(device)
    reports["unrolled_cuda_graph"] = {
        "error": _array_report(
            reference["error"].detach().cpu().numpy(),
            graphed.detach().cpu().numpy(),
        ),
        "grasp_grad": _array_report(
            reference_grad, graphed_input.grad.detach().cpu().numpy()
        ),
    }

    timing = {}
    timing_modules = {
        "fully_batched": lambda value: fully_batched_residual_stages(
            value, solution, e_matrix, gravity
        )["error"],
        "hybrid_exact_reduction": lambda value: hybrid_exact_reduction_stages(
            value, solution, e_matrix, gravity
        )["error"],
        "unrolled_eager": ExactUnrolledBatchedResidual(args.batch_size).to(device),
        "unrolled_cuda_graph": graphed_module,
    }

    def invoke(module, value):
        if isinstance(module, ExactUnrolledBatchedResidual):
            return module(value, solution, e_matrix, gravity)
        if module is graphed_module:
            return module(value, solution, e_matrix, gravity)
        return module(value)

    if args.timing_repeats > 0:
        for name, module in timing_modules.items():
            value = grasp.detach().clone().requires_grad_(True)
            for _ in range(3):
                value.grad = None
                invoke(module, value).square().sum().backward()
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            for _ in range(args.timing_repeats):
                value.grad = None
                invoke(module, value).square().sum().backward()
            torch.cuda.synchronize(device)
            seconds = time.perf_counter() - start
            timing[name] = {
                "seconds": seconds,
                "batch_iterations_per_second": args.timing_repeats / seconds,
                "samples_per_second": (
                    args.timing_repeats * args.batch_size / seconds
                ),
            }
        baseline_seconds = timing["unrolled_eager"]["seconds"]
        for item in timing.values():
            item["speedup_vs_exact_unrolled_eager"] = (
                baseline_seconds / item["seconds"]
            )

    first_fully_batched_divergence = next(
        (
            stage
            for stage, stage_report in reports["fully_batched"].items()
            if not stage_report["bitwise_equal"]
        ),
        None,
    )
    exact_candidates = {
        name: all(stage["bitwise_equal"] for stage in stages.values())
        for name, stages in reports.items()
    }
    print(
        json.dumps(
            {
                "device": str(device),
                "contact_count": args.contact_count,
                "batch_size": args.batch_size,
                "real_layouts_covered": layout_count,
                "first_fully_batched_divergence": first_fully_batched_divergence,
                "exact_candidates": exact_candidates,
                "reports": reports,
                "timing_repeats": args.timing_repeats,
                "timing": timing,
            },
            indent=2,
            sort_keys=True,
        )
    )
    if not exact_candidates["unrolled_cuda_graph"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
