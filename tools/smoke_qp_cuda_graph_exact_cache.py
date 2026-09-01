#!/usr/bin/env python3
"""Small H100 smoke for the integration-ready exact QP graph cache."""

from __future__ import annotations

import argparse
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-contact-graphs", type=int, default=3)
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    by_count = {}
    for path in sorted(glob.glob(str(args.input_root.resolve() / "**" / "*.npy"), recursive=True)):
        data = np.load(path, allow_pickle=True).item()
        by_count.setdefault(len(data["hand_cbody"]), (path, data))
    if not by_count:
        raise SystemExit("No real inputs found")

    # Revisit the first two counts after sweeping all counts.  With a bounded
    # cache this forces genuine LRU recapture; with an unbounded cache it proves
    # hits.  Both policies must remain numerically exact.
    counts = sorted(by_count)
    sequence = counts + counts[:2]
    reference_preprocess = ReferenceGraspMatrixModule().to(device)
    reference_residual = WrenchResidualModule().to(device)
    before_allocated = torch.cuda.memory_allocated(device)
    before_reserved = torch.cuda.memory_reserved(device)
    glue = ExactCudaGraphQPGlue(
        device, max_contact_graphs=args.max_contact_graphs
    )
    reports = []

    for count in sequence:
        path, data = by_count[count]
        position_np = data["obj_cpn_w"][:, :3].astype(np.float64)
        normal_np = data["obj_cpn_w"][:, 3:].astype(np.float64)
        center_np = data["ext_center"].astype(np.float32)
        gravity_np = data["ext_wrench"].astype(np.float32)
        qp = ContactQPTorch([0.1, 0.0], runtime_backend="exact_cache")
        qp.set_num_contact(count)

        ref_position = torch.tensor(
            position_np, dtype=torch.float64, device=device, requires_grad=True
        )
        ref_normal = torch.tensor(
            normal_np, dtype=torch.float64, device=device, requires_grad=True
        )
        center = torch.tensor(center_np, dtype=torch.float32, device=device)
        gravity = torch.tensor(gravity_np, dtype=torch.float32, device=device)
        e_matrix = torch.tensor(qp.E_matrix, dtype=torch.float32, device=device)
        ref_grasp = reference_preprocess(ref_position, ref_normal, center)
        ref_grasp_np = ref_grasp.detach().cpu().numpy()
        solution_np = solve_qp_numpy_interface(
            ref_grasp_np,
            gravity_np,
            qp.G_matrix,
            qp.E_matrix,
            qp.h_matrix,
            "clarabel",
            backend="clarabel_cpu",
        )
        if solution_np is None:
            raise RuntimeError(f"Clarabel returned None for {path}")
        solution = torch.tensor(
            solution_np.reshape(-1, 6), dtype=torch.float32, device=device
        )
        ref_error = reference_residual(
            ref_grasp, solution, e_matrix, gravity
        )
        ref_error.square().backward()

        graph_position = torch.tensor(
            position_np, dtype=torch.float64, device=device, requires_grad=True
        )
        graph_normal = torch.tensor(
            normal_np, dtype=torch.float64, device=device, requires_grad=True
        )
        graph_grasp = glue.preprocess(
            graph_position, graph_normal, center
        )
        graph_error = glue.residual(
            graph_grasp, solution, e_matrix, gravity
        )
        graph_error.square().backward()
        torch.cuda.synchronize(device)

        stage_equal = {
            "grasp": bool(torch.equal(ref_grasp, graph_grasp)),
            "error": bool(torch.equal(ref_error, graph_error)),
            "position_grad": bool(
                torch.equal(ref_position.grad, graph_position.grad)
            ),
            "normal_grad": bool(
                torch.equal(ref_normal.grad, graph_normal.grad)
            ),
        }
        reports.append(
            {
                "contact_count": count,
                "path": path,
                "stages_bitwise": stage_equal,
                "all_bitwise": all(stage_equal.values()),
            }
        )

    torch.cuda.synchronize(device)
    after_allocated = torch.cuda.memory_allocated(device)
    after_reserved = torch.cuda.memory_reserved(device)
    stats = glue.stats()
    all_bitwise = all(report["all_bitwise"] for report in reports)
    print(
        json.dumps(
            {
                "device": str(device),
                "sequence": sequence,
                "all_bitwise": all_bitwise,
                "reports": reports,
                "cache": {
                    "graph_pairs": stats.graph_pairs,
                    "contact_counts": stats.contact_counts,
                    "hits": stats.cache_hits,
                    "misses": stats.cache_misses,
                    "evictions": stats.evictions,
                    "capture_seconds": stats.capture_seconds,
                },
                "memory": {
                    "allocated_delta_bytes": after_allocated - before_allocated,
                    "reserved_delta_bytes": after_reserved - before_reserved,
                    "allocated_after_bytes": after_allocated,
                    "reserved_after_bytes": after_reserved,
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    if not all_bitwise:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
