#!/usr/bin/env python3
"""Record dtypes at the CPU/GPU boundaries of the baseline ADMM path."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dexonomy.op.gen_grasp_admm import (
    get_closest_triangles,
    load_obj_trimesh,
    point_to_triangle_simple,
)
from dexonomy.qp.qp_single import ContactQPTorch


def describe(value) -> dict[str, object]:
    return {
        "type": type(value).__name__,
        "dtype": str(value.dtype),
        "shape": list(value.shape),
        "device": str(value.device) if isinstance(value, torch.Tensor) else "cpu",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("ERROR: benchmark must run inside a Slurm allocation")
    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA is unavailable")

    torch.set_default_device("cuda:0")
    data = np.load(args.input, allow_pickle=True).item()
    mesh, vertices, normals, faces = load_obj_trimesh(data)
    points_np = np.asarray(data["obj_cpn_w"][:, :3])
    points = torch.zeros(points_np.shape)
    points.copy_(torch.from_numpy(points_np))
    closest, distance, triangle_vertices, triangle_normals = get_closest_triangles(
        mesh, points.detach().cpu().numpy(), vertices, normals, faces
    )
    projected_distance, projected_points, projected_normals = (
        point_to_triangle_simple(points, triangle_vertices, triangle_normals)
    )

    qp_arguments: dict[str, dict[str, object]] = {}

    def capture_qp(grasp_matrix, gravity, g_matrix, e_matrix, h_matrix, solver_type):
        qp_arguments.update(
            {
                "grasp_matrix_cpu_interface": describe(grasp_matrix),
                "gravity_cpu_interface": describe(np.asarray(gravity)),
                "G_matrix": describe(g_matrix),
                "E_matrix": describe(e_matrix),
                "h_matrix": describe(h_matrix),
            }
        )
        return np.zeros(grasp_matrix.shape[0] * 6, dtype=np.float64)

    solver = ContactQPTorch([0.1, 0.0])
    with patch("dexonomy.qp.qp_single.solve_qp_numpy_interface", capture_qp):
        qp_result = solver.solve(
            projected_points,
            -projected_normals,
            data["ext_wrench"],
            data["ext_center"],
        )

    report = {
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "input": args.input.as_posix(),
        "torch_default_dtype": str(torch.get_default_dtype()),
        "numpy_default_float_dtype": str(np.asarray([1.0]).dtype),
        "input_obj_contact_points": describe(points_np),
        "admm_points": describe(points),
        "mesh_vertices": describe(vertices),
        "mesh_normals": describe(normals),
        "mesh_faces": describe(faces),
        "trimesh_closest": describe(closest),
        "trimesh_distance": describe(distance),
        "triangle_vertices": describe(triangle_vertices),
        "triangle_normals": describe(triangle_normals),
        "projected_distance": describe(projected_distance),
        "projected_points": describe(projected_points),
        "projected_normals": describe(projected_normals),
        "qp_result_returned_to_admm": describe(qp_result),
        "qp_cpu_interface": qp_arguments,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
