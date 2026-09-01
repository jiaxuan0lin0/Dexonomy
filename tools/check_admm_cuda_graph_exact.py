#!/usr/bin/env python3
"""Validate full object-projection/QP CUDA Graph islands on real meshes."""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch
import trimesh

from dexonomy.op.gen_grasp_admm import load_obj_trimesh
from dexonomy.qp.qp_cuda_graph_prototype import (
    ObjectProjectionGraspModule,
    ReferenceObjectProjectionGraspModule,
    WrenchResidualModule,
    make_graphed_admm_qp_modules,
)
from dexonomy.qp.qp_single import ContactQPTorch, solve_qp_numpy_interface


STAGES = (
    "distance_fp64",
    "projected_position_fp64",
    "projected_normal_fp64",
    "grasp_matrix_fp32",
    "clarabel_P_fp64",
    "clarabel_q_fp64",
    "wrench_error_fp32",
    "contact_point_grad_fp64",
)


def _report(reference, candidate):
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    return {
        "bitwise_equal": bool(np.array_equal(reference, candidate)),
        "max_abs_error": float(
            np.max(np.abs(reference - candidate), initial=0.0)
        ),
        "values": reference.size,
    }


def _solver_matrices(grasp_matrix, e_matrix, gravity):
    param_to_force = grasp_matrix @ e_matrix
    flat = np.transpose(param_to_force, (1, 0, 2)).reshape(6, -1)
    return flat.T @ flat, gravity @ flat


def parse_args():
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


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    paths = _stratified_paths(args.input_root, args.limit)
    if not paths:
        raise SystemExit("No inputs found")

    eager_projection = ReferenceObjectProjectionGraspModule().to(device)
    eager_residual = WrenchResidualModule().to(device)
    graph_cache = {}
    mesh_cache = {}
    totals = {
        name: {"bitwise_equal": True, "max_abs_error": 0.0, "values": 0}
        for name in STAGES
    }
    first_mismatch = None
    solved = 0
    solution_none = 0
    timing_case = None

    for path in paths:
        data = np.load(path, allow_pickle=True).item()
        count = len(data["hand_cbody"])
        if count not in graph_cache:
            graph_cache[count] = make_graphed_admm_qp_modules(count, device)
        graph_projection, graph_residual = graph_cache[count]

        scene_path = str(data["scene_path"])
        cached_mesh = mesh_cache.get(scene_path)
        if cached_mesh is None:
            mesh, vertices, normals, faces = load_obj_trimesh(data, False)
            cached_mesh = (
                mesh,
                vertices.numpy(),
                normals.numpy(),
                faces.numpy(),
            )
            mesh_cache[scene_path] = cached_mesh
        mesh, vertices, normals, faces = cached_mesh
        points_np = np.asarray(data["obj_cpn_w"][:, :3], dtype=np.float32)
        _, _, face_ids = trimesh.proximity.closest_point(mesh, points_np)
        triangles_np = vertices[faces[face_ids]]
        triangle_normals_np = normals[faces[face_ids]]
        center_np = np.asarray(data["ext_center"], dtype=np.float32)
        gravity_np = np.asarray(data["ext_wrench"], dtype=np.float32)

        qp = ContactQPTorch([0.1, 0.0], runtime_backend="exact_cache")
        qp.set_num_contact(count)
        e_np = qp.E_matrix
        center = torch.tensor(center_np, dtype=torch.float32, device=device)
        gravity = torch.tensor(gravity_np, dtype=torch.float32, device=device)
        e_matrix = torch.tensor(e_np, dtype=torch.float32, device=device)
        triangles = torch.tensor(triangles_np, dtype=torch.float64, device=device)
        triangle_normals = torch.tensor(
            triangle_normals_np, dtype=torch.float64, device=device
        )

        eager_points = torch.tensor(
            points_np, dtype=torch.float32, device=device, requires_grad=True
        )
        eager_outputs = eager_projection(
            eager_points, triangles, triangle_normals, center
        )
        eager_grasp_np = eager_outputs[3].detach().cpu().numpy()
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
            solution_none += 1
            continue
        solution = torch.tensor(
            solution_np.reshape(-1, 6), dtype=torch.float32, device=device
        )
        eager_error = eager_residual(
            eager_outputs[3], solution, e_matrix, gravity
        )
        eager_error.square().backward()

        graph_points = torch.tensor(
            points_np, dtype=torch.float32, device=device, requires_grad=True
        )
        graph_outputs = graph_projection(
            graph_points, triangles, triangle_normals, center
        )
        graph_grasp_np = graph_outputs[3].detach().cpu().numpy()
        graph_error = graph_residual(
            graph_outputs[3], solution, e_matrix, gravity
        )
        graph_error.square().backward()
        torch.cuda.synchronize(device)

        eager_p, eager_q = _solver_matrices(eager_grasp_np, e_np, gravity_np)
        graph_p, graph_q = _solver_matrices(graph_grasp_np, e_np, gravity_np)
        case_reports = {
            "distance_fp64": _report(
                eager_outputs[0].detach().cpu().numpy(),
                graph_outputs[0].detach().cpu().numpy(),
            ),
            "projected_position_fp64": _report(
                eager_outputs[1].detach().cpu().numpy(),
                graph_outputs[1].detach().cpu().numpy(),
            ),
            "projected_normal_fp64": _report(
                eager_outputs[2].detach().cpu().numpy(),
                graph_outputs[2].detach().cpu().numpy(),
            ),
            "grasp_matrix_fp32": _report(eager_grasp_np, graph_grasp_np),
            "clarabel_P_fp64": _report(eager_p, graph_p),
            "clarabel_q_fp64": _report(eager_q, graph_q),
            "wrench_error_fp32": _report(
                eager_error.detach().cpu().numpy(),
                graph_error.detach().cpu().numpy(),
            ),
            "contact_point_grad_fp64": _report(
                eager_points.grad.detach().cpu().numpy(),
                graph_points.grad.detach().cpu().numpy(),
            ),
        }
        for name, report in case_reports.items():
            target = totals[name]
            target["bitwise_equal"] &= report["bitwise_equal"]
            target["max_abs_error"] = max(
                target["max_abs_error"], report["max_abs_error"]
            )
            target["values"] += report["values"]
            if not report["bitwise_equal"] and first_mismatch is None:
                first_mismatch = {"path": path, "stage": name, **report}
        solved += 1
        if timing_case is None:
            timing_case = (
                points_np,
                triangles,
                triangle_normals,
                center,
                solution,
                e_matrix,
                gravity,
                graph_projection,
                graph_residual,
            )

    timing = None
    if timing_case is not None and args.timing_repeats:
        (
            points_np,
            triangles,
            triangle_normals,
            center,
            solution,
            e_matrix,
            gravity,
            graph_projection,
            graph_residual,
        ) = timing_case

        def run_pair(projection, residual):
            points = torch.tensor(
                points_np, dtype=torch.float32, device=device, requires_grad=True
            )
            outputs = projection(points, triangles, triangle_normals, center)
            outputs[3].detach().cpu().numpy()
            error = residual(outputs[3], solution, e_matrix, gravity)
            error.square().backward()

        for _ in range(5):
            run_pair(eager_projection, eager_residual)
            run_pair(graph_projection, graph_residual)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(args.timing_repeats):
            run_pair(eager_projection, eager_residual)
        torch.cuda.synchronize(device)
        eager_seconds = time.perf_counter() - start
        start = time.perf_counter()
        for _ in range(args.timing_repeats):
            run_pair(graph_projection, graph_residual)
        torch.cuda.synchronize(device)
        graph_seconds = time.perf_counter() - start
        timing = {
            "repeats": args.timing_repeats,
            "eager_seconds": eager_seconds,
            "cuda_graph_seconds": graph_seconds,
            "speedup": eager_seconds / graph_seconds,
        }

    all_equal = all(item["bitwise_equal"] for item in totals.values())
    print(
        json.dumps(
            {
                "device": str(device),
                "inputs": len(paths),
                "solved_cases": solved,
                "solution_none_cases": solution_none,
                "captured_contact_counts": sorted(graph_cache),
                "all_stages_bitwise_equal": all_equal,
                "first_mismatch": first_mismatch,
                "stages": totals,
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
