#!/usr/bin/env python3
"""Reduced-volume Trimesh/Warp closest-point correctness microbenchmark."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import trimesh

from dexonomy.op.gen_grasp_admm import load_obj_trimesh, point_to_triangle_simple
from dexonomy.util.warp_util import WarpMeshClosest


def stats(values: list[float]) -> dict[str, float]:
    array = np.asarray(values)
    return {
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": float(np.max(array)),
    }


def query_points(
    mesh: trimesh.Trimesh, contact: np.ndarray, seed: int
) -> tuple[np.ndarray, list[str]]:
    state = np.random.get_state()
    np.random.seed(seed)
    surface, face_ids = trimesh.sample.sample_surface(mesh, 64)
    np.random.set_state(state)
    normals = mesh.face_normals[face_ids]
    diagonal = np.linalg.norm(mesh.bounds[1] - mesh.bounds[0])
    vertices = np.asarray(mesh.vertices)[:32]
    edges = np.asarray(mesh.vertices)[np.asarray(mesh.edges_unique[:32])].mean(axis=1)
    points = np.asarray(
        np.concatenate(
            [
                contact,
                surface,
                surface + normals * diagonal * 1.0e-4,
                surface - normals * diagonal * 1.0e-4,
                vertices,
                edges,
            ]
        ),
        dtype=np.float32,
    )
    labels = (
        ["contact"] * len(contact)
        + ["surface"] * len(surface)
        + ["outside"] * len(surface)
        + ["inside"] * len(surface)
        + ["vertex"] * len(vertices)
        + ["edge"] * len(edges)
    )
    return points, labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-meshes", default=8, type=int)
    parser.add_argument("--timing-repeats", default=100, type=int)
    parser.add_argument("--scene-contains")
    args = parser.parse_args()

    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("ERROR: benchmark must run inside Slurm")
    if os.uname().nodename.split(".")[0] != "crane7":
        raise SystemExit("ERROR: benchmark must run on crane7")
    torch.set_default_device("cuda:0")

    manifest = json.loads(args.manifest.read_text())
    selected = []
    seen_scenes = set()
    for entry in manifest["entries"]:
        path = args.source_root / entry["path"]
        data = np.load(path, allow_pickle=True).item()
        if args.scene_contains and args.scene_contains not in data["scene_path"]:
            continue
        if data["scene_path"] in seen_scenes:
            continue
        seen_scenes.add(data["scene_path"])
        selected.append((path, data))
        if len(selected) == args.max_meshes:
            break

    cp_errors: list[float] = []
    distance_errors: list[float] = []
    normal_angle_errors: list[float] = []
    normalized_errors: list[float] = []
    category_errors: dict[str, list[float]] = {}
    face_total = 0
    face_mismatches = 0
    brute_cpu_errors: list[float] = []
    brute_warp_errors: list[float] = []
    cpu_seconds = 0.0
    warp_seconds = 0.0
    mesh_reports = []

    for mesh_index, (input_path, data) in enumerate(selected):
        mesh, vertices, normals, faces = load_obj_trimesh(data)
        points_np, labels = query_points(
            mesh, data["obj_cpn_w"][:, :3], 12 + mesh_index
        )
        points = torch.as_tensor(points_np, dtype=torch.float32, device="cuda:0")
        warp_query = WarpMeshClosest(
            mesh, vertices, normals, faces, torch.device("cuda:0")
        )

        cpu_closest, cpu_distance, cpu_faces = trimesh.proximity.closest_point(
            mesh, points_np
        )
        (
            warp_closest,
            warp_distance,
            warp_triangles,
            warp_normals,
            warp_faces,
            _,
        ) = warp_query.query(points)
        torch.cuda.synchronize()
        warp_closest_np = warp_closest.cpu().numpy()
        warp_distance_np = warp_distance.cpu().numpy()
        warp_faces_np = warp_faces.cpu().numpy()

        cpu_face_tensor = torch.as_tensor(cpu_faces, dtype=torch.int64, device="cuda:0")
        gpu_faces = faces.to(device="cuda:0")
        cpu_triangles = vertices[gpu_faces[cpu_face_tensor]]
        cpu_normals = normals[gpu_faces[cpu_face_tensor]]
        _, _, cpu_interp = point_to_triangle_simple(
            points, cpu_triangles, cpu_normals
        )
        _, _, warp_interp = point_to_triangle_simple(
            points, warp_triangles, warp_normals
        )
        cosines = torch.sum(cpu_interp * warp_interp, dim=1).clamp(-1.0, 1.0)
        angles = torch.rad2deg(torch.acos(cosines)).cpu().numpy()

        point_error = np.linalg.norm(cpu_closest - warp_closest_np, axis=1)
        distance_error = np.abs(cpu_distance - warp_distance_np)
        diagonal = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
        cp_errors.extend(point_error.tolist())
        distance_errors.extend(distance_error.tolist())
        normal_angle_errors.extend(angles.tolist())
        normalized_errors.extend((point_error / diagonal).tolist())
        for label, error in zip(labels, point_error):
            category_errors.setdefault(label, []).append(float(error))
        face_total += len(cpu_faces)
        face_mismatches += int(np.count_nonzero(cpu_faces != warp_faces_np))
        brute_mask = (point_error > 2.0e-6) | (cpu_faces != warp_faces_np)
        for point_id in np.flatnonzero(brute_mask):
            tiled_point = np.repeat(
                points_np[point_id][None, :], len(mesh.faces), axis=0
            ).astype(np.float64)
            candidates = trimesh.triangles.closest_point(
                np.asarray(mesh.triangles, dtype=np.float64), tiled_point
            )
            distances = np.linalg.norm(candidates - points_np[point_id], axis=1)
            reference = candidates[int(np.argmin(distances))]
            brute_cpu_errors.append(
                float(np.linalg.norm(cpu_closest[point_id] - reference))
            )
            brute_warp_errors.append(
                float(np.linalg.norm(warp_closest_np[point_id] - reference))
            )

        for _ in range(3):
            trimesh.proximity.closest_point(mesh, points_np)
            warp_query.query(points)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(args.timing_repeats):
            trimesh.proximity.closest_point(mesh, points_np)
        cpu_seconds += time.perf_counter() - start
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(args.timing_repeats):
            warp_query.query(points)
        torch.cuda.synchronize()
        warp_seconds += time.perf_counter() - start
        mesh_reports.append(
            {
                "input": input_path.as_posix(),
                "points": len(points_np),
                "vertices": len(mesh.vertices),
                "faces": len(mesh.faces),
                "watertight": bool(mesh.is_watertight),
                "convex": bool(mesh.is_convex),
                "bbox_diagonal_m": diagonal,
            }
        )

    report = {
        "schema_version": 1,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "mesh_count": len(selected),
        "point_count": len(cp_errors),
        "timing_repeats_per_mesh": args.timing_repeats,
        "closest_point_error_m": stats(cp_errors),
        "distance_error_m": stats(distance_errors),
        "normal_angle_error_degrees": stats(normal_angle_errors),
        "closest_point_error_over_bbox_diagonal": stats(normalized_errors),
        "closest_point_error_m_by_category": {
            key: stats(values) for key, values in sorted(category_errors.items())
        },
        "face_mismatch_count": face_mismatches,
        "face_mismatch_rate": face_mismatches / face_total,
        "brute_force_checked_points": len(brute_cpu_errors),
        "cpu_error_vs_brute_force_m": stats(brute_cpu_errors),
        "warp_error_vs_brute_force_m": stats(brute_warp_errors),
        "cpu_trimesh_seconds": cpu_seconds,
        "warp_seconds": warp_seconds,
        "speedup": cpu_seconds / warp_seconds,
        "meshes": mesh_reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
