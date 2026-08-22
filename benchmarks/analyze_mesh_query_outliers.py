#!/usr/bin/env python3
"""Forensic analysis of Warp closest-point outliers against FP64 brute force."""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import trimesh

from benchmark_mesh_query import query_points
from dexonomy.op.gen_grasp_admm import load_obj_trimesh
from dexonomy.util.file_util import load_scene_cfg
from dexonomy.util.warp_util import WarpMeshClosest


def distribution(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "p99_9": float(np.percentile(values, 99.9)),
        "max": float(values.max()),
        "count_gt_2e-6": int(np.count_nonzero(values > 2.0e-6)),
        "count_gt_2e-5": int(np.count_nonzero(values > 2.0e-5)),
        "count_gt_1e-4": int(np.count_nonzero(values > 1.0e-4)),
    }


def warp_face_torch_refine(
    points: torch.Tensor, triangles: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Refine a Warp-selected face with bounded Torch point-triangle math."""
    a, b, c = triangles.unbind(dim=1)
    ab, ac, bc = b - a, c - a, c - b
    ap = points - a
    d00 = (ab * ab).sum(-1)
    d01 = (ab * ac).sum(-1)
    d02 = (ab * ap).sum(-1)
    d11 = (ac * ac).sum(-1)
    d12 = (ac * ap).sum(-1)
    eps = torch.as_tensor(1.0e-20, dtype=points.dtype, device=points.device)
    denominator = d00 * d11 - d01 * d01
    safe = torch.where(
        denominator.abs() > eps, denominator, torch.ones_like(denominator)
    )
    u = (d11 * d02 - d01 * d12) / safe
    v = (d00 * d12 - d01 * d02) / safe
    plane = a + u[:, None] * ab + v[:, None] * ac
    inside = (denominator.abs() > eps) & (u >= 0) & (v >= 0) & (u + v <= 1)

    t_ab = ((ap * ab).sum(-1) / (d00 + eps)).clamp(0, 1)
    t_ac = ((ap * ac).sum(-1) / (d11 + eps)).clamp(0, 1)
    bp = points - b
    d_bc = (bc * bc).sum(-1)
    t_bc = ((bp * bc).sum(-1) / (d_bc + eps)).clamp(0, 1)
    edge_points = torch.stack(
        [a + t_ab[:, None] * ab, a + t_ac[:, None] * ac, b + t_bc[:, None] * bc],
        dim=1,
    )
    edge_distances = torch.linalg.vector_norm(points[:, None, :] - edge_points, dim=-1)
    edge_id = edge_distances.argmin(dim=1)
    row = torch.arange(len(points), device=points.device)
    edge_closest = edge_points[row, edge_id]
    edge_bary = torch.stack(
        [
            torch.stack([1 - t_ab, t_ab, torch.zeros_like(t_ab)], dim=1),
            torch.stack([1 - t_ac, torch.zeros_like(t_ac), t_ac], dim=1),
            torch.stack([torch.zeros_like(t_bc), 1 - t_bc, t_bc], dim=1),
        ],
        dim=1,
    )[row, edge_id]
    plane_bary = torch.stack([1 - u - v, u, v], dim=1)
    closest = torch.where(inside[:, None], plane, edge_closest)
    bary = torch.where(inside[:, None], plane_bary, edge_bary)
    distance = torch.linalg.vector_norm(points - closest, dim=1)
    return closest, distance, bary


def interpolated_normals(
    normals: np.ndarray,
    faces: np.ndarray,
    face_ids: np.ndarray,
    bary: np.ndarray,
) -> np.ndarray:
    result = (normals[faces[face_ids]] * bary[:, :, None]).sum(axis=1)
    return result / np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1.0e-30)


def barycentric(triangle: np.ndarray, point: np.ndarray) -> np.ndarray:
    return trimesh.triangles.points_to_barycentric(
        triangle[None].astype(np.float64), point[None].astype(np.float64), method="cramer"
    )[0]


def brute_force(mesh: trimesh.Trimesh, point: np.ndarray, chunk: int = 4096):
    triangles = np.asarray(mesh.triangles, dtype=np.float64)
    best_distance = np.inf
    best_point = None
    best_face = -1
    all_distances = []
    for start in range(0, len(triangles), chunk):
        tri = triangles[start : start + chunk]
        tiled = np.repeat(point[None].astype(np.float64), len(tri), axis=0)
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        ab, ac, bc = b - a, c - a, c - b
        ap = tiled - a
        d00 = np.einsum("ij,ij->i", ab, ab)
        d01 = np.einsum("ij,ij->i", ab, ac)
        d02 = np.einsum("ij,ij->i", ab, ap)
        d11 = np.einsum("ij,ij->i", ac, ac)
        d12 = np.einsum("ij,ij->i", ac, ap)
        denominator = d00 * d11 - d01 * d01
        safe = np.where(np.abs(denominator) > 1.0e-30, denominator, 1.0)
        u = (d11 * d02 - d01 * d12) / safe
        v = (d00 * d12 - d01 * d02) / safe
        plane = a + u[:, None] * ab + v[:, None] * ac
        inside = (np.abs(denominator) > 1.0e-30) & (u >= 0) & (v >= 0) & (u + v <= 1)
        t_ab = np.clip(np.einsum("ij,ij->i", ap, ab) / (d00 + 1.0e-30), 0, 1)
        t_ac = np.clip(np.einsum("ij,ij->i", ap, ac) / (d11 + 1.0e-30), 0, 1)
        bp = tiled - b
        d_bc = np.einsum("ij,ij->i", bc, bc)
        t_bc = np.clip(np.einsum("ij,ij->i", bp, bc) / (d_bc + 1.0e-30), 0, 1)
        edge = np.stack(
            [a + t_ab[:, None] * ab, a + t_ac[:, None] * ac, b + t_bc[:, None] * bc],
            axis=1,
        )
        edge_id = np.linalg.norm(tiled[:, None] - edge, axis=2).argmin(axis=1)
        closest = edge[np.arange(len(tri)), edge_id]
        closest[inside] = plane[inside]
        distances = np.linalg.norm(closest - point, axis=1)
        all_distances.append(distances)
        index = int(np.argmin(distances))
        if distances[index] < best_distance:
            best_distance = float(distances[index])
            best_point = closest[index]
            best_face = start + index
    distances = np.concatenate(all_distances)
    return best_point, best_distance, best_face, distances


@dataclass
class Sample:
    mesh_index: int
    point_index: int
    category: str
    point: np.ndarray
    cpu_point: np.ndarray
    warp_point: np.ndarray
    cpu_distance: float
    warp_distance: float
    cpu_face: int
    warp_face: int
    cpu_bary: np.ndarray
    warp_bary: np.ndarray
    error: float
    diagonal: float


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--max-meshes", default=8, type=int)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or os.uname().nodename.split(".")[0] != "crane7":
        raise SystemExit("ERROR: run this diagnostic through Slurm on crane7")
    torch.set_default_device("cuda:0")

    manifest = json.loads(args.manifest.read_text())
    chosen = []
    seen = set()
    for entry in manifest["entries"]:
        path = args.source_root / entry["path"]
        data = np.load(path, allow_pickle=True).item()
        if data["scene_path"] in seen:
            continue
        seen.add(data["scene_path"])
        chosen.append((path, data))
        if len(chosen) == args.max_meshes:
            break

    samples: list[Sample] = []
    mesh_data = []
    metric_names = [
        "raw_cp",
        "raw_dist",
        "normal",
        "refine32_cp",
        "refine64_cp",
        "refine32_dist",
        "refine64_dist",
    ]
    metrics = {key: [] for key in metric_names}
    face_mismatches = 0
    ambiguity_flags = []

    for mesh_index, (input_path, data) in enumerate(chosen):
        mesh, vertices, normals, faces = load_obj_trimesh(data)
        points_np, labels = query_points(
            mesh, data["obj_cpn_w"][:, :3], 12 + mesh_index
        )
        points = torch.as_tensor(points_np, dtype=torch.float32, device="cuda:0")
        query = WarpMeshClosest(mesh, vertices, normals, faces, torch.device("cuda:0"))
        cpu_point, cpu_dist, cpu_face = trimesh.proximity.closest_point(
            mesh, points_np
        )
        raw_point, raw_dist, warp_tri64, _, warp_face, warp_uv = query.query(points)
        torch.cuda.synchronize()
        raw_point_np, raw_dist_np = raw_point.cpu().numpy(), raw_dist.cpu().numpy()
        warp_face_np, warp_uv_np = warp_face.cpu().numpy(), warp_uv.cpu().numpy()
        warp_bary = np.column_stack(
            [warp_uv_np[:, 0], warp_uv_np[:, 1], 1 - warp_uv_np.sum(1)]
        )
        cpu_bary = np.stack(
            [
                barycentric(mesh.triangles[f], point)
                for f, point in zip(cpu_face, cpu_point)
            ]
        )

        tri32 = warp_tri64.to(torch.float32)
        refine32, refine32_dist, refine32_bary = warp_face_torch_refine(
            points, tri32
        )
        refine64, refine64_dist, refine64_bary = warp_face_torch_refine(
            points.to(torch.float64), warp_tri64
        )
        refine32_np, refine64_np = refine32.cpu().numpy(), refine64.cpu().numpy()
        refine32_dist_np = refine32_dist.cpu().numpy()
        refine64_dist_np = refine64_dist.cpu().numpy()

        cpu_normal = interpolated_normals(
            np.asarray(mesh.vertex_normals),
            np.asarray(mesh.faces),
            cpu_face,
            cpu_bary,
        )
        warp_normal = interpolated_normals(
            np.asarray(mesh.vertex_normals),
            np.asarray(mesh.faces),
            warp_face_np,
            refine64_bary.cpu().numpy(),
        )
        angles = np.degrees(
            np.arccos(np.clip((cpu_normal * warp_normal).sum(1), -1, 1))
        )
        raw_error = np.linalg.norm(cpu_point - raw_point_np, axis=1)
        metrics["raw_cp"].extend(raw_error)
        metrics["raw_dist"].extend(np.abs(cpu_dist - raw_dist_np))
        metrics["normal"].extend(angles)
        metrics["refine32_cp"].extend(np.linalg.norm(cpu_point - refine32_np, axis=1))
        metrics["refine64_cp"].extend(np.linalg.norm(cpu_point - refine64_np, axis=1))
        metrics["refine32_dist"].extend(np.abs(cpu_dist - refine32_dist_np))
        metrics["refine64_dist"].extend(np.abs(cpu_dist - refine64_dist_np))
        face_mismatches += int(np.count_nonzero(cpu_face != warp_face_np))
        diagonal = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
        degenerate = (
            trimesh.triangles.area(mesh.triangles)
            <= diagonal * diagonal * 1.0e-14
        )
        ambiguity_flags.extend(
            (np.min(np.abs(warp_bary), axis=1) <= 1.0e-5)
            | degenerate[warp_face_np]
            | (np.linalg.norm(raw_point_np - refine64_np, axis=1) > 2.0e-6)
        )
        scene = load_scene_cfg(data["scene_path"])["scene"]
        mesh_path = Path(next(iter(scene.values()))["file_path"]).resolve()
        mesh_data.append((mesh, mesh_path, degenerate, input_path))
        for point_index in range(len(points_np)):
            samples.append(
                Sample(
                    mesh_index,
                    point_index,
                    labels[point_index],
                    points_np[point_index],
                    cpu_point[point_index],
                    raw_point_np[point_index],
                    float(cpu_dist[point_index]),
                    float(raw_dist_np[point_index]),
                    int(cpu_face[point_index]),
                    int(warp_face_np[point_index]),
                    cpu_bary[point_index],
                    warp_bary[point_index],
                    float(raw_error[point_index]),
                    diagonal,
                )
            )

    top = sorted(samples, key=lambda item: item.error, reverse=True)[:100]
    rows = []
    classes = {key: 0 for key in "ABCDEFGH"}
    gt_cpu_errors, gt_warp_errors = [], []
    gt_refine32_errors, gt_refine64_errors = [], []
    gt_cpu_distance_errors, gt_warp_distance_errors = [], []
    gt_refine32_distance_errors, gt_refine64_distance_errors = [], []
    gt_cpu_normal_errors, gt_warp_normal_errors = [], []
    detected_bad = 0
    for rank, sample in enumerate(top, 1):
        mesh, mesh_path, degenerate, input_path = mesh_data[sample.mesh_index]
        gt_point, gt_distance, gt_face, all_distances = brute_force(
            mesh, sample.point
        )
        tolerance = max(1.0e-12, sample.diagonal * 1.0e-9)
        equivalent_faces = np.flatnonzero(all_distances <= gt_distance + tolerance)
        cpu_gt = float(np.linalg.norm(sample.cpu_point - gt_point))
        warp_gt = float(np.linalg.norm(sample.warp_point - gt_point))
        point_t = torch.as_tensor(
            sample.point[None], dtype=torch.float64, device="cuda:0"
        )
        tri_t = torch.as_tensor(
            mesh.triangles[sample.warp_face][None].copy(),
            dtype=torch.float64,
            device="cuda:0",
        )
        refine64, refine64_distance, refine_bary = warp_face_torch_refine(
            point_t, tri_t
        )
        refine64_np = refine64[0].cpu().numpy()
        refine32, refine32_distance, _ = warp_face_torch_refine(
            point_t.float(), tri_t.float()
        )
        refine32_np = refine32[0].cpu().numpy()
        r32_gt = float(np.linalg.norm(refine32_np - gt_point))
        r64_gt = float(np.linalg.norm(refine64_np - gt_point))
        gt_bary = barycentric(mesh.triangles[gt_face], gt_point)
        gt_normal = interpolated_normals(
            np.asarray(mesh.vertex_normals),
            np.asarray(mesh.faces),
            np.asarray([gt_face]),
            gt_bary[None],
        )[0]
        cpu_normal = interpolated_normals(
            np.asarray(mesh.vertex_normals),
            np.asarray(mesh.faces),
            np.asarray([sample.cpu_face]),
            sample.cpu_bary[None],
        )[0]
        warp_normal = interpolated_normals(
            np.asarray(mesh.vertex_normals),
            np.asarray(mesh.faces),
            np.asarray([sample.warp_face]),
            refine_bary.cpu().numpy(),
        )[0]
        gt_cpu_normal_errors.append(
            float(
                np.degrees(
                    np.arccos(np.clip(np.dot(gt_normal, cpu_normal), -1, 1))
                )
            )
        )
        gt_warp_normal_errors.append(
            float(
                np.degrees(
                    np.arccos(np.clip(np.dot(gt_normal, warp_normal), -1, 1))
                )
            )
        )
        gt_cpu_errors.append(cpu_gt)
        gt_warp_errors.append(warp_gt)
        gt_refine32_errors.append(r32_gt)
        gt_refine64_errors.append(r64_gt)
        gt_cpu_distance_errors.append(abs(sample.cpu_distance - gt_distance))
        gt_warp_distance_errors.append(abs(sample.warp_distance - gt_distance))
        gt_refine32_distance_errors.append(
            abs(float(refine32_distance[0].cpu()) - gt_distance)
        )
        gt_refine64_distance_errors.append(
            abs(float(refine64_distance[0].cpu()) - gt_distance)
        )
        zero_barycentric = np.abs(sample.warp_bary) <= 1.0e-5
        on_vertex = int(np.count_nonzero(zero_barycentric)) >= 2
        on_edge = int(np.count_nonzero(zero_barycentric)) >= 1
        is_degenerate = bool(
            degenerate[sample.warp_face] or degenerate[sample.cpu_face]
        )
        if cpu_gt > warp_gt + tolerance:
            classification = "A"
        elif (
            sample.cpu_face != sample.warp_face
            and max(cpu_gt, warp_gt) <= 2.0e-6
        ):
            classification = "B"
        elif sample.warp_face == sample.cpu_face and r64_gt + 1.0e-12 < warp_gt:
            classification = "C"
        elif sample.warp_face not in equivalent_faces:
            classification = "D"
        elif is_degenerate:
            classification = "E"
        elif not mesh.is_watertight:
            classification = "F"
        elif r64_gt <= 2.0e-6 < warp_gt:
            classification = "G"
        else:
            classification = "H"
        classes[classification] += 1
        detected = (
            on_edge
            or is_degenerate
            or np.linalg.norm(sample.warp_point - refine64_np) > 2.0e-6
        )
        if detected and sample.error > 2.0e-5:
            detected_bad += 1
        rows.append(
            {
                "rank": rank,
                "classification": classification,
                "category": sample.category,
                "input_path": input_path.as_posix(),
                "mesh_path": mesh_path.as_posix(),
                "mesh_triangles": len(mesh.faces),
                "bbox_diagonal_m": sample.diagonal,
                "query_point": json.dumps(sample.point.tolist()),
                "trimesh_closest_point": json.dumps(sample.cpu_point.tolist()),
                "warp_closest_point": json.dumps(sample.warp_point.tolist()),
                "ground_truth_closest_point": json.dumps(gt_point.tolist()),
                "trimesh_distance_m": sample.cpu_distance,
                "warp_distance_m": sample.warp_distance,
                "ground_truth_distance_m": gt_distance,
                "trimesh_face_id": sample.cpu_face,
                "warp_face_id": sample.warp_face,
                "ground_truth_face_id": gt_face,
                "trimesh_triangle_vertices": json.dumps(
                    mesh.triangles[sample.cpu_face].tolist()
                ),
                "warp_triangle_vertices": json.dumps(
                    mesh.triangles[sample.warp_face].tolist()
                ),
                "trimesh_barycentric": json.dumps(sample.cpu_bary.tolist()),
                "warp_barycentric": json.dumps(sample.warp_bary.tolist()),
                "ground_truth_barycentric": json.dumps(gt_bary.tolist()),
                "warp_refine32_point": json.dumps(refine32_np.tolist()),
                "warp_refine64_point": json.dumps(refine64_np.tolist()),
                "on_shared_edge": on_edge,
                "on_shared_vertex": on_vertex,
                "triangle_degenerate": is_degenerate,
                "mesh_watertight": bool(mesh.is_watertight),
                "absolute_error_m": sample.error,
                "relative_bbox_error": sample.error / sample.diagonal,
                "trimesh_vs_gt_error_m": cpu_gt,
                "warp_vs_gt_error_m": warp_gt,
                "warp_refine32_vs_gt_error_m": r32_gt,
                "warp_refine64_vs_gt_error_m": r64_gt,
                "equivalent_ground_truth_face_count": len(equivalent_faces),
                "ambiguity_detected": detected,
            }
        )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    raw_cp = np.asarray(metrics["raw_cp"])
    fallback = np.asarray(ambiguity_flags, dtype=bool)
    bad = raw_cp > 2.0e-5
    fallback_rate = float(fallback.mean())
    micro_speedup = 21.990538686685063
    theoretical_speedup = 1.0 / (1.0 / micro_speedup + fallback_rate)
    normal_distribution = distribution(np.asarray(metrics["normal"]))
    normal_distribution["count_gt_0_1_degree"] = int(
        np.count_nonzero(np.asarray(metrics["normal"]) > 0.1)
    )
    normal_distribution["count_gt_0_5_degree"] = int(
        np.count_nonzero(np.asarray(metrics["normal"]) > 0.5)
    )
    distributions = {
        key: distribution(np.asarray(value)) for key, value in metrics.items()
    }
    distributions["normal"] = normal_distribution
    report = {
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "mesh_count": len(chosen),
        "point_count": len(samples),
        "distributions": distributions,
        "face_id_mismatch_count": face_mismatches,
        "top100_ground_truth": {
            "closest_point": {
                "trimesh": distribution(np.asarray(gt_cpu_errors)),
                "warp_raw": distribution(np.asarray(gt_warp_errors)),
                "warp_face_torch_refine_fp32": distribution(
                    np.asarray(gt_refine32_errors)
                ),
                "warp_face_torch_refine_fp64": distribution(
                    np.asarray(gt_refine64_errors)
                ),
            },
            "unsigned_distance": {
                "trimesh": distribution(np.asarray(gt_cpu_distance_errors)),
                "warp_raw": distribution(np.asarray(gt_warp_distance_errors)),
                "warp_face_torch_refine_fp32": distribution(
                    np.asarray(gt_refine32_distance_errors)
                ),
                "warp_face_torch_refine_fp64": distribution(
                    np.asarray(gt_refine64_distance_errors)
                ),
            },
            "normal_degrees": {
                "trimesh": distribution(np.asarray(gt_cpu_normal_errors)),
                "warp": distribution(np.asarray(gt_warp_normal_errors)),
            },
        },
        "classification_counts": classes,
        "ambiguity_detection": {
            "conservative_detector_fallback_count": int(fallback.sum()),
            "conservative_detector_fallback_rate": fallback_rate,
            "trimesh_disagreement_gt_2e-5_count": int(bad.sum()),
            "trimesh_disagreement_detected_count": detected_bad,
            "top100_warp_ground_truth_fallback_count": int(
                np.count_nonzero(np.asarray(gt_warp_errors) > 2.0e-5)
            ),
            "theoretical_speedup_with_conservative_fallback": theoretical_speedup,
            "theoretical_speedup_without_fallback": micro_speedup,
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
