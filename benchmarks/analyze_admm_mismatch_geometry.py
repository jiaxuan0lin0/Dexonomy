#!/usr/bin/env python3
"""Check ADMM success-flag mismatches against independent FP64 geometry."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import trimesh

from analyze_mesh_query_outliers import brute_force
from dexonomy.op.gen_grasp_admm import load_obj_trimesh
from dexonomy.util.admm_mesh_query import bounded_point_to_triangle
from dexonomy.util.warp_util import WarpMeshClosest


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values),
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": float(array.max()),
    }


def points_from_output(path: Path) -> np.ndarray:
    if not path.is_file():
        return np.empty((0, 3), dtype=np.float32)
    data = np.load(path, allow_pickle=True).item()
    return np.asarray(data["hand_cpn_w"][:, :3], dtype=np.float32)


def analyze_points(
    mesh: trimesh.Trimesh,
    query: WarpMeshClosest,
    points: np.ndarray,
) -> dict[str, float | int]:
    if not len(points):
        return {
            "point_count": 0,
            "trimesh_wrong_count": 0,
            "warp_wrong_count": 0,
            "trimesh_max_error_m": 0.0,
            "warp_raw_max_error_m": 0.0,
            "warp_refine_fp64_max_error_m": 0.0,
            "trimesh_errors_m": [],
            "warp_raw_errors_m": [],
            "warp_refine_fp64_errors_m": [],
        }
    cpu_point, _, _ = trimesh.proximity.closest_point(mesh, points)
    point_tensor = torch.as_tensor(points, dtype=torch.float32, device="cuda:0")
    raw_point, _, triangles, _, _, _ = query.query(point_tensor)
    refine_point, _ = bounded_point_to_triangle(
        point_tensor.to(torch.float64), triangles.to(torch.float64)
    )
    raw_array = raw_point.cpu().numpy()
    refine_array = refine_point.cpu().numpy()
    cpu_errors, raw_errors, refine_errors = [], [], []
    for index, point in enumerate(points):
        ground_truth, _, _, _ = brute_force(mesh, point)
        cpu_errors.append(float(np.linalg.norm(cpu_point[index] - ground_truth)))
        raw_errors.append(float(np.linalg.norm(raw_array[index] - ground_truth)))
        refine_errors.append(float(np.linalg.norm(refine_array[index] - ground_truth)))
    cpu_errors = np.asarray(cpu_errors)
    raw_errors = np.asarray(raw_errors)
    refine_errors = np.asarray(refine_errors)
    return {
        "point_count": len(points),
        "trimesh_wrong_count": int(np.count_nonzero(cpu_errors > 2.0e-6)),
        "warp_wrong_count": int(np.count_nonzero(raw_errors > 2.0e-6)),
        "trimesh_max_error_m": float(cpu_errors.max()),
        "warp_raw_max_error_m": float(raw_errors.max()),
        "warp_refine_fp64_max_error_m": float(refine_errors.max()),
        "trimesh_errors_m": cpu_errors.tolist(),
        "warp_raw_errors_m": raw_errors.tolist(),
        "warp_refine_fp64_errors_m": refine_errors.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mismatch-csv", required=True, type=Path)
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--baseline-root", required=True, type=Path)
    parser.add_argument("--candidate-root", required=True, type=Path)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or os.uname().nodename.split(".")[0] != "crane7":
        raise SystemExit("ERROR: run mismatch geometry analysis on crane7 through Slurm")
    torch.set_default_device("cuda:0")

    with args.mismatch_csv.open(newline="") as stream:
        mismatches = [
            row for row in csv.DictReader(stream) if row["classification"] in ("B", "C")
        ]
    rows = []
    all_trimesh_errors = []
    all_warp_errors = []
    all_refine_errors = []
    for mismatch in mismatches:
        relative = Path(mismatch["path"])
        data = np.load(args.input_root / relative, allow_pickle=True).item()
        mesh, vertices, normals, faces = load_obj_trimesh(data)
        warp_query = WarpMeshClosest(
            mesh, vertices, normals, faces, torch.device("cuda:0")
        )
        point_sets = {
            "initial": np.asarray(data["obj_cpn_w"][:, :3], dtype=np.float32),
            "baseline_output": points_from_output(args.baseline_root / relative),
            "candidate_output": points_from_output(args.candidate_root / relative),
        }
        analyses = {
            name: analyze_points(mesh, warp_query, points)
            for name, points in point_sets.items()
        }
        for result in analyses.values():
            all_trimesh_errors.extend(result["trimesh_errors_m"])
            all_warp_errors.extend(result["warp_raw_errors_m"])
            all_refine_errors.extend(result["warp_refine_fp64_errors_m"])
        trimesh_wrong = sum(
            result["trimesh_wrong_count"] for result in analyses.values()
        )
        warp_wrong = sum(result["warp_wrong_count"] for result in analyses.values())
        geometry_classification = (
            "G" if trimesh_wrong > 0 and warp_wrong == 0 else "H"
        )
        rows.append(
            {
                "backend": args.backend,
                "path": relative.as_posix(),
                "outcome_classification": mismatch["classification"],
                "geometry_classification": geometry_classification,
                "review_status": "REVIEW_REQUIRED",
                "trimesh_wrong_point_count": trimesh_wrong,
                "warp_wrong_point_count": warp_wrong,
                "initial": json.dumps(analyses["initial"]),
                "baseline_output": json.dumps(analyses["baseline_output"]),
                "candidate_output": json.dumps(analyses["candidate_output"]),
            }
        )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "schema_version": 1,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "backend": args.backend,
        "mismatch_count": len(rows),
        "outcome_classification_counts": dict(
            Counter(row["outcome_classification"] for row in rows)
        ),
        "geometry_classification_counts": dict(
            Counter(row["geometry_classification"] for row in rows)
        ),
        "trimesh_wrong_point_count": sum(
            row["trimesh_wrong_point_count"] for row in rows
        ),
        "warp_wrong_point_count": sum(row["warp_wrong_point_count"] for row in rows),
        "trimesh_error_distribution_m": distribution(all_trimesh_errors),
        "warp_raw_error_distribution_m": distribution(all_warp_errors),
        "warp_refine_fp64_error_distribution_m": distribution(all_refine_errors),
        "scope_note": (
            "Each success-flag mismatch checks initial object contacts and any "
            "available final baseline/candidate hand contacts against every triangle"
        ),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
