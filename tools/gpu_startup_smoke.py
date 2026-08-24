#!/usr/bin/env python3
"""Exercise one Slurm-bound CUDA device with PyTorch and Warp."""

from __future__ import annotations

import argparse
import json
import os

import clarabel
import mujoco
import numpy as np
import qpsolvers
import torch
import trimesh
import warp as wp
from hydra import compose, initialize_config_module

from dexonomy.qp.qp_single import QP_BACKENDS, RUNTIME_BACKENDS
from dexonomy.util.admm_mesh_query import MESH_QUERY_BACKENDS
from dexonomy.util.warp_util import WarpMeshClosest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-gpu", required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            f"expected exactly one visible CUDA device, got {torch.cuda.device_count()}"
        )
    name = torch.cuda.get_device_name(0)
    if args.expected_gpu.casefold() not in name.casefold():
        raise RuntimeError(f"expected {args.expected_gpu!r}, got {name!r}")

    left = torch.arange(4096, dtype=torch.float32, device="cuda:0").reshape(64, 64)
    right = torch.eye(64, dtype=torch.float32, device="cuda:0")
    checksum = float((left @ right).sum().item())
    torch.cuda.synchronize(0)

    wp.init()
    warp_device = wp.get_device("cuda:0")
    allocation = wp.zeros(1024, dtype=wp.float32, device=warp_device)
    wp.synchronize_device(warp_device)
    del allocation

    vertices_np = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    faces_np = np.asarray([[0, 1, 2]], dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=vertices_np, faces=faces_np, process=False)
    query = WarpMeshClosest(
        mesh,
        torch.as_tensor(vertices_np),
        torch.as_tensor(np.array(mesh.vertex_normals, copy=True)),
        torch.as_tensor(faces_np),
        torch.device("cuda:0"),
    )
    query_points = torch.tensor([[0.25, 0.25, 0.5]], dtype=torch.float32, device="cuda:0")
    closest, distance, _, _, face_ids, _ = query.query(query_points)
    torch.cuda.synchronize(0)
    if face_ids.tolist() != [0] or not torch.allclose(
        closest, torch.tensor([[0.25, 0.25, 0.0]], device="cuda:0"), atol=1.0e-6
    ):
        raise RuntimeError("Warp mesh closest-point smoke failed")

    with initialize_config_module(config_module="dexonomy.config", version_base=None):
        config = compose(
            config_name="base",
            overrides=[
                "op=grasp_admm",
                "hand=sharpa",
                "op.grasp.device=cuda",
                "op.grasp.gpus=[0]",
                "op.grasp.mesh_query_backend=warp_raw",
                "op.grasp.hand_projection_backend=numpy",
                "op.grasp.qp_backend=clarabel_cpu",
                "op.grasp.runtime_backend=exact_cache",
            ],
        )
    if config.op.grasp.runtime_backend != "exact_cache":
        raise RuntimeError("Hydra production config composition failed")

    properties = torch.cuda.get_device_properties(0)
    print(json.dumps({
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_procid": os.environ.get("SLURM_PROCID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "visible_device_count": torch.cuda.device_count(),
        "gpu_name": name,
        "gpu_memory_bytes": properties.total_memory,
        "compute_capability": [properties.major, properties.minor],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "warp": wp.__version__,
        "warp_device": str(warp_device),
        "matmul_checksum": checksum,
        "mesh_distance": float(distance.item()),
        "mujoco": mujoco.__version__,
        "qpsolvers": qpsolvers.__version__,
        "clarabel": clarabel.__version__,
        "mesh_backends": list(MESH_QUERY_BACKENDS),
        "qp_backends": list(QP_BACKENDS),
        "runtime_backends": list(RUNTIME_BACKENDS),
        "hydra_runtime_backend": config.op.grasp.runtime_backend,
        "status": "PASS",
    }, sort_keys=True))


if __name__ == "__main__":
    main()
