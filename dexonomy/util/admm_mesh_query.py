"""Selectable object-mesh query backends for grasp ADMM.

The module owns process-local state only.  This is intentional: grasp workers
are persistent processes, so each worker gets a bounded cache without sharing
CUDA or Warp objects across process boundaries.
"""

from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import trimesh

from dexonomy.util.file_util import load_scene_cfg
from dexonomy.util.warp_util import WarpMeshClosest


MESH_QUERY_BACKENDS = ("trimesh", "warp_raw")


def _canonical_tuple(value) -> tuple:
    return tuple(np.asarray(value).reshape(-1).tolist())


def mesh_cache_key(data: dict, legacy_api: bool, device: torch.device) -> tuple:
    if legacy_api:
        scene = data["scene_cfg"]["scene"]
    else:
        scene = load_scene_cfg(data["scene_path"])["scene"]
    if len(scene) != 1:
        raise ValueError("Only single-object scenes are supported")
    obj_cfg = next(iter(scene.values()))
    return (
        os.path.abspath(obj_cfg["file_path"]),
        _canonical_tuple(obj_cfg["scale"]),
        _canonical_tuple(obj_cfg["pose"]),
        str(device),
    )


def describe_tensor(value) -> dict[str, object]:
    if isinstance(value, torch.Tensor):
        return {
            "type": "Tensor",
            "dtype": str(value.dtype),
            "device": str(value.device),
            "shape": list(value.shape),
        }
    array = np.asarray(value)
    return {
        "type": type(value).__name__,
        "dtype": str(array.dtype),
        "device": "cpu",
        "shape": list(array.shape),
    }


@dataclass
class MeshCacheEntry:
    mesh: trimesh.Trimesh
    vertices: torch.Tensor
    normals: torch.Tensor
    faces: torch.Tensor
    warp_query: WarpMeshClosest

    def tensor_bytes(self) -> int:
        tensors = [self.vertices, self.normals, self.faces]
        query = self.warp_query
        tensors.extend(
            [
                query.out_points,
                query.out_distances,
                query.out_faces,
                query.out_barycentric,
            ]
        )
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


class WorkerMeshQueryRuntime:
    def __init__(self):
        self.cache: OrderedDict[tuple, MeshCacheEntry] = OrderedDict()
        self.backend: str | None = None
        self.cache_size = 0
        self.metrics_dir: Path | None = None
        self.counts: dict[str, int] = {}
        self.timings: dict[str, float] = {}
        self.dtypes: dict[str, list[dict[str, object]]] = {}
        self.histograms: dict[str, dict[int, int]] = {}
        self.float_stats: dict[str, dict[str, float | int]] = {}

    def configure(self, backend: str, cache_size: int, metrics_dir: Path | None) -> None:
        if backend not in MESH_QUERY_BACKENDS:
            raise ValueError(
                f"Unknown mesh_query_backend={backend!r}; "
                f"expected one of {MESH_QUERY_BACKENDS}"
            )
        if cache_size < 1:
            raise ValueError("mesh_cache_size must be at least 1")
        if self.backend is not None and self.backend != backend:
            self.cache.clear()
        self.backend = backend
        self.cache_size = cache_size
        self.metrics_dir = metrics_dir

    def increment(self, name: str, amount: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + amount

    def add_time(self, name: str, seconds: float) -> None:
        self.timings[name] = self.timings.get(name, 0.0) + seconds

    def observe_int(self, name: str, value: int) -> None:
        """Record a compact integer histogram without retaining trace events."""
        histogram = self.histograms.setdefault(name, {})
        integer = int(value)
        histogram[integer] = histogram.get(integer, 0) + 1

    def observe_float(self, name: str, value: float) -> None:
        """Record constant-size streaming statistics for detailed profiles."""
        number = float(value)
        stats = self.float_stats.setdefault(
            name,
            {"count": 0, "sum": 0.0, "min": number, "max": number},
        )
        stats["count"] = int(stats["count"]) + 1
        stats["sum"] = float(stats["sum"]) + number
        stats["min"] = min(float(stats["min"]), number)
        stats["max"] = max(float(stats["max"]), number)

    def record_dtype(self, name: str, value) -> None:
        description = describe_tensor(value)
        samples = self.dtypes.setdefault(name, [])
        signature = (
            description["type"],
            description["dtype"],
            description["device"],
        )
        existing = {
            (sample["type"], sample["dtype"], sample["device"])
            for sample in samples
        }
        if signature not in existing:
            samples.append(description)

    def get_warp_entry(
        self,
        key: tuple,
        loader: Callable[[], tuple],
        device: torch.device,
    ) -> MeshCacheEntry:
        if key in self.cache:
            self.increment("cache_hit")
            entry = self.cache.pop(key)
            self.cache[key] = entry
            return entry

        self.increment("cache_miss")
        start = time.perf_counter()
        mesh, vertices, normals, faces = loader()
        mesh_load_done = time.perf_counter()
        warp_query = WarpMeshClosest(mesh, vertices, normals, faces, device)
        torch.cuda.synchronize(device)
        build_done = time.perf_counter()
        self.add_time("mesh_load_seconds", mesh_load_done - start)
        self.add_time("bvh_build_seconds", build_done - mesh_load_done)
        self.increment("wp_mesh_build_count")
        self.increment("cuda_sync_count")
        self.increment("h2d_transfer_count", 5)
        entry = MeshCacheEntry(mesh, vertices, normals, faces, warp_query)
        self.cache[key] = entry
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
            self.increment("cache_eviction")
        return entry

    def flush(self) -> None:
        if self.metrics_dir is None:
            return
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        query_count = self.counts.get("query_count", 0)
        grasp_count = self.counts.get("grasp_count", 0)
        cache_requests = self.counts.get("cache_hit", 0) + self.counts.get(
            "cache_miss", 0
        )
        device = torch.cuda.current_device() if torch.cuda.is_available() else None
        report = {
            "schema_version": 1,
            "pid": os.getpid(),
            "backend": self.backend,
            "cache_limit": self.cache_size,
            "cache_entries": len(self.cache),
            "cache_tensor_bytes": sum(
                entry.tensor_bytes() for entry in self.cache.values()
            ),
            "counts": self.counts,
            "timings_seconds": self.timings,
            "histograms": {
                name: {str(value): count for value, count in sorted(values.items())}
                for name, values in self.histograms.items()
            },
            "float_stats": self.float_stats,
            "query_per_grasp": query_count / grasp_count if grasp_count else 0.0,
            "cache_hit_rate": (
                self.counts.get("cache_hit", 0) / cache_requests
                if cache_requests
                else 0.0
            ),
            "dtypes": self.dtypes,
            "torch_cuda_memory_allocated": (
                torch.cuda.memory_allocated(device) if device is not None else 0
            ),
            "torch_cuda_memory_reserved": (
                torch.cuda.memory_reserved(device) if device is not None else 0
            ),
            "torch_cuda_max_memory_allocated": (
                torch.cuda.max_memory_allocated(device) if device is not None else 0
            ),
        }
        output = self.metrics_dir / f"worker-{os.getpid()}.json"
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(output)


_RUNTIME = WorkerMeshQueryRuntime()


def reset_worker_mesh_query_runtime() -> None:
    global _RUNTIME
    _RUNTIME = WorkerMeshQueryRuntime()


def mesh_query_runtime() -> WorkerMeshQueryRuntime:
    return _RUNTIME


class ADMMObjectMeshQuery:
    def __init__(
        self,
        backend: str,
        mesh: trimesh.Trimesh,
        vertices: torch.Tensor,
        normals: torch.Tensor,
        faces: torch.Tensor,
        warp_query: WarpMeshClosest | None = None,
    ):
        self.backend = backend
        self.mesh = mesh
        self.vertices = vertices
        self.normals = normals
        self.faces = faces
        self.warp_query = warp_query

    def query(self, points: torch.Tensor):
        runtime = mesh_query_runtime()
        runtime.increment("query_count")
        start = time.perf_counter()
        if self.backend == "trimesh":
            point_array = points.detach().cpu().numpy()
            runtime.increment("d2h_transfer_count")
            runtime.increment("cuda_sync_count")
            closest, distance, face_ids = trimesh.proximity.closest_point(
                self.mesh, point_array
            )
            triangle_vertices = self.vertices[self.faces[face_ids]]
            triangle_normals = self.normals[self.faces[face_ids]]
            runtime.record_dtype("raw_closest", closest)
            runtime.record_dtype("tri_vert", triangle_vertices)
            runtime.record_dtype("tri_norm", triangle_normals)
            runtime.add_time("mesh_query_host_seconds", time.perf_counter() - start)
            return closest, distance, triangle_vertices, triangle_normals

        raw_closest, raw_distance, triangle_vertices, triangle_normals, _, _ = (
            self.warp_query.query(points)
        )
        runtime.record_dtype("raw_warp_closest", raw_closest)
        runtime.record_dtype("tri_vert", triangle_vertices)
        runtime.record_dtype("tri_norm", triangle_normals)
        query_done = time.perf_counter()
        runtime.add_time("mesh_query_host_seconds", query_done - start)
        return raw_closest, raw_distance, triangle_vertices, triangle_normals


def create_admm_object_mesh_query(
    data: dict,
    legacy_api: bool,
    backend: str,
    cache_size: int,
    device: torch.device,
    metrics_dir: Path | None,
    loader: Callable[[], tuple],
) -> ADMMObjectMeshQuery:
    runtime = mesh_query_runtime()
    runtime.configure(backend, cache_size, metrics_dir)
    runtime.increment("grasp_count")
    if backend == "trimesh":
        start = time.perf_counter()
        mesh, vertices, normals, faces = loader()
        runtime.add_time("mesh_load_seconds", time.perf_counter() - start)
        return ADMMObjectMeshQuery(backend, mesh, vertices, normals, faces)

    key = mesh_cache_key(data, legacy_api, device)
    entry = runtime.get_warp_entry(key, loader, device)
    runtime.record_dtype("vertices", entry.vertices)
    runtime.record_dtype("normals", entry.normals)
    runtime.record_dtype("faces", entry.faces)
    runtime.record_dtype("faces", entry.warp_query.faces)
    return ADMMObjectMeshQuery(
        backend,
        entry.mesh,
        entry.vertices,
        entry.normals,
        entry.faces,
        entry.warp_query,
    )
