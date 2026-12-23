import os
import multiprocessing as mp
import logging
import glob
import copy
import gc
import hashlib
import heapq
import pickle
import shutil
import sqlite3
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from itertools import islice
import numpy as np
import torch
import trimesh
import mujoco
import time
from pathlib import Path, PurePosixPath
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation as R
from typing import Callable, Iterable, Iterator, List, Tuple
from hydra.utils import to_absolute_path

from dexonomy.sim import MuJoCo_OptEnv, MuJoCo_OptCfg, HandCfg
from dexonomy.qp.qp_single import (
    ContactQP,
    ContactQPTorch,
    QPExactCudaGraphFailure,
    QPShadowMismatch,
)
from dexonomy.util.np_util import np_array32
from dexonomy.util.file_util import load_scene_cfg, safe_wrapper, task_object_cfg
from dexonomy.util.path_log import PathLogSpool, sigterm_as_exit
from dexonomy.util.packed_dataset import (
    PackedDatasetManifest,
    PackedRecordRef,
    load_packed_record,
    logical_input_path,
)
from dexonomy.util.admm_mesh_query import (
    create_admm_object_mesh_query,
    mesh_cache_key,
    mesh_query_runtime,
    reset_worker_mesh_query_runtime,
)
from dexonomy.util.sharpa_projection_exact import (
    ExactCachedProximityQuery,
    SharpaProjectionPlan,
    build_sharpa_projection_plan,
    project_to_sharpa_exact,
)


MUJOCO_MODEL_BACKENDS = ("fresh_compile", "scene_cache")


@dataclass(frozen=True)
class HandProjectionOracleContext:
    """Reference-only geometry state for the scalar projection oracle."""

    geom_filter: str
    hand_cbody: tuple[str, ...]
    meshes: tuple[trimesh.Trimesh | None, ...]
    proxyes: tuple[trimesh.proximity.ProximityQuery | None, ...]
    selected_geom_ids: tuple[int, ...]


_MUJOCO_MODEL_CACHE: OrderedDict[str, MuJoCo_OptEnv] = OrderedDict()
_ACTIVE_MUJOCO_CACHE_KEY: str | None = None


def reset_worker_mujoco_model_cache() -> None:
    global _ACTIVE_MUJOCO_CACHE_KEY
    _MUJOCO_MODEL_CACHE.clear()
    _ACTIVE_MUJOCO_CACHE_KEY = None


def _invalidate_mujoco_model_cache(key: str | None) -> None:
    if key is not None:
        _MUJOCO_MODEL_CACHE.pop(key, None)


def _file_signature(path: str) -> tuple[str, int, int]:
    resolved = os.path.realpath(to_absolute_path(path))
    stat = os.stat(resolved)
    return resolved, stat.st_size, stat.st_mtime_ns


def _mujoco_scene_cache_key(
    scene_cfg: dict,
    hand_xml_path: str,
    sim_cfg: MuJoCo_OptCfg,
) -> str:
    """Return a process-local key for an exact compiled-model input."""
    payload = pickle.dumps(
        (
            scene_cfg,
            _file_signature(hand_xml_path),
            sim_cfg,
        ),
        protocol=pickle.HIGHEST_PROTOCOL,
    )
    return hashlib.sha256(payload).hexdigest()


def _acquire_mujoco_env(
    backend: str,
    cache_size: int,
    hand_cfg: HandCfg,
    scene_cfg: dict,
    sim_cfg: MuJoCo_OptCfg,
    debug_render: bool,
    debug_view: bool,
) -> tuple[MuJoCo_OptEnv, str | None, bool]:
    """Build or clone a MuJoCo environment without sharing mutable state."""
    global _ACTIVE_MUJOCO_CACHE_KEY
    if backend not in MUJOCO_MODEL_BACKENDS:
        raise ValueError(
            f"Unknown mujoco_model_backend={backend!r}; "
            f"expected one of {MUJOCO_MODEL_BACKENDS}"
        )
    if backend == "fresh_compile":
        _ACTIVE_MUJOCO_CACHE_KEY = None
        return (
            MuJoCo_OptEnv(
                hand_cfg=hand_cfg,
                scene_cfg=scene_cfg,
                sim_cfg=sim_cfg,
                debug_render=debug_render,
                debug_view=debug_view,
            ),
            None,
            False,
        )
    if cache_size <= 0:
        raise ValueError("mujoco_model_cache_size must be positive")
    if debug_render or debug_view:
        raise ValueError(
            "mujoco_model_backend=scene_cache requires debug_render=false and "
            "debug_view=false"
        )

    key = _mujoco_scene_cache_key(scene_cfg, hand_cfg.xml_path, sim_cfg)
    _ACTIVE_MUJOCO_CACHE_KEY = key
    prototype = _MUJOCO_MODEL_CACHE.get(key)
    cache_hit = prototype is not None
    if prototype is None:
        prototype = MuJoCo_OptEnv(
            hand_cfg=hand_cfg,
            scene_cfg=scene_cfg,
            sim_cfg=sim_cfg,
            debug_render=False,
            debug_view=False,
        )
        _MUJOCO_MODEL_CACHE[key] = prototype
        while len(_MUJOCO_MODEL_CACHE) > cache_size:
            _MUJOCO_MODEL_CACHE.popitem(last=False)
    else:
        _MUJOCO_MODEL_CACHE.move_to_end(key)

    try:
        # Always clone, including on a miss, so the cached prototype remains at
        # its pristine post-construction margins, keyframe and configuration.
        env = prototype.clone_compiled_model()
    except Exception:
        _invalidate_mujoco_model_cache(key)
        raise
    return env, key, cache_hit

def load_obj_trimesh(data: dict, legacy_api=False):
    if legacy_api:
        full_scene_cfg = data["scene_cfg"]
    else:
        full_scene_cfg = load_scene_cfg(data["scene_path"])
    # Single-object scenes behave as before; planes (e.g. a table) may be added.
    obj_name, obj_cfg = task_object_cfg(full_scene_cfg)
    assert obj_cfg['type'] == 'rigid_object', "Only rigid object is supported now"
    obj_mesh_tri = trimesh.load_mesh(obj_cfg['file_path'])
    # scale and translate
    obj_mesh_tri.apply_scale(obj_cfg['scale'])
    obj_tran = obj_cfg['pose'][:3]
    obj_rot = obj_cfg['pose'][3:]
    obj_rot = R.from_quat([obj_rot[1], obj_rot[2], obj_rot[3], obj_rot[0]]).as_matrix()
    obj_homo = np.eye(4)
    obj_homo[:3, :3] = obj_rot
    obj_homo[:3, 3] = obj_tran
    obj_mesh_tri.apply_transform(obj_homo)
    
    vertices = torch.tensor(obj_mesh_tri.vertices)
    normals = torch.tensor(obj_mesh_tri.vertex_normals)
    faces = torch.LongTensor(obj_mesh_tri.faces)
    
    return obj_mesh_tri, vertices, normals, faces

def get_closest_triangles(mesh: trimesh.Trimesh, 
                          points: np.ndarray,
                          vertices: torch.Tensor = None, 
                          normals: torch.Tensor = None,
                          faces: torch.LongTensor = None
                          ):
    closest, dist, tri_ids = trimesh.proximity.closest_point(mesh, points)
    if vertices is None:
        return closest, dist

    tri_vert = vertices[faces[tri_ids]]
    tri_norm = normals[faces[tri_ids]]
    
    return closest, dist, tri_vert, tri_norm

def point_to_triangle(points, triangles, normals=None, eps=1e-20):
    """
    Batched shortest distance from points to triangles in 3D.
    Also returns the closest points on the triangles.
    Handles degenerate triangles robustly.

    Args:
        points: (N,3) tensor of points
        tris:   (N,3,3) tensor of triangles
        eps:    small value to avoid division by zero

    Returns:
        distances: (N,) tensor of distances
        closest_points: (N,3) tensor of closest points on triangles
    """
    # Extract vertices
    A, B, C = triangles.unbind(dim=1)  # each (N, 3)
    NA, NB, NC = None, None, None
    if normals is not None:
        NA, NB, NC = normals.unbind(dim=1)  # each (N, 3)

    # Compute edges
    AB = B - A
    AC = C - A
    BC = C - B

    # Vector from A to point
    AP = points - A

    # Compute barycentric coordinates
    dot00 = torch.sum(AB * AB, dim=1)
    dot01 = torch.sum(AB * AC, dim=1)
    dot02 = torch.sum(AB * AP, dim=1)
    dot11 = torch.sum(AC * AC, dim=1)
    dot12 = torch.sum(AC * AP, dim=1)

    inv_denom = 1.0 / (dot00 * dot11 - dot01 * dot01 + eps)
    u = (dot11 * dot02 - dot01 * dot12) * inv_denom
    v = (dot00 * dot12 - dot01 * dot02) * inv_denom

    # Check if inside triangle
    inside = (u >= 0) & (v >= 0) & (u + v <= 1)

    # Projection onto plane
    proj = A + u.unsqueeze(1) * AB + v.unsqueeze(1) * AC

    # Closest points on edges
    # Edge AB
    t_ab = torch.clamp(torch.sum(AP * AB, dim=1) / (dot00 + eps), 0, 1)
    p_ab = A + t_ab.unsqueeze(1) * AB

    # Edge AC
    t_ac = torch.clamp(torch.sum(AP * AC, dim=1) / (dot11 + eps), 0, 1)
    p_ac = A + t_ac.unsqueeze(1) * AC

    # Edge BC
    BP = points - B
    dot_bc = torch.sum(BC * BC, dim=1)
    t_bc = torch.clamp(torch.sum(BP * BC, dim=1) / (dot_bc + eps), 0, 1)
    p_bc = B + t_bc.unsqueeze(1) * BC

    # Compute distances
    dist_proj = torch.norm(points - proj, dim=1)
    dist_ab = torch.norm(points - p_ab, dim=1)
    dist_ac = torch.norm(points - p_ac, dim=1)
    dist_bc = torch.norm(points - p_bc, dim=1)

    # Find minimum distance for outside points
    dist_out, idx_out = torch.min(
        torch.stack([dist_ab, dist_ac, dist_bc], dim=1), dim=1
    )
    closest_out = torch.stack([p_ab, p_ac, p_bc], dim=1)[
        torch.arange(points.shape[0]), idx_out
    ]
    
    # compute u, v, w
    # u * AB + v * AC = w * A + u * B + v * C
    
    # Edge AB: (u, v) = (t_ab, 0)
    u_ab = t_ab
    v_ab = torch.zeros_like(t_ab)
    
    # Edge AC: (u, v) = (0, t_ac)
    u_ac = torch.zeros_like(t_ac)
    v_ac = t_ac
    
    # Edge BC: (u, v) = (1 - t_bc, t_bc)
    u_bc = 1 - t_bc
    v_bc = t_bc
    
    u_out = torch.stack([u_ab, u_ac, u_bc], dim=1)[
        torch.arange(points.shape[0]), idx_out
    ]
    v_out = torch.stack([v_ab, v_ac, v_bc], dim=1)[
        torch.arange(points.shape[0]), idx_out
    ]
    

    # Final results
    distances = torch.where(inside, dist_proj, dist_out)
    closest_points = torch.where(inside.unsqueeze(1), proj, closest_out)
    
    uv_coords = torch.stack([
        torch.where(inside, u, u_out),
        torch.where(inside, v, v_out)
    ], dim=1)
    
    if normals is not None:
        normals_intp = (1 - uv_coords[:, 0] - uv_coords[:, 1]).unsqueeze(1) * NA \
          + uv_coords[:, 0].unsqueeze(1) * NB + uv_coords[:, 1].unsqueeze(1) * NC
        normals_intp = normals_intp / (torch.norm(normals_intp, dim=1, keepdim=True) + eps)
        return distances, closest_points, normals_intp
    else:
        return distances, closest_points

def point_to_triangle_simple(points, triangles, normals=None, eps=1e-20):
    # Extract vertices
    A, B, C = triangles.unbind(dim=1)  # each (N, 3)
    NA, NB, NC = None, None, None
    if normals is not None:
        NA, NB, NC = normals.unbind(dim=1)  # each (N, 3)

    # Compute edges
    AB = B - A
    AC = C - A
    BC = C - B

    # Vector from A to point
    AP = points - A

    # Compute barycentric coordinates
    dot00 = torch.sum(AB * AB, dim=1)
    dot01 = torch.sum(AB * AC, dim=1)
    dot02 = torch.sum(AB * AP, dim=1)
    dot11 = torch.sum(AC * AC, dim=1)
    dot12 = torch.sum(AC * AP, dim=1)
    
    inv_denom = 1.0 / (dot00 * dot11 - dot01 * dot01 + eps)
    u = (dot11 * dot02 - dot01 * dot12) * inv_denom
    v = (dot00 * dot12 - dot01 * dot02) * inv_denom
    
    proj = A + u.unsqueeze(1) * AB + v.unsqueeze(1) * AC
    distance = torch.norm(points - proj, dim=-1, keepdim=True)

    if normals is not None:
        normals_intp = (1 - u - v).unsqueeze(1) * NA \
          + u.unsqueeze(1) * NB + v.unsqueeze(1) * NC
        normals_intp = normals_intp / (torch.norm(normals_intp, dim=1, keepdim=True) + eps)
        return distance, proj, normals_intp
    else:
        return distance, proj

def _create_geom_trimesh(
    env: MuJoCo_OptEnv, geom_id: int
) -> trimesh.Trimesh | None:
    geom_type = env._model.geom_type[geom_id]
    if geom_type != mujoco.mjtGeom.mjGEOM_MESH:
        return None
    mesh_id = env._model.geom_dataid[geom_id]
    vertex_start = env._model.mesh_vertadr[mesh_id]
    vertex_num = env._model.mesh_vertnum[mesh_id]
    face_start = env._model.mesh_faceadr[mesh_id]
    face_num = env._model.mesh_facenum[mesh_id]
    vertices = env._model.mesh_vert[vertex_start : vertex_start + vertex_num]
    faces = env._model.mesh_face[face_start : face_start + face_num]
    return trimesh.Trimesh(vertices=vertices, faces=faces)


def _select_projection_geom(
    env: MuJoCo_OptEnv, hand_cbody: str, geom_filter: str
) -> int:
    body_id = env._model.body(env._cfg.hand_prefix + hand_cbody).id
    geom_ids = np.where(env._model.geom_bodyid == body_id)[0]
    if geom_ids.size == 0:
        raise RuntimeError(f"Body '{hand_cbody}' has no geoms")
    for geom_id_raw in geom_ids:
        geom_id = int(geom_id_raw)
        is_visual = (
            env._model.geom_contype[geom_id] == 0
            and env._model.geom_conaffinity[geom_id] == 0
        )
        if geom_filter == "visual" and not is_visual:
            continue
        if geom_filter == "collision" and is_visual:
            continue
        return geom_id
    raise RuntimeError("No geom left after filter")


def create_hand_projection_oracle_context(
    env: MuJoCo_OptEnv,
    hand_cbody: List[str],
    geom_filter: str = "collision",
) -> HandProjectionOracleContext:
    """Build the original scalar oracle state for strict A/B tools only.

    Production never calls this function.  Contact order and duplicates are
    retained, including Sharpa's deliberate first-collision-geom choice for a
    body with multiple collision geoms.
    """

    selected_geom_ids = tuple(
        _select_projection_geom(env, body_name, geom_filter)
        for body_name in hand_cbody
    )
    meshes = [None] * env._model.ngeom
    proxyes = [None] * env._model.ngeom
    for geom_id in selected_geom_ids:
        if (
            env._model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_MESH
            and proxyes[geom_id] is None
        ):
            mesh = _create_geom_trimesh(env, geom_id)
            meshes[geom_id] = mesh
            proxyes[geom_id] = trimesh.proximity.ProximityQuery(mesh)

    return HandProjectionOracleContext(
        geom_filter=geom_filter,
        hand_cbody=tuple(hand_cbody),
        meshes=tuple(meshes),
        proxyes=tuple(proxyes),
        selected_geom_ids=selected_geom_ids,
    )


# Hands sharing the Sharpa MJCF structure (bodies, collision geoms) that the exact
# projection and the batched production path were validated on.  ``sharpa_rl`` differs
# only in joint ranges, drive gains and armature (tests/test_sharpa_rl_hand.py).
SHARPA_FAST_PATH_HANDS = ("sharpa", "sharpa_rl")


def create_sharpa_projection_plan(
    env: MuJoCo_OptEnv,
    hand_cbody: List[str],
    runtime=None,
) -> SharpaProjectionPlan:
    """Build one exact production plan owned by one sample/environment.

    No process-global or parent-process cache is involved.  Only immutable
    model metadata is stored in the plan; ``project_to_sharpa_exact`` reads the
    current articulated poses from ``env._data`` on every ADMM hand step.
    """

    selected_geom_ids = tuple(
        _select_projection_geom(env, body_name, "collision")
        for body_name in hand_cbody
    )
    proxyes = [None] * env._model.ngeom
    for geom_id in selected_geom_ids:
        if (
            env._model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_MESH
            and proxyes[geom_id] is None
        ):
            mesh = _create_geom_trimesh(env, geom_id)
            if mesh is None:
                raise RuntimeError(f"Failed to build mesh for geom {geom_id}")
            proxyes[geom_id] = ExactCachedProximityQuery(mesh)

    plan = build_sharpa_projection_plan(
        env,
        hand_cbody,
        proxyes,
        selected_geom_ids,
    )
    if runtime is not None:
        runtime.increment("hand_projection_plan_count")
        runtime.increment("hand_projection_plan_contact_count", len(hand_cbody))
        runtime.increment(
            "hand_projection_plan_mesh_proxy_count",
            sum(proxy is not None for proxy in proxyes),
        )
    return plan


def project_to_hand_scalar_oracle(
    pts: np.ndarray,  # (N, 3)
    hand_cbody: List[str],  # (N,)
    env: MuJoCo_OptEnv,
    context: HandProjectionOracleContext,
    geom_filter: str = "collision",
    runtime=None,
):
    """Original per-contact implementation retained only as a strict oracle."""

    projection_start = time.perf_counter()
    if runtime is not None:
        runtime.increment("hand_projection_call_count")
        runtime.observe_int("hand_projection_nc", pts.shape[0])
    q_world = np.zeros_like(pts)
    q_body = np.zeros_like(pts)
    if context.geom_filter != geom_filter:
        raise ValueError(
            "Oracle context geom_filter does not match scalar projection"
        )
    if context.hand_cbody != tuple(hand_cbody):
        raise ValueError(
            "Oracle context hand_cbody does not match scalar projection"
        )
    for i in range(pts.shape[0]):
        lookup_start = time.perf_counter()
        body_id = env._model.body(env._cfg.hand_prefix + hand_cbody[i]).id
        b_r = env._data.xmat[body_id].reshape(3, 3)
        b_t = env._data.xpos[body_id]
        g_id = context.selected_geom_ids[i]
        if runtime is not None:
            runtime.add_time(
                "hand_projection_lookup_seconds", time.perf_counter() - lookup_start
            )
        
        transform_start = time.perf_counter()
        g_r = R.from_quat(env._model.geom_quat[g_id], scalar_first=True).as_matrix().reshape(3, 3)
        g_t = env._model.geom_pos[g_id]
        
        g_t = b_t + b_r @ g_t
        g_r = b_r @ g_r
        
        g_type = env._model.geom_type[g_id]
        g_size = env._model.geom_size[g_id]
        
        p_local = (pts[i] - g_t) @ g_r
        p_local = p_local.reshape(1, 3)
        if runtime is not None:
            runtime.add_time(
                "hand_projection_transform_seconds",
                time.perf_counter() - transform_start,
            )
        geom_start = time.perf_counter()
        if g_type == mujoco.mjtGeom.mjGEOM_BOX:
            geom_name = "box"
            h = g_size[:3]
            q_local = np.clip(p_local, -h, h)
            d = np.maximum(h - np.abs(q_local), 0.)
            k = np.argmin(d, axis=-1, keepdims=True) # which axis to project (N, 1)
            s = np.sign(np.take_along_axis(q_local, k, -1)) \
              * np.take_along_axis(h[None,...], k, -1) # project to +h/-h (N, 1)
            np.put_along_axis(q_local, k, s, -1)
            # n_local = np.zeros_like(q_local)
            # np.put_along_axis(n_local, k, np.sign(s), -1)
            # TODO: corner case
        elif g_type == mujoco.mjtGeom.mjGEOM_SPHERE:
            geom_name = "sphere"
            r = g_size[0]
            d = np.linalg.norm(p_local, axis=-1, keepdims=True)
            q_local = p_local * (r / (d + 1e-9))
            # n_local = p_local / (d + 1e-9)
        elif g_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            geom_name = "cylinder"
            r, h = g_size[0], g_size[1]
            xy = p_local[:, :2]
            z = p_local[:, 2:3]
            dxy = np.linalg.norm(xy, axis=-1, keepdims=True)
            z_clipped = np.clip(z, -h, h)
            xy_clipped = np.where(dxy > r, xy / (dxy + 1e-9) * r, xy)
            q_local = np.concatenate([xy_clipped, z_clipped], axis=-1)
            dist_to_side = np.maximum(r - dxy, 0)
            dist_to_cap = np.maximum(h - np.abs(z), 0)
            dists = np.concatenate([dist_to_side, dist_to_cap], axis=-1)
            k = np.argmin(dists, axis=-1, keepdims=True) # 0: side, 1: cap
            cap_proj_z = np.sign(z) * h
            side_proj_xy = xy / (dxy + 1e-9) * r
            final_xy = np.where(k == 0, side_proj_xy, xy_clipped)
            final_z = np.where(k == 1, cap_proj_z, z_clipped)
            q_local = np.concatenate([final_xy, final_z], axis=-1)
        elif g_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
            geom_name = "capsule"
            r, h = g_size[0], g_size[1]
            xy = p_local[:, :2]
            z = p_local[:, 2]
            to_side = np.abs(z) <= h
            # if to side
            dxy = np.linalg.norm(xy, axis=-1)
            xy_side = xy / (dxy + 1e-9)[...,None] * r
            q_side = np.concatenate([xy_side, z[...,None]], axis=-1)
            # if to cap
            z_clipped = np.clip(z, -h, h)
            dcap = np.sqrt((z - z_clipped)**2 + dxy**2)
            xy_cap = xy / (dcap[...,None] + 1e-9) * r
            z_cap = (z - z_clipped) / (dcap + 1e-9) * r + z_clipped
            q_cap = np.concatenate([xy_cap, z_cap[...,None]], axis=-1)
            q_local = np.where(to_side[..., None], q_side, q_cap)
        elif g_type == mujoco.mjtGeom.mjGEOM_MESH:
            geom_name = "mesh"
            # mesh = meshes[g_id]
            # q_local, dist, _ = trimesh.proximity.closest_point(mesh, p_local)
            proxy = context.proxyes[g_id]
            mesh_start = time.perf_counter()
            q_local, dist, _ = proxy.on_surface(p_local)
            if runtime is not None:
                runtime.add_time(
                    "hand_projection_mesh_query_seconds",
                    time.perf_counter() - mesh_start,
                )
        else:
            raise NotImplementedError(f"geom type {g_type} not supported yet")
        if runtime is not None:
            runtime.increment(f"hand_projection_geom_{geom_name}_count")
            runtime.add_time(
                f"hand_projection_geom_{geom_name}_seconds",
                time.perf_counter() - geom_start,
            )
            
        output_transform_start = time.perf_counter()
        q_world[i] = (q_local @ g_r.T + g_t).reshape(3)
        q_body[i] = ((q_world[i] - b_t) @ b_r).reshape(3)
        if runtime is not None:
            runtime.add_time(
                "hand_projection_transform_seconds",
                time.perf_counter() - output_transform_start,
            )
    if runtime is not None:
        runtime.add_time(
            "hand_projection_seconds", time.perf_counter() - projection_start
        )
    return q_world, q_body



PRIOR_STIFFNESS_KEYS = (
    "prior_joint_stiffness",
    "prior_wrist_trans_stiffness",
    "prior_wrist_rot_stiffness",
)


def _optional_grasp_value(grasp_cfg, name: str):
    """Value of an optional ``op.grasp`` key (dict or OmegaConf), or None if unset."""
    try:
        return _cfg_value(grasp_cfg, name, None)
    except Exception:  # missing keys of struct configs
        return None


def _optional_sim_overrides(grasp_cfg) -> dict:
    """MuJoCo_OptCfg overrides from optional config keys (none by default).

    ``op.grasp.plane_margin`` replaces the optimisation's 0.02 m plane margin,
    which otherwise keeps every hand geom 2 cm above a table plane.
    """
    plane_margin = _optional_grasp_value(grasp_cfg, "plane_margin")
    return {} if plane_margin is None else {"plane_margin": float(plane_margin)}


def _uses_scalar_only_options(grasp_cfg) -> bool:
    """True if an option only the per-sample (scalar) path implements is on."""
    if _optional_sim_overrides(grasp_cfg):
        return True
    return any(float(_optional_grasp_value(grasp_cfg, k) or 0.0) > 0 for k in PRIOR_STIFFNESS_KEYS)


class InitPosePrior:
    """Optional pull of the hand towards a reference pose during GraspADMM.

    Off unless one of ``op.grasp.prior_joint_stiffness`` [N m/rad],
    ``prior_wrist_trans_stiffness`` [N/m] or ``prior_wrist_rot_stiffness``
    [N m/rad] is positive; none of them is in the default config, so existing
    runs are unchanged.  The reference is the record's optional ``prior_qpos``
    (e.g. the unperturbed demonstration pose) or else its initial
    ``grasp_qpos``.  Joints are pulled through the position-actuator targets
    (extra torque ``k (q_ref - q)``); the free hand root gets a spring wrench
    towards the reference wrist pose.  Applied after the contact springs of
    every hand step, before MuJoCo integrates.
    """

    def __init__(self, sim_env: MuJoCo_OptEnv, ref_qpos: np.ndarray, k_joint: float,
                 k_trans: float, k_rot: float):
        model = sim_env._model
        self.ref = np.asarray(ref_qpos, dtype=np.float64).reshape(-1)
        self.k_joint, self.k_trans, self.k_rot = k_joint, k_trans, k_rot
        self.joint_to_ctrl = sim_env._hand_qpos2ctrl_mat[:, 6:]
        self.gain = np.asarray(model.actuator_gainprm[:, 0], dtype=np.float64)
        self.root_id = model.body(sim_env._cfg.hand_prefix + "world").id

    @classmethod
    def from_cfg(cls, grasp_cfg, sim_env: MuJoCo_OptEnv, grasp_data: dict):
        k = [float(_optional_grasp_value(grasp_cfg, key) or 0.0) for key in PRIOR_STIFFNESS_KEYS]
        if not any(value > 0 for value in k):
            return None
        ref = grasp_data.get("prior_qpos")
        if ref is None:
            ref = grasp_data["grasp_qpos"][0]
        return cls(sim_env, ref, *k)

    def apply(self, sim_env: MuJoCo_OptEnv) -> None:
        data = sim_env._data
        q = np.asarray(sim_env.get_hand_qpos(), dtype=np.float64)
        if self.k_joint > 0:
            data.ctrl[:] += self.joint_to_ctrl @ (self.ref[7:] - q[7:]) * (self.k_joint / self.gain)
        if self.k_trans > 0 or self.k_rot > 0:
            # Orientation error as a world-frame rotation vector: q_ref * q^-1.
            err = np.zeros(4)
            q_conj = np.zeros(4)
            mujoco.mju_negQuat(q_conj, q[3:7])
            mujoco.mju_mulQuat(err, self.ref[3:7], q_conj)
            if err[0] < 0:
                err = -err
            rotvec = R.from_quat(err, scalar_first=True).as_rotvec()
            mujoco.mj_applyFT(
                sim_env._model,
                data,
                self.k_trans * (self.ref[:3] - q[:3]),
                self.k_rot * rotvec,
                q[:3].copy(),
                self.root_id,
                data.qfrc_applied,
            )


class GraspFilter:
    def __init__(self, cfg: dict, sim_env: MuJoCo_OptEnv, log_name: str):
        self.cfg = cfg
        self.sim_env = sim_env
        self.log_name = log_name

    def forward(self, info: dict) -> tuple[bool, dict]:
        contact_thre = self.cfg.contact.thre if "contact" in self.cfg else None
        ho_c, hh_c = self.sim_env.get_contacts(contact_thre)
        if "limit" in self.cfg and self.cfg.limit and not self._limit_filter():
            return False, ho_c
        if "collision" in self.cfg and self.cfg.collision:
            if not self._collision_filter(ho_c, hh_c):
                return False, ho_c
        if "contact" in self.cfg and self.cfg.contact:
            if not self._contact_filter(ho_c, info["required_cbody"]):
                return False, ho_c
        if "qp" in self.cfg and self.cfg.qp:
            if not self._qp_filter(ho_c, info["ext_wrench"], info["ext_center"]):
                return False, ho_c
        return True, ho_c

    def early_stop(self) -> bool:
        contact_thre = self.cfg.contact.thre if "contact" in self.cfg else None
        ho_c, hh_c = self.sim_env.get_contacts(contact_thre)
        return self._collision_filter(ho_c, hh_c, slience=True)

    def _collision_filter(self, ho_c: dict, hh_c: dict, slience: bool = False) -> bool:
        col_cfg = self.cfg.collision
        if len(hh_c["dist"]) > 0 and min(hh_c["dist"]) < col_cfg.hh_thre:
            if not slience:
                logging.debug(f"{self.log_name} collision hh {min(hh_c['dist'])}")
            return False

        if len(ho_c["dist"]) > 0 and min(ho_c["dist"]) < col_cfg.ho_thre:
            if not slience:
                logging.debug(f"{self.log_name} collision ho {min(ho_c['dist'])}")
            return False
        return True

    def _contact_filter(self, ho_c: dict, required_cbody: list[str]):
        contact_cfg = self.cfg.contact
        if len(ho_c["dist"]) == 0:
            logging.debug(f"{self.log_name} no contact")
            return False
        ho_cb = set(ho_c["bn1"])
        if contact_cfg.check_body:
            for rcb in required_cbody:
                if len(ho_cb.intersection(set(rcb))) == 0:
                    logging.debug(f"{self.log_name} required: {rcb} current: {ho_cb}")
                    return False
        return True

    def _qp_filter(
        self, ho_c: dict, ext_wrench: np.ndarray, ext_center: np.ndarray
    ) -> bool:
        qp_cfg = self.cfg.qp
        contact_wrenches, wrench_error = ContactQP(miu_coef=qp_cfg.miu_coef).solve(
            ho_c["pos"], ho_c["normal"], ext_wrench, ext_center
        )
        if wrench_error > qp_cfg.thre or contact_wrenches is None:
            logging.debug(f"{self.log_name} bad QP error {wrench_error}")
            return False
        # the squeeze's contact forces: the QP's (an internal distribution, its normal forces summing to about 1)
        # scaled so that they sum to squeeze_force_n when given (the object's own need, the caller's: its weight over
        # the friction with a safety factor), else times squeeze_scale (Dexonomy's own: 10)
        force = qp_cfg.get("squeeze_force_n")
        if force:
            normal = np.abs(np.sum(contact_wrenches[:, :3] * np.asarray(ho_c["normal"])[:, :3], axis=1)).sum()
            scale = float(force) / max(float(normal), 1e-9)
        else:
            scale = qp_cfg.get("squeeze_scale", 10)
        ho_c["wrench"] = scale * contact_wrenches
        return True

    def _limit_filter(self) -> bool:
        ret = self.sim_env.check_qpos_limit(self.cfg.limit.thre)
        if not ret:
            logging.debug(f"{self.log_name} qpos limit")
        return ret

_ISOLATED_WORKER_GPU_ID: int | None = None


@dataclass(frozen=True)
class _PreloadedGraspRecord:
    """One decoded logical input owned by exactly one grasp invocation.

    Scene-local B=2 scheduling has to inspect the contact count before it can
    decide whether two records are compatible.  Carrying the already-decoded
    dictionary into the existing scalar/B=2 bodies prevents that inspection
    from turning into a second NPY or packed-bundle read.
    """

    input_path: str
    data: dict
    input_load_seconds: float


def _cfg_value(cfg, name: str, default=None):
    """Read a plain-dict or OmegaConf value without resolving missing keys."""

    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _grasp_input_path(input_source, cfg) -> str:
    init_dir = str(_cfg_value(cfg, "init_dir"))
    return (
        logical_input_path(init_dir, input_source)
        if isinstance(input_source, PackedRecordRef)
        else input_source
    )


def _preloaded_grasp_record(param) -> _PreloadedGraspRecord | None:
    if len(param) < 4:
        return None
    record = param[3]
    if not isinstance(record, _PreloadedGraspRecord):
        raise TypeError("grasp param[3] must be a _PreloadedGraspRecord")
    if record.input_load_seconds < 0:
        raise ValueError("preloaded input_load_seconds cannot be negative")
    return record


def _load_grasp_record_once(param) -> _PreloadedGraspRecord:
    """Decode a normal or packed grasp record once for scene-local dispatch."""

    if not isinstance(param, (tuple, list)) or len(param) < 2:
        raise ValueError("A grasp param requires an input source and config")
    existing = _preloaded_grasp_record(param)
    input_source, cfg = param[0], param[1]
    input_path = _grasp_input_path(input_source, cfg)
    if existing is not None:
        if existing.input_path != input_path:
            raise ValueError(
                "Preloaded grasp record path does not match its input source: "
                f"{existing.input_path!r} != {input_path!r}"
            )
        return existing

    grasp_cfg = _cfg_value(_cfg_value(cfg, "op", {}), "grasp", {})
    started = time.perf_counter()
    if isinstance(input_source, PackedRecordRef):
        data = load_packed_record(
            input_source,
            int(_cfg_value(grasp_cfg, "packed_reader_cache_size", 2)),
        )
    else:
        data = np.load(input_path, allow_pickle=True).item()
    elapsed = time.perf_counter() - started
    return _PreloadedGraspRecord(input_path, data, elapsed)


def _consume_grasp_record(param, cfg, grasp_cfg):
    """Return the scalar-oracle input tuple, reusing param[3] when present."""

    input_source = param[0]
    input_path = _grasp_input_path(input_source, cfg)
    preloaded = _preloaded_grasp_record(param)
    if preloaded is not None:
        if preloaded.input_path != input_path:
            raise ValueError(
                "Preloaded grasp record path does not match its input source: "
                f"{preloaded.input_path!r} != {input_path!r}"
            )
        return input_path, preloaded.data, preloaded.input_load_seconds

    input_load_start = time.perf_counter()
    if isinstance(input_source, PackedRecordRef):
        grasp_data = load_packed_record(
            input_source,
            int(getattr(grasp_cfg, "packed_reader_cache_size", 2)),
        )
    else:
        grasp_data = np.load(input_path, allow_pickle=True).item()
    return input_path, grasp_data, time.perf_counter() - input_load_start


def _preloaded_input_seconds(param) -> float:
    preloaded = _preloaded_grasp_record(param)
    return 0.0 if preloaded is None else preloaded.input_load_seconds


def init_worker(gpu_id: int | None = None, isolated_per_gpu: bool = False):
    """Initialize process-local state, optionally pinning this worker to one GPU."""
    global _ISOLATED_WORKER_GPU_ID
    OmegaConf.register_new_resolver("hydra", lambda *args: None, replace=True)
    reset_worker_mesh_query_runtime()
    reset_worker_mujoco_model_cache()
    # Import lazily so ordinary CPU/eager runs never initialize the CUDA-Graph
    # prototype module.  Clearing before device pinning also prevents a direct
    # reinitializer or forked child from retaining another process/device's
    # graph owner.
    from dexonomy.qp.qp_cuda_graph_exact import (
        reset_process_exact_cuda_graph_qp_glue_cache,
    )
    from dexonomy.qp.qp_batch2_exact import (
        reset_process_exact_batch2_qp_glue_cache,
    )

    reset_process_exact_cuda_graph_qp_glue_cache()
    reset_process_exact_batch2_qp_glue_cache()
    _ISOLATED_WORKER_GPU_ID = None
    if not isolated_per_gpu:
        return
    if gpu_id is None:
        raise ValueError("isolated_per_gpu worker initialization requires a GPU id")
    if not torch.cuda.is_available():
        raise RuntimeError("isolated_per_gpu worker requires CUDA")
    gpu_id = int(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    torch.cuda.init()
    torch.set_default_device(device)
    _ISOLATED_WORKER_GPU_ID = gpu_id
    logging.debug(
        "Worker %s pinned to GPU %s; visible devices: %s",
        os.getpid(),
        gpu_id,
        torch.cuda.device_count(),
    )

def _single_grasp_impl_body(param):
    pipeline_start = time.perf_counter()
    input_source, cfg = param[0], param[1]
    if isinstance(cfg, dict):
        cfg = OmegaConf.create(cfg)
    preloaded = _preloaded_grasp_record(param)
    if preloaded is not None:
        pipeline_start -= preloaded.input_load_seconds
    input_path = _grasp_input_path(input_source, cfg)
    if cfg.op.grasp.device == "cuda":
        gpu_id = int(param[2])
        if _ISOLATED_WORKER_GPU_ID is not None:
            if gpu_id != _ISOLATED_WORKER_GPU_ID:
                raise RuntimeError(
                    f"Isolated worker for GPU {_ISOLATED_WORKER_GPU_ID} "
                    f"received a GPU {gpu_id} task"
                )
            device = torch.device(f"cuda:{gpu_id}")
            if torch.cuda.current_device() != gpu_id:
                raise RuntimeError(
                    f"Isolated worker expected current GPU {gpu_id}, got "
                    f"{torch.cuda.current_device()}"
                )
        elif torch.cuda.is_available():
            # Reference behavior: tasks in the shared pool may target different GPUs.
            torch.cuda._initialized = False
            torch.cuda.init()
            device = torch.device(f"cuda:{gpu_id}")
            logging.debug(f"Worker {os.getpid()}: GPU {gpu_id} ready, "
                        f"visible devices: {torch.cuda.device_count()}")
        else:
            torch.set_default_device("cpu")
            device = torch.device('cpu')
            logging.warning(f"Worker {os.getpid()}: CUDA not available, using CPU")
        if _ISOLATED_WORKER_GPU_ID is None:
            torch.set_default_device(device)
    else:
        device = torch.device("cpu")
    grasp_path = input_path.replace(cfg.init_dir, cfg.grasp_dir)
    if cfg.legacy_api:
        parts = grasp_path.split('/')
        obj_id = parts[-2]
        if obj_id.endswith("_floating"):
            obj_id = obj_id.replace("_floating", "/floating")
        elif obj_id.startswith("floating_"):
            obj_id = obj_id.replace("floating_", "") + "/floating"
        grasp_path = "/".join(parts[:-2] + [obj_id, parts[-1]])
    grasp_cfg, pregrasp_cfg = cfg.op.grasp, cfg.op.pregrasp
    mujoco_model_backend = getattr(
        grasp_cfg, "mujoco_model_backend", "fresh_compile"
    )
    mujoco_model_cache_size = int(
        getattr(grasp_cfg, "mujoco_model_cache_size", 8)
    )
    debug_path = grasp_path.replace(cfg.grasp_dir, cfg.debug_dir)

    input_path, grasp_data, input_load_seconds = _consume_grasp_record(
        param, cfg, grasp_cfg
    )
    scene_start = time.perf_counter()
    if cfg.legacy_api:
        key_map = {"evolution_num": "n_evo",
                  "hand_type": "hand_name",
                  "hand_template_name": "tmpl_name",
                  "hand_worldframe_contacts": "hand_cpn_w",
                  "hand_contact_body_names": "hand_cbody",
                  "necessary_contact_body_names": "required_cbody",
                  "obj_worldframe_contacts": "obj_cpn_w"
                  }
        grasp_data = {key_map.get(k, k): v for k, v in grasp_data.items()}
        if 'grasp_qpos' in grasp_data:
            grasp_data['grasp_qpos'] = grasp_data['grasp_qpos'][None,...]
        if 'squeeze_qpos' in grasp_data:
            grasp_data['squeeze_qpos'] = grasp_data['squeeze_qpos'][None,...]
        if 'pregrasp_qpos' in grasp_data:
            grasp_data['pregrasp_qpos'] = grasp_data['pregrasp_qpos'][None,...]
        # scene_cfg change to absolute path recursively
        def update_relative_path(d: dict):
            for k, v in d.items():
                if isinstance(v, dict):
                    update_relative_path(v)
                elif k.endswith("_path") and isinstance(v, str):
                    d[k] = os.path.abspath(to_absolute_path(v))
                elif isinstance(v, str) and v == 'rigid_mesh':
                    d[k] = 'rigid_object'
            return
        update_relative_path(grasp_data['scene_cfg'])
        if 'task' not in grasp_data['scene_cfg']:
            grasp_data['scene_cfg']['task'] = {
              'type': 'force_closure',
              'obj_name': grasp_data['scene_cfg']['interest_obj_name']
            }
            grasp_data['ext_center'] = np.array(grasp_data['obj_gravity_center'])
            grasp_data['ext_wrench'] = np.zeros(6)
        scene_cfg = grasp_data['scene_cfg']
    else:
        scene_cfg = load_scene_cfg(grasp_data["scene_path"])
    scene_seconds = time.perf_counter() - scene_start
    mujoco_init_start = time.perf_counter()
    sim_cfg = MuJoCo_OptCfg(obj_margin=pregrasp_cfg.cdist, **_optional_sim_overrides(grasp_cfg))
    sim_env, mujoco_cache_key, mujoco_cache_hit = _acquire_mujoco_env(
        backend=mujoco_model_backend,
        cache_size=mujoco_model_cache_size,
        hand_cfg=HandCfg(xml_path=cfg.hand.xml_path, freejoint=True),
        scene_cfg=scene_cfg,
        sim_cfg=sim_cfg,
        debug_render=cfg.debug_render,
        debug_view=cfg.debug_view,
    )
    sim_env.reset_qpos(grasp_data["grasp_qpos"][0])
    sim_env.set_obj_margin(grasp_cfg.cdist)
    pose_prior = InitPosePrior.from_cfg(grasp_cfg, sim_env, grasp_data)
    mujoco_init_seconds = time.perf_counter() - mujoco_init_start
    
    grasp_filter = GraspFilter(grasp_cfg.filter, sim_env, f"{input_path} grasp")
    pregrasp_filter = GraspFilter(
        pregrasp_cfg.filter, sim_env, f"{input_path} pregrasp"
    )

    # Generate grasp qpos
    hand_cbody, obj_cpn_w = grasp_data["hand_cbody"], grasp_data["obj_cpn_w"]
    mesh_init_start = time.perf_counter()
    mesh_query = create_admm_object_mesh_query(
        grasp_data,
        cfg.legacy_api,
        grasp_cfg.mesh_query_backend,
        grasp_cfg.mesh_cache_size,
        device,
        (
            Path(to_absolute_path(str(grasp_cfg.runtime_metrics_dir)))
            if getattr(grasp_cfg, "runtime_metrics_dir", None) is not None
            else None
        ),
        lambda: load_obj_trimesh(grasp_data, cfg.legacy_api),
    )
    mesh_init_seconds = time.perf_counter() - mesh_init_start
    runtime = mesh_query_runtime()
    runtime.add_time("input_load_seconds", input_load_seconds)
    runtime.add_time("scene_config_seconds", scene_seconds)
    runtime.add_time("mujoco_init_reset_seconds", mujoco_init_seconds)
    if mujoco_model_backend == "scene_cache":
        runtime.increment(
            "mujoco_model_cache_hit_count" if mujoco_cache_hit
            else "mujoco_model_cache_miss_count"
        )
    runtime.add_time("mesh_query_init_seconds", mesh_init_seconds)
    qp_init_start = time.perf_counter()
    qpsolver = ContactQPTorch(
        grasp_cfg.opt_miu_coef,
        backend=getattr(grasp_cfg, "qp_backend", "clarabel_cpu"),
        runtime_backend=getattr(grasp_cfg, "runtime_backend", "baseline"),
        runtime=runtime,
    )
    runtime.add_time("qp_init_seconds", time.perf_counter() - qp_init_start)
    hand_init_start = time.perf_counter()
    hand_cpn_w = grasp_data["hand_cpn_w"]
    hand_cpn_b = sim_env.transform_cpn_w2b(hand_cbody, grasp_data["hand_cpn_w"])
    sharpa_projection_plan = create_sharpa_projection_plan(
        sim_env,
        hand_cbody,
        runtime=runtime,
    )
    runtime.add_time("hand_projection_init_seconds", time.perf_counter() - hand_init_start)
    tensor_init_start = time.perf_counter()
    NC = len(hand_cpn_b)
    cp_o = torch.zeros((NC, 3), requires_grad=False)
    cp_h = torch.zeros((NC, 3), requires_grad=False)
    lam = torch.zeros((NC, 3), requires_grad=False)
    cp_o.copy_(torch.from_numpy(obj_cpn_w[:, :3]))
    cp_h.copy_(torch.from_numpy(hand_cpn_w[:, :3]))
    runtime.increment("h2d_transfer_count", 2)
    runtime.record_dtype("cp_o_initial", cp_o)
    runtime.record_dtype("cp_h", cp_h)
    lam.zero_()
    rho = grasp_cfg.rho_admm
    alpha = grasp_cfg.lr_obj
    runtime.add_time("admm_tensor_init_seconds", time.perf_counter() - tensor_init_start)

    terminated = False
    admm_start = time.perf_counter()
    for iter in range(grasp_cfg.step):
        cp = torch.zeros((NC, 3), requires_grad=True)
        with torch.no_grad(): cp[:] = cp_o
        # ADMM step 1
        runtime.record_dtype("cp", cp)
        object_step_start = time.perf_counter()
        _, _, tri_vert, tri_norm = mesh_query.query(cp.detach())
        for ii in range(grasp_cfg.step_obj):
            cp.grad = None
            _, cp_o, cn_o = point_to_triangle_simple(
                cp, tri_vert, tri_norm
            )
            cn_o = - cn_o
            runtime.record_dtype("cp_o_projected", cp_o)
            runtime.record_dtype("qp_input_position", cp_o)
            runtime.record_dtype("qp_input_normal", cn_o)
            qp_start = time.perf_counter()
            runtime.increment("d2h_transfer_count")
            runtime.increment("h2d_transfer_count")
            runtime.increment("cuda_sync_count")
            try:
                res = qpsolver.solve(
                    cp_o,
                    cn_o,
                    grasp_data['ext_wrench'],
                    grasp_data['ext_center'],
                )
                if res == None:
                    runtime.increment("qp_failure_count")
                    terminated = True
                    break
            except (QPShadowMismatch, QPExactCudaGraphFailure):
                # Validation mismatches must fail the whole strict run.  The
                # generic QP fallback below is intentional for production
                # solver failures, but must never hide an equivalence failure
                # or a failure of the automatically selected exact graph path.
                raise
            except Exception:
                logging.exception("QP backend failed")
                runtime.increment("qp_failure_count")
                terminated = True
                break
            finally:
                runtime.add_time("qp_seconds", time.perf_counter() - qp_start)
            runtime.increment("h2d_transfer_count", 3)
            if grasp_cfg.square_res or cfg.hand_name == "shadow": # trick
                res = res**2
            backward_start = time.perf_counter()
            res.backward()
            runtime.add_time("qp_backward_seconds", time.perf_counter() - backward_start)
            with torch.no_grad():
                rho = grasp_cfg.rho_admm
                cp.grad += rho * (cp - cp_h - lam)
                # project grad to plane
                cp.grad -= torch.sum(cp.grad * cn_o, dim=-1, keepdim=True) * cn_o
                cp -= alpha * cp.grad
                closest, _, tri_vert, tri_norm = mesh_query.query(cp.detach())
                if isinstance(closest, np.ndarray):
                    cp.copy_(torch.from_numpy(closest))
                    runtime.increment("h2d_transfer_count")
                else:
                    cp.copy_(closest)
                cp_o[:] = cp
        object_step_seconds = time.perf_counter() - object_step_start
        runtime.add_time("admm_object_step_seconds", object_step_seconds)
        if terminated: break
        # ADMM step 2
        hand_step_start = time.perf_counter()
        with torch.no_grad():
            cp = cp_o - lam
            cp_cpu = None
            if not grasp_cfg.fix_hand_local_cp:
                runtime.increment("d2h_transfer_count")
                runtime.increment("d2h_transfer_bytes", cp.numel() * cp.element_size())
                runtime.increment("cuda_sync_count")
                cp_cpu = cp.detach().cpu().numpy()
                projection_start = time.perf_counter()
                runtime.increment("hand_projection_call_count")
                runtime.observe_int("hand_projection_nc", cp.shape[0])
                _, tmp = project_to_sharpa_exact(
                    cp_cpu,
                    sim_env,
                    sharpa_projection_plan,
                )
                runtime.add_time(
                    "hand_projection_seconds",
                    time.perf_counter() - projection_start,
                )
                hand_cpn_b[:, :3] = tmp
        for ii in range(grasp_cfg.step_hand):
            if cp_cpu is None:
                transfer_start = time.perf_counter()
                cp_cpu = cp.detach().cpu().numpy()
                runtime.increment("d2h_transfer_count")
                runtime.increment("d2h_transfer_bytes", cp.numel() * cp.element_size())
                runtime.increment("cuda_sync_count")
            apply_start = time.perf_counter()
            curr_diff = sim_env.apply_contact_forces_no_normal(
                hand_cbody, hand_cpn_b, cp_cpu
            )
            if pose_prior is not None:
                pose_prior.apply(sim_env)
            runtime.add_time("mujoco_apply_forces_seconds", time.perf_counter() - apply_start)
            sim_step_start = time.perf_counter()
            sim_env.step_sim(grasp_cfg.substep)
            sim_step_seconds = time.perf_counter() - sim_step_start
            runtime.add_time("mujoco_step_seconds", sim_step_seconds)
            runtime.add_time("mujoco_seconds", time.perf_counter() - apply_start)
            if ii == 0 or np.max(prev_diff - curr_diff) > 1e-4:
                prev_diff = np.copy(curr_diff)
                continue
            else:
                prev_diff = np.copy(curr_diff)
        hand_step_seconds = time.perf_counter() - hand_step_start
        runtime.add_time("admm_hand_step_seconds", hand_step_seconds)
        # ADMM step 3
        dual_start = time.perf_counter()
        with torch.no_grad():
            cpn_h = sim_env.transform_cpn_b2w(hand_cbody, hand_cpn_b)
            cp_h.copy_(torch.from_numpy(cpn_h[:, :3]))
            runtime.increment("h2d_transfer_count")
            dist = (cp_h - cp_o)
            lam_norm = torch.linalg.norm(lam, dim=-1, keepdim=True)
            condition = lam_norm > 2e-2
            lam = lam + dist
            lam = torch.where(condition, 0., lam)
        dual_seconds = time.perf_counter() - dual_start
        runtime.add_time("admm_dual_update_seconds", dual_seconds)

    runtime.add_time("admm_total_seconds", time.perf_counter() - admm_start)

    if terminated: # fallback
        fallback_start = time.perf_counter()
        runtime.increment("terminated_count")
        sim_env.reset_qpos(grasp_data["grasp_qpos"][0])
        hand_cbody, obj_cpn_w = grasp_data["hand_cbody"], grasp_data["obj_cpn_w"]
        hand_cpn_b = sim_env.transform_cpn_w2b(hand_cbody, grasp_data["hand_cpn_w"])
        for ii in range(20):
            curr_diff = sim_env.apply_contact_forces(hand_cbody, hand_cpn_b, obj_cpn_w)
            if pose_prior is not None:
                pose_prior.apply(sim_env)
            sim_env.step_sim(10)
            if ii == 0 or np.max(prev_diff - curr_diff) > 1e-4:
                prev_diff = np.copy(curr_diff)
                continue
            else:
                prev_diff = np.copy(curr_diff)
            if grasp_filter.early_stop():
                break
        runtime.add_time("fallback_seconds", time.perf_counter() - fallback_start)
    
    grasp_data["grasp_qpos"] = np_array32(sim_env.get_hand_qpos())[None]

    filter_start = time.perf_counter()
    succ_flag, ho_c = grasp_filter.forward(grasp_data)
    runtime.add_time("grasp_filter_seconds", time.perf_counter() - filter_start)
    grasp_data["ho_c"] = ho_c
    if not succ_flag:
        runtime.increment("grasp_filter_failure_count")
        debug_start = time.perf_counter()
        sim_env.save_debug(debug_path)
        runtime.add_time("debug_save_seconds", time.perf_counter() - debug_start)
        return input_path

    # Generate squeeze qpos
    squeeze_start = time.perf_counter()
    squeeze_qpos = sim_env.get_squeeze_qpos(
        grasp_data["grasp_qpos"][0], ho_c["bn1"], ho_c["pos"], ho_c["wrench"]
    )
    grasp_data["squeeze_qpos"] = np_array32(squeeze_qpos)[None]
    runtime.add_time("squeeze_qpos_seconds", time.perf_counter() - squeeze_start)

    # Update contact information in template
    if cfg.tmpl_upd_mode == "orig":
        hand_cpn_w = sim_env.transform_cpn_b2w(hand_cbody, hand_cpn_b)
    elif cfg.tmpl_upd_mode == "real" or cfg.tmpl_upd_mode == "disabled":
        hand_cpn_w = np.concatenate([ho_c["pos"], ho_c["normal"]], axis=-1)
        grasp_data["hand_cbody"] = ho_c["bn1"]
    elif cfg.tmpl_upd_mode == "hybrid":
        hand_cpn_w = sim_env.transform_cpn_b2w(hand_cbody, hand_cpn_b)
        for h_cb, h_cpn_w in zip(hand_cbody, hand_cpn_w):
            for c_bn1, c_pos, c_normal in zip(ho_c["bn1"], ho_c["pos"], ho_c["normal"]):
                if c_bn1 == h_cb:
                    dist = np.linalg.norm(h_cpn_w[:3] - c_pos)
                    angle = np.arccos(
                        np.clip((h_cpn_w[3:] * c_normal).sum(), a_min=-1, a_max=1)
                    )
                    if dist < 0.03 and angle < np.pi / 4:
                        h_cpn_w[:3], h_cpn_w[3:] = c_pos, c_normal
                        break
    else:
        raise NotImplementedError(
            f"Undefined template update strategy: {cfg.tmpl_upd_mode}. Available choices: [orig, real, hybrid, disabled]"
        )
    grasp_data["hand_cpn_w"] = hand_cpn_w

    # Generate pregrasp qpos list
    if pregrasp_cfg:
        pregrasp_start = time.perf_counter()
        pregrasp_lst, n_interval = [], 2
        for ii in range(pregrasp_cfg.step):
            curr_margin = pregrasp_cfg.cdist * min((ii + 1) / pregrasp_cfg.step * 2, 1)
            sim_env.set_obj_margin(curr_margin)
            sim_env.keep_hand_stable()
            sim_env.step_sim(grasp_cfg.substep)
            pregrasp_lst.append(np.copy(sim_env.get_hand_qpos()))
            if ii % n_interval == 0 and curr_margin >= pregrasp_cfg.cdist:
                if pregrasp_filter.early_stop():
                    break

        succ_flag, _ = pregrasp_filter.forward(None)
        runtime.add_time("pregrasp_seconds", time.perf_counter() - pregrasp_start)
        if not succ_flag:
            runtime.increment("pregrasp_filter_failure_count")
            debug_start = time.perf_counter()
            sim_env.save_debug(debug_path)
            runtime.add_time("debug_save_seconds", time.perf_counter() - debug_start)
            return input_path

        pregrasp_qpos = np.stack(pregrasp_lst, axis=0)[::-n_interval]
        grasp_data["pregrasp_qpos"] = np_array32(pregrasp_qpos)

    output_start = time.perf_counter()
    debug_start = time.perf_counter()
    sim_env.save_debug(debug_path)
    runtime.add_time("debug_save_seconds", time.perf_counter() - debug_start)
    os.makedirs(os.path.dirname(grasp_path), exist_ok=True)
    grasp_data["n_evo"] += 1
    np.save(grasp_path, grasp_data)
    runtime.increment("successful_grasp_count")
    runtime.add_time("output_io_seconds", time.perf_counter() - output_start)
    runtime.add_time("pipeline_body_seconds", time.perf_counter() - pipeline_start)
    logging.debug(f"save to {grasp_path}")
    return input_path


@dataclass
class _Batch2GraspState:
    """One fully independent sample owned by the internal B=2 path.

    The established single-sample worker above intentionally remains the
    exactness oracle and fallback.  The scene worker selects this private state
    machine automatically only for the fully validated production profile.
    """

    pipeline_start: float
    input_path: str
    cfg: object
    device: torch.device
    grasp_path: str
    debug_path: str
    grasp_cfg: object
    pregrasp_cfg: object
    sim_env: MuJoCo_OptEnv
    mujoco_cache_key: str | None
    grasp_data: dict
    grasp_filter: GraspFilter
    pregrasp_filter: GraspFilter
    hand_cbody: list[str]
    mesh_query: object
    runtime: object
    qpsolver: ContactQPTorch
    hand_cpn_b: np.ndarray
    sharpa_projection_plan: SharpaProjectionPlan
    nc: int
    cp_o: torch.Tensor
    cp_h: torch.Tensor
    lam: torch.Tensor
    rho: float
    alpha: float
    terminated: bool = False
    iteration: int = 0
    prev_diff: np.ndarray | None = None


@dataclass
class _Batch2ObjectContext:
    state: _Batch2GraspState
    started: float
    cp: torch.Tensor | None
    tri_vert: torch.Tensor | None
    tri_norm: torch.Tensor | None
    projected: torch.Tensor | None = None
    normal: torch.Tensor | None = None
    previous_cp_o: torch.Tensor | None = None


def _prepare_batch2_grasp_state(param) -> _Batch2GraspState:
    """Prepare one sample without entering ADMM or touching its output path."""

    pipeline_start = time.perf_counter()
    input_source, cfg = param[0], param[1]
    if isinstance(cfg, dict):
        cfg = OmegaConf.create(cfg)
    preloaded = _preloaded_grasp_record(param)
    if preloaded is not None:
        pipeline_start -= preloaded.input_load_seconds
    input_path = _grasp_input_path(input_source, cfg)
    if cfg.op.grasp.device == "cuda":
        gpu_id = int(param[2])
        if _ISOLATED_WORKER_GPU_ID is not None:
            if gpu_id != _ISOLATED_WORKER_GPU_ID:
                raise RuntimeError(
                    f"Isolated worker for GPU {_ISOLATED_WORKER_GPU_ID} "
                    f"received a GPU {gpu_id} task"
                )
            device = torch.device(f"cuda:{gpu_id}")
            if torch.cuda.current_device() != gpu_id:
                raise RuntimeError(
                    f"Isolated worker expected current GPU {gpu_id}, got "
                    f"{torch.cuda.current_device()}"
                )
        elif torch.cuda.is_available():
            torch.cuda._initialized = False
            torch.cuda.init()
            device = torch.device(f"cuda:{gpu_id}")
            logging.debug(
                "Worker %s: GPU %s ready, visible devices: %s",
                os.getpid(),
                gpu_id,
                torch.cuda.device_count(),
            )
        else:
            torch.set_default_device("cpu")
            device = torch.device("cpu")
            logging.warning(
                "Worker %s: CUDA not available, using CPU", os.getpid()
            )
        if _ISOLATED_WORKER_GPU_ID is None:
            torch.set_default_device(device)
    else:
        device = torch.device("cpu")

    grasp_path = input_path.replace(cfg.init_dir, cfg.grasp_dir)
    if cfg.legacy_api:
        parts = grasp_path.split("/")
        obj_id = parts[-2]
        if obj_id.endswith("_floating"):
            obj_id = obj_id.replace("_floating", "/floating")
        elif obj_id.startswith("floating_"):
            obj_id = obj_id.replace("floating_", "") + "/floating"
        grasp_path = "/".join(parts[:-2] + [obj_id, parts[-1]])
    grasp_cfg, pregrasp_cfg = cfg.op.grasp, cfg.op.pregrasp
    mujoco_model_backend = getattr(
        grasp_cfg, "mujoco_model_backend", "fresh_compile"
    )
    mujoco_model_cache_size = int(
        getattr(grasp_cfg, "mujoco_model_cache_size", 8)
    )
    debug_path = grasp_path.replace(cfg.grasp_dir, cfg.debug_dir)

    input_path, grasp_data, input_load_seconds = _consume_grasp_record(
        param, cfg, grasp_cfg
    )
    scene_start = time.perf_counter()
    if cfg.legacy_api:
        key_map = {
            "evolution_num": "n_evo",
            "hand_type": "hand_name",
            "hand_template_name": "tmpl_name",
            "hand_worldframe_contacts": "hand_cpn_w",
            "hand_contact_body_names": "hand_cbody",
            "necessary_contact_body_names": "required_cbody",
            "obj_worldframe_contacts": "obj_cpn_w",
        }
        grasp_data = {key_map.get(k, k): v for k, v in grasp_data.items()}
        if "grasp_qpos" in grasp_data:
            grasp_data["grasp_qpos"] = grasp_data["grasp_qpos"][None, ...]
        if "squeeze_qpos" in grasp_data:
            grasp_data["squeeze_qpos"] = grasp_data["squeeze_qpos"][None, ...]
        if "pregrasp_qpos" in grasp_data:
            grasp_data["pregrasp_qpos"] = grasp_data["pregrasp_qpos"][None, ...]

        def update_relative_path(data: dict):
            for key, value in data.items():
                if isinstance(value, dict):
                    update_relative_path(value)
                elif key.endswith("_path") and isinstance(value, str):
                    data[key] = os.path.abspath(to_absolute_path(value))
                elif isinstance(value, str) and value == "rigid_mesh":
                    data[key] = "rigid_object"

        update_relative_path(grasp_data["scene_cfg"])
        if "task" not in grasp_data["scene_cfg"]:
            grasp_data["scene_cfg"]["task"] = {
                "type": "force_closure",
                "obj_name": grasp_data["scene_cfg"]["interest_obj_name"],
            }
            grasp_data["ext_center"] = np.array(
                grasp_data["obj_gravity_center"]
            )
            grasp_data["ext_wrench"] = np.zeros(6)
        scene_cfg = grasp_data["scene_cfg"]
    else:
        scene_cfg = load_scene_cfg(grasp_data["scene_path"])
    scene_seconds = time.perf_counter() - scene_start

    mujoco_init_start = time.perf_counter()
    sim_cfg = MuJoCo_OptCfg(obj_margin=pregrasp_cfg.cdist)
    sim_env, mujoco_cache_key, mujoco_cache_hit = _acquire_mujoco_env(
        backend=mujoco_model_backend,
        cache_size=mujoco_model_cache_size,
        hand_cfg=HandCfg(xml_path=cfg.hand.xml_path, freejoint=True),
        scene_cfg=scene_cfg,
        sim_cfg=sim_cfg,
        debug_render=cfg.debug_render,
        debug_view=cfg.debug_view,
    )
    sim_env.reset_qpos(grasp_data["grasp_qpos"][0])
    sim_env.set_obj_margin(grasp_cfg.cdist)
    mujoco_init_seconds = time.perf_counter() - mujoco_init_start
    grasp_filter = GraspFilter(
        grasp_cfg.filter, sim_env, f"{input_path} grasp"
    )
    pregrasp_filter = GraspFilter(
        pregrasp_cfg.filter, sim_env, f"{input_path} pregrasp"
    )

    hand_cbody = grasp_data["hand_cbody"]
    obj_cpn_w = grasp_data["obj_cpn_w"]
    mesh_init_start = time.perf_counter()
    mesh_query = create_admm_object_mesh_query(
        grasp_data,
        cfg.legacy_api,
        grasp_cfg.mesh_query_backend,
        grasp_cfg.mesh_cache_size,
        device,
        (
            Path(to_absolute_path(str(grasp_cfg.runtime_metrics_dir)))
            if getattr(grasp_cfg, "runtime_metrics_dir", None) is not None
            else None
        ),
        lambda: load_obj_trimesh(grasp_data, cfg.legacy_api),
    )
    mesh_init_seconds = time.perf_counter() - mesh_init_start
    runtime = mesh_query_runtime()
    runtime.add_time("input_load_seconds", input_load_seconds)
    runtime.add_time("scene_config_seconds", scene_seconds)
    runtime.add_time("mujoco_init_reset_seconds", mujoco_init_seconds)
    if mujoco_model_backend == "scene_cache":
        runtime.increment(
            "mujoco_model_cache_hit_count"
            if mujoco_cache_hit
            else "mujoco_model_cache_miss_count"
        )
    runtime.add_time("mesh_query_init_seconds", mesh_init_seconds)

    qp_init_start = time.perf_counter()
    qpsolver = ContactQPTorch(
        grasp_cfg.opt_miu_coef,
        backend=getattr(grasp_cfg, "qp_backend", "clarabel_cpu"),
        runtime_backend=getattr(grasp_cfg, "runtime_backend", "baseline"),
        runtime=runtime,
    )
    runtime.add_time("qp_init_seconds", time.perf_counter() - qp_init_start)
    hand_init_start = time.perf_counter()
    hand_cpn_w = grasp_data["hand_cpn_w"]
    hand_cpn_b = sim_env.transform_cpn_w2b(hand_cbody, hand_cpn_w)
    sharpa_projection_plan = create_sharpa_projection_plan(
        sim_env, hand_cbody, runtime=runtime
    )
    runtime.add_time(
        "hand_projection_init_seconds", time.perf_counter() - hand_init_start
    )

    tensor_init_start = time.perf_counter()
    nc = len(hand_cpn_b)
    cp_o = torch.zeros((nc, 3), requires_grad=False)
    cp_h = torch.zeros((nc, 3), requires_grad=False)
    lam = torch.zeros((nc, 3), requires_grad=False)
    cp_o.copy_(torch.from_numpy(obj_cpn_w[:, :3]))
    cp_h.copy_(torch.from_numpy(hand_cpn_w[:, :3]))
    runtime.increment("h2d_transfer_count", 2)
    runtime.record_dtype("cp_o_initial", cp_o)
    runtime.record_dtype("cp_h", cp_h)
    lam.zero_()
    runtime.add_time(
        "admm_tensor_init_seconds", time.perf_counter() - tensor_init_start
    )
    return _Batch2GraspState(
        pipeline_start=pipeline_start,
        input_path=input_path,
        cfg=cfg,
        device=device,
        grasp_path=grasp_path,
        debug_path=debug_path,
        grasp_cfg=grasp_cfg,
        pregrasp_cfg=pregrasp_cfg,
        sim_env=sim_env,
        mujoco_cache_key=mujoco_cache_key,
        grasp_data=grasp_data,
        grasp_filter=grasp_filter,
        pregrasp_filter=pregrasp_filter,
        hand_cbody=hand_cbody,
        mesh_query=mesh_query,
        runtime=runtime,
        qpsolver=qpsolver,
        hand_cpn_b=hand_cpn_b,
        sharpa_projection_plan=sharpa_projection_plan,
        nc=nc,
        cp_o=cp_o,
        cp_h=cp_h,
        lam=lam,
        rho=grasp_cfg.rho_admm,
        alpha=grasp_cfg.lr_obj,
    )


def _begin_batch2_object_step(state: _Batch2GraspState) -> _Batch2ObjectContext:
    previous_cp_o = state.cp_o
    cp = torch.zeros((state.nc, 3), requires_grad=True)
    with torch.no_grad():
        cp[:] = state.cp_o
    state.runtime.record_dtype("cp", cp)
    started = time.perf_counter()
    _, _, tri_vert, tri_norm = state.mesh_query.query(cp.detach())
    return _Batch2ObjectContext(
        state,
        started,
        cp,
        tri_vert,
        tri_norm,
        previous_cp_o=previous_cp_o,
    )


def _project_batch2_object_step(context: _Batch2ObjectContext) -> None:
    state = context.state
    context.cp.grad = None
    _, projected, normal = point_to_triangle_simple(
        context.cp, context.tri_vert, context.tri_norm
    )
    context.projected = projected
    context.normal = -normal
    # Preserve the original loop's Python assignment semantics exactly:
    # ``_, cp_o, cn_o = point_to_triangle_simple(...)`` rebinds ``cp_o``
    # from its initial FP32 allocation to this FP64 projected tensor.  That
    # dtype then intentionally flows into the hand step and promotes ``lam``
    # to FP64.  Merely copying back into the initial state buffer changes the
    # full ADMM trajectory even when the QP island itself is byte exact.
    state.cp_o = context.projected
    state.runtime.record_dtype("cp_o_projected", context.projected)
    state.runtime.record_dtype("qp_input_position", context.projected)
    state.runtime.record_dtype("qp_input_normal", context.normal)
    state.runtime.increment("d2h_transfer_count")
    state.runtime.increment("h2d_transfer_count")
    state.runtime.increment("cuda_sync_count")


def _finish_batch2_object_step(context: _Batch2ObjectContext) -> None:
    state = context.state
    if context.normal is None or context.cp.grad is None:
        raise RuntimeError("B=2 object step was finished before QP backward")
    with torch.no_grad():
        context.cp.grad += state.rho * (
            context.cp - state.cp_h - state.lam
        )
        context.cp.grad -= (
            torch.sum(
                context.cp.grad * context.normal,
                dim=-1,
                keepdim=True,
            )
            * context.normal
        )
        context.cp -= state.alpha * context.cp.grad
        closest, _, context.tri_vert, context.tri_norm = state.mesh_query.query(
            context.cp.detach()
        )
        if isinstance(closest, np.ndarray):
            context.cp.copy_(torch.from_numpy(closest))
            state.runtime.increment("h2d_transfer_count")
        else:
            context.cp.copy_(closest)
        state.cp_o[:] = context.cp


def _finish_batch2_object_timer(context: _Batch2ObjectContext) -> None:
    context.state.runtime.add_time(
        "admm_object_step_seconds", time.perf_counter() - context.started
    )


def _advance_batch2_hand_dual(state: _Batch2GraspState) -> None:
    hand_step_start = time.perf_counter()
    with torch.no_grad():
        cp = state.cp_o - state.lam
        cp_cpu = None
        if not state.grasp_cfg.fix_hand_local_cp:
            state.runtime.increment("d2h_transfer_count")
            state.runtime.increment(
                "d2h_transfer_bytes", cp.numel() * cp.element_size()
            )
            state.runtime.increment("cuda_sync_count")
            cp_cpu = cp.detach().cpu().numpy()
            projection_start = time.perf_counter()
            state.runtime.increment("hand_projection_call_count")
            state.runtime.observe_int("hand_projection_nc", cp.shape[0])
            _, tmp = project_to_sharpa_exact(
                cp_cpu, state.sim_env, state.sharpa_projection_plan
            )
            state.runtime.add_time(
                "hand_projection_seconds",
                time.perf_counter() - projection_start,
            )
            state.hand_cpn_b[:, :3] = tmp
    for inner_index in range(state.grasp_cfg.step_hand):
        if cp_cpu is None:
            cp_cpu = cp.detach().cpu().numpy()
            state.runtime.increment("d2h_transfer_count")
            state.runtime.increment(
                "d2h_transfer_bytes", cp.numel() * cp.element_size()
            )
            state.runtime.increment("cuda_sync_count")
        apply_start = time.perf_counter()
        curr_diff = state.sim_env.apply_contact_forces_no_normal(
            state.hand_cbody, state.hand_cpn_b, cp_cpu
        )
        state.runtime.add_time(
            "mujoco_apply_forces_seconds", time.perf_counter() - apply_start
        )
        sim_step_start = time.perf_counter()
        state.sim_env.step_sim(state.grasp_cfg.substep)
        sim_step_seconds = time.perf_counter() - sim_step_start
        state.runtime.add_time("mujoco_step_seconds", sim_step_seconds)
        state.runtime.add_time(
            "mujoco_seconds", time.perf_counter() - apply_start
        )
        if (
            inner_index == 0
            or np.max(state.prev_diff - curr_diff) > 1e-4
        ):
            state.prev_diff = np.copy(curr_diff)
            continue
        state.prev_diff = np.copy(curr_diff)
    state.runtime.add_time(
        "admm_hand_step_seconds", time.perf_counter() - hand_step_start
    )

    dual_start = time.perf_counter()
    with torch.no_grad():
        cpn_h = state.sim_env.transform_cpn_b2w(
            state.hand_cbody, state.hand_cpn_b
        )
        state.cp_h.copy_(torch.from_numpy(cpn_h[:, :3]))
        state.runtime.increment("h2d_transfer_count")
        distance = state.cp_h - state.cp_o
        lam_norm = torch.linalg.norm(state.lam, dim=-1, keepdim=True)
        condition = lam_norm > 2e-2
        state.lam = state.lam + distance
        state.lam = torch.where(condition, 0.0, state.lam)
    state.runtime.add_time(
        "admm_dual_update_seconds", time.perf_counter() - dual_start
    )
    state.iteration += 1


def _validate_batch2_grasp_states(
    states: tuple[_Batch2GraspState, _Batch2GraspState],
) -> None:
    if len(states) != 2:
        raise ValueError("The internal B=2 gate requires exactly two states")
    first, second = states
    if first.input_path == second.input_path:
        raise ValueError("The B=2 gate refuses duplicate input/output records")
    if first.device.type != "cuda" or second.device != first.device:
        raise ValueError("The B=2 gate requires one shared CUDA device")
    if first.nc != second.nc:
        raise ValueError("The B=2 gate requires the same contact count")
    if any(str(state.cfg.hand_name) not in SHARPA_FAST_PATH_HANDS for state in states):
        raise ValueError("The B=2 state machine is restricted to Sharpa")
    if any(int(state.grasp_cfg.step_obj) != 1 for state in states):
        raise ValueError(
            "The current B=2 state machine requires production step_obj=1"
        )
    if any(
        state.qpsolver.runtime_backend != "exact_cache" for state in states
    ):
        raise ValueError("The B=2 gate requires the cumulative exact_cache path")
    signatures = []
    for state in states:
        signatures.append(
            (
                int(state.grasp_cfg.step),
                int(state.grasp_cfg.step_obj),
                int(state.grasp_cfg.step_hand),
                int(state.grasp_cfg.substep),
                float(state.grasp_cfg.rho_admm),
                float(state.grasp_cfg.lr_obj),
                bool(state.grasp_cfg.square_res),
                state.qpsolver.backend,
                state.qpsolver.solver_type,
                tuple(float(value) for value in state.qpsolver.miu_coef),
            )
        )
    if signatures[0] != signatures[1]:
        raise ValueError("B=2 states must have identical ADMM/QP semantics")


def _record_batch2_combined_time(
    states: tuple[_Batch2GraspState, ...], name: str, elapsed: float
) -> None:
    """Count shared work once when both samples use one runtime accumulator."""

    runtimes = []
    for state in states:
        if all(state.runtime is not runtime for runtime in runtimes):
            runtimes.append(state.runtime)
    share = elapsed / len(runtimes)
    for runtime in runtimes:
        runtime.add_time(name, share)


def _mark_batch2_qp_failure(
    state: _Batch2GraspState, error: Exception | None
) -> None:
    state.runtime.increment("qp_failure_count")
    state.terminated = True
    if error is not None:
        logging.error(
            "QP backend failed for %s",
            state.input_path,
            exc_info=(type(error), error, error.__traceback__),
        )


def _solve_batch2_context_serially(context: _Batch2ObjectContext) -> None:
    """Complete one original QP/backward/object update before another replay."""

    state = context.state
    qp_start = time.perf_counter()
    try:
        value = state.qpsolver.solve(
            context.projected,
            context.normal,
            state.grasp_data["ext_wrench"],
            state.grasp_data["ext_center"],
        )
        if value is None:
            _mark_batch2_qp_failure(state, None)
            _finish_batch2_object_timer(context)
            return
    except (QPShadowMismatch, QPExactCudaGraphFailure):
        raise
    except Exception as error:
        _mark_batch2_qp_failure(state, error)
        _finish_batch2_object_timer(context)
        return
    finally:
        state.runtime.add_time("qp_seconds", time.perf_counter() - qp_start)

    state.runtime.increment("h2d_transfer_count", 3)
    if state.grasp_cfg.square_res or state.cfg.hand_name == "shadow":
        value = value**2
    backward_start = time.perf_counter()
    value.backward()
    state.runtime.add_time(
        "qp_backward_seconds", time.perf_counter() - backward_start
    )
    _finish_batch2_object_step(context)
    _finish_batch2_object_timer(context)


def _restore_and_release_batch2_contexts(
    contexts: tuple[_Batch2ObjectContext, _Batch2ObjectContext],
) -> tuple[_Batch2GraspState, _Batch2GraspState]:
    """Restore pre-projection state, then sever every failed-tape reference."""

    states = []
    for context in contexts:
        if context.previous_cp_o is None:
            raise RuntimeError("B=2 fallback cannot restore the pre-projection cp_o")
        if context.cp is None:
            raise RuntimeError("B=2 fallback received an already released context")
        context.state.cp_o = context.previous_cp_o
        context.cp.grad = None
        states.append(context.state)

    # ``projected``/``normal`` own the path into the failed CUDA-Graph tape;
    # ``cp`` and the triangle tensors retain its upstream autograd inputs.
    # Release all of them before constructing either scalar fallback so a
    # failed graph pool (especially an OOM path) is not kept live by Python.
    for context in contexts:
        context.projected = None
        context.normal = None
        context.cp = None
        context.tri_vert = None
        context.tri_norm = None
        context.previous_cp_o = None
    return states[0], states[1]


def _retry_batch2_states_serially(
    states: tuple[_Batch2GraspState, _Batch2GraspState],
) -> None:
    """Rebuild and complete scalar object steps strictly in sample order."""

    for state in states:
        fresh = _begin_batch2_object_step(state)
        _project_batch2_object_step(fresh)
        _solve_batch2_context_serially(fresh)


def _retry_batch2_contexts_serially(
    contexts: tuple[_Batch2ObjectContext, _Batch2ObjectContext],
) -> None:
    """Discard a failed shared tape and rebuild each object step in order."""

    states = _restore_and_release_batch2_contexts(contexts)
    gc.collect()
    _retry_batch2_states_serially(states)


def _record_batch2_factory_fallback(
    states: tuple[_Batch2GraspState, _Batch2GraspState],
    stage: str,
    elapsed: float,
) -> None:
    runtimes = []
    for state in states:
        if all(state.runtime is not runtime for runtime in runtimes):
            runtimes.append(state.runtime)
    for runtime in runtimes:
        runtime.increment("qp_batch2_pair_count")
        runtime.increment("qp_batch2_graph_fallback_count")
        runtime.increment(f"qp_batch2_{stage}_fallback_count")
        runtime.add_time("qp_batch2_pair_seconds", elapsed)


def _solve_batch2_object_contexts(
    contexts: tuple[_Batch2ObjectContext, ...],
) -> None:
    """Solve one or two prepared object states and apply their exact update."""

    if not contexts or len(contexts) > 2:
        raise ValueError("Expected one or two active object contexts")
    for context in contexts:
        if context.projected is None or context.normal is None:
            _project_batch2_object_step(context)
    if len(contexts) == 1:
        _solve_batch2_context_serially(contexts[0])
        return

    from dexonomy.qp.qp_batch2_exact import (
        Batch2SingleFallbackRequired,
        get_process_exact_batch2_qp_glue,
    )

    states = tuple(context.state for context in contexts)
    qp_start = time.perf_counter()
    fallback_required = False
    try:
        try:
            glue = get_process_exact_batch2_qp_glue(states[0].device)
        except Exception:
            _record_batch2_factory_fallback(
                states, "factory", time.perf_counter() - qp_start
            )
            fallback_required = True
        if not fallback_required:
            try:
                result = glue.solve_pair(
                    tuple(state.qpsolver for state in states),
                    tuple(context.projected for context in contexts),
                    tuple(context.normal for context in contexts),
                    tuple(state.grasp_data["ext_wrench"] for state in states),
                    tuple(state.grasp_data["ext_center"] for state in states),
                )
            except Batch2SingleFallbackRequired:
                fallback_required = True
    finally:
        _record_batch2_combined_time(
            states, "qp_seconds", time.perf_counter() - qp_start
        )
    if fallback_required:
        _retry_batch2_contexts_serially(contexts)
        return

    transaction = result if hasattr(result, "commit") else None
    outcomes = tuple(result)

    valid_contexts = []
    failed_outcomes = []
    losses = []
    backward_elapsed = 0.0
    fallback_stage = "loss_setup"
    deferred_retry = False
    try:
        for context, outcome in zip(contexts, outcomes):
            state = context.state
            if outcome.solver_error is not None:
                failed_outcomes.append((state, outcome.solver_error))
                continue
            if outcome.solution_is_none:
                failed_outcomes.append((state, None))
                continue
            loss = outcome.wrench_error
            if state.grasp_cfg.square_res or state.cfg.hand_name == "shadow":
                loss = loss**2
            valid_contexts.append(context)
            losses.append(loss)
        if losses:
            fallback_stage = "backward"
            backward_start = time.perf_counter()
            if len(losses) == 1:
                losses[0].backward()
            else:
                # The B=2 graphs share an autograd tape.  Launch the two scalar
                # roots together, without adding a cross-sample reduction.
                torch.autograd.backward(tuple(losses))
            backward_elapsed = time.perf_counter() - backward_start
        fallback_stage = "object_update"
        for context in valid_contexts:
            _finish_batch2_object_step(context)
    except Exception:
        if transaction is None:
            raise
        transaction.rollback(fallback_stage)
        deferred_retry = True
    if deferred_retry:
        # The active exception scope has ended.  Restore both samples and clear
        # partial leaf gradients before severing every old context/tape edge.
        retry_states = _restore_and_release_batch2_contexts(contexts)

        # ``transaction`` itself owns its outcomes, while the local outcome,
        # loss, and loop variables independently retain the same failed tape.
        # Drop all of them before a fresh single-sample CUDA graph is captured.
        result = None
        transaction = None
        outcomes = ()
        losses.clear()
        valid_contexts.clear()
        failed_outcomes.clear()
        loss = None
        outcome = None
        context = None
        state = None
        gc.collect()
        _retry_batch2_states_serially(retry_states)
        return
    if transaction is not None:
        transaction.commit()
    if backward_elapsed:
        _record_batch2_combined_time(
            tuple(context.state for context in valid_contexts),
            "qp_backward_seconds",
            backward_elapsed,
        )
    for state, error in failed_outcomes:
        _mark_batch2_qp_failure(state, error)
    for context in valid_contexts:
        context.state.runtime.increment("h2d_transfer_count", 3)
    _record_batch2_combined_time(
        states,
        "admm_object_step_seconds",
        time.perf_counter() - min(context.started for context in contexts),
    )


def _run_batch2_admm(
    states: tuple[_Batch2GraspState, _Batch2GraspState],
) -> None:
    """Interleave two independent 100-step states only at the QP boundary."""

    _validate_batch2_grasp_states(states)
    admm_start = time.perf_counter()
    while True:
        active = tuple(
            state
            for state in states
            if not state.terminated
            and state.iteration < int(state.grasp_cfg.step)
        )
        if not active:
            break
        # Complete each query/projection immediately before touching the next
        # sample.  Some mesh backends retain process-local scratch buffers;
        # deferring sample 0's projection until after sample 1's query would
        # create a new aliasing contract absent from the serial oracle.
        context_list = []
        for state in active:
            context = _begin_batch2_object_step(state)
            _project_batch2_object_step(context)
            context_list.append(context)
        contexts = tuple(context_list)
        _solve_batch2_object_contexts(contexts)
        for state in active:
            if not state.terminated:
                _advance_batch2_hand_dual(state)
    elapsed = time.perf_counter() - admm_start
    _record_batch2_combined_time(states, "admm_total_seconds", elapsed)


def _finalize_batch2_grasp_state(state: _Batch2GraspState) -> str:
    """Run the unchanged per-sample fallback, filters, and output commit."""

    if state.terminated:
        fallback_start = time.perf_counter()
        state.runtime.increment("terminated_count")
        state.sim_env.reset_qpos(state.grasp_data["grasp_qpos"][0])
        state.hand_cbody = state.grasp_data["hand_cbody"]
        obj_cpn_w = state.grasp_data["obj_cpn_w"]
        state.hand_cpn_b = state.sim_env.transform_cpn_w2b(
            state.hand_cbody, state.grasp_data["hand_cpn_w"]
        )
        for inner_index in range(20):
            curr_diff = state.sim_env.apply_contact_forces(
                state.hand_cbody, state.hand_cpn_b, obj_cpn_w
            )
            state.sim_env.step_sim(10)
            if (
                inner_index == 0
                or np.max(state.prev_diff - curr_diff) > 1e-4
            ):
                state.prev_diff = np.copy(curr_diff)
                continue
            state.prev_diff = np.copy(curr_diff)
            if state.grasp_filter.early_stop():
                break
        state.runtime.add_time(
            "fallback_seconds", time.perf_counter() - fallback_start
        )

    state.grasp_data["grasp_qpos"] = np_array32(
        state.sim_env.get_hand_qpos()
    )[None]
    filter_start = time.perf_counter()
    succ_flag, ho_c = state.grasp_filter.forward(state.grasp_data)
    state.runtime.add_time(
        "grasp_filter_seconds", time.perf_counter() - filter_start
    )
    state.grasp_data["ho_c"] = ho_c
    if not succ_flag:
        state.runtime.increment("grasp_filter_failure_count")
        debug_start = time.perf_counter()
        state.sim_env.save_debug(state.debug_path)
        state.runtime.add_time(
            "debug_save_seconds", time.perf_counter() - debug_start
        )
        return state.input_path

    squeeze_start = time.perf_counter()
    squeeze_qpos = state.sim_env.get_squeeze_qpos(
        state.grasp_data["grasp_qpos"][0],
        ho_c["bn1"],
        ho_c["pos"],
        ho_c["wrench"],
    )
    state.grasp_data["squeeze_qpos"] = np_array32(squeeze_qpos)[None]
    state.runtime.add_time(
        "squeeze_qpos_seconds", time.perf_counter() - squeeze_start
    )

    if state.cfg.tmpl_upd_mode == "orig":
        hand_cpn_w = state.sim_env.transform_cpn_b2w(
            state.hand_cbody, state.hand_cpn_b
        )
    elif state.cfg.tmpl_upd_mode in ("real", "disabled"):
        hand_cpn_w = np.concatenate([ho_c["pos"], ho_c["normal"]], axis=-1)
        state.grasp_data["hand_cbody"] = ho_c["bn1"]
    elif state.cfg.tmpl_upd_mode == "hybrid":
        hand_cpn_w = state.sim_env.transform_cpn_b2w(
            state.hand_cbody, state.hand_cpn_b
        )
        for h_cb, h_cpn_w in zip(state.hand_cbody, hand_cpn_w):
            for c_bn1, c_pos, c_normal in zip(
                ho_c["bn1"], ho_c["pos"], ho_c["normal"]
            ):
                if c_bn1 == h_cb:
                    distance = np.linalg.norm(h_cpn_w[:3] - c_pos)
                    angle = np.arccos(
                        np.clip(
                            (h_cpn_w[3:] * c_normal).sum(),
                            a_min=-1,
                            a_max=1,
                        )
                    )
                    if distance < 0.03 and angle < np.pi / 4:
                        h_cpn_w[:3], h_cpn_w[3:] = c_pos, c_normal
                        break
    else:
        raise NotImplementedError(
            "Undefined template update strategy: "
            f"{state.cfg.tmpl_upd_mode}. Available choices: "
            "[orig, real, hybrid, disabled]"
        )
    state.grasp_data["hand_cpn_w"] = hand_cpn_w

    if state.pregrasp_cfg:
        pregrasp_start = time.perf_counter()
        pregrasp_list, interval = [], 2
        for inner_index in range(state.pregrasp_cfg.step):
            curr_margin = state.pregrasp_cfg.cdist * min(
                (inner_index + 1) / state.pregrasp_cfg.step * 2, 1
            )
            state.sim_env.set_obj_margin(curr_margin)
            state.sim_env.keep_hand_stable()
            state.sim_env.step_sim(state.grasp_cfg.substep)
            pregrasp_list.append(np.copy(state.sim_env.get_hand_qpos()))
            if (
                inner_index % interval == 0
                and curr_margin >= state.pregrasp_cfg.cdist
                and state.pregrasp_filter.early_stop()
            ):
                break
        succ_flag, _ = state.pregrasp_filter.forward(None)
        state.runtime.add_time(
            "pregrasp_seconds", time.perf_counter() - pregrasp_start
        )
        if not succ_flag:
            state.runtime.increment("pregrasp_filter_failure_count")
            debug_start = time.perf_counter()
            state.sim_env.save_debug(state.debug_path)
            state.runtime.add_time(
                "debug_save_seconds", time.perf_counter() - debug_start
            )
            return state.input_path
        pregrasp_qpos = np.stack(pregrasp_list, axis=0)[::-interval]
        state.grasp_data["pregrasp_qpos"] = np_array32(pregrasp_qpos)

    output_start = time.perf_counter()
    debug_start = time.perf_counter()
    state.sim_env.save_debug(state.debug_path)
    state.runtime.add_time(
        "debug_save_seconds", time.perf_counter() - debug_start
    )
    os.makedirs(os.path.dirname(state.grasp_path), exist_ok=True)
    state.grasp_data["n_evo"] += 1
    np.save(state.grasp_path, state.grasp_data)
    state.runtime.increment("successful_grasp_count")
    state.runtime.add_time(
        "output_io_seconds", time.perf_counter() - output_start
    )
    state.runtime.add_time(
        "pipeline_body_seconds", time.perf_counter() - state.pipeline_start
    )
    logging.debug("save to %s", state.grasp_path)
    return state.input_path


def _batch2_grasp_impl(params: tuple[tuple, tuple]) -> list[str]:
    """Execute the private B=2 full-pipeline implementation.

    It deliberately has no public configuration entry point; compatible
    records are selected automatically by the scene worker.  Per-sample output
    commits remain ordered and independent, matching the scalar transaction
    boundary.
    """

    global _ACTIVE_MUJOCO_CACHE_KEY
    if len(params) != 2:
        raise ValueError("The internal B=2 pipeline requires exactly two params")
    states: list[_Batch2GraspState] = []
    _ACTIVE_MUJOCO_CACHE_KEY = None
    try:
        for param in params:
            states.append(_prepare_batch2_grasp_state(param))
        pair = (states[0], states[1])
        _run_batch2_admm(pair)
        return [_finalize_batch2_grasp_state(state) for state in pair]
    except BaseException:
        keys = {state.mujoco_cache_key for state in states}
        keys.add(_ACTIVE_MUJOCO_CACHE_KEY)
        for key in keys:
            _invalidate_mujoco_model_cache(key)
        raise
    finally:
        _ACTIVE_MUJOCO_CACHE_KEY = None


def _batch2_grasp(params: tuple[tuple, tuple]) -> list[str]:
    """Strict production wrapper for two logical inputs and one physical pair."""

    if len(params) != 2:
        raise ValueError("The B=2 wrapper requires exactly two params")
    for param in params:
        if not isinstance(param, (tuple, list)) or len(param) < 2:
            raise ValueError("Each B=2 entry must be a normal grasp param")
        cfg = param[1]
        strict = (
            bool(cfg.get("strict_worker_errors", False))
            if isinstance(cfg, dict)
            else bool(getattr(cfg, "strict_worker_errors", False))
        )
        if not strict:
            raise ValueError("The production B=2 path requires strict_worker_errors")

    preloaded_seconds = sum(_preloaded_input_seconds(param) for param in params)
    start = time.perf_counter()
    try:
        return _batch2_grasp_impl(params)
    except mujoco.FatalError as exc:
        # One input of the pair exceeded MuJoCo's arena (e.g. an init pose with ~24k contacts on
        # an object with hundreds of convex pieces).  Redo both inputs on the scalar path, which
        # the B=2 path reproduces exactly, from freshly loaded records (the failed attempt may
        # have modified the preloaded ones); the one that fails again counts as a failed grasp.
        logging.warning(f"B=2 pair hit a MuJoCo fatal error ({exc}); rerunning both inputs one by one")
        return [_single_grasp_capacity_safe(tuple(param[:3])) for param in params]
    finally:
        elapsed = time.perf_counter() - start + preloaded_seconds
        runtime = mesh_query_runtime()
        runtime.increment("input_wall_logical_count", 2)
        runtime.add_time("input_wall_seconds", elapsed)
        runtime.increment("qp_batch2_logical_input_count", 2)
        runtime.add_time("qp_batch2_input_wall_seconds", elapsed)
        runtime.increment("grasp_batch2_physical_pair_count")
        runtime.add_time(
            "grasp_batch2_physical_pipeline_wall_seconds", elapsed
        )
        runtime.flush()


def _single_grasp_impl(param):
    """Run one sample and invalidate a reused model after any exception."""
    global _ACTIVE_MUJOCO_CACHE_KEY
    _ACTIVE_MUJOCO_CACHE_KEY = None
    try:
        return _single_grasp_impl_body(param)
    except BaseException:
        _invalidate_mujoco_model_cache(_ACTIVE_MUJOCO_CACHE_KEY)
        raise
    finally:
        _ACTIVE_MUJOCO_CACHE_KEY = None


def _single_grasp_capacity_safe(param):
    """``_single_grasp_impl``, except that a MuJoCo fatal error (arena overflow) fails only this
    input: it is returned as consumed, without a grasp output, instead of aborting the stage."""
    try:
        return _single_grasp_impl(param)
    except mujoco.FatalError as exc:
        cfg = param[1]
        if isinstance(cfg, dict):
            cfg = OmegaConf.create(cfg)
        input_path = _grasp_input_path(param[0], cfg)
        logging.warning(f"{input_path}: MuJoCo fatal error, counted as a failed grasp: {exc}")
        mesh_query_runtime().increment("mujoco_fatal_failure_count")
        return input_path


@safe_wrapper
def _single_grasp(param):
    preloaded_seconds = _preloaded_input_seconds(param)
    start = time.perf_counter()
    try:
        return _single_grasp_capacity_safe(param)
    finally:
        elapsed = time.perf_counter() - start + preloaded_seconds
        runtime = mesh_query_runtime()
        runtime.increment("input_wall_logical_count")
        runtime.add_time("input_wall_seconds", elapsed)
        runtime.flush()


def _ensure_isolated_grasp_worker(param) -> None:
    """Lazily initialize the GPU needed by an isolated scalar or B=2 task.

    ``multiprocessing.Pool`` does not report initializer failures through its
    AsyncResult; it repeatedly replaces the failed worker instead.  Performing
    the one-time CUDA setup in the first task makes an initialization failure a
    regular task exception that the parent can propagate without hanging.
    """
    if _ISOLATED_WORKER_GPU_ID is None:
        try:
            init_worker(int(param[2]), True)
        except BaseException as exc:
            raise RuntimeError(
                f"Failed to initialize isolated worker for GPU {param[2]}"
            ) from exc


def _isolated_grasp_worker(param):
    """Run one scalar-oracle grasp in a lazily initialized GPU worker."""

    _ensure_isolated_grasp_worker(param)
    try:
        return _single_grasp(param)
    except Exception:
        raise
    except BaseException as exc:
        # Pool workers only serialize Exception subclasses to their parent.
        raise RuntimeError("Isolated grasp worker aborted") from exc


def _static_grasp_worker(params):
    """Run one worker-sticky list so a mesh key never migrates workers."""
    return [_single_grasp(param) for param in params]


@dataclass(frozen=True)
class SceneTaskChunk:
    """A bounded, single-scene unit executed serially by one worker process."""

    scene_key: tuple[str, ...]
    chunk_ordinal: int
    params: tuple[tuple, ...]


def _logical_relative_input_path(input_source, init_dir: str) -> str:
    """Return a canonical logical input path without decoding an NPY record."""
    if isinstance(input_source, PackedRecordRef):
        return input_source.logical_path

    root = os.path.abspath(str(init_dir))
    path = os.path.abspath(str(input_source))
    relative = os.path.relpath(path, root)
    if relative == os.pardir or relative.startswith(os.pardir + os.sep):
        raise ValueError(f"Input path escapes init_dir: {input_source}")
    return PurePosixPath(*Path(relative).parts).as_posix()


def _scene_key_from_logical_path(logical_path: str) -> tuple[str, ...]:
    """Derive the exact scene directory from ``template/scene/.../file``.

    The template component is deliberately excluded: different Sharpa
    templates applied to the same scene use the same object mesh and compiled
    MuJoCo model.  Every component between template and filename remains in the
    key, so nested scene variants such as ``floating/scale020`` never collide.
    """
    parts = PurePosixPath(logical_path).parts
    if len(parts) < 3 or parts[0] in ("", ".", ".."):
        raise ValueError(
            "scene-local scheduling requires logical paths shaped like "
            f"template/scene/file, got {logical_path!r}"
        )
    scene_parts = tuple(parts[1:-1])
    if not scene_parts or any(part in ("", ".", "..") for part in scene_parts):
        raise ValueError(f"Invalid scene path in {logical_path!r}")
    return scene_parts


def _iter_normal_input_paths(init_dir: str) -> Iterator[str]:
    """Walk an ordinary init tree deterministically with directory-bounded RAM."""
    for directory, child_dirs, filenames in os.walk(str(init_dir)):
        child_dirs.sort()
        for filename in sorted(filenames):
            if filename.endswith(".npy"):
                yield os.path.join(directory, filename)


@dataclass(frozen=True)
class SceneInputUnit:
    """All pending records for one logical scene across every template."""

    scene_key: tuple[str, ...]
    input_sources: tuple


def _iter_template_scene_records(
    template_root: Path,
    template_name: str,
    include_path: Callable[[str], bool],
) -> Iterator[tuple[tuple[str, ...], tuple[str, ...], str, str]]:
    """Yield one template subtree in strict relative-path order."""

    def visit(directory: Path):
        try:
            entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        except OSError as exc:
            raise RuntimeError(f"Cannot scan init directory: {directory}") from exc
        child_dirs = []
        npy_entries = []
        for entry in entries:
            path = Path(entry.path)
            if entry.is_symlink():
                raise RuntimeError(
                    f"scene-local input trees must not contain symlinks: {path}"
                )
            if entry.is_dir(follow_symlinks=False):
                child_dirs.append(path)
            elif entry.name.endswith(".npy"):
                if not entry.is_file(follow_symlinks=False):
                    raise RuntimeError(f"Init record is not a regular file: {path}")
                npy_entries.append(path)
        if child_dirs and npy_entries:
            raise ValueError(
                "scene-local input requires leaf scene directories; found both "
                f"child directories and NPY records in {directory}"
            )
        for path in npy_entries:
            relative_parts = path.relative_to(template_root).parts
            if len(relative_parts) < 2:
                raise ValueError(
                    "scene-local scheduling requires template/scene/file, "
                    f"got {template_name}/{path.name}"
                )
            source = str(path)
            if include_path(source):
                yield (
                    tuple(relative_parts[:-1]),
                    tuple(relative_parts),
                    template_name,
                    source,
                )
        for child_dir in child_dirs:
            yield from visit(child_dir)

    yield from visit(template_root)


def _iter_normal_scene_units(
    init_dir: str,
    *,
    include_path: Callable[[str], bool] | None = None,
    max_templates: int = 128,
    max_records_per_scene: int = 4096,
) -> Iterator[SceneInputUnit]:
    """Merge template-major trees into a bounded, exact scene-major stream.

    There is one lazy cursor per top-level template and ``heapq.merge`` keeps
    one look-ahead record per cursor.  No NPY payload is decoded and no
    epoch-wide path collection is built.  The only record collection retained
    is the current complete scene, guarded by ``max_records_per_scene``.
    """
    root = Path(init_dir)
    if include_path is None:
        include_path = lambda _path: True
    max_templates = int(max_templates)
    max_records_per_scene = int(max_records_per_scene)
    if max_templates < 1 or max_records_per_scene < 1:
        raise ValueError(
            "scene_schedule_max_templates and "
            "scene_schedule_max_records_per_scene must be positive"
        )
    try:
        root_entries = sorted(os.scandir(root), key=lambda entry: entry.name)
    except OSError as exc:
        raise RuntimeError(f"Cannot scan init root: {root}") from exc

    template_entries = []
    for entry in root_entries:
        path = Path(entry.path)
        if entry.is_symlink():
            raise RuntimeError(
                f"scene-local input trees must not contain symlinks: {path}"
            )
        if entry.is_dir(follow_symlinks=False):
            template_entries.append(entry)
        elif entry.name.endswith(".npy"):
            raise ValueError(
                "scene-local scheduling requires every NPY under a template "
                f"directory, got {path}"
            )
    if len(template_entries) > max_templates:
        raise ValueError(
            f"Found {len(template_entries)} template roots, exceeding the "
            f"configured bound {max_templates}"
        )
    if not template_entries:
        return

    streams = [
        _iter_template_scene_records(
            Path(entry.path), entry.name, include_path
        )
        for entry in template_entries
    ]
    merged = heapq.merge(
        *streams,
        key=lambda record: (record[0], record[1], record[2]),
    )
    active_key = None
    active_sources = []
    for scene_key, _relative_parts, _template_name, source in merged:
        if active_key is not None and scene_key != active_key:
            yield SceneInputUnit(active_key, tuple(active_sources))
            active_sources.clear()
        active_key = scene_key
        active_sources.append(source)
        if len(active_sources) > max_records_per_scene:
            raise ValueError(
                f"Scene {scene_key} exceeds the configured bound of "
                f"{max_records_per_scene} records; refusing to split a "
                "production scene implicitly"
            )
    if active_key is not None:
        yield SceneInputUnit(active_key, tuple(active_sources))


def _assign_scene_units_to_gpus(
    scene_units: Iterable[SceneInputUnit],
    *,
    cfg_dict: dict,
    gpu_ids: tuple[int, ...],
    process_per_gpu: int,
    gpu_loads: list[int],
    test_target_tasks_per_worker: int = 0,
) -> tuple[tuple[SceneTaskChunk, ...], ...]:
    """Assign complete scenes to GPUs using deterministic record-count LPT."""
    gpu_ids = tuple(int(gpu_id) for gpu_id in gpu_ids)
    process_per_gpu = int(process_per_gpu)
    test_target_tasks_per_worker = int(test_target_tasks_per_worker)
    if not gpu_ids or len(gpu_loads) != len(gpu_ids):
        raise ValueError("gpu_loads must contain one entry per GPU")
    if process_per_gpu < 1 or test_target_tasks_per_worker < 0:
        raise ValueError(
            "process_per_gpu must be positive and the test split target nonnegative"
        )
    scenes = list(scene_units)
    assignments: list[list[tuple[SceneInputUnit, int]]] = [
        [] for _ in gpu_ids
    ]
    for scene in sorted(
        scenes, key=lambda item: (-len(item.input_sources), item.scene_key)
    ):
        gpu_index = min(
            range(len(gpu_ids)), key=lambda index: (gpu_loads[index], index)
        )
        assignments[gpu_index].append((scene, gpu_ids[gpu_index]))
        gpu_loads[gpu_index] += len(scene.input_sources)

    split_size = None
    if test_target_tasks_per_worker:
        total_records = sum(len(scene.input_sources) for scene in scenes)
        target_tasks = (
            len(gpu_ids) * process_per_gpu * test_target_tasks_per_worker
        )
        split_size = max(1, (total_records + target_tasks - 1) // target_tasks)

    gpu_tasks: list[list[SceneTaskChunk]] = [[] for _ in gpu_ids]
    for gpu_index, scene_assignments in enumerate(assignments):
        for scene, gpu_id in scene_assignments:
            unit_size = len(scene.input_sources) if split_size is None else split_size
            for ordinal, offset in enumerate(
                range(0, len(scene.input_sources), unit_size)
            ):
                sources = scene.input_sources[offset : offset + unit_size]
                params = tuple((source, cfg_dict, gpu_id) for source in sources)
                gpu_tasks[gpu_index].append(
                    SceneTaskChunk(scene.scene_key, ordinal, params)
                )
    return tuple(tuple(tasks) for tasks in gpu_tasks)


def _iter_scene_gpu_windows(
    scene_units: Iterable[SceneInputUnit],
    *,
    cfg_dict: dict,
    gpu_ids: Iterable[int],
    process_per_gpu: int,
    window_scenes: int,
    test_target_tasks_per_worker: int = 0,
) -> Iterator[tuple[tuple[SceneTaskChunk, ...], ...]]:
    """Yield bounded per-GPU task windows without splitting production scenes."""
    gpu_ids = tuple(int(gpu_id) for gpu_id in gpu_ids)
    if not gpu_ids or len(gpu_ids) != len(set(gpu_ids)):
        raise ValueError("scene-local scheduling requires unique GPU ids")
    process_per_gpu = int(process_per_gpu)
    window_scenes = int(window_scenes)
    if process_per_gpu < 1 or window_scenes < 1:
        raise ValueError(
            "process_per_gpu and scene_schedule_window_scenes must be positive"
        )

    gpu_loads = [0] * len(gpu_ids)
    scene_iterator = iter(scene_units)
    while True:
        window = list(islice(scene_iterator, window_scenes))
        if not window:
            return
        yield _assign_scene_units_to_gpus(
            window,
            cfg_dict=cfg_dict,
            gpu_ids=gpu_ids,
            process_per_gpu=process_per_gpu,
            gpu_loads=gpu_loads,
            test_target_tasks_per_worker=test_target_tasks_per_worker,
        )


def _validate_scene_chunk_gpu(chunk: SceneTaskChunk) -> int:
    if not chunk.params:
        raise ValueError("Scene task chunks cannot be empty")
    gpu_ids = {int(param[2]) for param in chunk.params}
    if len(gpu_ids) != 1:
        raise RuntimeError(f"Scene chunk crosses GPUs: {sorted(gpu_ids)}")
    return next(iter(gpu_ids))


def _isolated_scene_chunk_scalar_oracle_worker(
    chunk: SceneTaskChunk,
) -> list[str]:
    """Reference scene worker retained as a private exactness oracle."""

    _validate_scene_chunk_gpu(chunk)
    return [_isolated_grasp_worker(param) for param in chunk.params]


def _batch2_scene_config_signature(param) -> tuple | None:
    """Return validated B=2 semantics or ``None`` for scalar-only configs."""

    if not isinstance(param, (tuple, list)) or len(param) < 3:
        return None
    cfg = param[1]
    missing = object()
    try:
        op_cfg = _cfg_value(cfg, "op", missing)
        if op_cfg is missing:
            return None
        grasp_cfg = _cfg_value(op_cfg, "grasp", missing)
        if grasp_cfg is missing:
            return None
        if _uses_scalar_only_options(grasp_cfg):
            # Optional regulariser / plane margin exist only in the scalar path.
            return None
        if _cfg_value(cfg, "strict_worker_errors", missing) is not True:
            return None
        if _cfg_value(cfg, "legacy_api", missing) is not False:
            return None
        if str(_cfg_value(cfg, "hand_name", missing)) not in SHARPA_FAST_PATH_HANDS:
            return None
        if str(_cfg_value(cfg, "tmpl_upd_mode", missing)) != "hybrid":
            return None

        expected_strings = {
            "device": "cuda",
            "qp_backend": "clarabel_cpu",
            "runtime_backend": "exact_cache",
            "mesh_query_backend": "warp_raw",
            "mujoco_model_backend": "scene_cache",
        }
        if any(
            str(_cfg_value(grasp_cfg, name, missing)) != expected
            for name, expected in expected_strings.items()
        ):
            return None
        expected_integers = {
            "step": 100,
            "step_obj": 1,
            "step_hand": 1,
            "substep": 10,
        }
        if any(
            isinstance(_cfg_value(grasp_cfg, name, missing), bool)
            or int(_cfg_value(grasp_cfg, name, missing)) != expected
            for name, expected in expected_integers.items()
        ):
            return None
        expected_floats = {
            "rho_admm": 1e3,
            "lr_obj": 2e-4,
        }
        if any(
            isinstance(_cfg_value(grasp_cfg, name, missing), bool)
            or float(_cfg_value(grasp_cfg, name, missing)) != expected
            for name, expected in expected_floats.items()
        ):
            return None
        if _cfg_value(grasp_cfg, "square_res", missing) is not True:
            return None
        if _cfg_value(grasp_cfg, "fix_hand_local_cp", missing) is not False:
            return None
        miu_coef = tuple(
            float(value)
            for value in _cfg_value(grasp_cfg, "opt_miu_coef", missing)
        )
        if miu_coef != (0.1, 0.0):
            return None
        return ("sharpa_exact_scene_local_mps_v1",)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None


def _record_shape(value) -> tuple[int, ...] | None:
    if isinstance(value, (str, bytes)):
        return None
    try:
        shape = np.shape(value)
    except (TypeError, ValueError):
        return None
    if not shape or any(
        not isinstance(dimension, (int, np.integer)) or dimension < 0
        for dimension in shape
    ):
        return None
    return tuple(int(dimension) for dimension in shape)


def _grasp_record_contact_count(data: dict) -> int | None:
    """Read and cross-check actual NC without normalizing/mutating the record."""

    if not isinstance(data, dict):
        return None
    aliases = (
        ("hand_cbody", "hand_contact_body_names"),
        ("hand_cpn_w", "hand_worldframe_contacts"),
        ("obj_cpn_w", "obj_worldframe_contacts"),
    )
    shapes = []
    for canonical, legacy in aliases:
        if canonical in data:
            value = data[canonical]
        elif legacy in data:
            value = data[legacy]
        else:
            return None
        shape = _record_shape(value)
        if shape is None:
            return None
        shapes.append(shape)
    body_shape, hand_shape, object_shape = shapes
    if len(body_shape) != 1 or body_shape[0] < 1:
        return None
    contact_count = body_shape[0]
    if hand_shape != (contact_count, 6):
        return None
    if object_shape != (contact_count, 6):
        return None
    return contact_count


def _batch2_scene_compatibility_key(
    param, record: _PreloadedGraspRecord
) -> tuple | None:
    signature = _batch2_scene_config_signature(param)
    if signature is None:
        return None
    contact_count = _grasp_record_contact_count(record.data)
    if contact_count is None:
        return None
    return signature, contact_count


def _param_with_preloaded_record(param, record: _PreloadedGraspRecord) -> tuple:
    values = tuple(param)
    if len(values) < 3:
        raise ValueError("A scene grasp param requires source, config, and GPU")
    if len(values) >= 4:
        existing = _preloaded_grasp_record(values)
        if existing is not record and existing != record:
            raise ValueError("A grasp param cannot carry two preloaded records")
        return values
    return values + (record,)


def _scene_scalar_grasp(param):
    grasp_cfg = _cfg_value(_cfg_value(param[1], "op", {}), "grasp", {})
    if str(_cfg_value(grasp_cfg, "device", "")) == "cuda":
        return _isolated_grasp_worker(param)
    return _single_grasp(param)


def _isolated_scene_chunk_worker(chunk: SceneTaskChunk) -> list[str]:
    """Run one complete scene with one final physical metrics commit."""

    _validate_scene_chunk_gpu(chunk)
    runtime = mesh_query_runtime()
    with runtime.defer_flush():
        return _isolated_scene_chunk_worker_body(chunk)


def _isolated_scene_chunk_worker_body(chunk: SceneTaskChunk) -> list[str]:
    """Stream a scene, pairing equal-NC records and preserving result order.

    Template count and per-template candidate count are deliberately absent
    from this scheduler.  It keeps at most one decoded record for each actual
    B=2 compatibility key, so templates added by later epochs are handled in
    exactly the same bounded stream as the original set.
    """

    results: list[str | None] = [None] * len(chunk.params)
    pending: dict[tuple, tuple[int, tuple]] = {}

    for index, param in enumerate(chunk.params):
        # Unsupported devices/configurations retain the ordinary scalar path,
        # including its existing safe-wrapper behavior and one normal load.
        if _batch2_scene_config_signature(param) is None:
            results[index] = _scene_scalar_grasp(param)
            continue

        record = _load_grasp_record_once(param)
        extended_param = _param_with_preloaded_record(param, record)
        key = _batch2_scene_compatibility_key(extended_param, record)
        if key is None:
            # Malformed/missing contact dimensions are not scheduler errors.
            # The strict scalar oracle consumes the same decoded object once
            # and therefore raises (or succeeds) exactly where it did before.
            results[index] = _scene_scalar_grasp(extended_param)
            continue

        previous = pending.pop(key, None)
        if previous is None:
            pending[key] = (index, extended_param)
            continue

        previous_index, previous_param = previous
        _ensure_isolated_grasp_worker(previous_param)
        pair_results = _batch2_grasp((previous_param, extended_param))
        if not isinstance(pair_results, (list, tuple)) or len(pair_results) != 2:
            raise RuntimeError("B=2 scene worker returned the wrong result count")
        results[previous_index], results[index] = pair_results

    # Flush unmatched NC/configuration keys through the original scalar body
    # in canonical input order.  Sorting avoids dict insertion order becoming
    # an observable output/side-effect ordering rule.
    for index, param in sorted(pending.values(), key=lambda item: item[0]):
        results[index] = _scene_scalar_grasp(param)

    if any(result is None for result in results):
        raise RuntimeError("Scene worker failed to fill every canonical result slot")
    return results


def _lpt_partition_groups(groups, worker_count):
    """Assign whole mesh groups to workers with deterministic LPT balancing."""
    worker_groups = [[] for _ in range(worker_count)]
    worker_loads = [0] * worker_count
    for key, params in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
        worker_index = min(range(worker_count), key=lambda index: (worker_loads[index], index))
        worker_groups[worker_index].extend(params)
        worker_loads[worker_index] += len(params)
    return worker_groups


def _grouped_worker_params(param_lst, cfg_dict, worker_count):
    groups = {}
    for param in param_lst:
        data = np.load(param[0], allow_pickle=True).item()
        key = mesh_cache_key(
            data,
            cfg_dict["legacy_api"],
            torch.device(f"cuda:{param[2]}"),
        )
        groups.setdefault(key, []).append(param)
    return _lpt_partition_groups(groups, worker_count)


WORKER_POOL_MODES = ("reference", "shared", "isolated_per_gpu")


def _partition_isolated_gpu_params(
    input_paths, cfg_dict, gpu_ids, process_per_gpu
):
    """Partition tasks so every per-GPU pool receives only its assigned GPU id."""
    gpu_ids = tuple(int(gpu_id) for gpu_id in gpu_ids)
    process_per_gpu = int(process_per_gpu)
    if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("isolated_per_gpu requires unique GPU ids")
    if process_per_gpu < 1:
        raise ValueError("process_per_gpu must be positive")
    partitions = {gpu_id: [] for gpu_id in gpu_ids}
    slot_count = len(gpu_ids) * process_per_gpu
    for index, path in enumerate(input_paths):
        slot_index = index % slot_count
        gpu_id = gpu_ids[slot_index // process_per_gpu]
        partitions[gpu_id].append((path, cfg_dict, gpu_id))
    return [(gpu_id, partitions[gpu_id]) for gpu_id in gpu_ids]


def _run_isolated_gpu_pools(
    partitions,
    process_per_gpu,
    *,
    stall_timeout_seconds=1800.0,
    worker_fn=_isolated_grasp_worker,
    pool_factory=mp.Pool,
):
    """Run one concurrent process pool per GPU and propagate pool failures."""
    stall_timeout_seconds = float(stall_timeout_seconds)
    if stall_timeout_seconds <= 0:
        raise ValueError("stall_timeout_seconds must be positive")
    pools = []
    iterators = []

    def terminate_pools():
        for pool in pools:
            try:
                pool.terminate()
            except BaseException:
                logging.exception("Failed to terminate an isolated GPU pool")

    def join_pools():
        for pool in pools:
            try:
                pool.join()
            except BaseException:
                logging.exception("Failed to join an isolated GPU pool")

    try:
        for gpu_id, params in partitions:
            if not params:
                continue
            pool = pool_factory(
                processes=process_per_gpu,
            )
            pools.append(pool)
            # Pools run independently.  The parent polls their unordered
            # iterators itself so a task exception is observed immediately.
            # MapResult/map_async delays its exception until every task in the
            # map has drained, which is unacceptable for a full-data run.
            iterators.append(
                {
                    "iterator": pool.imap_unordered(worker_fn, params, chunksize=1),
                    "remaining": len(params),
                }
            )
        for pool in pools:
            pool.close()

        results = []
        pending = list(iterators)
        last_result_time = time.monotonic()
        while pending:
            made_progress = False
            for state in tuple(pending):
                try:
                    result = state["iterator"].next(timeout=0.01)
                except mp.TimeoutError:
                    continue
                except StopIteration as exc:
                    raise RuntimeError(
                        "Isolated GPU pool ended before returning every task"
                    ) from exc
                results.append(result)
                state["remaining"] -= 1
                if state["remaining"] == 0:
                    pending.remove(state)
                made_progress = True
                last_result_time = time.monotonic()
            if pending and not made_progress:
                stalled_seconds = time.monotonic() - last_result_time
                if stalled_seconds >= stall_timeout_seconds:
                    raise RuntimeError(
                        "No isolated GPU worker returned a result for "
                        f"{stalled_seconds:.1f}s; treating the pool as stalled"
                    )
                time.sleep(0.01)
        join_pools()
        return results
    except BaseException:
        terminate_pools()
        join_pools()
        raise


def _run_scene_local_gpu_pools(
    assignment_windows,
    gpu_ids,
    process_per_gpu,
    *,
    stall_timeout_seconds=1800.0,
    worker_fn=_isolated_scene_chunk_worker,
    pool_factory=mp.Pool,
    result_sink: Callable[[str], None] | None = None,
):
    """Dynamically schedule complete-scene tasks in one process pool per GPU."""
    gpu_ids = tuple(int(gpu_id) for gpu_id in gpu_ids)
    process_per_gpu = int(process_per_gpu)
    stall_timeout_seconds = float(stall_timeout_seconds)
    if not gpu_ids or len(gpu_ids) != len(set(gpu_ids)):
        raise ValueError("scene-local pools require unique GPU ids")
    if process_per_gpu < 1:
        raise ValueError("process_per_gpu must be positive")
    if stall_timeout_seconds <= 0:
        raise ValueError("stall_timeout_seconds must be positive")

    window_iterator = iter(assignment_windows)
    try:
        first_window = next(window_iterator)
    except StopIteration:
        return [] if result_sink is None else 0
    if len(first_window) != len(gpu_ids):
        raise ValueError("Scene assignment window has the wrong GPU count")

    pools = []
    collected_results = [] if result_sink is None else None
    result_count = 0

    def terminate_pools():
        for pool in pools:
            try:
                pool.terminate()
            except BaseException:
                logging.exception("Failed to terminate a scene-local worker pool")

    def join_pools():
        for pool in pools:
            try:
                pool.join()
            except BaseException:
                logging.exception("Failed to join a scene-local worker pool")

    try:
        # Dynamic work stealing is intentionally scoped to a single GPU.  A
        # task is a whole scene in production, so whichever worker claims it
        # retains Warp/MuJoCo locality for every record in that scene while
        # fast workers continue claiming later scenes.
        pools = [
            pool_factory(processes=process_per_gpu) for _gpu_id in gpu_ids
        ]
        current_window = first_window
        while True:
            if len(current_window) != len(gpu_ids):
                raise ValueError(
                    "Scene assignment window has the wrong GPU count"
                )
            pending = []
            expected_paths = set()
            for gpu_index, chunks in enumerate(current_window):
                if not chunks:
                    continue
                for chunk in chunks:
                    for input_source, cfg_dict, _gpu_id in chunk.params:
                        if int(_gpu_id) != gpu_ids[gpu_index]:
                            raise RuntimeError(
                                f"GPU {gpu_ids[gpu_index]} pool received a "
                                f"GPU {_gpu_id} scene task"
                            )
                        expected_path = (
                            logical_input_path(cfg_dict["init_dir"], input_source)
                            if isinstance(input_source, PackedRecordRef)
                            else input_source
                        )
                        if expected_path in expected_paths:
                            raise RuntimeError(
                                f"Duplicate scene-local input path: {expected_path}"
                            )
                        expected_paths.add(expected_path)
                pending.append(
                    {
                        "iterator": pools[gpu_index].imap_unordered(
                            worker_fn, chunks, chunksize=1
                        ),
                        "remaining": len(chunks),
                    }
                )

            last_result_time = time.monotonic()
            seen_paths = set()
            while pending:
                made_progress = False
                for state in tuple(pending):
                    try:
                        chunk_results = state["iterator"].next(timeout=0.01)
                    except mp.TimeoutError:
                        continue
                    except StopIteration as exc:
                        raise RuntimeError(
                            "Scene-local worker ended before returning every chunk"
                        ) from exc
                    if not isinstance(chunk_results, (list, tuple)):
                        raise RuntimeError(
                            "Scene-local worker returned a non-sequence result"
                        )
                    for result in chunk_results:
                        if not isinstance(result, str):
                            raise RuntimeError(
                                "Scene-local worker returned a non-path result"
                            )
                        if result not in expected_paths:
                            raise RuntimeError(
                                f"Scene-local worker returned an unknown path: {result}"
                            )
                        if result in seen_paths:
                            raise RuntimeError(
                                f"Scene-local worker returned a duplicate path: {result}"
                            )
                        seen_paths.add(result)
                        if result_sink is None:
                            collected_results.append(result)
                        else:
                            result_sink(result)
                        result_count += 1
                    state["remaining"] -= 1
                    if state["remaining"] == 0:
                        pending.remove(state)
                    made_progress = True
                    last_result_time = time.monotonic()
                if pending and not made_progress:
                    stalled_seconds = time.monotonic() - last_result_time
                    if stalled_seconds >= stall_timeout_seconds:
                        raise RuntimeError(
                            "No scene-local worker returned a chunk for "
                            f"{stalled_seconds:.1f}s; treating the pool as stalled"
                        )
                    time.sleep(0.01)

            if seen_paths != expected_paths:
                missing_count = len(expected_paths.difference(seen_paths))
                raise RuntimeError(
                    "Scene-local workers did not return every input path; "
                    f"missing={missing_count}"
                )

            try:
                current_window = next(window_iterator)
            except StopIteration:
                break

        for pool in pools:
            pool.close()
        join_pools()
        return collected_results if result_sink is None else result_count
    except BaseException:
        terminate_pools()
        join_pools()
        raise


class _LoggedPathIndex:
    """Exact disk-backed membership for resume logs, avoiding a huge RAM set."""

    def __init__(self, log_path: Path):
        self._database_path: Path | None = None
        self._connection: sqlite3.Connection | None = None
        if not log_path.is_file():
            return
        log_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, database_name = tempfile.mkstemp(
            prefix=f".{log_path.name}.done-", suffix=".sqlite3", dir=log_path.parent
        )
        os.close(descriptor)
        self._database_path = Path(database_name)
        try:
            self._connection = sqlite3.connect(database_name)
            self._connection.execute("PRAGMA journal_mode=OFF")
            self._connection.execute("PRAGMA synchronous=OFF")
            self._connection.execute("CREATE TABLE done(path TEXT PRIMARY KEY) WITHOUT ROWID")
            batch = []
            with log_path.open("r", encoding="utf-8", errors="surrogateescape") as stream:
                for line in stream:
                    path = line.rstrip("\n")
                    if path:
                        batch.append((path,))
                    if len(batch) >= 8192:
                        self._connection.executemany(
                            "INSERT OR IGNORE INTO done(path) VALUES (?)", batch
                        )
                        batch.clear()
                if batch:
                    self._connection.executemany(
                        "INSERT OR IGNORE INTO done(path) VALUES (?)", batch
                    )
            self._connection.commit()
        except BaseException:
            self.close()
            raise

    def contains(self, path: str) -> bool:
        if self._connection is None:
            return False
        row = self._connection.execute(
            "SELECT 1 FROM done WHERE path=? LIMIT 1", (path,)
        ).fetchone()
        return row is not None

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None
        if self._database_path is not None:
            try:
                self._database_path.unlink()
            except FileNotFoundError:
                pass
            self._database_path = None


def _operate_scene_local_grasp(
    cfg,
    cfg_dict: dict,
    *,
    process_per_gpu: int,
) -> int:
    """Execute the bounded scene-local scheduler and atomically commit its log."""
    if cfg.op.grasp.device != "cuda":
        raise ValueError("mesh_task_schedule=scene_local requires CUDA")
    if getattr(cfg.op.grasp, "worker_pool_mode", "reference") != "isolated_per_gpu":
        raise ValueError(
            "mesh_task_schedule=scene_local requires "
            "worker_pool_mode=isolated_per_gpu"
        )
    if not cfg.strict_worker_errors:
        raise ValueError("mesh_task_schedule=scene_local requires strict_worker_errors=true")

    log_path = Path(cfg.log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    max_templates = int(
        getattr(cfg.op.grasp, "scene_schedule_max_templates", 128)
    )
    max_records_per_scene = int(
        getattr(
            cfg.op.grasp,
            "scene_schedule_max_records_per_scene",
            4096,
        )
    )
    worker_cfg_dict = cfg_dict
    packed_manifest = getattr(cfg.op.grasp, "packed_input_manifest", None)
    packed_dataset = None
    if packed_manifest is not None:
        packed_dataset = PackedDatasetManifest(
            Path(to_absolute_path(str(packed_manifest)))
        )
        # scene_layout rejects bundle shards: a shard may cut through a scene
        # or template and therefore cannot preserve the whole-scene contract.
        packed_layout = packed_dataset.scene_layout(max_templates=max_templates)

        # The scene merge has one lazy cursor per template.  Give every spawned
        # worker enough process-local reader slots for that layout without
        # mutating the caller's resolved config or exposing another tuning
        # switch in the production runner.
        worker_cfg_dict = copy.deepcopy(cfg_dict)
        worker_grasp_cfg = worker_cfg_dict["op"]["grasp"]
        configured_cache_size = int(
            worker_grasp_cfg.get("packed_reader_cache_size", 2)
        )
        worker_grasp_cfg["packed_reader_cache_size"] = max(
            configured_cache_size,
            packed_layout.reader_cache_size,
        )

    # Construct the disk-backed resume index only after eager packed-manifest
    # validation, so a rejected shard or malformed layout cannot leak its
    # temporary SQLite file.
    logged_index = _LoggedPathIndex(log_path) if cfg.skip_done else None
    counters = {"pending": 0}

    def include_path(path: str) -> bool:
        if cfg.debug_name is not None and cfg.debug_name not in path:
            return False
        if logged_index is not None and logged_index.contains(path):
            return False
        counters["pending"] += 1
        return True

    if packed_dataset is None:
        scene_units = _iter_normal_scene_units(
            cfg.init_dir,
            include_path=include_path,
            max_templates=max_templates,
            max_records_per_scene=max_records_per_scene,
        )
    else:
        def include_record(record: PackedRecordRef) -> bool:
            return include_path(logical_input_path(cfg.init_dir, record))

        scene_units = packed_dataset.iter_scene_units(
            include_record=include_record,
            max_templates=max_templates,
            max_records_per_scene=max_records_per_scene,
        )

    gpu_ids = tuple(int(gpu_id) for gpu_id in cfg.op.grasp.gpus)
    test_split_target = int(
        getattr(cfg.op.grasp, "scene_test_target_tasks_per_worker", 0)
    )
    if test_split_target:
        logging.warning(
            "scene_test_target_tasks_per_worker=%d enables benchmark-only "
            "scene splitting; production scene affinity is disabled for this run",
            test_split_target,
        )
    assignment_windows = _iter_scene_gpu_windows(
        scene_units,
        cfg_dict=worker_cfg_dict,
        gpu_ids=gpu_ids,
        process_per_gpu=process_per_gpu,
        window_scenes=int(
            getattr(cfg.op.grasp, "scene_schedule_window_scenes", 512)
        ),
        test_target_tasks_per_worker=test_split_target,
    )

    # Every returned path has its output fully written, so the spool may be
    # published periodically; an interrupted stage then resumes with skip_done
    # instead of recomputing all finished scenes.
    spool = PathLogSpool(
        log_path,
        keep_existing=bool(cfg.skip_done),
        checkpoint_seconds=float(cfg.get("path_log_checkpoint_seconds", 300)),
    )
    try:
        with sigterm_as_exit():
            result_count = _run_scene_local_gpu_pools(
                assignment_windows,
                gpu_ids,
                process_per_gpu,
                stall_timeout_seconds=getattr(
                    cfg.op.grasp, "worker_stall_timeout_seconds", 1800
                ),
                result_sink=spool.add,
            )
        spool.commit()
        logging.info(
            "Finish scene-local grasp generation: %d pending inputs, %d results",
            counters["pending"],
            result_count,
        )
        return result_count
    except BaseException:
        spool.abort()
        raise
    finally:
        if logged_index is not None:
            logged_index.close()


def operate_grasp_admm(cfg: dict):
    n_worker = cfg.n_worker
    gpu_slots = []
    if cfg.op.grasp.device == "cuda":
        mp.set_start_method('spawn', force=True)
        n_gpu = len(cfg.op.grasp.gpus)
        process_per_gpu = cfg.op.grasp.process_per_gpu
        n_worker = n_gpu * process_per_gpu
        for gpu_id in cfg.op.grasp.gpus:
            gpu_slots.extend([gpu_id] * process_per_gpu)
    else:
        torch.set_default_device("cpu")

    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    schedule = getattr(cfg.op.grasp, "mesh_task_schedule", "unordered")
    if schedule not in ("unordered", "grouped", "scene_local"):
        raise ValueError(f"Unknown mesh_task_schedule={schedule!r}")
    pool_mode = getattr(cfg.op.grasp, "worker_pool_mode", "reference")
    if pool_mode not in WORKER_POOL_MODES:
        raise ValueError(
            f"Unknown worker_pool_mode={pool_mode!r}; expected one of {WORKER_POOL_MODES}"
        )
    if cfg.op.grasp.device == "cuda":
        if pool_mode != "isolated_per_gpu":
            raise ValueError(
                "CUDA grasp production requires "
                "worker_pool_mode=isolated_per_gpu for process-local graphs"
            )
        if not cfg.strict_worker_errors:
            raise ValueError(
                "CUDA grasp production requires strict_worker_errors=true"
            )
    if schedule == "scene_local":
        return _operate_scene_local_grasp(
            cfg,
            cfg_dict,
            process_per_gpu=process_per_gpu,
        )

    packed_manifest = getattr(cfg.op.grasp, "packed_input_manifest", None)
    packed_input = packed_manifest is not None
    if packed_input:
        if not cfg.strict_worker_errors:
            raise ValueError("packed_input_manifest requires strict_worker_errors=true")
        cache_size = int(getattr(cfg.op.grasp, "packed_reader_cache_size", 2))
        if cache_size < 1:
            raise ValueError("packed_reader_cache_size must be positive")
        packed_dataset = PackedDatasetManifest(
            Path(to_absolute_path(str(packed_manifest)))
        )
        input_path_lst = list(packed_dataset.iter_record_refs())
    else:
        input_path_lst = glob.glob(os.path.join(cfg.init_dir, "**/*.npy"), recursive=True)

    # Debug mode: only process the debug name
    if cfg.debug_name is not None:
        if packed_input:
            input_path_lst = [
                record
                for record in input_path_lst
                if cfg.debug_name in logical_input_path(cfg.init_dir, record)
            ]
        else:
            input_path_lst = [p for p in input_path_lst if cfg.debug_name in p]

    # Skip already logged paths
    logged_paths = []
    if cfg.skip_done and os.path.exists(cfg.log_path):
        with open(cfg.log_path, "r") as f:
            logged_paths = f.readlines()
        logged_paths = [p.split("\n")[0] for p in logged_paths]
        if packed_input:
            logged_path_set = set(logged_paths)
            input_path_lst = [
                record
                for record in input_path_lst
                if logical_input_path(cfg.init_dir, record) not in logged_path_set
            ]
        else:
            input_path_lst = list(set(input_path_lst).difference(set(logged_paths)))

    logging.info(f"Find {len(input_path_lst)} initialization")
    if len(input_path_lst) == 0:
        return

    if packed_input and schedule != "unordered":
        raise ValueError(
            "packed_input_manifest currently supports only "
            "mesh_task_schedule=unordered"
        )
    if pool_mode == "isolated_per_gpu":
        if cfg.op.grasp.device != "cuda":
            raise ValueError("worker_pool_mode=isolated_per_gpu requires CUDA")
        if schedule != "unordered":
            raise ValueError(
                "worker_pool_mode=isolated_per_gpu currently supports only "
                "mesh_task_schedule=unordered"
            )
        partitions = _partition_isolated_gpu_params(
            input_path_lst,
            cfg_dict,
            cfg.op.grasp.gpus,
            process_per_gpu,
        )
        if n_worker == 1 or cfg.debug_view:
            active_partitions = [item for item in partitions if item[1]]
            if len(active_partitions) != 1:
                raise ValueError(
                    "Direct/debug isolated execution requires exactly one active GPU"
                )
            gpu_id, params = active_partitions[0]
            init_worker(gpu_id, True)
            results = [_single_grasp(param) for param in params]
        else:
            results = _run_isolated_gpu_pools(
                partitions,
                process_per_gpu,
                stall_timeout_seconds=getattr(
                    cfg.op.grasp, "worker_stall_timeout_seconds", 1800
                ),
            )
    else:
        if cfg.op.grasp.device == "cuda":
            param_lst = []
            for i, path in enumerate(input_path_lst):
                worker_idx = i % n_worker
                gpu_id = gpu_slots[worker_idx]
                param_lst.append((path, cfg_dict, gpu_id))
        else:
            worker_cfg = OmegaConf.create(cfg_dict)  # resolved: a spawned worker has no Hydra
            param_lst = zip(input_path_lst, [worker_cfg] * len(input_path_lst))
        if n_worker == 1 or cfg.debug_view:
            results = [_single_grasp(ip) for ip in param_lst]
        else:
            initializer = init_worker if cfg.op.grasp.device == "cuda" else None
            # Not fork: after wp.init() in the parent, the first backward() of a forked worker crashes.
            with mp.get_context("spawn").Pool(
                processes=n_worker,
                initializer=initializer,
                maxtasksperchild=1 if schedule == "grouped" else None,
            ) as pool:
                if schedule == "grouped":
                    worker_params = _grouped_worker_params(param_lst, cfg_dict, n_worker)
                    nested_results = pool.map(
                        _static_grasp_worker, worker_params, chunksize=1
                    )
                    results = [result for batch in nested_results for result in batch]
                else:
                    jobs = pool.imap_unordered(_single_grasp, param_lst)
                    results = list(jobs)

    # Write one complete path log only after every pool has finished successfully.
    write_mode = "a" if cfg.skip_done else "w"
    with open(cfg.log_path, write_mode) as f:
        f.write("\n".join(results) + "\n")

    logging.info(f"Finish grasp generation")

    return
