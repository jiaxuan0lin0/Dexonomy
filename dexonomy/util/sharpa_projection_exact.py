"""Exact, vectorized Sharpa hand-contact projection.

The production ADMM loop builds one :class:`SharpaProjectionPlan` per sample
and MuJoCo environment.  The plan contains only immutable model metadata;
articulated body poses are read from that sample's live ``MjData`` on every
projection call.

The mesh query remains the reference trimesh query, one contact at a time.  In
particular, this does not substitute a different BVH or approximate the Sharpa
palm: doing either can change the selected triangle and the optimization
trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import mujoco
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from trimesh import proximity as trimesh_proximity
from trimesh import util as trimesh_util


class ExactCachedProximityQuery:
    """The installed trimesh closest-point path with its KD tree cached.

    ``trimesh.proximity.nearby_faces`` rebuilds an identical ``cKDTree`` on
    every call.  Sharpa performs a one-point mesh query up to 100 times per
    sample.  Caching that immutable tree changes neither the R-tree candidate
    order nor any floating-point operation after candidate selection.

    The method below intentionally mirrors the installed trimesh implementation
    rather than using ``closest_point_naive`` or a different accelerator.  A
    version upgrade therefore requires re-running the strict reference test.
    """

    def __init__(self, mesh: trimesh.Trimesh):
        self.mesh = mesh
        self._rtree = mesh.triangles_tree
        self._kdtree = cKDTree(mesh.vertices[mesh.referenced_vertices])
        self._triangles = mesh.triangles.view(np.ndarray)

    def on_surface(self, points: np.ndarray):
        points = np.asanyarray(points, dtype=np.float64)
        if not trimesh_util.is_shape(points, (-1, 3)):
            raise ValueError("points must be (n,3)!")

        vertex_distance = self._kdtree.query(points)[0].reshape((-1, 1))
        vertex_distance += trimesh_proximity.tol.merge
        bounds = np.column_stack(
            (points - vertex_distance, points + vertex_distance)
        )
        candidates = [list(self._rtree.intersection(bound)) for bound in bounds]
        all_candidates = np.concatenate(candidates)
        candidate_counts = list(map(len, candidates))
        point_indices = np.repeat(np.arange(len(points)), candidate_counts)
        query_points = points[point_indices, :]
        query_triangles = self._triangles[all_candidates]
        query_closest = trimesh_proximity._corresponding(
            query_triangles, query_points
        )
        query_vectors = query_points - query_closest
        query_distances = trimesh_util.diagonal_dot(query_vectors, query_vectors)
        query_groups = np.cumsum(candidate_counts)[:-1]
        split_distances = np.array_split(query_distances, query_groups)
        indices = np.int32(
            [
                distance.argsort()[:2]
                if len(distance) > 1
                else [0, 0]
                for distance in split_distances
            ]
        )
        indices[1:] += query_groups.reshape(-1, 1)

        two_points = query_closest[indices]
        two_distances = query_distances[indices]
        two_candidates = all_candidates[indices]
        result_closest = query_closest[indices[:, 0]]
        result_triangle = two_candidates[:, 0]
        result_distance = two_distances[:, 0]

        check_distance = (
            np.ptp(two_distances, axis=1) < trimesh_proximity.tol.merge
        )
        check_magnitude = np.all(
            np.abs(two_distances) > trimesh_proximity.tol.merge, axis=1
        )
        correction_mask = np.bitwise_and(check_distance, check_magnitude)
        normals = self.mesh.face_normals[two_candidates[correction_mask]]
        vectors = query_vectors[indices[correction_mask]] / (
            two_distances[correction_mask].reshape(-1, 2, 1) ** 0.5
        )
        dots = (normals * vectors).sum(axis=2)
        correction_indices = dots.argmax(axis=1)
        result_triangle[correction_mask] = two_candidates[
            correction_mask, correction_indices
        ]
        result_distance[correction_mask] = two_distances[
            correction_mask, correction_indices
        ]
        result_closest[correction_mask] = two_points[
            correction_mask, correction_indices
        ]
        result_distance **= 0.5
        return result_closest, result_distance, result_triangle


@dataclass(frozen=True)
class SharpaProjectionPlan:
    """Immutable geometry metadata for one ordered contact template."""

    hand_cbody: tuple[str, ...]
    body_ids: np.ndarray
    geom_ids: np.ndarray
    geom_types: np.ndarray
    geom_sizes: np.ndarray
    geom_positions: np.ndarray
    geom_rotations: np.ndarray
    mesh_proxies: tuple[
        trimesh.proximity.ProximityQuery | ExactCachedProximityQuery | None, ...
    ]


def _readonly_copy(values, dtype=None) -> np.ndarray:
    """Own and freeze model metadata stored in a projection plan."""

    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _first_collision_geom(env, body_name: str) -> int:
    body_id = env._model.body(env._cfg.hand_prefix + body_name).id
    geom_ids = np.flatnonzero(env._model.geom_bodyid == body_id)
    if geom_ids.size == 0:
        raise RuntimeError(f"Body {body_name!r} has no geoms")
    for raw_geom_id in geom_ids:
        geom_id = int(raw_geom_id)
        is_visual = (
            env._model.geom_contype[geom_id] == 0
            and env._model.geom_conaffinity[geom_id] == 0
        )
        if not is_visual:
            return geom_id
    raise RuntimeError(f"Body {body_name!r} has no collision geom")


def build_sharpa_projection_plan(
    env,
    hand_cbody: Sequence[str],
    mesh_proxies: Sequence[
        trimesh.proximity.ProximityQuery | ExactCachedProximityQuery | None
    ],
    selected_geom_ids: Sequence[int] | None = None,
) -> SharpaProjectionPlan:
    """Cache exact scalar-projection metadata for a Sharpa template.

    ``selected_geom_ids`` may be supplied from the existing lazy projection
    context.  Otherwise the same first-collision-geom rule is evaluated here.
    The mesh proxy sequence remains indexed by MuJoCo geom id.
    """

    names = tuple(str(name) for name in hand_cbody)
    body_ids = _readonly_copy(
        [env._model.body(env._cfg.hand_prefix + name).id for name in names],
        dtype=np.int32,
    )
    if selected_geom_ids is None:
        geom_ids = _readonly_copy(
            [_first_collision_geom(env, name) for name in names],
            dtype=np.int32,
        )
    else:
        geom_ids = _readonly_copy(selected_geom_ids, dtype=np.int32)
    if geom_ids.shape != body_ids.shape:
        raise ValueError("selected_geom_ids must have one entry per contact")

    geom_types = _readonly_copy(env._model.geom_type[geom_ids], dtype=np.int32)
    supported = np.isin(
        geom_types,
        [
            mujoco.mjtGeom.mjGEOM_BOX,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            mujoco.mjtGeom.mjGEOM_MESH,
        ],
    )
    if not bool(np.all(supported)):
        unsupported = sorted({int(value) for value in geom_types[~supported]})
        raise ValueError(
            "The exact Sharpa prototype supports box, sphere, cylinder, "
            f"capsule, and mesh collision geoms; got {unsupported}"
        )

    # This is exactly the conversion performed on every contact by the scalar
    # implementation.  MuJoCo geom quaternions are model constants, so doing it
    # once cannot alter state-dependent arithmetic.
    geom_rotations = Rotation.from_quat(
        env._model.geom_quat[geom_ids], scalar_first=True
    ).as_matrix().reshape(-1, 3, 3)

    proxies = tuple(mesh_proxies)
    for geom_id, geom_type in zip(geom_ids, geom_types):
        if geom_type == mujoco.mjtGeom.mjGEOM_MESH and proxies[int(geom_id)] is None:
            raise ValueError(f"Missing reference mesh proxy for geom {int(geom_id)}")

    return SharpaProjectionPlan(
        hand_cbody=names,
        body_ids=body_ids,
        geom_ids=geom_ids,
        geom_types=geom_types,
        geom_sizes=_readonly_copy(env._model.geom_size[geom_ids]),
        geom_positions=_readonly_copy(env._model.geom_pos[geom_ids]),
        geom_rotations=_readonly_copy(geom_rotations),
        mesh_proxies=proxies,
    )


def project_to_sharpa_exact(
    points: np.ndarray,
    env,
    plan: SharpaProjectionPlan,
) -> tuple[np.ndarray, np.ndarray]:
    """Project one ordered Sharpa contact set with scalar-bitwise outputs.

    The output arrays intentionally inherit ``points.dtype``.  In the existing
    CUDA pipeline ``points`` is FP32, and the world-point assignment therefore
    creates an FP32 rounding boundary before the body-frame transform.  That
    boundary is preserved below; removing it changes output bits.
    """

    points = np.asarray(points)
    expected_shape = (len(plan.hand_cbody), 3)
    if points.shape != expected_shape:
        raise ValueError(f"Expected points shape {expected_shape}, got {points.shape}")

    body_rotations = env._data.xmat[plan.body_ids].reshape(-1, 3, 3)
    body_positions = env._data.xpos[plan.body_ids]

    geom_positions = body_positions + (
        body_rotations @ plan.geom_positions[..., None]
    ).squeeze(-1)
    geom_rotations = body_rotations @ plan.geom_rotations
    local_points = (
        (points - geom_positions)[:, None, :] @ geom_rotations
    ).squeeze(1)
    local_projected = np.empty_like(local_points, dtype=np.float64)

    # Keep each primitive expression in the same order as the one-contact
    # scalar oracle in ``project_to_hand``.  Only independent contacts are
    # stacked along the leading dimension; no reduction crosses contacts.
    box_indices = np.flatnonzero(plan.geom_types == mujoco.mjtGeom.mjGEOM_BOX)
    if box_indices.size:
        box_points = local_points[box_indices]
        half_extents = plan.geom_sizes[box_indices, :3]
        box_projected = np.clip(box_points, -half_extents, half_extents)
        distance_to_face = np.maximum(
            half_extents - np.abs(box_projected), 0.0
        )
        projection_axes = np.argmin(
            distance_to_face, axis=-1, keepdims=True
        )
        signed_faces = np.sign(
            np.take_along_axis(box_projected, projection_axes, axis=-1)
        ) * np.take_along_axis(half_extents, projection_axes, axis=-1)
        np.put_along_axis(
            box_projected, projection_axes, signed_faces, axis=-1
        )
        local_projected[box_indices] = box_projected

    sphere_indices = np.flatnonzero(
        plan.geom_types == mujoco.mjtGeom.mjGEOM_SPHERE
    )
    if sphere_indices.size:
        sphere_points = local_points[sphere_indices]
        radius = plan.geom_sizes[sphere_indices, 0]
        distance = np.linalg.norm(sphere_points, axis=-1, keepdims=True)
        local_projected[sphere_indices] = sphere_points * (
            radius[:, None] / (distance + 1e-9)
        )

    cylinder_indices = np.flatnonzero(
        plan.geom_types == mujoco.mjtGeom.mjGEOM_CYLINDER
    )
    if cylinder_indices.size:
        cylinder_points = local_points[cylinder_indices]
        xy = cylinder_points[:, :2]
        z = cylinder_points[:, 2:3]
        radius = plan.geom_sizes[cylinder_indices, 0, None]
        half_length = plan.geom_sizes[cylinder_indices, 1, None]

        radial_distance = np.linalg.norm(xy, axis=-1, keepdims=True)
        clipped_z = np.clip(z, -half_length, half_length)
        clipped_xy = np.where(
            radial_distance > radius,
            xy / (radial_distance + 1e-9) * radius,
            xy,
        )
        distance_to_side = np.maximum(radius - radial_distance, 0)
        distance_to_cap = np.maximum(half_length - np.abs(z), 0)
        distances = np.concatenate(
            [distance_to_side, distance_to_cap], axis=-1
        )
        projection_axes = np.argmin(distances, axis=-1, keepdims=True)
        cap_projected_z = np.sign(z) * half_length
        side_projected_xy = xy / (radial_distance + 1e-9) * radius
        final_xy = np.where(
            projection_axes == 0, side_projected_xy, clipped_xy
        )
        final_z = np.where(
            projection_axes == 1, cap_projected_z, clipped_z
        )
        local_projected[cylinder_indices] = np.concatenate(
            [final_xy, final_z], axis=-1
        )

    capsule_indices = np.flatnonzero(
        plan.geom_types == mujoco.mjtGeom.mjGEOM_CAPSULE
    )
    if capsule_indices.size:
        capsule_points = local_points[capsule_indices]
        xy = capsule_points[:, :2]
        z = capsule_points[:, 2]
        radius = plan.geom_sizes[capsule_indices, 0]
        half_length = plan.geom_sizes[capsule_indices, 1]

        project_to_side = np.abs(z) <= half_length
        radial_distance = np.linalg.norm(xy, axis=-1)
        side_xy = (
            xy / (radial_distance + 1e-9)[:, None] * radius[:, None]
        )
        side_points = np.concatenate([side_xy, z[:, None]], axis=-1)

        clipped_z = np.clip(z, -half_length, half_length)
        cap_distance = np.sqrt(
            (z - clipped_z) ** 2 + radial_distance**2
        )
        cap_xy = xy / (cap_distance + 1e-9)[:, None] * radius[:, None]
        cap_z = (
            (z - clipped_z) / (cap_distance + 1e-9) * radius + clipped_z
        )
        cap_points = np.concatenate([cap_xy, cap_z[:, None]], axis=-1)
        local_projected[capsule_indices] = np.where(
            project_to_side[:, None], side_points, cap_points
        )

    # Preserve the reference trimesh query and its one-point call shape.  A
    # grouped or GPU BVH query is a separate candidate which must prove exact
    # triangle/tie selection before it can replace this path.
    mesh_indices = np.flatnonzero(plan.geom_types == mujoco.mjtGeom.mjGEOM_MESH)
    for index_raw in mesh_indices:
        index = int(index_raw)
        geom_id = int(plan.geom_ids[index])
        projected, _, _ = plan.mesh_proxies[geom_id].on_surface(
            local_points[index : index + 1]
        )
        local_projected[index] = projected[0]

    world_points = np.empty_like(points)
    body_points = np.empty_like(points)
    world_points[:] = (
        local_projected[:, None, :]
        @ np.swapaxes(geom_rotations, -1, -2)
    ).squeeze(1) + geom_positions
    # ``world_points`` is deliberately read back after assignment so FP32
    # inputs reproduce the scalar implementation's intermediate rounding.
    body_points[:] = (
        (world_points - body_positions)[:, None, :] @ body_rotations
    ).squeeze(1)
    return world_points, body_points
