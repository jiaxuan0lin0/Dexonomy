"""Stage-level FP64 oracle for researching Sharpa projection on CUDA.

Nothing in this module is selected by the production pipeline.  The CUDA path
exists only to identify the first numerical divergence from the scalar NumPy
reference before any GPU implementation is considered for integration.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import torch

from dexonomy.util.sharpa_projection_exact import SharpaProjectionPlan


STAGE_NAMES = (
    "geom_positions_fp64",
    "geom_rotations_fp64",
    "local_points_fp64",
    "local_projected_fp64",
    "world_pre_round_fp64",
    "world_output",
    "body_pre_round_fp64",
    "body_output",
)


def scalar_capsule_fp64_stages(
    points: np.ndarray,
    body_rotations: np.ndarray,
    body_positions: np.ndarray,
    plan: SharpaProjectionPlan,
) -> dict[str, np.ndarray]:
    """Run the original scalar capsule arithmetic and expose every boundary."""

    points = np.asarray(points)
    body_rotations = np.asarray(body_rotations, dtype=np.float64)
    body_positions = np.asarray(body_positions, dtype=np.float64)
    count = points.shape[0]
    if points.shape != (count, 3):
        raise ValueError("points must have shape [N, 3]")
    if body_rotations.shape != (count, 3, 3):
        raise ValueError("body_rotations must have shape [N, 3, 3]")
    if body_positions.shape != (count, 3):
        raise ValueError("body_positions must have shape [N, 3]")

    stages = {
        "geom_positions_fp64": np.empty((count, 3), dtype=np.float64),
        "geom_rotations_fp64": np.empty((count, 3, 3), dtype=np.float64),
        "local_points_fp64": np.empty((count, 3), dtype=np.float64),
        "local_projected_fp64": np.empty((count, 3), dtype=np.float64),
        "world_pre_round_fp64": np.empty((count, 3), dtype=np.float64),
        "world_output": np.empty((count, 3), dtype=points.dtype),
        "body_pre_round_fp64": np.empty((count, 3), dtype=np.float64),
        "body_output": np.empty((count, 3), dtype=points.dtype),
    }
    for index in range(count):
        body_rotation = body_rotations[index]
        body_position = body_positions[index]
        geom_position = body_position + body_rotation @ plan.geom_positions[index]
        geom_rotation = body_rotation @ plan.geom_rotations[index]
        local_point = (points[index] - geom_position) @ geom_rotation

        radius = plan.geom_sizes[index, 0]
        half_length = plan.geom_sizes[index, 1]
        xy = local_point[None, :2]
        z = local_point[None, 2]
        to_side = np.abs(z) <= half_length
        radial_distance = np.linalg.norm(xy, axis=-1)
        side_xy = xy / (radial_distance + 1e-9)[..., None] * radius
        side_point = np.concatenate([side_xy, z[..., None]], axis=-1)
        clipped_z = np.clip(z, -half_length, half_length)
        cap_distance = np.sqrt(
            (z - clipped_z) ** 2 + radial_distance**2
        )
        cap_xy = xy / (cap_distance[..., None] + 1e-9) * radius
        cap_z = (
            (z - clipped_z) / (cap_distance + 1e-9) * radius + clipped_z
        )
        cap_point = np.concatenate([cap_xy, cap_z[..., None]], axis=-1)
        local_projected = np.where(to_side[..., None], side_point, cap_point)[0]
        world_pre_round = local_projected @ geom_rotation.T + geom_position
        world_output = np.asarray(world_pre_round, dtype=points.dtype)
        body_pre_round = (world_output - body_position) @ body_rotation

        stages["geom_positions_fp64"][index] = geom_position
        stages["geom_rotations_fp64"][index] = geom_rotation
        stages["local_points_fp64"][index] = local_point
        stages["local_projected_fp64"][index] = local_projected
        stages["world_pre_round_fp64"][index] = world_pre_round
        stages["world_output"][index] = world_output
        stages["body_pre_round_fp64"][index] = body_pre_round
        stages["body_output"][index] = body_pre_round
    return stages


def torch_capsule_fp64_stages(
    points: np.ndarray,
    body_rotations: np.ndarray,
    body_positions: np.ndarray,
    plan: SharpaProjectionPlan,
    device: torch.device | str,
) -> dict[str, np.ndarray]:
    """Run a batched FP64 Torch candidate and copy all stages to the host."""

    device = torch.device(device)
    points_np = np.asarray(points)
    points_t = torch.as_tensor(points_np, device=device).to(torch.float64)
    body_rotations_t = torch.as_tensor(
        np.asarray(body_rotations), dtype=torch.float64, device=device
    )
    body_positions_t = torch.as_tensor(
        np.asarray(body_positions), dtype=torch.float64, device=device
    )
    geom_positions_local_t = torch.as_tensor(
        plan.geom_positions, dtype=torch.float64, device=device
    )
    geom_rotations_local_t = torch.as_tensor(
        plan.geom_rotations, dtype=torch.float64, device=device
    )
    geom_sizes_t = torch.as_tensor(
        plan.geom_sizes, dtype=torch.float64, device=device
    )

    geom_positions = body_positions_t + torch.matmul(
        body_rotations_t, geom_positions_local_t.unsqueeze(-1)
    ).squeeze(-1)
    geom_rotations = torch.matmul(body_rotations_t, geom_rotations_local_t)
    local_points = torch.matmul(
        (points_t - geom_positions).unsqueeze(1), geom_rotations
    ).squeeze(1)

    xy = local_points[:, :2]
    z = local_points[:, 2]
    radius = geom_sizes_t[:, 0]
    half_length = geom_sizes_t[:, 1]
    to_side = torch.abs(z) <= half_length
    radial_distance = torch.linalg.vector_norm(xy, dim=-1)
    side_xy = xy / (radial_distance + 1e-9).unsqueeze(-1) * radius.unsqueeze(-1)
    side_points = torch.cat([side_xy, z.unsqueeze(-1)], dim=-1)
    clipped_z = torch.clamp(z, min=-half_length, max=half_length)
    cap_distance = torch.sqrt((z - clipped_z).square() + radial_distance.square())
    cap_xy = xy / (cap_distance + 1e-9).unsqueeze(-1) * radius.unsqueeze(-1)
    cap_z = (z - clipped_z) / (cap_distance + 1e-9) * radius + clipped_z
    cap_points = torch.cat([cap_xy, cap_z.unsqueeze(-1)], dim=-1)
    local_projected = torch.where(to_side.unsqueeze(-1), side_points, cap_points)
    world_pre_round = torch.matmul(
        local_projected.unsqueeze(1), geom_rotations.transpose(-1, -2)
    ).squeeze(1) + geom_positions
    world_output = world_pre_round.to(
        torch.float32 if points_np.dtype == np.float32 else torch.float64
    )
    body_pre_round = torch.matmul(
        (world_output.to(torch.float64) - body_positions_t).unsqueeze(1),
        body_rotations_t,
    ).squeeze(1)
    body_output = body_pre_round.to(world_output.dtype)

    torch_stages = {
        "geom_positions_fp64": geom_positions,
        "geom_rotations_fp64": geom_rotations,
        "local_points_fp64": local_points,
        "local_projected_fp64": local_projected,
        "world_pre_round_fp64": world_pre_round,
        "world_output": world_output,
        "body_pre_round_fp64": body_pre_round,
        "body_output": body_output,
    }
    return {
        name: tensor.detach().cpu().numpy() for name, tensor in torch_stages.items()
    }


def _ordered_float_key(value: np.generic) -> int:
    if value.dtype == np.float32:
        bits = int(np.asarray(value).view(np.uint32))
        sign = 1 << 31
        mask = (1 << 32) - 1
    elif value.dtype == np.float64:
        bits = int(np.asarray(value).view(np.uint64))
        sign = 1 << 63
        mask = (1 << 64) - 1
    else:
        raise TypeError(f"Unsupported floating dtype {value.dtype}")
    return (~bits & mask) if bits & sign else (bits | sign)


def max_ulp_distance(reference: np.ndarray, candidate: np.ndarray) -> int | None:
    """Return exact max ULP distance, or ``None`` when NaNs are present."""

    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    if reference.dtype != candidate.dtype:
        raise TypeError("ULP comparison requires matching dtypes")
    if np.isnan(reference).any() or np.isnan(candidate).any():
        return None
    maximum = 0
    for ref_value, candidate_value in zip(reference.flat, candidate.flat):
        maximum = max(
            maximum,
            abs(_ordered_float_key(ref_value) - _ordered_float_key(candidate_value)),
        )
    return maximum


def compare_fp64_stages(
    reference: Mapping[str, np.ndarray],
    candidate: Mapping[str, np.ndarray],
) -> dict[str, dict[str, float | int | bool | None]]:
    """Build a stage-by-stage bitwise, absolute-error and ULP report."""

    report = {}
    for name in STAGE_NAMES:
        ref = np.asarray(reference[name])
        got = np.asarray(candidate[name])
        if ref.shape != got.shape or ref.dtype != got.dtype:
            report[name] = {
                "bitwise_equal": False,
                "shape_equal": ref.shape == got.shape,
                "dtype_equal": ref.dtype == got.dtype,
                "max_abs_error": None,
                "max_ulp": None,
            }
            continue
        report[name] = {
            "bitwise_equal": bool(np.array_equal(ref, got)),
            "shape_equal": True,
            "dtype_equal": True,
            "max_abs_error": float(np.max(np.abs(ref - got), initial=0.0)),
            "max_ulp": max_ulp_distance(ref, got),
        }
    return report
