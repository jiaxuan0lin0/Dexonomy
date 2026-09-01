"""Exact CUDA-Graph modules for QP GPU glue and extended prototypes.

Clarabel, P/q construction, and all solver semantics intentionally remain on
the CPU.  Production uses only ``make_graphed_qp_modules``, which captures the
validated Torch operations on either side of that CPU solve.  The larger
projection/ADMM helpers below remain isolated research prototypes.
"""

from __future__ import annotations

import torch

from dexonomy.qp.qp_single import torch_normal_to_rot


def _fill_grasp_matrix(
    position: torch.Tensor,
    rotation: torch.Tensor,
    gravity_center: torch.Tensor,
) -> torch.Tensor:
    """Shared arithmetic after normal-to-rotation conversion."""
    axis_0, axis_1, axis_2 = (
        rotation[..., 0],
        rotation[..., 1],
        rotation[..., 2],
    )
    relative_position = position - gravity_center[None, :3]
    count = position.shape[0]
    grasp_matrix = torch.zeros(
        (count, 6, 6), dtype=torch.float32, device=position.device
    )
    grasp_matrix[:, :3, 0] = axis_0
    grasp_matrix[:, 3:, 3] = axis_0
    grasp_matrix[:, :3, 1] = axis_1
    grasp_matrix[:, 3:, 4] = axis_1
    grasp_matrix[:, :3, 2] = axis_2
    grasp_matrix[:, 3:, 5] = axis_2
    grasp_matrix[:, 3:, 0] = torch.linalg.cross(relative_position, axis_0)
    grasp_matrix[:, 3:, 1] = torch.linalg.cross(relative_position, axis_1)
    grasp_matrix[:, 3:, 2] = torch.linalg.cross(relative_position, axis_2)
    return grasp_matrix


class ReferenceGraspMatrixModule(torch.nn.Module):
    """Literal production implementation, retained only as the A/B oracle."""

    def forward(
        self,
        position: torch.Tensor,
        normal: torch.Tensor,
        gravity_center: torch.Tensor,
    ) -> torch.Tensor:
        return _fill_grasp_matrix(
            position, torch_normal_to_rot(normal), gravity_center
        )


class GraspMatrixModule(torch.nn.Module):
    """Capture-safe, bitwise candidate for the QP grasp matrix operation."""

    def __init__(self):
        super().__init__()
        # The production helper constructs the Y tangent with ``torch.tensor``
        # inside forward.  Host-to-device creation during CUDA capture is not
        # permitted.  Register both exact FP64 constants before capture and use
        # a fixed-shape torch.where instead of dynamic boolean assignment.
        self.register_buffer(
            "tangent_x",
            torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "tangent_y",
            torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64),
            persistent=False,
        )

    def _capture_safe_normal_to_rot(self, normal: torch.Tensor) -> torch.Tensor:
        if normal.dtype != self.tangent_x.dtype:
            raise TypeError(
                "Capture-safe production prototype expects FP64 projected normals"
            )
        z_axis = normal / (torch.norm(normal, dim=-1, keepdim=True) + 1e-8)
        mask = torch.abs(z_axis[..., 0]) > 0.9
        tangent_guess = torch.where(
            mask.unsqueeze(-1),
            self.tangent_y.expand_as(z_axis),
            self.tangent_x.expand_as(z_axis),
        )
        y_axis = torch.linalg.cross(z_axis, tangent_guess)
        y_axis = y_axis / (
            torch.norm(y_axis, dim=-1, keepdim=True) + 1e-8
        )
        x_axis = torch.linalg.cross(y_axis, z_axis)
        return torch.stack([z_axis, x_axis, y_axis], dim=-1)

    def forward(
        self,
        position: torch.Tensor,
        normal: torch.Tensor,
        gravity_center: torch.Tensor,
    ) -> torch.Tensor:
        rotation = self._capture_safe_normal_to_rot(normal)
        return _fill_grasp_matrix(position, rotation, gravity_center)


class ObjectProjectionGraspModule(torch.nn.Module):
    """Existing triangle projection plus QP preprocessing as one GPU island."""

    def __init__(self):
        super().__init__()
        self.grasp_matrix = GraspMatrixModule()

    def forward(
        self,
        contact_points: torch.Tensor,
        triangles: torch.Tensor,
        triangle_normals: torch.Tensor,
        gravity_center: torch.Tensor,
    ):
        vertex_a, vertex_b, vertex_c = triangles.unbind(dim=1)
        normal_a, normal_b, normal_c = triangle_normals.unbind(dim=1)
        edge_ab = vertex_b - vertex_a
        edge_ac = vertex_c - vertex_a
        point_from_a = contact_points - vertex_a
        dot_00 = torch.sum(edge_ab * edge_ab, dim=1)
        dot_01 = torch.sum(edge_ab * edge_ac, dim=1)
        dot_02 = torch.sum(edge_ab * point_from_a, dim=1)
        dot_11 = torch.sum(edge_ac * edge_ac, dim=1)
        dot_12 = torch.sum(edge_ac * point_from_a, dim=1)
        inverse_denominator = 1.0 / (
            dot_00 * dot_11 - dot_01 * dot_01 + 1e-20
        )
        u = (dot_11 * dot_02 - dot_01 * dot_12) * inverse_denominator
        v = (dot_00 * dot_12 - dot_01 * dot_02) * inverse_denominator
        projected = (
            vertex_a + u.unsqueeze(1) * edge_ab + v.unsqueeze(1) * edge_ac
        )
        distance = torch.norm(
            contact_points - projected, dim=-1, keepdim=True
        )
        interpolated_normal = (
            (1 - u - v).unsqueeze(1) * normal_a
            + u.unsqueeze(1) * normal_b
            + v.unsqueeze(1) * normal_c
        )
        interpolated_normal = interpolated_normal / (
            torch.norm(interpolated_normal, dim=1, keepdim=True) + 1e-20
        )
        object_normal = -interpolated_normal
        grasp_matrix = self.grasp_matrix(
            projected, object_normal, gravity_center
        )
        return distance, projected, object_normal, grasp_matrix


class ReferenceObjectProjectionGraspModule(ObjectProjectionGraspModule):
    """Object projection with the literal production normal conversion."""

    def __init__(self):
        super().__init__()
        self.grasp_matrix = ReferenceGraspMatrixModule()


class WrenchResidualModule(torch.nn.Module):
    """The existing detached-solution-to-wrench-error operation."""

    def forward(
        self,
        grasp_matrix: torch.Tensor,
        solution: torch.Tensor,
        e_matrix: torch.Tensor,
        gravity: torch.Tensor,
    ) -> torch.Tensor:
        param_to_force = torch.matmul(grasp_matrix, e_matrix)
        contact_wrenches = torch.matmul(
            param_to_force, solution.unsqueeze(-1)
        ).squeeze(-1)
        total_wrench = torch.sum(contact_wrenches, dim=0) + gravity
        return torch.norm(total_wrench)


def make_graphed_qp_modules(
    num_contacts: int,
    device: torch.device | str,
    position_dtype: torch.dtype = torch.float64,
    warmup_iterations: int = 3,
):
    """Capture the two GPU islands separated by the unchanged CPU solver."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA Graph prototype requires CUDA")
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("CUDA Graph prototype requires a CUDA device")
    if num_contacts < 1:
        raise ValueError("num_contacts must be positive")

    preprocess = GraspMatrixModule().to(device)
    residual = WrenchResidualModule().to(device)
    position = torch.zeros(
        (num_contacts, 3),
        dtype=position_dtype,
        device=device,
        requires_grad=True,
    )
    normal = torch.zeros_like(position)
    normal[:, 0] = 1.0
    normal.requires_grad_(True)
    gravity_center = torch.zeros(3, dtype=torch.float32, device=device)
    grasp_matrix = torch.zeros(
        (num_contacts, 6, 6),
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    solution = torch.zeros((num_contacts, 6), dtype=torch.float32, device=device)
    e_matrix = torch.zeros(
        (num_contacts, 6, 6), dtype=torch.float32, device=device
    )
    gravity = torch.zeros(6, dtype=torch.float32, device=device)
    # These islands are separated by a CPU Clarabel call.  Clarabel may
    # legitimately return ``None``, in which case production skips residual
    # and the next replay is another preprocess.  A tuple passed to
    # ``make_graphed_callables`` shares one private pool and is only valid when
    # every replay follows the capture order.  Capture the islands in separate
    # calls so each invocation receives its own default pool and either graph
    # may safely be skipped without imposing an ordering contract on the next
    # sample.
    graphed_preprocess = torch.cuda.make_graphed_callables(
        preprocess,
        (position, normal, gravity_center),
        num_warmup_iters=warmup_iterations,
    )
    graphed_residual = torch.cuda.make_graphed_callables(
        residual,
        (grasp_matrix, solution, e_matrix, gravity),
        num_warmup_iters=warmup_iterations,
    )
    return graphed_preprocess, graphed_residual


def make_graphed_admm_qp_modules(
    num_contacts: int,
    device: torch.device | str,
    warmup_iterations: int = 3,
):
    """Capture triangle projection/QP glue and residual/backward islands."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA Graph prototype requires CUDA")
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("CUDA Graph prototype requires a CUDA device")
    if num_contacts < 1:
        raise ValueError("num_contacts must be positive")

    projection = ObjectProjectionGraspModule().to(device)
    residual = WrenchResidualModule().to(device)
    contact_points = torch.zeros(
        (num_contacts, 3), dtype=torch.float32, device=device, requires_grad=True
    )
    # A nondegenerate dummy triangle avoids capturing NaN/Inf values during
    # warmup.  Runtime arguments retain the same fixed shapes and dtypes.
    triangles = torch.zeros(
        (num_contacts, 3, 3), dtype=torch.float64, device=device
    )
    triangles[:, 1, 0] = 1.0
    triangles[:, 2, 1] = 1.0
    triangle_normals = torch.zeros_like(triangles)
    triangle_normals[:, :, 2] = 1.0
    gravity_center = torch.zeros(3, dtype=torch.float32, device=device)
    grasp_matrix = torch.zeros(
        (num_contacts, 6, 6),
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    solution = torch.zeros((num_contacts, 6), dtype=torch.float32, device=device)
    e_matrix = torch.zeros(
        (num_contacts, 6, 6), dtype=torch.float32, device=device
    )
    gravity = torch.zeros(6, dtype=torch.float32, device=device)
    return torch.cuda.make_graphed_callables(
        (projection, residual),
        (
            (contact_points, triangles, triangle_normals, gravity_center),
            (grasp_matrix, solution, e_matrix, gravity),
        ),
        num_warmup_iters=warmup_iterations,
    )
