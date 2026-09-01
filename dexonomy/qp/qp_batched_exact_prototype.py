"""Unintegrated cross-sample batching prototype for QP GPU glue."""

from __future__ import annotations

import torch

from dexonomy.qp.qp_single import torch_normal_to_rot


class BatchedGraspMatrixModule(torch.nn.Module):
    """Build FP32 grasp matrices for B samples sharing one contact count."""

    def forward(
        self,
        position: torch.Tensor,
        normal: torch.Tensor,
        gravity_center: torch.Tensor,
    ) -> torch.Tensor:
        if position.ndim != 3 or position.shape[-1] != 3:
            raise ValueError("position must have shape [B, N, 3]")
        batch, contacts, _ = position.shape
        rotation = torch_normal_to_rot(normal.reshape(-1, 3)).reshape(
            batch, contacts, 3, 3
        )
        axis_0 = rotation[..., 0]
        axis_1 = rotation[..., 1]
        axis_2 = rotation[..., 2]
        relative_position = position - gravity_center[:, None, :3]
        grasp = torch.zeros(
            (batch, contacts, 6, 6),
            dtype=torch.float32,
            device=position.device,
        )
        grasp[..., :3, 0] = axis_0
        grasp[..., 3:, 3] = axis_0
        grasp[..., :3, 1] = axis_1
        grasp[..., 3:, 4] = axis_1
        grasp[..., :3, 2] = axis_2
        grasp[..., 3:, 5] = axis_2
        grasp[..., 3:, 0] = torch.linalg.cross(relative_position, axis_0)
        grasp[..., 3:, 1] = torch.linalg.cross(relative_position, axis_1)
        grasp[..., 3:, 2] = torch.linalg.cross(relative_position, axis_2)
        return grasp


class BatchedWrenchResidualModule(torch.nn.Module):
    """Evaluate B independent detached Clarabel solutions in one Torch graph."""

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
        total_wrench = torch.sum(contact_wrenches, dim=1) + gravity
        return torch.linalg.vector_norm(total_wrench, dim=1)
