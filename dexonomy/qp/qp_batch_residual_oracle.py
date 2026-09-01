"""Stage oracle and exact unrolled residual candidate for sample batching."""

from __future__ import annotations

import torch

from dexonomy.qp.qp_cuda_graph_prototype import WrenchResidualModule


def single_sample_residual_stages(
    grasp_matrix: torch.Tensor,
    solution: torch.Tensor,
    e_matrix: torch.Tensor,
    gravity: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Literal production residual with every numerical boundary exposed."""
    param_to_force = torch.matmul(grasp_matrix, e_matrix)
    contact_wrenches = torch.matmul(
        param_to_force, solution.unsqueeze(-1)
    ).squeeze(-1)
    wrench_sum = torch.sum(contact_wrenches, dim=0)
    total_wrench = wrench_sum + gravity
    error = torch.norm(total_wrench)
    return {
        "param_to_force": param_to_force,
        "contact_wrenches": contact_wrenches,
        "wrench_sum": wrench_sum,
        "total_wrench": total_wrench,
        "error": error,
    }


def loop_reference_residual_stages(
    grasp_matrix: torch.Tensor,
    solution: torch.Tensor,
    e_matrix: torch.Tensor,
    gravity: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Stack B literal single-sample stage results without changing a reduction."""
    per_sample = [
        single_sample_residual_stages(
            grasp_matrix[index], solution[index], e_matrix, gravity[index]
        )
        for index in range(grasp_matrix.shape[0])
    ]
    return {
        name: torch.stack([sample[name] for sample in per_sample])
        for name in per_sample[0]
    }


def fully_batched_residual_stages(
    grasp_matrix: torch.Tensor,
    solution: torch.Tensor,
    e_matrix: torch.Tensor,
    gravity: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Current candidate, including its cross-sample reduction dispatch."""
    param_to_force = torch.matmul(grasp_matrix, e_matrix)
    contact_wrenches = torch.matmul(
        param_to_force, solution.unsqueeze(-1)
    ).squeeze(-1)
    wrench_sum = torch.sum(contact_wrenches, dim=1)
    total_wrench = wrench_sum + gravity
    error = torch.linalg.vector_norm(total_wrench, dim=1)
    return {
        "param_to_force": param_to_force,
        "contact_wrenches": contact_wrenches,
        "wrench_sum": wrench_sum,
        "total_wrench": total_wrench,
        "error": error,
    }


def hybrid_exact_reduction_stages(
    grasp_matrix: torch.Tensor,
    solution: torch.Tensor,
    e_matrix: torch.Tensor,
    gravity: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Batch matmuls, but invoke the original reduction/norm per sample."""
    param_to_force = torch.matmul(grasp_matrix, e_matrix)
    contact_wrenches = torch.matmul(
        param_to_force, solution.unsqueeze(-1)
    ).squeeze(-1)
    wrench_sum = torch.stack(
        [
            torch.sum(contact_wrenches[index], dim=0)
            for index in range(contact_wrenches.shape[0])
        ]
    )
    total_wrench = wrench_sum + gravity
    error = torch.stack(
        [torch.norm(total_wrench[index]) for index in range(total_wrench.shape[0])]
    )
    return {
        "param_to_force": param_to_force,
        "contact_wrenches": contact_wrenches,
        "wrench_sum": wrench_sum,
        "total_wrench": total_wrench,
        "error": error,
    }


class ExactUnrolledBatchedResidual(torch.nn.Module):
    """Fixed-B unroll of the production residual, suitable for CUDA Graphs.

    A Python loop is intentional at capture time.  Each captured subgraph has
    the exact tensor rank and reduction dimension of one production sample.
    Replay then submits the whole fixed batch with one CUDA Graph launch while
    retaining those per-sample kernels and reduction order.
    """

    def __init__(self, batch_size: int):
        super().__init__()
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = int(batch_size)
        self.single = WrenchResidualModule()

    def forward(
        self,
        grasp_matrix: torch.Tensor,
        solution: torch.Tensor,
        e_matrix: torch.Tensor,
        gravity: torch.Tensor,
    ) -> torch.Tensor:
        if grasp_matrix.shape[0] != self.batch_size:
            raise ValueError(
                f"Expected fixed batch {self.batch_size}, got {grasp_matrix.shape[0]}"
            )
        return torch.stack(
            [
                self.single(
                    grasp_matrix[index],
                    solution[index],
                    e_matrix,
                    gravity[index],
                )
                for index in range(self.batch_size)
            ]
        )


def make_graphed_exact_unrolled_residual(
    batch_size: int,
    num_contacts: int,
    device: torch.device | str,
    warmup_iterations: int = 3,
):
    """Capture fixed-B exact residual forward and backward."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA Graph residual prototype requires CUDA")
    device = torch.device(device)
    module = ExactUnrolledBatchedResidual(batch_size).to(device)
    grasp_matrix = torch.zeros(
        (batch_size, num_contacts, 6, 6),
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    solution = torch.full(
        (batch_size, num_contacts, 6),
        0.1,
        dtype=torch.float32,
        device=device,
    )
    e_matrix = torch.zeros(
        (num_contacts, 6, 6), dtype=torch.float32, device=device
    )
    gravity = torch.zeros((batch_size, 6), dtype=torch.float32, device=device)
    return torch.cuda.make_graphed_callables(
        module,
        (grasp_matrix, solution, e_matrix, gravity),
        num_warmup_iters=warmup_iterations,
    )
