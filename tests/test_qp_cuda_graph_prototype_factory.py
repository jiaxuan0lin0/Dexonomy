import unittest
from unittest import mock

import torch

import dexonomy.qp.qp_cuda_graph_prototype as prototype


class QPCudaGraphPrototypeFactoryTest(unittest.TestCase):
    def test_qp_islands_use_independent_capture_calls_and_tuple_interface(self):
        preprocess = mock.MagicMock(name="preprocess_module")
        residual = mock.MagicMock(name="residual_module")
        preprocess.to.return_value = preprocess
        residual.to.return_value = residual

        position = mock.MagicMock(name="position")
        normal = mock.MagicMock(name="normal")
        gravity_center = mock.MagicMock(name="gravity_center")
        grasp_matrix = mock.MagicMock(name="grasp_matrix")
        solution = mock.MagicMock(name="solution")
        e_matrix = mock.MagicMock(name="e_matrix")
        gravity = mock.MagicMock(name="gravity")
        zero_results = iter(
            (
                position,
                gravity_center,
                grasp_matrix,
                solution,
                e_matrix,
                gravity,
            )
        )
        graphed_preprocess = object()
        graphed_residual = object()

        with (
            mock.patch.object(
                prototype.torch.cuda, "is_available", return_value=True
            ),
            mock.patch.object(
                prototype, "GraspMatrixModule", return_value=preprocess
            ),
            mock.patch.object(
                prototype, "WrenchResidualModule", return_value=residual
            ),
            mock.patch.object(
                prototype.torch,
                "zeros",
                side_effect=lambda *args, **kwargs: next(zero_results),
            ),
            mock.patch.object(
                prototype.torch, "zeros_like", return_value=normal
            ),
            mock.patch.object(
                prototype.torch.cuda,
                "make_graphed_callables",
                side_effect=(graphed_preprocess, graphed_residual),
            ) as capture,
        ):
            result = prototype.make_graphed_qp_modules(
                7,
                "cuda:2",
                position_dtype=torch.float64,
                warmup_iterations=5,
            )

        self.assertEqual(result, (graphed_preprocess, graphed_residual))
        self.assertEqual(capture.call_count, 2)
        first, second = capture.call_args_list
        self.assertIs(first.args[0], preprocess)
        self.assertEqual(
            first.args[1], (position, normal, gravity_center)
        )
        self.assertEqual(first.kwargs, {"num_warmup_iters": 5})
        self.assertIs(second.args[0], residual)
        self.assertEqual(
            second.args[1], (grasp_matrix, solution, e_matrix, gravity)
        )
        self.assertEqual(second.kwargs, {"num_warmup_iters": 5})
        self.assertIsNot(first.args[0], second.args[0])


if __name__ == "__main__":
    unittest.main()
