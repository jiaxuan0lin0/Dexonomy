import unittest
from unittest import mock

import numpy as np
import torch

import dexonomy.qp.qp_cuda_graph_exact as exact_graph_module
import dexonomy.qp.qp_single as qp_module
from dexonomy.qp.qp_cuda_graph_prototype import (
    GraspMatrixModule,
    WrenchResidualModule,
)
from dexonomy.qp.qp_single import (
    ContactQPTorch,
)


class _ExactCPUStandIn:
    """Arithmetic-identical stand-in that exercises production glue wiring."""

    def __init__(self):
        self.preprocess_module = GraspMatrixModule()
        self.residual_module = WrenchResidualModule()
        self.preprocess_calls = 0
        self.residual_calls = 0

    def preprocess(self, position, normal, gravity_center):
        self.preprocess_calls += 1
        return self.preprocess_module(position, normal, gravity_center)

    def residual(self, grasp_matrix, solution, e_matrix, gravity):
        self.residual_calls += 1
        return self.residual_module(
            grasp_matrix, solution, e_matrix, gravity
        )


class _MetricExactCPUStandIn(_ExactCPUStandIn):
    def __init__(self):
        super().__init__()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.capture_seconds = 0.0
        self.entries = 3

    def metric_snapshot(self):
        return (
            self.hits,
            self.misses,
            self.evictions,
            self.capture_seconds,
            self.entries,
        )

    def preprocess(self, position, normal, gravity_center):
        self.misses += 1
        self.evictions += 1
        self.capture_seconds += 0.25
        return super().preprocess(position, normal, gravity_center)

    def residual(self, grasp_matrix, solution, e_matrix, gravity):
        self.hits += 1
        return super().residual(grasp_matrix, solution, e_matrix, gravity)


class _MetricRuntime:
    def __init__(self):
        self.counts = {}
        self.timings = {}
        self.histograms = {}

    def increment(self, name, amount=1):
        self.counts[name] = self.counts.get(name, 0) + amount

    def add_time(self, name, seconds):
        self.timings[name] = self.timings.get(name, 0.0) + seconds

    def observe_int(self, name, value):
        histogram = self.histograms.setdefault(name, {})
        histogram[value] = histogram.get(value, 0) + 1

    def record_dtype(self, name, value):
        pass


class ContactQPCudaGraphIntegrationTest(unittest.TestCase):
    @staticmethod
    def inputs(count=5):
        rng = np.random.default_rng(71)
        position = rng.standard_normal((count, 3))
        normal = rng.standard_normal((count, 3))
        gravity = rng.standard_normal(6)
        gravity_center = rng.standard_normal(3)
        solution = rng.uniform(0.01, 0.2, (count, 6))
        return position, normal, gravity, gravity_center, solution

    @staticmethod
    def tensors(position, normal):
        return (
            torch.tensor(position, dtype=torch.float64, requires_grad=True),
            torch.tensor(normal, dtype=torch.float64, requires_grad=True),
        )

    @staticmethod
    def tensor_signature(device, dtype):
        tensor = mock.Mock()
        tensor.device = torch.device(device)
        tensor.dtype = dtype
        return tensor

    def test_cuda_branch_replaces_only_two_torch_islands_and_is_bitwise(self):
        position_np, normal_np, gravity, center, solution = self.inputs()
        eager_position, eager_normal = self.tensors(position_np, normal_np)
        graph_position, graph_normal = self.tensors(position_np, normal_np)
        eager = ContactQPTorch([0.1, 0.0], runtime_backend="exact_cache")
        graph = ContactQPTorch(
            [0.1, 0.0],
            runtime_backend="exact_cache",
        )
        graph._uses_exact_cuda_graph = lambda _pos, _normal: True
        stand_in = _ExactCPUStandIn()
        graph._qp_gpu_glue = stand_in

        with mock.patch.object(
            qp_module,
            "solve_qp_numpy_interface",
            side_effect=[solution.copy(), solution.copy()],
        ) as solve:
            eager_error = eager.solve(
                eager_position, eager_normal, gravity, center
            )
            graph_error = graph.solve(
                graph_position, graph_normal, gravity, center
            )

        self.assertEqual(solve.call_count, 2)
        eager_solver_args = solve.call_args_list[0].args
        graph_solver_args = solve.call_args_list[1].args
        # Grasp plus every unchanged Clarabel input is byte/value identical.
        for eager_value, graph_value in zip(
            eager_solver_args[:5], graph_solver_args[:5]
        ):
            np.testing.assert_array_equal(graph_value, eager_value)
        self.assertEqual(eager_solver_args[5], graph_solver_args[5])
        eager_kwargs = solve.call_args_list[0].kwargs
        graph_kwargs = solve.call_args_list[1].kwargs
        self.assertEqual(eager_kwargs["backend"], graph_kwargs["backend"])
        np.testing.assert_array_equal(
            eager_kwargs["G_matrix_sparse"].toarray(),
            graph_kwargs["G_matrix_sparse"].toarray(),
        )
        torch.testing.assert_close(graph_error, eager_error, rtol=0, atol=0)
        self.assertTrue(torch.equal(graph_error, eager_error))

        eager_error.square().backward()
        graph_error.square().backward()
        self.assertTrue(torch.equal(graph_position.grad, eager_position.grad))
        self.assertTrue(torch.equal(graph_normal.grad, eager_normal.grad))
        self.assertEqual(stand_in.preprocess_calls, 1)
        self.assertEqual(stand_in.residual_calls, 1)

    def test_graph_preprocess_failure_falls_back_to_exact_eager_order(self):
        position_np, normal_np, gravity, center, solution = self.inputs(2)
        eager_position, eager_normal = self.tensors(position_np, normal_np)
        graph_position, graph_normal = self.tensors(position_np, normal_np)
        eager = ContactQPTorch([0.1, 0.0])
        runtime = _MetricRuntime()
        graph = ContactQPTorch([0.1, 0.0])
        graph._uses_exact_cuda_graph = lambda _pos, _normal: True
        graph.runtime = runtime
        stand_in = _MetricExactCPUStandIn()

        def fail(*args):
            raise RuntimeError("capture failed")

        stand_in.preprocess = fail
        graph._qp_gpu_glue = stand_in
        with mock.patch.object(
            qp_module,
            "solve_qp_numpy_interface",
            side_effect=[solution.copy(), solution.copy()],
        ) as solve:
            eager_error = eager.solve(
                eager_position, eager_normal, gravity, center
            )
            graph_error = graph.solve(
                graph_position, graph_normal, gravity, center
            )
        np.testing.assert_array_equal(
            solve.call_args_list[1].args[0], solve.call_args_list[0].args[0]
        )
        self.assertTrue(torch.equal(graph_error, eager_error))
        eager_error.square().backward()
        graph_error.square().backward()
        self.assertTrue(torch.equal(graph_position.grad, eager_position.grad))
        self.assertTrue(torch.equal(graph_normal.grad, eager_normal.grad))
        self.assertEqual(stand_in.residual_calls, 0)
        self.assertEqual(runtime.counts["qp_cuda_graph_fallback_count"], 1)
        self.assertEqual(
            runtime.counts["qp_cuda_graph_preprocess_fallback_count"], 1
        )

    def test_graph_residual_failure_falls_back_to_exact_eager_order(self):
        position_np, normal_np, gravity, center, solution = self.inputs(2)
        eager_position, eager_normal = self.tensors(position_np, normal_np)
        graph_position, graph_normal = self.tensors(position_np, normal_np)
        eager = ContactQPTorch([0.1, 0.0])
        runtime = _MetricRuntime()
        graph = ContactQPTorch([0.1, 0.0])
        graph._uses_exact_cuda_graph = lambda _pos, _normal: True
        graph.runtime = runtime
        stand_in = _MetricExactCPUStandIn()

        def fail(*args):
            raise RuntimeError("replay failed")

        stand_in.residual = fail
        graph._qp_gpu_glue = stand_in
        with mock.patch.object(
            qp_module,
            "solve_qp_numpy_interface",
            side_effect=[solution.copy(), solution.copy()],
        ) as solve:
            eager_error = eager.solve(
                eager_position, eager_normal, gravity, center
            )
            graph_error = graph.solve(
                graph_position, graph_normal, gravity, center
            )
        np.testing.assert_array_equal(
            solve.call_args_list[1].args[0], solve.call_args_list[0].args[0]
        )
        self.assertTrue(torch.equal(graph_error, eager_error))
        eager_error.square().backward()
        graph_error.square().backward()
        self.assertTrue(torch.equal(graph_position.grad, eager_position.grad))
        self.assertTrue(torch.equal(graph_normal.grad, eager_normal.grad))
        self.assertEqual(runtime.counts["qp_cuda_graph_fallback_count"], 1)
        self.assertEqual(
            runtime.counts["qp_cuda_graph_residual_fallback_count"], 1
        )

    def test_async_preprocess_failure_at_d2h_sync_falls_back_to_eager(self):
        position_np, normal_np, gravity, center, solution = self.inputs(2)
        eager_position, eager_normal = self.tensors(position_np, normal_np)
        graph_position, graph_normal = self.tensors(position_np, normal_np)
        eager = ContactQPTorch([0.1, 0.0])
        runtime = _MetricRuntime()
        graph = ContactQPTorch([0.1, 0.0])
        graph._uses_exact_cuda_graph = lambda _pos, _normal: True
        graph.runtime = runtime
        stand_in = _MetricExactCPUStandIn()

        class DeferredFailure:
            def detach(self):
                return self

            def cpu(self):
                raise RuntimeError("asynchronous replay failure")

        stand_in.preprocess = lambda *args: DeferredFailure()
        graph._qp_gpu_glue = stand_in
        with mock.patch.object(
            qp_module,
            "solve_qp_numpy_interface",
            side_effect=[solution.copy(), solution.copy()],
        ) as solve:
            eager_error = eager.solve(
                eager_position, eager_normal, gravity, center
            )
            graph_error = graph.solve(
                graph_position, graph_normal, gravity, center
            )
        np.testing.assert_array_equal(
            solve.call_args_list[1].args[0], solve.call_args_list[0].args[0]
        )
        self.assertTrue(torch.equal(graph_error, eager_error))
        eager_error.square().backward()
        graph_error.square().backward()
        self.assertTrue(torch.equal(graph_position.grad, eager_position.grad))
        self.assertTrue(torch.equal(graph_normal.grad, eager_normal.grad))
        self.assertEqual(runtime.counts["qp_cuda_graph_fallback_count"], 1)
        self.assertEqual(
            runtime.counts["qp_cuda_graph_preprocess_sync_fallback_count"], 1
        )

    def test_cpu_fp64_input_keeps_eager_path(self):
        contact_qp = ContactQPTorch([0.1, 0.0])
        cpu_fp64_position = self.tensor_signature("cpu", torch.float64)
        cpu_fp64_normal = self.tensor_signature("cpu", torch.float64)
        self.assertFalse(
            contact_qp._uses_exact_cuda_graph(
                cpu_fp64_position, cpu_fp64_normal
            )
        )

    def test_cuda_fp64_input_selects_graph_without_a_public_switch(self):
        contact_qp = ContactQPTorch([0.1, 0.0])
        cuda_fp64_position = self.tensor_signature("cuda:0", torch.float64)
        cuda_fp64_normal = self.tensor_signature("cuda:0", torch.float64)
        self.assertTrue(
            contact_qp._uses_exact_cuda_graph(
                cuda_fp64_position, cuda_fp64_normal
            )
        )

    def test_cuda_fp32_input_keeps_legacy_eager_path(self):
        contact_qp = ContactQPTorch([0.1, 0.0])
        cuda_fp32_position = self.tensor_signature("cuda:0", torch.float32)
        cuda_fp32_normal = self.tensor_signature("cuda:0", torch.float32)
        self.assertFalse(
            contact_qp._uses_exact_cuda_graph(
                cuda_fp32_position, cuda_fp32_normal
            )
        )

    def test_production_process_cache_is_fixed_to_all_twelve_real_counts(self):
        contact_qp = ContactQPTorch([0.1, 0.0])
        sentinel = object()
        with mock.patch.object(
            exact_graph_module,
            "get_process_exact_cuda_graph_qp_glue",
            return_value=sentinel,
        ) as factory:
            first = contact_qp._exact_cuda_graph_glue(
                torch.device("cuda:2")
            )
            second = contact_qp._exact_cuda_graph_glue(
                torch.device("cuda:2")
            )
        self.assertIs(first, sentinel)
        self.assertIs(second, sentinel)
        factory.assert_called_once_with(
            torch.device("cuda:2"), max_contact_graphs=12
        )

    def test_process_cache_metrics_are_aggregated_by_runtime(self):
        position_np, normal_np, gravity, center, solution = self.inputs(5)
        position, normal = self.tensors(position_np, normal_np)
        runtime = _MetricRuntime()
        graph = ContactQPTorch(
            [0.1, 0.0],
            runtime_backend="exact_cache",
            runtime=runtime,
        )
        graph._uses_exact_cuda_graph = lambda _pos, _normal: True
        graph._qp_gpu_glue = _MetricExactCPUStandIn()
        with mock.patch.object(
            qp_module,
            "solve_qp_numpy_interface",
            return_value=solution,
        ):
            error = graph.solve(position, normal, gravity, center)
        self.assertIsNotNone(error)
        self.assertEqual(runtime.counts["qp_cuda_graph_cache_miss_count"], 1)
        self.assertEqual(runtime.counts["qp_cuda_graph_cache_hit_count"], 1)
        self.assertEqual(runtime.counts["qp_cuda_graph_cache_eviction_count"], 1)
        self.assertEqual(runtime.timings["qp_cuda_graph_capture_seconds"], 0.25)
        self.assertEqual(
            runtime.histograms["qp_cuda_graph_cache_miss_nc"], {5: 1}
        )
        self.assertEqual(
            runtime.histograms["qp_cuda_graph_cache_entries"], {3: 2}
        )


if __name__ == "__main__":
    unittest.main()
