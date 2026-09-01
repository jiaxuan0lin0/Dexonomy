import os
import unittest
from unittest import mock

import numpy as np
import torch

import dexonomy.qp.qp_batch2_exact as batch2
from dexonomy.qp.qp_batch2_exact import (
    Batch2SingleFallbackRequired,
    Batch2QPSampleOutcome,
    ExactBatch2QPGlue,
)
from dexonomy.qp.qp_single import ContactQPTorch, QPShadowMismatch


class _MetricRuntime:
    def __init__(self):
        self.counts = {}
        self.times = {}
        self.histograms = {}

    def increment(self, name, amount=1):
        self.counts[name] = self.counts.get(name, 0) + amount

    def add_time(self, name, seconds):
        self.times[name] = self.times.get(name, 0.0) + seconds

    def observe_int(self, name, value):
        values = self.histograms.setdefault(name, {})
        values[value] = values.get(value, 0) + 1

    def record_dtype(self, name, value):
        pass


class Batch2QPSampleOutcomeTest(unittest.TestCase):
    def test_none_value_and_error_are_distinct_outcomes(self):
        none_outcome = Batch2QPSampleOutcome(None)
        error = RuntimeError("solver failed")
        error_outcome = Batch2QPSampleOutcome(None, error)
        value_outcome = Batch2QPSampleOutcome(torch.tensor(1.0))

        self.assertTrue(none_outcome.solution_is_none)
        self.assertFalse(error_outcome.solution_is_none)
        self.assertIs(error_outcome.solver_error, error)
        self.assertFalse(value_outcome.solution_is_none)
        with self.assertRaisesRegex(ValueError, "both a value and an error"):
            Batch2QPSampleOutcome(torch.tensor(1.0), error)


class Batch2CpuSolverTest(unittest.TestCase):
    def setUp(self):
        self.grasp = np.zeros((2, 6, 6), dtype=np.float32)
        self.gravity = np.zeros(6, dtype=np.float32)

    @staticmethod
    def solver(backend):
        solver = ContactQPTorch(
            [0.1, 0.0], backend=backend, runtime_backend="exact_cache"
        )
        solver.set_num_contact(2)
        return solver

    def test_direct_backend_is_called_once_with_cached_sparse_constraint(self):
        solver = self.solver("clarabel_direct")
        expected = np.arange(12, dtype=np.float64)
        with mock.patch.object(
            batch2, "solve_qp_numpy_interface", return_value=expected
        ) as solve:
            actual = batch2._solve_cpu_one(solver, self.grasp, self.gravity)

        self.assertIs(actual, expected)
        solve.assert_called_once()
        self.assertEqual(solve.call_args.kwargs["backend"], "clarabel_direct")
        self.assertIs(
            solve.call_args.kwargs["G_matrix_sparse"],
            solver._direct_constraint_cache[2],
        )

    def test_stable_production_backend_uses_cached_direct_constraint(self):
        solver = self.solver("clarabel_cpu")
        expected = np.arange(12, dtype=np.float64)
        with mock.patch.object(
            batch2, "solve_qp_numpy_interface", return_value=expected
        ) as solve:
            actual = batch2._solve_cpu_one(solver, self.grasp, self.gravity)

        self.assertIs(actual, expected)
        solve.assert_called_once()
        self.assertEqual(solve.call_args.kwargs["backend"], "clarabel_cpu")
        self.assertIs(
            solve.call_args.kwargs["G_matrix_sparse"],
            solver._direct_constraint_cache[2],
        )

    def test_shadow_preserves_reference_then_direct_order(self):
        solver = self.solver("clarabel_shadow")
        expected = np.arange(12, dtype=np.float64)
        with mock.patch.object(
            batch2,
            "solve_qp_reference_numpy_interface",
            return_value=expected,
        ) as reference, mock.patch.object(
            batch2,
            "solve_qp_numpy_interface",
            return_value=expected.copy(),
        ) as solve:
            actual = batch2._solve_cpu_one(solver, self.grasp, self.gravity)

        np.testing.assert_array_equal(actual, expected)
        reference.assert_called_once()
        solve.assert_called_once()
        self.assertEqual(solve.call_args.kwargs["backend"], "clarabel_cpu")

    def test_shadow_status_and_value_mismatches_are_hard_failures(self):
        solver = self.solver("clarabel_shadow")
        expected = np.arange(12, dtype=np.float64)
        for direct in (None, expected + 1.0):
            with self.subTest(direct_is_none=direct is None):
                with mock.patch.object(
                    batch2,
                    "solve_qp_reference_numpy_interface",
                    return_value=expected,
                ), mock.patch.object(
                    batch2,
                    "solve_qp_numpy_interface",
                    return_value=direct,
                ):
                    with self.assertRaises(QPShadowMismatch):
                        batch2._solve_cpu_one(
                            solver, self.grasp, self.gravity
                        )


class ExactBatch2QPGlueSemanticsTest(unittest.TestCase):
    count = 2

    def _reset_pair_inputs(self):
        self.solvers = tuple(
            ContactQPTorch(
                [0.1, 0.0], runtime_backend="exact_cache"
            )
            for _ in range(2)
        )
        self.positions = tuple(
            torch.full(
                (self.count, 3),
                float(index + 1),
                dtype=torch.float64,
                requires_grad=True,
            )
            for index in range(2)
        )
        self.normals = tuple(
            torch.full(
                (self.count, 3),
                float(index + 3),
                dtype=torch.float64,
                requires_grad=True,
            )
            for index in range(2)
        )
        self.gravities = tuple(
            np.full(6, index, dtype=np.float32) for index in range(2)
        )
        self.centers = tuple(
            np.full(3, index, dtype=np.float32) for index in range(2)
        )

    def setUp(self):
        self._reset_pair_inputs()
        self.preprocess_calls = []
        self.residual_calls = []

        def preprocess(position, normal, center):
            self.preprocess_calls.append((position, normal, center))
            # One scalar per sample is enough for this control-flow test and
            # leaves an autograd path to each independent input.
            return position.sum(dim=(1, 2)) + normal.sum(dim=(1, 2))

        def residual(grasp, solution, e_matrix, gravity):
            self.residual_calls.append(
                (grasp, solution, e_matrix, gravity)
            )
            return torch.stack(
                [
                    grasp[index] + solution[index].sum()
                    for index in range(2)
                ]
            )

        self.glue = object.__new__(ExactBatch2QPGlue)
        self.glue.device = torch.device("cpu")
        self.glue._pid = os.getpid()
        self.glue.warmup_iterations = 1
        self.glue._cache = {}
        self.glue._pair = mock.Mock(
            return_value=(preprocess, residual)
        )
        self.validate_patch = mock.patch.object(
            ExactBatch2QPGlue,
            "_validate_pair",
            return_value=self.count,
        )
        self.validate_patch.start()
        self.addCleanup(self.validate_patch.stop)

    def solve(self):
        return self.glue.solve_pair(
            self.solvers,
            self.positions,
            self.normals,
            self.gravities,
            self.centers,
        )

    def commit_metric_case(self, valid_count, *, graph_cache_hit):
        self._reset_pair_inputs()
        runtime = _MetricRuntime()
        for solver in self.solvers:
            solver.runtime = runtime
        self.glue._cache.clear()
        if graph_cache_hit:
            self.glue._cache[self.count] = (object(), object())
        solutions = [
            np.ones(self.count * 6) if index < valid_count else None
            for index in range(2)
        ]
        if valid_count == 1:
            self.solvers[0]._graph_residual = mock.Mock(
                return_value=torch.tensor(1.0, requires_grad=True)
            )
        with mock.patch.object(
            batch2, "_solve_cpu_one", side_effect=solutions
        ):
            transaction = self.solve()
        transaction.commit()
        return runtime, transaction

    def test_both_successes_keep_solver_order_and_joint_backward(self):
        call_order = []

        def solve_one(solver, grasp, gravity):
            call_order.append(self.solvers.index(solver))
            return np.full(self.count * 6, len(call_order), dtype=np.float64)

        with mock.patch.object(batch2, "_solve_cpu_one", side_effect=solve_one):
            transaction = self.solve()
            outcomes = tuple(transaction)

        self.assertEqual(call_order, [0, 1])
        self.assertEqual(len(self.preprocess_calls), 1)
        self.assertEqual(len(self.residual_calls), 1)
        self.assertTrue(all(outcome.solver_error is None for outcome in outcomes))
        torch.autograd.backward(
            tuple(outcome.wrench_error for outcome in outcomes)
        )
        transaction.commit()
        for position, normal in zip(self.positions, self.normals):
            self.assertTrue(torch.equal(position.grad, torch.ones_like(position)))
            self.assertTrue(torch.equal(normal.grad, torch.ones_like(normal)))

    def test_none_is_per_sample_and_survivor_uses_single_residual(self):
        survivor = torch.tensor(9.0, requires_grad=True)
        self.solvers[1]._graph_residual = mock.Mock(return_value=survivor)
        with mock.patch.object(
            batch2,
            "_solve_cpu_one",
            side_effect=(None, np.ones(self.count * 6)),
        ):
            transaction = self.solve()
            outcomes = tuple(transaction)

        self.assertTrue(outcomes[0].solution_is_none)
        self.assertIs(outcomes[1].wrench_error, survivor)
        self.assertEqual(self.residual_calls, [])
        self.solvers[1]._graph_residual.assert_called_once()
        transaction.commit()

    def test_ordinary_exception_is_per_sample_and_does_not_skip_second(self):
        failure = RuntimeError("ordinary Clarabel failure")
        survivor = torch.tensor(7.0, requires_grad=True)
        self.solvers[1]._graph_residual = mock.Mock(return_value=survivor)
        call_order = []

        def solve_one(solver, grasp, gravity):
            index = self.solvers.index(solver)
            call_order.append(index)
            if index == 0:
                raise failure
            return np.ones(self.count * 6)

        with mock.patch.object(batch2, "_solve_cpu_one", side_effect=solve_one):
            transaction = self.solve()
            outcomes = tuple(transaction)

        self.assertEqual(call_order, [0, 1])
        self.assertIs(outcomes[0].solver_error, failure)
        self.assertFalse(outcomes[0].solution_is_none)
        self.assertIs(outcomes[1].wrench_error, survivor)
        transaction.commit()

    def test_shadow_mismatch_aborts_pair_before_second_solver(self):
        mismatch = QPShadowMismatch("strict mismatch")
        solve_one = mock.Mock(side_effect=mismatch)
        with mock.patch.object(batch2, "_solve_cpu_one", solve_one):
            with self.assertRaises(QPShadowMismatch):
                self.solve()
        solve_one.assert_called_once()

    def test_constraint_setup_error_requests_ordered_single_fallback(self):
        failure = RuntimeError("constraint allocation failed")
        self.solvers[0].set_num_contact = mock.Mock(side_effect=failure)
        with self.assertRaises(Batch2SingleFallbackRequired) as raised:
            self.solve()
        self.assertEqual(raised.exception.stage, "constraint_setup")
        self.assertEqual(self.preprocess_calls, [])

    def test_preprocess_failure_requests_ordered_single_fallback(self):
        self.glue._pair = mock.Mock(
            return_value=(
                mock.Mock(side_effect=RuntimeError("replay failed")),
                mock.Mock(),
            )
        )
        with self.assertRaises(Batch2SingleFallbackRequired) as raised:
            self.solve()
        self.assertEqual(raised.exception.stage, "preprocess")

    def test_residual_failure_requests_ordered_single_fallback(self):
        def preprocess(position, normal, center):
            return position.sum(dim=-1)[..., None, None].expand(-1, -1, 6, 6)

        self.glue._pair = mock.Mock(
            return_value=(
                preprocess,
                mock.Mock(side_effect=RuntimeError("residual replay failed")),
            )
        )
        with mock.patch.object(
            batch2,
            "_solve_cpu_one",
            return_value=np.ones(self.count * 6),
        ):
            with self.assertRaises(Batch2SingleFallbackRequired) as raised:
                self.solve()
        self.assertEqual(raised.exception.stage, "residual")

    def test_commit_records_two_logical_calls_and_one_physical_pair(self):
        runtime = _MetricRuntime()
        for solver in self.solvers:
            solver.runtime = runtime
        with mock.patch.object(
            batch2,
            "_solve_cpu_one",
            return_value=np.ones(self.count * 6),
        ):
            transaction = self.solve()
        torch.autograd.backward(
            tuple(outcome.wrench_error for outcome in transaction)
        )
        transaction.commit()

        self.assertEqual(runtime.counts["qp_call_count"], 2)
        self.assertEqual(runtime.histograms["qp_nc"], {self.count: 2})
        self.assertEqual(runtime.counts["qp_cuda_graph_preprocess_count"], 2)
        self.assertEqual(runtime.counts["qp_cuda_graph_residual_count"], 2)
        self.assertEqual(runtime.counts["qp_cuda_graph_cache_miss_count"], 1)
        self.assertEqual(runtime.counts["qp_cuda_graph_cache_hit_count"], 3)
        self.assertEqual(runtime.counts["qp_grasp_matrix_d2h_count"], 2)
        self.assertEqual(runtime.counts["qp_cuda_sync_count"], 2)
        self.assertEqual(runtime.counts["qp_batch2_pair_count"], 1)
        self.assertEqual(
            runtime.counts["qp_batch2_graph_preprocess_replay_count"], 1
        )
        self.assertEqual(runtime.counts["qp_batch2_grasp_matrix_d2h_count"], 1)
        self.assertEqual(runtime.counts["qp_batch2_cuda_sync_count"], 1)
        self.assertEqual(runtime.counts["qp_batch2_residual_pair_count"], 1)

    def test_logical_graph_cache_replays_follow_valid_count_on_miss(self):
        for valid_count in (0, 1, 2):
            with self.subTest(valid_count=valid_count):
                runtime, _transaction = self.commit_metric_case(
                    valid_count, graph_cache_hit=False
                )
                replay_count = 2 + valid_count
                self.assertEqual(
                    runtime.counts["qp_cuda_graph_cache_miss_count"], 1
                )
                self.assertEqual(
                    runtime.counts["qp_cuda_graph_cache_hit_count"],
                    replay_count - 1,
                )
                self.assertEqual(
                    sum(
                        runtime.histograms[
                            "qp_cuda_graph_cache_entries"
                        ].values()
                    ),
                    replay_count,
                )

    def test_logical_graph_cache_replays_follow_valid_count_on_hit(self):
        for valid_count in (0, 1, 2):
            with self.subTest(valid_count=valid_count):
                runtime, _transaction = self.commit_metric_case(
                    valid_count, graph_cache_hit=True
                )
                replay_count = 2 + valid_count
                self.assertNotIn(
                    "qp_cuda_graph_cache_miss_count", runtime.counts
                )
                self.assertEqual(
                    runtime.counts["qp_cuda_graph_cache_hit_count"],
                    replay_count,
                )
                self.assertEqual(
                    sum(
                        runtime.histograms[
                            "qp_cuda_graph_cache_entries"
                        ].values()
                    ),
                    replay_count,
                )

    def test_partial_survivor_records_single_graph_physical_cache_metrics(self):
        for cache_result in ("hit", "miss"):
            with self.subTest(cache_result=cache_result):
                self._reset_pair_inputs()
                runtime = _MetricRuntime()
                for solver in self.solvers:
                    solver.runtime = runtime

                def residual(*_args):
                    capture = self.solvers[0].runtime
                    capture.increment(
                        f"qp_cuda_graph_cache_{cache_result}_count"
                    )
                    capture.observe_int("qp_cuda_graph_cache_entries", 3)
                    if cache_result == "miss":
                        capture.observe_int(
                            "qp_cuda_graph_cache_miss_nc", self.count
                        )
                        capture.add_time(
                            "qp_cuda_graph_capture_seconds", 0.25
                        )
                    return torch.tensor(1.0, requires_grad=True)

                self.solvers[0]._graph_residual = mock.Mock(
                    side_effect=residual
                )
                with mock.patch.object(
                    batch2,
                    "_solve_cpu_one",
                    side_effect=(np.ones(self.count * 6), None),
                ):
                    transaction = self.solve()
                transaction.commit()

                prefix = "qp_batch2_partial_single_graph_"
                self.assertEqual(
                    runtime.counts[f"{prefix}cache_{cache_result}_count"], 1
                )
                self.assertEqual(
                    runtime.histograms[f"{prefix}cache_entries"], {3: 1}
                )
                if cache_result == "miss":
                    self.assertEqual(
                        runtime.histograms[f"{prefix}cache_miss_nc"],
                        {self.count: 1},
                    )
                    self.assertEqual(
                        runtime.times[f"{prefix}capture_seconds"], 0.25
                    )

    def test_partial_residual_failure_keeps_physical_cache_metrics_only(self):
        runtime = _MetricRuntime()
        for solver in self.solvers:
            solver.runtime = runtime

        def failed_residual(*_args):
            capture = self.solvers[0].runtime
            capture.increment("qp_cuda_graph_cache_miss_count")
            capture.observe_int("qp_cuda_graph_cache_miss_nc", self.count)
            capture.observe_int("qp_cuda_graph_cache_entries", 1)
            capture.add_time("qp_cuda_graph_capture_seconds", 0.75)
            raise RuntimeError("single residual replay failed")

        self.solvers[0]._graph_residual = mock.Mock(
            side_effect=failed_residual
        )
        with mock.patch.object(
            batch2,
            "_solve_cpu_one",
            side_effect=(np.ones(self.count * 6), None),
        ):
            with self.assertRaises(Batch2SingleFallbackRequired) as raised:
                self.solve()

        self.assertEqual(raised.exception.stage, "residual")
        prefix = "qp_batch2_partial_single_graph_"
        self.assertNotIn("qp_call_count", runtime.counts)
        self.assertEqual(runtime.counts[f"{prefix}cache_miss_count"], 1)
        self.assertEqual(
            runtime.histograms[f"{prefix}cache_miss_nc"], {self.count: 1}
        )
        self.assertEqual(runtime.histograms[f"{prefix}cache_entries"], {1: 1})
        self.assertEqual(runtime.times[f"{prefix}capture_seconds"], 0.75)
        self.assertEqual(runtime.counts["qp_batch2_residual_fallback_count"], 1)

    def test_deferred_rollback_discards_logical_metrics_and_solver_caches(self):
        runtime = _MetricRuntime()
        for solver in self.solvers:
            solver.runtime = runtime
        with mock.patch.object(
            batch2,
            "_solve_cpu_one",
            return_value=np.ones(self.count * 6),
        ):
            transaction = self.solve()
        for solver in self.solvers:
            solver._device_cache[("poison",)] = object()
        self.glue._cache[self.count] = (object(), object())

        transaction.metrics["pair_started"] = 10.0
        transaction.metrics["pair_solve_seconds"] = 2.0
        with mock.patch.object(batch2.time, "perf_counter", return_value=15.0):
            transaction.rollback("backward")

        self.assertNotIn("qp_call_count", runtime.counts)
        self.assertEqual(runtime.counts["qp_batch2_pair_count"], 1)
        self.assertEqual(runtime.counts["qp_batch2_graph_fallback_count"], 1)
        self.assertEqual(runtime.counts["qp_batch2_backward_fallback_count"], 1)
        self.assertEqual(runtime.times["qp_batch2_pair_seconds"], 2.0)
        self.assertEqual(
            runtime.times["qp_batch2_deferred_wasted_seconds"], 3.0
        )
        self.assertNotIn(self.count, self.glue._cache)
        self.assertTrue(
            all(("poison",) not in solver._device_cache for solver in self.solvers)
        )

    def test_partial_single_graph_physical_metrics_survive_deferred_rollback(self):
        runtime = _MetricRuntime()
        for solver in self.solvers:
            solver.runtime = runtime

        def residual(*_args):
            capture = self.solvers[0].runtime
            capture.increment("qp_cuda_graph_cache_miss_count")
            capture.observe_int("qp_cuda_graph_cache_miss_nc", self.count)
            capture.observe_int("qp_cuda_graph_cache_entries", 1)
            capture.add_time("qp_cuda_graph_capture_seconds", 0.5)
            return torch.tensor(1.0, requires_grad=True)

        self.solvers[0]._graph_residual = mock.Mock(side_effect=residual)
        with mock.patch.object(
            batch2,
            "_solve_cpu_one",
            side_effect=(np.ones(self.count * 6), None),
        ):
            transaction = self.solve()
        transaction.metrics["pair_started"] = 20.0
        transaction.metrics["pair_solve_seconds"] = 4.0
        with mock.patch.object(batch2.time, "perf_counter", return_value=27.0):
            transaction.rollback("backward")

        prefix = "qp_batch2_partial_single_graph_"
        self.assertNotIn("qp_call_count", runtime.counts)
        self.assertEqual(runtime.counts[f"{prefix}cache_miss_count"], 1)
        self.assertEqual(
            runtime.histograms[f"{prefix}cache_miss_nc"], {self.count: 1}
        )
        self.assertEqual(runtime.histograms[f"{prefix}cache_entries"], {1: 1})
        self.assertEqual(runtime.times[f"{prefix}capture_seconds"], 0.5)
        self.assertEqual(runtime.times["qp_batch2_pair_seconds"], 4.0)
        self.assertEqual(
            runtime.times["qp_batch2_deferred_wasted_seconds"], 3.0
        )


class ExactBatch2ProcessCacheTest(unittest.TestCase):
    def setUp(self):
        batch2.reset_process_exact_batch2_qp_glue_cache()
        self.addCleanup(batch2.reset_process_exact_batch2_qp_glue_cache)
        self.cuda_available = mock.patch.object(
            batch2.torch.cuda, "is_available", return_value=True
        )
        self.current_device = mock.patch.object(
            batch2.torch.cuda, "current_device", return_value=2
        )
        self.cuda_available.start()
        self.current_device.start()
        self.addCleanup(self.cuda_available.stop)
        self.addCleanup(self.current_device.stop)

    def test_factory_reuses_by_device_and_warmup_then_resets(self):
        first = batch2.get_process_exact_batch2_qp_glue(
            "cuda:2", warmup_iterations=3
        )
        same = batch2.get_process_exact_batch2_qp_glue(
            torch.device("cuda:2"), warmup_iterations=3
        )
        different = batch2.get_process_exact_batch2_qp_glue(
            "cuda:2", warmup_iterations=4
        )
        self.assertIs(first, same)
        self.assertIsNot(first, different)

        batch2.reset_process_exact_batch2_qp_glue_cache()
        after_reset = batch2.get_process_exact_batch2_qp_glue("cuda:2")
        self.assertIsNot(first, after_reset)

    def test_factory_discards_inherited_pid_owner(self):
        parent = batch2.get_process_exact_batch2_qp_glue("cuda:2")
        with mock.patch.object(
            batch2.os, "getpid", return_value=parent._pid + 1
        ):
            child = batch2.get_process_exact_batch2_qp_glue("cuda:2")
        self.assertIsNot(parent, child)
        self.assertEqual(child._pid, parent._pid + 1)


if __name__ == "__main__":
    unittest.main()
