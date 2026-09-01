import types
import sys
import unittest
import weakref
from unittest import mock

import numpy as np
import torch

import dexonomy.op.gen_grasp_admm as grasp_module
from dexonomy.qp.qp_batch2_exact import (
    Batch2QPSampleOutcome,
    Batch2SingleFallbackRequired,
)
from dexonomy.qp.qp_single import QPExactCudaGraphFailure, QPShadowMismatch


class _Runtime:
    def __init__(self):
        self.increments = {}
        self.times = {}
        self.flush_count = 0

    def increment(self, name, value=1):
        self.increments[name] = self.increments.get(name, 0) + value

    def add_time(self, name, value):
        self.times[name] = self.times.get(name, 0.0) + value

    def observe_int(self, name, value):
        pass

    def record_dtype(self, name, value):
        pass

    def flush(self):
        self.flush_count += 1


def _state(index, qpsolver=None):
    return types.SimpleNamespace(
        input_path=f"input-{index}.npy",
        runtime=_Runtime(),
        grasp_cfg=types.SimpleNamespace(
            square_res=True,
            step=2,
        ),
        cfg=types.SimpleNamespace(hand_name="sharpa"),
        qpsolver=qpsolver or mock.Mock(),
        grasp_data={
            "ext_wrench": object(),
            "ext_center": object(),
        },
        device=torch.device("cpu"),
        terminated=False,
        iteration=0,
    )


def _context(state, value):
    position = torch.full(
        (2, 3), float(value), dtype=torch.float64, requires_grad=True
    )
    normal = torch.ones_like(position, requires_grad=True)
    return grasp_module._Batch2ObjectContext(
        state=state,
        started=0.0,
        cp=position,
        tri_vert=torch.empty(0),
        tri_norm=torch.empty(0),
        projected=position,
        normal=normal,
    )


class Batch2ObjectSolveTest(unittest.TestCase):
    def setUp(self):
        self.states = (_state(0), _state(1))
        self.contexts = tuple(
            _context(state, index + 1)
            for index, state in enumerate(self.states)
        )
        self.project = mock.patch.object(
            grasp_module, "_project_batch2_object_step"
        )
        self.finish = mock.patch.object(
            grasp_module, "_finish_batch2_object_step"
        )
        self.timer = mock.patch.object(
            grasp_module, "_finish_batch2_object_timer"
        )
        self.project_mock = self.project.start()
        self.finish_mock = self.finish.start()
        self.timer_mock = self.timer.start()
        self.addCleanup(self.project.stop)
        self.addCleanup(self.finish.stop)
        self.addCleanup(self.timer.stop)

    def test_two_successes_use_joint_backward_without_cross_sample_reduction(self):
        outcomes = tuple(
            Batch2QPSampleOutcome(context.projected.sum())
            for context in self.contexts
        )
        glue = mock.Mock()
        glue.solve_pair.return_value = outcomes
        with mock.patch(
            "dexonomy.qp.qp_batch2_exact.get_process_exact_batch2_qp_glue",
            return_value=glue,
        ):
            grasp_module._solve_batch2_object_contexts(self.contexts)

        # These unit contexts arrive pre-projected, as they do from the
        # state-machine driver; the solve boundary must not query/project a
        # second time.
        self.project_mock.assert_not_called()
        self.assertEqual(self.finish_mock.call_count, 2)
        self.timer_mock.assert_not_called()
        self.assertTrue(
            all("admm_object_step_seconds" in state.runtime.times for state in self.states)
        )
        self.assertTrue(
            all(context.cp.grad is not None for context in self.contexts)
        )
        self.assertTrue(
            all(not state.terminated for state in self.states)
        )

    def test_ordinary_failure_terminates_only_its_state(self):
        failure = RuntimeError("ordinary solver failure")
        outcomes = (
            Batch2QPSampleOutcome(None, failure),
            Batch2QPSampleOutcome(self.contexts[1].projected.sum()),
        )
        glue = mock.Mock()
        glue.solve_pair.return_value = outcomes
        with mock.patch(
            "dexonomy.qp.qp_batch2_exact.get_process_exact_batch2_qp_glue",
            return_value=glue,
        ):
            grasp_module._solve_batch2_object_contexts(self.contexts)

        self.assertTrue(self.states[0].terminated)
        self.assertFalse(self.states[1].terminated)
        self.assertEqual(self.finish_mock.call_args_list, [mock.call(self.contexts[1])])
        self.timer_mock.assert_not_called()
        self.assertTrue(
            all("admm_object_step_seconds" in state.runtime.times for state in self.states)
        )

    def test_shadow_mismatch_remains_a_hard_pair_failure(self):
        glue = mock.Mock()
        glue.solve_pair.side_effect = QPShadowMismatch("strict")
        with mock.patch(
            "dexonomy.qp.qp_batch2_exact.get_process_exact_batch2_qp_glue",
            return_value=glue,
        ):
            with self.assertRaises(QPShadowMismatch):
                grasp_module._solve_batch2_object_contexts(self.contexts)
        self.finish_mock.assert_not_called()

    def test_final_exact_graph_failure_remains_a_hard_pair_failure(self):
        glue = mock.Mock()
        glue.solve_pair.side_effect = QPExactCudaGraphFailure("strict")
        with mock.patch(
            "dexonomy.qp.qp_batch2_exact.get_process_exact_batch2_qp_glue",
            return_value=glue,
        ):
            with self.assertRaises(QPExactCudaGraphFailure):
                grasp_module._solve_batch2_object_contexts(self.contexts)
        self.finish_mock.assert_not_called()

    def test_internal_graph_signal_retries_complete_samples_in_order(self):
        glue = mock.Mock()
        glue.solve_pair.side_effect = Batch2SingleFallbackRequired("preprocess")
        calls = []
        for context in self.contexts:
            context.previous_cp_o = context.cp.detach().clone()
            context.state.cp_o = context.projected

        def begin(state):
            calls.append(("begin", state.input_path))
            return _context(state, 4)

        def serial(context):
            calls.append(("complete", context.state.input_path))

        with (
            mock.patch(
                "dexonomy.qp.qp_batch2_exact.get_process_exact_batch2_qp_glue",
                return_value=glue,
            ),
            mock.patch.object(
                grasp_module, "_begin_batch2_object_step", side_effect=begin
            ),
            mock.patch.object(grasp_module, "_project_batch2_object_step"),
            mock.patch.object(
                grasp_module,
                "_solve_batch2_context_serially",
                side_effect=serial,
            ),
        ):
            grasp_module._solve_batch2_object_contexts(self.contexts)

        self.assertEqual(
            calls,
            [
                ("begin", "input-0.npy"),
                ("complete", "input-0.npy"),
                ("begin", "input-1.npy"),
                ("complete", "input-1.npy"),
            ],
        )

    def test_deferred_backward_failure_rolls_back_grad_and_cp_before_retry(self):
        for context in self.contexts:
            context.previous_cp_o = context.cp.detach().clone()
            context.state.cp_o = context.projected
            context.state.grasp_cfg.square_res = False
        previous_cp_o = tuple(
            context.previous_cp_o for context in self.contexts
        )
        old_cp_with_partial_grad = self.contexts[0].cp
        released_tensor_refs = tuple(
            weakref.ref(value)
            for context_index, context in enumerate(self.contexts)
            for name, value in (
                ("cp", context.cp),
                ("projected", context.projected),
                ("normal", context.normal),
                ("tri_vert", context.tri_vert),
                ("tri_norm", context.tri_norm),
            )
            if not (
                context_index == 0 and name in ("cp", "projected")
            )
        )
        tape_refs = []
        rollback_stages = []

        class TapeToken:
            pass

        class Transaction:
            def __init__(self, outcomes):
                self.outcomes = outcomes

            def __iter__(self):
                return iter(self.outcomes)

            def commit(self):
                raise AssertionError("failed backward must not commit")

            def rollback(self, stage):
                rollback_stages.append(stage)

        class Glue:
            def solve_pair(self, *_args):
                tokens = (TapeToken(), TapeToken())
                tape_refs.extend(weakref.ref(token) for token in tokens)
                return Transaction(
                    tuple(Batch2QPSampleOutcome(token) for token in tokens)
                )

        events = []

        def failed_backward(_losses):
            old_cp_with_partial_grad.grad = torch.ones_like(
                old_cp_with_partial_grad
            )
            raise RuntimeError("deferred graph failure")

        def begin(state):
            index = self.states.index(state)
            self.assertIsNone(sys.exc_info()[0])
            self.assertIsNone(old_cp_with_partial_grad.grad)
            self.assertTrue(tape_refs)
            self.assertTrue(all(reference() is None for reference in tape_refs))
            self.assertTrue(
                all(reference() is None for reference in released_tensor_refs)
            )
            for old_context, previous in zip(self.contexts, previous_cp_o):
                self.assertIs(old_context.state.cp_o, previous)
                self.assertIsNone(old_context.cp)
                self.assertIsNone(old_context.projected)
                self.assertIsNone(old_context.normal)
                self.assertIsNone(old_context.tri_vert)
                self.assertIsNone(old_context.tri_norm)
                self.assertIsNone(old_context.previous_cp_o)
            events.append(("begin", index))
            return _context(state, 8)

        def project(context):
            events.append(("project", self.states.index(context.state)))

        def serial(context):
            events.append(("serial", self.states.index(context.state)))

        with (
            mock.patch(
                "dexonomy.qp.qp_batch2_exact.get_process_exact_batch2_qp_glue",
                return_value=Glue(),
            ),
            mock.patch.object(
                grasp_module.torch.autograd,
                "backward",
                new=failed_backward,
            ),
            mock.patch.object(
                grasp_module, "_begin_batch2_object_step", side_effect=begin
            ),
            mock.patch.object(
                grasp_module,
                "_project_batch2_object_step",
                side_effect=project,
            ),
            mock.patch.object(
                grasp_module,
                "_solve_batch2_context_serially",
                side_effect=serial,
            ),
        ):
            grasp_module._solve_batch2_object_contexts(self.contexts)

        self.assertEqual(rollback_stages, ["backward"])
        self.assertEqual(
            events,
            [
                ("begin", 0),
                ("project", 0),
                ("serial", 0),
                ("begin", 1),
                ("project", 1),
                ("serial", 1),
            ],
        )


class Batch2DtypeStateTest(unittest.TestCase):
    def test_projection_rebinds_cp_o_to_fp64_tensor(self):
        initial = torch.zeros((2, 3), dtype=torch.float32)
        cp = torch.ones((2, 3), dtype=torch.float32, requires_grad=True)
        projected = cp.to(torch.float64) + 2.0
        normal = cp.to(torch.float64) + 3.0
        state = types.SimpleNamespace(cp_o=initial, runtime=_Runtime())
        context = grasp_module._Batch2ObjectContext(
            state=state,
            started=0.0,
            cp=cp,
            tri_vert=torch.empty(0),
            tri_norm=torch.empty(0),
            previous_cp_o=initial,
        )
        with mock.patch.object(
            grasp_module,
            "point_to_triangle_simple",
            return_value=(torch.tensor(0.0), projected, -normal),
        ):
            grasp_module._project_batch2_object_step(context)
        self.assertIs(state.cp_o, projected)
        self.assertEqual(state.cp_o.dtype, torch.float64)
        self.assertIs(context.projected, projected)

    def test_dual_update_promotes_lam_exactly_like_single_body(self):
        runtime = _Runtime()
        env = mock.Mock()
        env.transform_cpn_b2w.return_value = np.full((2, 6), 0.25)
        state = types.SimpleNamespace(
            cp_o=torch.ones((2, 3), dtype=torch.float64),
            cp_h=torch.zeros((2, 3), dtype=torch.float32),
            lam=torch.zeros((2, 3), dtype=torch.float32),
            grasp_cfg=types.SimpleNamespace(
                fix_hand_local_cp=True,
                step_hand=0,
                substep=1,
            ),
            runtime=runtime,
            sim_env=env,
            hand_cbody=["a", "b"],
            hand_cpn_b=np.zeros((2, 6)),
            sharpa_projection_plan=object(),
            prev_diff=None,
            iteration=0,
        )
        grasp_module._advance_batch2_hand_dual(state)
        self.assertEqual(state.lam.dtype, torch.float64)
        torch.testing.assert_close(
            state.lam,
            torch.full((2, 3), -0.75, dtype=torch.float64),
            rtol=0,
            atol=0,
        )
        self.assertEqual(state.iteration, 1)


class Batch2OrderedSingleReplayTest(unittest.TestCase):
    def test_shared_single_graph_buffer_is_backwarded_before_next_solve(self):
        calls = []
        outstanding = {"value": False}

        class Loss:
            def __init__(self, index):
                self.index = index

            def backward(self):
                self_outer.assertTrue(outstanding["value"])
                calls.append(("backward", self.index))
                outstanding["value"] = False

        self_outer = self
        states = []
        old_contexts = []
        fresh_contexts = {}
        for index in range(2):
            def solve(*_args, sample=index):
                if outstanding["value"]:
                    raise RuntimeError("shared graph replayed before backward")
                outstanding["value"] = True
                calls.append(("solve", sample))
                return Loss(sample)

            previous = torch.full((2, 3), float(index), dtype=torch.float32)
            state = _state(index, types.SimpleNamespace(solve=solve))
            state.grasp_cfg.square_res = False
            state.cp_o = torch.ones((2, 3), dtype=torch.float64)
            states.append(state)
            old = _context(state, index + 1)
            old.previous_cp_o = previous
            old_contexts.append(old)
            fresh_contexts[state.input_path] = _context(state, index + 3)

        def finish(context):
            calls.append(("update", states.index(context.state)))

        with (
            mock.patch.object(
                grasp_module,
                "_begin_batch2_object_step",
                side_effect=lambda state: fresh_contexts[state.input_path],
            ),
            mock.patch.object(grasp_module, "_project_batch2_object_step"),
            mock.patch.object(
                grasp_module, "_finish_batch2_object_step", side_effect=finish
            ),
            mock.patch.object(grasp_module, "_finish_batch2_object_timer"),
        ):
            grasp_module._retry_batch2_contexts_serially(tuple(old_contexts))

        self.assertEqual(
            calls,
            [
                ("solve", 0),
                ("backward", 0),
                ("update", 0),
                ("solve", 1),
                ("backward", 1),
                ("update", 1),
            ],
        )
        self.assertFalse(outstanding["value"])


class Batch2AdmmStateMachineTest(unittest.TestCase):
    def test_failed_state_stops_while_survivor_finishes_its_iterations(self):
        first, second = _state(0), _state(1)
        context_counts = []

        def begin(state):
            return types.SimpleNamespace(state=state)

        def solve(contexts):
            context_counts.append(len(contexts))
            if len(context_counts) == 1:
                first.terminated = True

        def hand_dual(state):
            state.iteration += 1

        with (
            mock.patch.object(grasp_module, "_validate_batch2_grasp_states"),
            mock.patch.object(
                grasp_module, "_begin_batch2_object_step", side_effect=begin
            ),
            mock.patch.object(grasp_module, "_project_batch2_object_step"),
            mock.patch.object(
                grasp_module, "_solve_batch2_object_contexts", side_effect=solve
            ),
            mock.patch.object(
                grasp_module, "_advance_batch2_hand_dual", side_effect=hand_dual
            ) as hand,
        ):
            grasp_module._run_batch2_admm((first, second))

        self.assertEqual(context_counts, [2, 1])
        self.assertEqual(first.iteration, 0)
        self.assertEqual(second.iteration, 2)
        self.assertEqual(hand.call_args_list, [mock.call(second), mock.call(second)])


class Batch2FailureTransactionTest(unittest.TestCase):
    def test_second_finalize_failure_keeps_order_and_invalidates_both_models(self):
        states = [
            types.SimpleNamespace(mujoco_cache_key="scene-a"),
            types.SimpleNamespace(mujoco_cache_key="scene-b"),
        ]
        committed = []

        def finalize(state):
            if state is states[1]:
                raise RuntimeError("second finalize failed")
            committed.append(state)
            return "first.npy"

        invalidated = []
        with (
            mock.patch.object(
                grasp_module,
                "_prepare_batch2_grasp_state",
                side_effect=states,
            ),
            mock.patch.object(grasp_module, "_run_batch2_admm"),
            mock.patch.object(
                grasp_module,
                "_finalize_batch2_grasp_state",
                side_effect=finalize,
            ),
            mock.patch.object(
                grasp_module,
                "_invalidate_mujoco_model_cache",
                side_effect=invalidated.append,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "second finalize"):
                grasp_module._batch2_grasp_impl(((1,), (2,)))

        self.assertEqual(committed, [states[0]])
        self.assertEqual(set(invalidated), {None, "scene-a", "scene-b"})
        self.assertIsNone(grasp_module._ACTIVE_MUJOCO_CACHE_KEY)

    def test_second_prepare_failure_invalidates_completed_and_active_models(self):
        state = types.SimpleNamespace(mujoco_cache_key="scene-a")

        def prepare(param):
            if param[0] == "second.npy":
                grasp_module._ACTIVE_MUJOCO_CACHE_KEY = "scene-b"
                raise RuntimeError("second prepare failed")
            grasp_module._ACTIVE_MUJOCO_CACHE_KEY = "scene-a"
            return state

        invalidated = []
        with (
            mock.patch.object(
                grasp_module, "_prepare_batch2_grasp_state", side_effect=prepare
            ),
            mock.patch.object(
                grasp_module,
                "_invalidate_mujoco_model_cache",
                side_effect=invalidated.append,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "second prepare"):
                grasp_module._batch2_grasp_impl(
                    (("first.npy", object()), ("second.npy", object()))
                )
        self.assertEqual(set(invalidated), {"scene-a", "scene-b"})
        self.assertIsNone(grasp_module._ACTIVE_MUJOCO_CACHE_KEY)


class Batch2ProductionWrapperTest(unittest.TestCase):
    def test_requires_strict_workers(self):
        params = (
            ("a.npy", {"strict_worker_errors": True}, 0),
            ("b.npy", {"strict_worker_errors": False}, 0),
        )
        with mock.patch.object(grasp_module, "_batch2_grasp_impl") as impl:
            with self.assertRaisesRegex(ValueError, "strict_worker_errors"):
                grasp_module._batch2_grasp(params)
        impl.assert_not_called()

    def test_records_two_logical_inputs_and_flushes_on_extended_params(self):
        runtime = _Runtime()
        params = (
            (
                "a.npy",
                {"strict_worker_errors": True},
                0,
                grasp_module._PreloadedGraspRecord("a.npy", {}, 1.0),
            ),
            (
                "b.npy",
                {"strict_worker_errors": True},
                0,
                grasp_module._PreloadedGraspRecord("b.npy", {}, 2.0),
            ),
        )
        with (
            mock.patch.object(
                grasp_module, "_batch2_grasp_impl", return_value=["a.npy", "b.npy"]
            ),
            mock.patch.object(
                grasp_module, "mesh_query_runtime", return_value=runtime
            ),
            mock.patch.object(
                grasp_module.time,
                "perf_counter",
                side_effect=(10.0, 14.0),
            ),
        ):
            result = grasp_module._batch2_grasp(params)
        self.assertEqual(result, ["a.npy", "b.npy"])
        self.assertEqual(runtime.increments["input_wall_logical_count"], 2)
        self.assertEqual(runtime.increments["qp_batch2_logical_input_count"], 2)
        self.assertIn("input_wall_seconds", runtime.times)
        self.assertIn("qp_batch2_input_wall_seconds", runtime.times)
        self.assertGreaterEqual(runtime.times["input_wall_seconds"], 3.0)
        self.assertGreaterEqual(
            runtime.times["qp_batch2_input_wall_seconds"], 3.0
        )
        self.assertEqual(
            runtime.increments["grasp_batch2_physical_pair_count"], 1
        )
        self.assertEqual(
            runtime.times["grasp_batch2_physical_pipeline_wall_seconds"],
            7.0,
        )
        self.assertEqual(runtime.flush_count, 1)


if __name__ == "__main__":
    unittest.main()
