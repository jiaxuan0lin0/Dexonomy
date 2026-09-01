#!/usr/bin/env python3
"""CPU/static tests for init_matcher_warp_capture_probe."""

from __future__ import annotations

import ast
import inspect
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.accel_lab import init_matcher_warp_capture_probe as probe


class _FakeStream:
    def __init__(self, handle):
        self.cuda_stream = handle


class InitMatcherWarpCaptureProbeTest(unittest.TestCase):
    def test_installed_source_and_r1_r3_causal_audit(self) -> None:
        audit = probe.static_source_audit()
        self.assertTrue(audit["passed"], audit["checks"])
        self.assertTrue(audit["checks"]["r1_begin_unknown_stream"])
        self.assertTrue(audit["checks"]["r2_begin_unknown_stream"])
        self.assertTrue(audit["checks"]["r3_end_unknown_capture_stream"])
        self.assertEqual(len(audit["evidence"]["failure_reports"]), 3)

    def test_equal_handle_reuses_active_object_without_delegate(self) -> None:
        calls = []
        torch_stream = _FakeStream(123)
        active = _FakeStream(123)
        selected, route = probe.select_active_or_delegate(
            torch_stream, active, lambda value: calls.append(value)
        )
        self.assertIs(selected, active)
        self.assertEqual(route, "reused_active")
        self.assertEqual(calls, [])

    def test_different_handle_delegates_unchanged(self) -> None:
        replacement = _FakeStream(789)
        calls = []

        def delegate(value):
            calls.append(value)
            return replacement

        torch_stream = _FakeStream(123)
        selected, route = probe.select_active_or_delegate(
            torch_stream, _FakeStream(456), delegate
        )
        self.assertIs(selected, replacement)
        self.assertEqual(route, "delegated")
        self.assertEqual(calls, [torch_stream])

    def test_layer_matrix_keeps_failures_in_separate_processes(self) -> None:
        self.assertEqual(
            probe.VARIANTS_BY_LAYER,
            {
                "minimal": ("official", "duplicate_wrapper"),
                "dex_forward": ("original", "reuse_active"),
                "dex_autograd": ("reuse_active",),
                "matcher": ("reuse_active",),
            },
        )

    def test_capture_recording_is_not_counted_as_gpu_execution(self) -> None:
        contract = probe.capture_execution_contract()
        self.assertEqual(contract["warmup_gpu_executions"], 1)
        self.assertEqual(contract["capture_recording_gpu_executions"], 0)
        self.assertEqual(contract["first_replay_gpu_executions"], 1)
        self.assertEqual(probe.MINIMAL_BODY_DELTA, 2.0)
        self.assertEqual(probe.minimal_expected_value(), 4.0)
        official = probe.WARP_TORCH_TEST.read_text()
        self.assertIn("passed = (t == num_iters * 4.0).all()", official)

    def test_forward_and_autograd_clone_only_after_replay_sync(self) -> None:
        helper = inspect.getsource(probe._capture_after_warmup)
        replay = helper.index("graph.replay()")
        synchronized = helper.index("capture_torch_stream.synchronize()", replay)
        returned = helper.index("return recorded_result_refs", synchronized)
        self.assertLess(replay, synchronized)
        self.assertLess(synchronized, returned)
        for runner in (probe._run_dex_forward, probe._run_dex_autograd):
            source = inspect.getsource(runner)
            capture = source.index("_capture_after_warmup(")
            clone = source.index("item.detach().clone() for item in result_refs_after_replay")
            self.assertLess(capture, clone)

        autograd = inspect.getsource(probe._run_dex_autograd)
        self.assertIn("reference_environment, reference_points", autograd)
        self.assertIn("candidate_environment, candidate_points", autograd)
        self.assertIn("warm_body=candidate_body", autograd)
        self.assertIn("capture_body=candidate_body", autograd)
        self.assertIn("capture_on_warm_stream=True", autograd)

    def test_autograd_candidate_keeps_warm_and_capture_on_one_stream(self) -> None:
        helper = inspect.getsource(probe._capture_after_warmup)
        self.assertIn("capture_torch_stream = warm_torch_stream", helper)
        self.assertIn("capture_warp_stream = warm_warp_stream", helper)
        self.assertIn(
            'stream_policy = "same_persistent_stream_for_warmup_and_capture"',
            helper,
        )
        self.assertIn('capture_error_mode="global"', helper)
        self.assertNotIn('capture_error_mode="relaxed"', helper)

    def test_autograd_candidate_owns_first_accumulation_lifecycle(self) -> None:
        runner = inspect.getsource(probe._run_dex_autograd)
        reference_fixture = runner.index(
            "reference_environment, reference_points = _synthetic_collision_fixture"
        )
        candidate_fixture = runner.index(
            "candidate_environment, candidate_points = _synthetic_collision_fixture"
        )
        reference_backward = runner.index(
            "eager = body(reference_environment, reference_points)"
        )
        candidate_warm = runner.index("warm_body=candidate_body")
        candidate_capture = runner.index("capture_body=candidate_body")
        self.assertLess(reference_fixture, candidate_fixture)
        self.assertLess(candidate_fixture, reference_backward)
        self.assertLess(reference_backward, candidate_warm)
        self.assertLess(candidate_warm, candidate_capture)
        self.assertIn(
            'require(candidate_points.grad is None, "candidate grad existed', runner
        )
        self.assertIn('"candidate_grad_materialized": True', runner)
        self.assertIn("candidate_points.grad = None", runner)
        self.assertIn('"candidate_grad_reset_to_none_before_capture": True', runner)
        self.assertIn("after_warmup=candidate_warmup_state", runner)

    def test_matcher_consumes_graph_state_only_after_replay(self) -> None:
        from tools.accel_lab import init_matcher_cuda_graph_gate as matcher_gate

        runner = inspect.getsource(probe._run_matcher)
        captured = runner.index("_capture_matcher_on_warm_stream(")
        replayed = runner.index("candidate.replay(template, block)")
        synchronized = runner.index("candidate.synchronize()")
        cloned = runner.index("gate.clone_tensor_tree(graph_output)", synchronized)
        compared = runner.index("gate.compare_checkpoints(", cloned)
        self.assertLess(captured, replayed)
        self.assertLess(replayed, synchronized)
        self.assertLess(synchronized, cloned)
        self.assertLess(cloned, compared)

        capture_helper = inspect.getsource(probe._capture_matcher_on_warm_stream)
        self.assertNotIn("candidate.stream = torch.cuda.Stream", capture_helper)
        self.assertIn("candidate.stream.wait_stream(parent)", capture_helper)
        self.assertIn("stream=candidate.stream", capture_helper)
        self.assertIn('capture_error_mode="global"', capture_helper)
        self.assertNotIn('capture_error_mode="relaxed"', capture_helper)
        self.assertIn("reference_environment", runner)
        self.assertIn("candidate_environment", runner)

        replay_method = inspect.getsource(matcher_gate.ExactMatcherGraph.replay)
        self.assertLess(
            replay_method.index("self.graph.replay()"),
            replay_method.index("postprocess_matcher("),
        )
        capture_method = inspect.getsource(matcher_gate.ExactMatcherGraph.capture)
        self.assertNotIn("compare_checkpoints", capture_method)
        self.assertNotIn("clone_tensor_tree", capture_method)

    def test_explicit_warp_bootstrap_creates_runtime(self) -> None:
        marker = object()
        with mock.patch.object(probe.wp.context, "runtime", None):
            with mock.patch.object(probe.wp, "init") as initializer:
                initializer.side_effect = lambda: setattr(
                    probe.wp.context, "runtime", marker
                )
                result = probe.initialize_warp_runtime()
                initializer.assert_called_once_with()
                self.assertIs(probe.wp.context.runtime, marker)
        self.assertFalse(result["initialized_before"])
        self.assertTrue(result["initialized_after"])

    def test_bootstrap_precedes_validation_and_science_dispatch(self) -> None:
        source = inspect.getsource(probe.run)
        bootstrap = source.index("initialize_warp_runtime()")
        validation = source.index("validate_runtime(args)")
        science = source.index("active_stream_reuse(reuse)")
        self.assertLess(bootstrap, validation)
        self.assertLess(validation, science)

    def test_every_device_conversion_site_is_below_science_guard(self) -> None:
        tree = ast.parse(probe.PROBE_SOURCE.read_text())
        owners = set()
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for child in ast.walk(node):
                if not isinstance(child, ast.Call):
                    continue
                function = child.func
                if (
                    isinstance(function, ast.Attribute)
                    and function.attr == "device_from_torch"
                    and isinstance(function.value, ast.Name)
                    and function.value.id == "wp"
                ):
                    owners.add(node.name)
        self.assertEqual(
            owners,
            {
                "active_stream_reuse",
                "_run_minimal",
                "_synthetic_collision_fixture",
                "_run_dex_forward",
                "_run_dex_autograd",
                "_capture_matcher_on_warm_stream",
                "_run_matcher",
            },
        )
        guard_source = inspect.getsource(probe.active_stream_reuse)
        self.assertLess(
            guard_source.index("require_warp_runtime_initialized()"),
            guard_source.index("wp.device_from_torch"),
        )

    def test_output_is_fresh_and_lab_only(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix=f"{probe.PROBE_PREFIX}_unit_", dir=probe.LAB_ROOT
        ) as raw:
            with self.assertRaisesRegex(probe.ProbeError, "overwrite"):
                probe.validate_output_root(Path(raw))
        candidate = probe.LAB_ROOT / f"{probe.PROBE_PREFIX}_unit_fresh"
        if not candidate.exists():
            self.assertEqual(probe.validate_output_root(candidate), candidate.resolve())
        with self.assertRaisesRegex(probe.ProbeError, "below"):
            probe.validate_output_root(Path("/tmp/init_matcher_warp_capture_probe"))


if __name__ == "__main__":
    unittest.main()
