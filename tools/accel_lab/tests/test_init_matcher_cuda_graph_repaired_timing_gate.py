#!/usr/bin/env python3
"""CPU/static tests for the repaired matcher CUDA-graph A/B/A sidecar."""

from __future__ import annotations

import contextlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.accel_lab import init_matcher_cuda_graph_gate as inner
from tools.accel_lab.tests import init_matcher_cuda_graph_repaired_timing_gate as gate


class InitMatcherCudaGraphRepairedTimingGateTest(unittest.TestCase):
    def test_r5_evidence_and_contract_are_current(self) -> None:
        evidence = gate.validated_r5_matcher_evidence()
        self.assertTrue(all(evidence["checks"].values()), evidence["checks"])
        r1 = gate.validated_r1_failure_evidence()
        self.assertTrue(all(r1["checks"].values()), r1["checks"])
        audit = gate.repair_contract_audit()
        self.assertTrue(audit["passed"], audit)
        self.assertTrue(audit["downstream_no_backward"]["passed"])

    def test_original_33_templates_are_snapshotted(self) -> None:
        snapshot = gate.immutable_science_snapshot()
        self.assertEqual(snapshot["original_template_count"], 33)
        self.assertEqual(len(snapshot["original_templates"]), 33)
        self.assertEqual(
            snapshot["production_warp_util"]["sha256"],
            gate.sha256_file(gate.PRODUCTION_WARP_UTIL),
        )

    def test_capture_interposition_is_scoped_and_ledgered(self) -> None:
        original_capture = inner.ExactMatcherGraph.capture
        original_replay = inner.ExactMatcherGraph.replay

        class Candidate:
            checkpoints = None
            capture_seconds = None

        candidate = Candidate()

        def fake_capture(**kwargs):
            kwargs["candidate"].capture_seconds = 0.25
            return {"stream_policy": "same_persistent_stream_for_warmup_and_capture"}

        ledger = []
        replay_ledger = []
        with mock.patch.object(gate.probe, "_capture_matcher_on_warm_stream", fake_capture):
            with mock.patch.object(gate.time, "perf_counter", side_effect=(10.0, 10.5)):
                with gate.repaired_graph_capture(ledger, replay_ledger):
                    self.assertIsNot(inner.ExactMatcherGraph.capture, original_capture)
                    self.assertIsNot(inner.ExactMatcherGraph.replay, original_replay)
                    inner.ExactMatcherGraph.capture(candidate, {}, {})
        self.assertIs(inner.ExactMatcherGraph.capture, original_capture)
        self.assertIs(inner.ExactMatcherGraph.replay, original_replay)
        self.assertEqual(len(ledger), 1)
        self.assertTrue(ledger[0]["succeeded"])
        self.assertEqual(ledger[0]["purpose"], "uninstrumented_timing_graph")
        self.assertEqual(ledger[0]["graph_recording_seconds"], 0.25)
        self.assertGreaterEqual(
            ledger[0]["required_warmup_restaging_and_capture_seconds"], 0.25
        )

    def test_multiview_read_fails_with_grad_and_succeeds_under_no_grad(self) -> None:
        import torch

        base = torch.arange(4.0, requires_grad=True)
        first, _second = base.view(2, 2).unbind(0)
        with torch.no_grad():
            base.add_(1.0)
        with self.assertRaisesRegex(RuntimeError, "returns multiple views"):
            first * 2.0
        with torch.no_grad():
            result = first * 2.0
        self.assertTrue(torch.equal(result, torch.tensor([2.0, 4.0])))

    def test_replay_no_grad_is_narrow_and_method_is_restored(self) -> None:
        import inspect
        import torch

        source = inspect.getsource(gate.repaired_graph_capture)
        replay_start = source.index("def replay(")
        replay_source = source[replay_start:]
        no_grad = replay_source.index("with gate.torch.no_grad():")
        postprocess = replay_source.index("result = gate.postprocess_matcher(")
        self.assertLess(no_grad, postprocess)
        self.assertIn('"scope": "postprocess_matcher_only"', replay_source)
        self.assertIn("gate.ExactMatcherGraph.replay = original_replay", replay_source)
        self.assertNotIn("optimization_loop(", replay_source)

        class FakeCudaGraph:
            calls = 0

            def replay(self):
                self.calls += 1

        class Candidate:
            captured = True
            terminal = {"terminal": object()}
            stream = object()
            warp_stream = object()
            graph = FakeCudaGraph()
            device = "cpu"
            opt_q = object()
            opt_t = object()
            obj_scale = object()
            staged = 0

            def stage_loaded_inputs(self, tmpl_sample, obj_sample):
                self.staged += 1

        observed = []

        def fake_postprocess(**kwargs):
            observed.append(torch.is_grad_enabled())
            return {"value": torch.tensor(1.0)}

        replay_ledger = []
        with gate.repaired_graph_capture([], replay_ledger):
            with mock.patch.object(
                gate.gate.torch.cuda, "stream", return_value=contextlib.nullcontext()
            ), mock.patch.object(
                gate.gate.wp, "ScopedStream", return_value=contextlib.nullcontext()
            ), mock.patch.object(
                gate.gate, "postprocess_matcher", side_effect=fake_postprocess
            ):
                result = inner.ExactMatcherGraph.replay(Candidate(), {}, {})
        self.assertEqual(observed, [False])
        self.assertEqual(result["value"].item(), 1.0)
        self.assertEqual(replay_ledger[0]["scope"], "postprocess_matcher_only")
        self.assertFalse(replay_ledger[0]["postprocess_grad_enabled"])

    def test_amortization_reports_first_use_and_asymptote(self) -> None:
        timing = {
            "timed_scope": "matcher plus endpoint",
            "eager_bracket_wall_seconds": 10.0,
            "runs": {"graph_B": {"wall_seconds": 4.0}},
        }
        capture = {
            "graph_recording_seconds": 2.0,
            "required_warmup_restaging_and_capture_seconds": 6.0,
        }
        report = gate.amortization_report(timing, capture, horizons=(1, 10))
        self.assertEqual(report["first_task_including_graph_recording_seconds"], 6.0)
        self.assertEqual(report["first_task_including_full_required_cold_seconds"], 10.0)
        self.assertEqual(report["break_even_task_count_full_required_cold"], 1)
        self.assertEqual(report["asymptotic_speedup"], 2.5)
        self.assertEqual(
            report["horizons"]["10"]["candidate_seconds_per_task_full_required_cold"],
            4.6,
        )

    def test_strict_gate_requires_checkpoints_outputs_and_timed_aba(self) -> None:
        exact = {"passed": True}
        report = {
            "gates": {
                "all_iteration_checkpoints": exact,
                "complete_matcher_tree": exact,
                "deterministic_filter": exact,
                "serialized_complete_init": exact,
                "cumulative_lazy_endpoint": exact,
            },
            "timing": {
                "order": ["eager_A1", "graph_B", "eager_A2"],
                "uninstrumented_warm_cumulative_raw_exact": exact,
                "eager_A1_cumulative_raw_exact": exact,
                "timed_graph_cumulative_raw_exact": exact,
                "eager_A2_cumulative_raw_exact": exact,
            },
        }
        self.assertTrue(gate.strict_inner_science_gate(report)["passed"])
        report["timing"]["timed_graph_cumulative_raw_exact"] = {"passed": False}
        self.assertFalse(gate.strict_inner_science_gate(report)["passed"])

    def test_output_is_fresh_and_lab_scoped(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix=f"{gate.OUTPUT_PREFIX}_unit_", dir=gate.LAB_ROOT
        ) as raw:
            with self.assertRaisesRegex(gate.RepairedTimingError, "overwrite"):
                gate.validate_output_root(Path(raw))
        candidate = gate.LAB_ROOT / f"{gate.OUTPUT_PREFIX}_unit_fresh"
        if not candidate.exists():
            self.assertEqual(gate.validate_output_root(candidate), candidate.resolve())
        with self.assertRaisesRegex(gate.RepairedTimingError, "below"):
            gate.validate_output_root(Path("/tmp/init_matcher_cuda_graph_repaired_timing"))


if __name__ == "__main__":
    unittest.main()
