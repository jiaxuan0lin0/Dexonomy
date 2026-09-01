#!/usr/bin/env python3
"""CPU-only contracts for the InitFilter ReLUQP segmented graph gate."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from tools.accel_lab import init_filter_qp_segment_graph_gate as gate


class InitFilterQPSegmentGraphContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cpu = gate._cpu_exact_gate()

    def test_static_source_boundary_is_fail_closed(self) -> None:
        report = gate._source_audit()
        self.assertTrue(report["passed"])
        self.assertTrue(report["checks"]["host_early_stop_is_mandatory"])
        self.assertEqual(
            report["exact_graph_boundary"]["steps_per_segment"], 25
        )
        self.assertEqual(report["exact_graph_boundary"]["maximum_segments"], 40)
        self.assertIn("Not exact", report["structural_blockers"]["whole_1000_step_graph"])

    def test_official_nc7_cpu_path_is_raw_exact(self) -> None:
        self.assertTrue(self.cpu["passed"])
        self.assertEqual(self.cpu["shape"]["contacts"], 7)
        self.assertEqual(self.cpu["shape"]["nx"], 42)
        self.assertEqual(self.cpu["shape"]["nc"], 50)
        self.assertTrue(
            self.cpu["checks"]["dynamic_a_b_a_all_flags_and_results_raw_exact"]
        )
        self.assertEqual(self.cpu["dynamic_reuse_order"], ["a0", "b", "a1"])
        self.assertTrue(all(v["passed"] for v in self.cpu["variants"].values()))

    def test_cpu_gate_exercises_cache_and_multiple_checks(self) -> None:
        self.assertTrue(self.cpu["checks"]["cache_hit_exercised"])
        self.assertTrue(
            self.cpu["checks"]["multiple_convergence_checks_exercised"]
        )
        self.assertTrue(self.cpu["checks"]["same_shape_inputs_really_changed"])
        cache = self.cpu["cache"]
        self.assertEqual(cache["constraint_misses"], 1)
        self.assertEqual(cache["solver_misses"], 1)
        self.assertGreaterEqual(cache["constraint_hits"], 1)
        self.assertGreaterEqual(cache["solver_hits"], 1)

    def test_raw_comparator_rejects_signed_zero(self) -> None:
        self.assertFalse(
            gate._raw_equal(torch.tensor([0.0]), torch.tensor([-0.0]))
        )

    def test_output_is_fresh_and_lab_scoped(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="init_filter_qp_segment_graph_unit_",
            dir=gate.ALLOWED_OUTPUT_ROOT,
        ) as raw:
            with self.assertRaisesRegex(gate.GateError, "overwrite"):
                gate._validate_output(Path(raw))
        fresh = (
            gate.ALLOWED_OUTPUT_ROOT
            / "init_filter_qp_segment_graph_unit_fresh_never_create"
        )
        if not fresh.exists():
            self.assertEqual(gate._validate_output(fresh), fresh.resolve())

    def test_custom_abba_block_count_is_honored(self) -> None:
        # No CUDA work: deterministic elapsed values isolate the timing-loop
        # contract used by the NC10 long-repeat launcher.
        elapsed = [1.0, 0.5, 0.5, 1.0] * 3
        with mock.patch.object(
            gate, "_synchronized_elapsed", side_effect=elapsed
        ) as timed:
            report = gate._paired_abba_timing(
                lambda: None,
                lambda: None,
                abba_blocks=3,
            )
        self.assertEqual(timed.call_count, 12)
        self.assertEqual(report["abba_blocks"], 3)
        self.assertEqual(len(report["blocks"]), 3)
        self.assertEqual(report["median_bracket_speedup"], 2.0)
        self.assertTrue(report["passed"])


if __name__ == "__main__":
    unittest.main()
