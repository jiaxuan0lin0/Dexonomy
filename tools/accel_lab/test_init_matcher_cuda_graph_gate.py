#!/usr/bin/env python3
"""CPU-only contract tests for init_matcher_cuda_graph_gate."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from tools.accel_lab import init_matcher_cuda_graph_gate as gate
from tools.accel_lab.init_matcher_cuda_graph_static import (
    CaptureHealthOnlyBypassAdam,
)
from tools.accel_lab.init_filter_lazy_index_gate import _cpu_smoke as lazy_cpu_smoke


class InitMatcherGraphContractTest(unittest.TestCase):
    def test_bitwise_gate_supports_zero_dimensional_tensors(self) -> None:
        positive_zero = torch.tensor(0.0)
        self.assertTrue(gate.bitwise_equal(positive_zero, positive_zero.clone()))
        self.assertFalse(gate.bitwise_equal(positive_zero, torch.tensor(-0.0)))

    def test_adam_subclass_inherits_numerical_step(self) -> None:
        self.assertIs(CaptureHealthOnlyBypassAdam.step, torch.optim.Adam.step)
        self.assertIsNot(
            CaptureHealthOnlyBypassAdam._cuda_graph_capture_health_check,
            torch.optim.Adam._cuda_graph_capture_health_check,
        )

    def test_checkpoint_gate_is_raw_bitwise(self) -> None:
        counts = {
            "q": gate.SEMANTIC_STEPS,
            "t": gate.SEMANTIC_STEPS,
            "loss": gate.SEMANTIC_STEPS,
            "grad_q": gate.SEMANTIC_UPDATES,
            "grad_t": gate.SEMANTIC_UPDATES,
        }
        reference = {
            key: [torch.full((2,), float(index)) for index in range(count)]
            for key, count in counts.items()
        }
        candidate = {
            key: torch.stack(value, dim=0) for key, value in reference.items()
        }
        report = gate.compare_checkpoints(reference, candidate)
        self.assertTrue(report["passed"])
        self.assertEqual(set(report["highlight_steps"]), {"0", "1", "49", "98"})

        # +0 and -0 compare numerically equal but are not raw-byte exact.
        candidate["loss"][49] = torch.tensor(-0.0)
        reference["loss"][49] = torch.tensor(0.0)
        report = gate.compare_checkpoints(reference, candidate)
        self.assertFalse(report["passed"])
        self.assertEqual(report["first_mismatch"], {"field": "loss", "step": 49})

    def test_payload_comparison_checks_order_and_bytes(self) -> None:
        reference = [("a.npy", b"a"), ("b.npy", b"b")]
        self.assertTrue(gate.compare_payloads(reference, list(reference))["passed"])
        self.assertFalse(gate.compare_payloads(reference, list(reversed(reference)))["passed"])

    def test_cumulative_lazy_filter_contract(self) -> None:
        self.assertTrue(lazy_cpu_smoke()["passed"])
        evidence = gate.validated_lazy_filter_evidence()
        self.assertEqual(evidence["status"], "go_exact_timing")
        self.assertGreater(evidence["filter_speedup"], 1.0)
        self.assertTrue(evidence["complete_payload_raw_exact"])

    def test_output_must_be_fresh_and_lab_scoped(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="init_matcher_cuda_graph_unit_", dir=gate.LAB_ROOT
        ) as raw:
            existing = Path(raw)
            with self.assertRaisesRegex(gate.GateError, "overwrite"):
                gate.validate_output_root(existing)
        candidate = gate.LAB_ROOT / "init_matcher_cuda_graph_unit_fresh"
        if not candidate.exists():
            self.assertEqual(gate.validate_output_root(candidate), candidate.resolve())


if __name__ == "__main__":
    unittest.main()
