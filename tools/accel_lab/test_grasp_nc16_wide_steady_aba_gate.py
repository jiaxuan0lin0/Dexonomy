#!/usr/bin/env python3
"""CPU/static tests for the full-100 NC16 wide steady gate."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tools.accel_lab import grasp_nc16_wide_steady_aba_gate as gate


class WideSteadyGateTests(unittest.TestCase):
    def test_coordinate_windows_are_unique_disjoint_and_real(self) -> None:
        self.assertEqual(len(gate.COORDINATES), 600)
        self.assertEqual(len(set(gate.COORDINATES)), 600)
        for width in gate.WIDTHS:
            cold = gate.lane_coordinates(width, "cold")
            steady = gate.lane_coordinates(width, "steady")
            self.assertEqual(len(cold), width)
            self.assertEqual(len(steady), width)
            self.assertEqual(len(set(cold)), width)
            self.assertEqual(len(set(steady)), width)
            self.assertFalse(set(cold) & set(steady))
            self.assertTrue(
                all(0 <= scene < 60 and 0 <= record < 10
                    for scene, record in cold + steady)
            )

    def test_wave_contract_separates_trace_from_performance(self) -> None:
        self.assertEqual(
            [item["name"] for item in gate.WAVE_DEFINITIONS],
            ["cold_trace", "steady_trace", "steady_timing"],
        )
        self.assertEqual(
            [item["trace_enabled"] for item in gate.WAVE_DEFINITIONS],
            [True, True, False],
        )
        self.assertEqual(
            [item["included_in_performance"] for item in gate.WAVE_DEFINITIONS],
            [False, False, True],
        )

    def test_conservative_statistic_uses_faster_a_and_ten_percent(self) -> None:
        stable = gate.summarize_performance(10.0, 5.0, 10.5)
        self.assertTrue(stable["a_stable_at_10_percent"])
        self.assertEqual(stable["conservative_speedup_min_a_over_b"], 2.0)
        unstable = gate.summarize_performance(10.0, 5.0, 12.0)
        self.assertFalse(unstable["a_stable_at_10_percent"])
        self.assertEqual(unstable["conservative_speedup_min_a_over_b"], 2.0)

    @staticmethod
    def _one_lane_payload() -> list[dict]:
        return [
            {
                "lane": 0,
                "iteration": step,
                "phase": phase,
                "fields": {
                    "sentinel": {
                        "kind": "numpy",
                        "dtype": "float64",
                        "shape": [1],
                        "sha256": f"{step:02x}".ljust(64, "0"),
                    }
                },
            }
            for step in range(gate.ADMM_STEPS)
            for phase in gate.TRACE_PHASES
        ]

    def test_lane_trace_is_full_100_steps_and_preserves_global_lane(self) -> None:
        payload = self._one_lane_payload()
        gate._trace_contract(payload, 1)
        with tempfile.TemporaryDirectory() as directory:
            report = gate._write_lane_trace(
                Path(directory), 17, payload, source_lane=0
            )
            self.assertEqual(report["rows"], 400)
            rows = json.loads(Path(report["path"]).read_text(encoding="utf-8"))
            self.assertEqual({row["lane"] for row in rows}, {17})
            self.assertEqual(len(rows), 400)

    def test_three_step_report_is_exact_but_not_steady_authority(self) -> None:
        report = gate.interpret_three_step_report()
        self.assertEqual([row["width"] for row in report["rows"]], [8, 16, 32, 64])
        self.assertTrue(all(row["raw_trace_a1_b_a2_exact"]
                            for row in report["rows"]))
        self.assertTrue(all(not row["a_stable_at_10_percent"]
                            for row in report["rows"]))
        b8 = report["rows"][0]
        self.assertGreater(b8["conservative_gpu_component_speedup"], 10.0)
        self.assertLess(b8["conservative_gpu_component_speedup"], 20.0)
        b32 = report["rows"][2]
        self.assertGreater(b32["conservative_object_speedup"], 1.0)
        self.assertLess(b32["conservative_object_speedup"], 1.1)

    def test_static_audit_is_cpu_only_and_complete(self) -> None:
        report = gate.static_audit()
        self.assertTrue(report["passed"], report["checks"])
        self.assertTrue(all(report["checks"].values()))
        self.assertEqual(report["scope"]["steady_speedup_formula"], "min(A1, A2) / B")
        self.assertEqual(report["immutability"]["original_templates"]["count"], 33)
        self.assertEqual(report["plans"]["b256"]["cold"]["unique_lane_count"], 256)
        self.assertEqual(report["plans"]["b256"]["steady"]["unique_lane_count"], 256)

    def test_launcher_is_one_width_private_mps_and_no_slurm_mutation(self) -> None:
        text = gate.LAUNCHER.read_text(encoding="utf-8")
        self.assertIn("nvidia-cuda-mps-control -d", text)
        self.assertIn("CUDA_VISIBLE_DEVICES=0", text)
        self.assertIn("--baseline-workers 15", text)
        self.assertIn("--cpu-solver-workers 60", text)
        self.assertNotIn("sbatch", text)
        self.assertNotIn("scancel", text)
        self.assertNotIn("salloc", text)


if __name__ == "__main__":
    unittest.main()
