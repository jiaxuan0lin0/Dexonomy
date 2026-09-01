#!/usr/bin/env python3
"""CPU/static tests for the p15 x B2 hybrid-owner certification gate."""

from __future__ import annotations

import unittest

from tools.accel_lab import grasp_nc16_hybrid_owner_aba_gate as gate


class HybridOwnerGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inventory = gate.inventory_gate.load_homogeneous_inventory()

    def test_plans_are_fifteen_disjoint_same_scene_pairs(self) -> None:
        cold = gate.hybrid_plan(self.inventory, "cold")
        steady = gate.hybrid_plan(self.inventory, "steady")
        for plan in (cold, steady):
            self.assertEqual(plan["width"], 30)
            self.assertEqual(plan["unique_lane_count"], 30)
            self.assertEqual(plan["unique_scene_count"], 15)
            self.assertEqual(len(plan["geometry_groups"]), 15)
            for group in plan["geometry_groups"]:
                self.assertEqual(len(group["lanes"]), 2)
                scenes = {
                    tuple(plan["lanes"][lane]["scene_key"])
                    for lane in group["lanes"]
                }
                self.assertEqual(len(scenes), 1)
        cold_paths = {item["logical_path"] for item in cold["lanes"]}
        steady_paths = {item["logical_path"] for item in steady["lanes"]}
        self.assertFalse(cold_paths & steady_paths)

    def test_evidence_model_prefers_p15_b2(self) -> None:
        model = gate.evidence_model()
        self.assertTrue(model["three_step_screen"]["raw_exact_all_widths"])
        self.assertFalse(model["three_step_screen"]["stable_a_bracket_any_width"])
        self.assertGreater(
            model["three_step_screen"]["rows"][0][
                "conservative_gpu_component_speedup"
            ],
            16.0,
        )
        alternatives = model["alternatives"]
        self.assertEqual(
            [(item["processes"], item["batch"]) for item in alternatives],
            [(15, 2), (8, 4), (4, 8)],
        )
        speedups = [
            item["host_linear_speedup_vs_current_p15_throughput"]
            for item in alternatives
        ]
        self.assertGreater(speedups[0], speedups[1])
        self.assertGreater(speedups[1], speedups[2])
        self.assertGreater(model["recommended"]["gpu_capacity_ceiling_speedup"], 2.0)
        self.assertLess(model["recommended"]["gpu_capacity_ceiling_speedup"], 2.2)
        self.assertLess(model["recommended"]["estimated_peak_memory_mib"], 20 * 1024)

    def test_cpu_budget_is_explicit_and_bounded(self) -> None:
        self.assertEqual(
            gate.OWNER_PROCESSES * (1 + gate.CPU_SOLVER_WORKERS_PER_OWNER),
            45,
        )
        model = gate.evidence_model()
        self.assertEqual(model["alternatives"][0]["cpu_execution_slots"], 45)
        self.assertLessEqual(
            max(item["cpu_execution_slots"] for item in model["alternatives"]),
            60,
        )

    def test_wave_and_conservative_timing_contract(self) -> None:
        self.assertEqual(
            [item["name"] for item in gate.WAVE_DEFINITIONS],
            ["cold_trace", "steady_trace", "steady_timing"],
        )
        self.assertEqual(
            [item["trace_enabled"] for item in gate.WAVE_DEFINITIONS],
            [True, True, False],
        )
        stable = gate.summarize_performance(4.0, 2.0, 4.2)
        self.assertTrue(stable["a_stable_at_10_percent"])
        self.assertEqual(stable["conservative_speedup_min_a_over_b"], 2.0)
        unstable = gate.summarize_performance(4.0, 2.0, 5.0)
        self.assertFalse(unstable["a_stable_at_10_percent"])

    def test_synthetic_hybrid_aggregate_requires_all_pids_and_graphs(self) -> None:
        reports = []
        for owner in range(gate.OWNER_PROCESSES):
            reports.append(
                {
                    "pid": 1000 + owner,
                    "barrier_index": owner,
                    "lanes": [2 * owner, 2 * owner + 1],
                    "wall_seconds": 1.0 + owner / 100.0,
                    "fast_path_contract_passed": True,
                    "fallback_count": 0,
                    "early_stop_count": 0,
                    "oom_count": 0,
                    "trace_lanes": [],
                    "owner_diagnostics_delta": {
                        "graph_capture_by_nc": {str(gate.NC): 1}
                    },
                }
            )
        summary = gate._aggregate_hybrid_wave(
            reports, trace_enabled=False,
            expected_graph_captures=gate.OWNER_PROCESSES,
        )
        self.assertTrue(summary["fast_path_contract_passed"])
        self.assertEqual(summary["owner_process_count"], 15)
        self.assertEqual(summary["lane_count"], 30)

    def test_static_audit_is_cpu_only_and_complete(self) -> None:
        report = gate.static_audit()
        self.assertTrue(report["passed"], report["checks"])
        self.assertTrue(all(report["checks"].values()))
        self.assertEqual(report["scope"]["cpu_execution_slots"], 45)
        self.assertEqual(report["scope"]["total_lanes"], 30)
        self.assertEqual(report["immutability"]["original_templates"]["count"], 33)

    def test_launcher_is_read_only_private_mps_and_fixed_topology(self) -> None:
        text = gate.LAUNCHER.read_text(encoding="utf-8")
        self.assertIn("nvidia-cuda-mps-control -d", text)
        self.assertIn('nvidia-cuda-mps-control <<<"quit"', text)
        self.assertIn("CUDA_VISIBLE_DEVICES=0", text)
        self.assertIn("--owner-processes 15", text)
        self.assertIn("--owner-batch 2", text)
        self.assertNotIn('exec "$python" "$driver"', text)
        self.assertIn('\n"$python" "$driver" run "$output_dir"', text)
        self.assertIn(
            '[[ "$mps_root" == "/tmp/dexonomy-mps-wide-lab-${expected_job_id}."*',
            text,
        )
        self.assertIn('if ! rm -rf -- "$mps_root"; then', text)
        self.assertLess(
            text.index('nvidia-cuda-mps-control <<<"quit"'),
            text.index('rm -rf -- "$mps_root"'),
        )
        self.assertIn("trap cleanup EXIT", text)
        self.assertIn("trap 'exit 130' INT", text)
        self.assertIn("trap 'exit 143' TERM", text)
        self.assertIn('exit "$status"', text)
        self.assertNotIn("sbatch", text)
        self.assertNotIn("scancel", text)
        self.assertNotIn("salloc", text)


if __name__ == "__main__":
    unittest.main()
