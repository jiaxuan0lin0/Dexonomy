#!/usr/bin/env python3
"""CPU/static tests for the persistent-pool B2 throughput gate."""

from __future__ import annotations

import unittest

from tools.accel_lab import grasp_nc16_hybrid_owner_throughput_gate as gate


class HybridOwnerThroughputGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inventory = gate.inventory_gate.load_homogeneous_inventory()

    def test_r1_is_strict_exactness_authority(self) -> None:
        authority = gate.authority_contract()
        self.assertTrue(authority["passed"], authority["checks"])
        self.assertTrue(all(authority["checks"].values()))
        self.assertEqual(
            authority["r1_performance"]["conservative_speedup_min_a_over_b"],
            0.9897732773521576,
        )

    def test_corrected_diagnosis_rejects_linear_b8_scaling(self) -> None:
        diagnosis = gate.corrected_r1_diagnosis()
        self.assertGreater(diagnosis["old_wall_underprediction_factor"], 2.5)
        self.assertGreater(diagnosis["fixed_pair_max_over_mean"], 1.35)
        self.assertLess(
            diagnosis["single_batch_optimistic_dynamic_speedup_ceiling"], 1.40
        )
        self.assertLess(
            diagnosis["gpu_util_percent"]["hybrid_b2"],
            diagnosis["gpu_util_percent"]["scalar_a1"],
        )

    def test_plan_is_thirty_unique_same_scene_pairs(self) -> None:
        plan = gate.throughput_plan(self.inventory)
        self.assertEqual(plan["task_count"], 30)
        self.assertEqual(plan["lane_count"], 60)
        self.assertEqual(plan["unique_scene_count"], 30)
        self.assertEqual(plan["unique_record_count"], 60)
        for task in plan["tasks"]:
            self.assertEqual(len(task["records"]), 2)
            self.assertEqual(
                len({tuple(item["scene_key"]) for item in task["records"]}), 1
            )

    def test_mode_orders_are_deterministic_distinct_permutations(self) -> None:
        orders = [gate.mode_task_order(mode) for mode in gate.MODE_ORDER]
        self.assertEqual(len(set(orders)), 3)
        for order in orders:
            self.assertEqual(sorted(order), list(range(gate.TASK_COUNT)))
        self.assertEqual(orders[0], gate.mode_task_order("scalar_a1"))

    def test_queue_summary_exposes_tail_and_requires_all_workers(self) -> None:
        reports = []
        for task in range(gate.TASK_COUNT):
            reports.append({
                "task_index": task,
                "pid": 1000 + task % gate.WORKERS,
                "service_seconds": 1.0 + task / 100.0,
                "result": {
                    "lanes": [
                        {
                            "runtime_delta": {"counts": {}},
                            "terminated": False,
                            "oom_count": 0,
                        },
                        {
                            "runtime_delta": {"counts": {}},
                            "terminated": False,
                            "oom_count": 0,
                        },
                    ]
                },
            })
        summary = gate.summarize_queue(
            "scalar_a1", 3.0, reports,
            {"errors": [], "sample_count": 1},
        )
        self.assertEqual(summary["task_count"], 30)
        self.assertEqual(summary["lane_count"], 60)
        self.assertEqual(len(summary["worker_pids"]), 15)
        self.assertGreater(summary["scheduling_and_tail_tax_seconds"], 0.0)
        self.assertTrue(summary["fast_path_contract_passed"])

    def test_performance_is_conservative_and_requires_eight_percent(self) -> None:
        def mode(wall):
            return {"wall_seconds": wall}
        result = gate.summarize_performance(mode(4.0), mode(3.5), mode(4.1))
        self.assertTrue(result["a_stable_at_10_percent"])
        self.assertAlmostEqual(result["conservative_speedup_min_a_over_b"], 4 / 3.5)
        self.assertTrue(result["profitable_at_1p08"])
        unstable = gate.summarize_performance(mode(4.0), mode(3.5), mode(5.0))
        self.assertFalse(unstable["a_stable_at_10_percent"])

    def test_static_audit_is_complete_and_cpu_only(self) -> None:
        report = gate.static_audit()
        self.assertTrue(report["passed"], report["checks"])
        self.assertTrue(all(report["checks"].values()))
        self.assertEqual(report["scope"]["cold_trace_repetitions"], 0)
        self.assertEqual(len(report["scope"]["graph_capture_phases"]), 2)
        self.assertEqual(report["immutability"]["original_templates"]["count"], 33)

    def test_launcher_is_private_mps_and_never_allocates_or_cancels(self) -> None:
        text = gate.LAUNCHER.read_text(encoding="utf-8")
        self.assertIn("nvidia-cuda-mps-control -d", text)
        self.assertIn('nvidia-cuda-mps-control <<<"quit"', text)
        self.assertIn("CUDA_VISIBLE_DEVICES=0", text)
        self.assertIn("trap cleanup EXIT", text)
        self.assertIn("trap 'exit 130' INT", text)
        self.assertIn("trap 'exit 143' TERM", text)
        self.assertIn('exit "$status"', text)
        self.assertNotIn("sbatch", text)
        self.assertNotIn("salloc", text)
        self.assertNotIn("scancel", text)


if __name__ == "__main__":
    unittest.main()
