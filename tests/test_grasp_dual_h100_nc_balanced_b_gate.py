from collections import Counter
import unittest

from tools.accel_lab import grasp_dual_h100_nc_balanced_b_gate as gate


class NcBalancedBStaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.plan = gate.build_assignment_plan()

    def test_exact_disjoint_330_cover_and_165_per_card(self) -> None:
        lanes = [
            set(position for chunk in lane for position in chunk)
            for lane in self.plan.lane_chunks
        ]
        self.assertEqual([sum(map(len, lane)) for lane in self.plan.lane_chunks], [165, 165])
        self.assertTrue(lanes[0].isdisjoint(lanes[1]))
        self.assertEqual(lanes[0] | lanes[1], set(range(330)))

    def test_nc_families_owned_once_except_nc6_five_plus_five(self) -> None:
        checks = self.plan.report["checks"]
        self.assertTrue(checks["whole_nc_families_disjoint"])
        self.assertTrue(checks["all_non_split_families_owned_once"])
        self.assertTrue(checks["nc6_exact_5_plus_5"])
        self.assertEqual(self.plan.report["split_nc"], 6)

    def test_p15_chunk_sizes_and_pairability(self) -> None:
        for lane in self.plan.lane_chunks:
            self.assertEqual(len(lane), 15)
            self.assertEqual(Counter(map(len, lane)), Counter({10: 7, 12: 7, 11: 1}))
        self.assertEqual(
            [lane["pairable_logical_inputs"] for lane in self.plan.report["lanes"]],
            [164, 164],
        )
        self.assertEqual(self.plan.report["predicted_batch2_logical_input_count"], 328)

    def test_every_chunk_has_even_nc_counts_except_one_singleton_per_card(self) -> None:
        for lane in self.plan.report["lanes"]:
            odd_chunks = [chunk for chunk in lane["chunks"] if chunk["odd_nc_counts"]]
            self.assertEqual(len(odd_chunks), 1)
            self.assertEqual(odd_chunks[0]["odd_nc_counts"], {6: 1})

    def test_static_gate_freezes_r1_and_production(self) -> None:
        report = gate.static_report()
        self.assertTrue(report["passed"])
        self.assertTrue(report["r1_reference"]["passed"])
        self.assertAlmostEqual(report["r1_reference"]["wall_seconds"], 39.07045846618712)
        self.assertTrue(report["frozen_production_passed"])

    def test_launcher_is_job_locked_private_mps_and_never_submits(self) -> None:
        text = gate.RUNTIME_LAUNCHER.read_text(encoding="utf-8")
        self.assertIn("readonly expected_job_id=62495", text)
        self.assertIn('dexonomy-mps-dual-lab-${expected_job_id}.XXXXXX', text)
        self.assertIn("nvidia-cuda-mps-control -d", text)
        self.assertIn("grasp_dual_h100_nc_balanced_b_gate.py run", text)
        self.assertNotIn("sbatch", text)
        self.assertNotIn("srun", text)


if __name__ == "__main__":
    unittest.main()
