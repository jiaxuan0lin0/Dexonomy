from collections import Counter
from pathlib import Path
import unittest

from tools.accel_lab import grasp_dual_h100_template_lpt_b_gate as gate


class TemplateLptBStaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.plan = gate.build_assignment_plan()

    def test_exact_disjoint_330_cover_and_165_per_card(self) -> None:
        chunks = self.plan.lane_chunks
        lane_sets = [set(position for chunk in lane for position in chunk) for lane in chunks]
        self.assertEqual([sum(map(len, lane)) for lane in chunks], [165, 165])
        self.assertFalse(lane_sets[0].intersection(lane_sets[1]))
        self.assertEqual(lane_sets[0] | lane_sets[1], set(range(330)))
        self.assertTrue(self.plan.report["checks"]["canonical_union_330"])
        self.assertTrue(self.plan.report["checks"]["no_duplicate_inputs"])

    def test_template_contract_is_16_full_per_card_plus_low_nc_5_5(self) -> None:
        self.assertEqual(self.plan.split_template.name, "16_Lateral")
        self.assertEqual(self.plan.split_template.nc, 2)
        self.assertEqual([len(lane) for lane in self.plan.lane_full_templates], [16, 16])
        self.assertTrue(self.plan.report["checks"]["split_is_exact_5_plus_5"])

    def test_each_card_has_eight_chunks_seven_20_and_one_25(self) -> None:
        for chunks in self.plan.lane_chunks:
            self.assertEqual(len(chunks), 8)
            self.assertEqual(Counter(map(len, chunks)), Counter({20: 7, 25: 1}))

    def test_static_pairability_is_328(self) -> None:
        self.assertEqual(
            self.plan.report["predicted_batch2_logical_input_count"], 328
        )
        self.assertEqual(
            [lane["pairable_logical_inputs"] for lane in self.plan.report["lanes"]],
            [164, 164],
        )

    def test_r1_reference_numbers_and_bytes_are_frozen(self) -> None:
        audit = gate.r1_reference_audit()
        self.assertTrue(audit["passed"], audit["checks"])
        self.assertAlmostEqual(audit["wall_seconds"], 39.07045846618712)
        self.assertEqual(audit["npy_snapshot"]["file_count"], 101)

    def test_launcher_is_independent_private_mps_and_never_submits(self) -> None:
        text = gate.RUNTIME_LAUNCHER.read_text(encoding="utf-8")
        self.assertIn("readonly expected_job_id=62495", text)
        self.assertIn("nvidia-cuda-mps-control -d", text)
        self.assertIn('dexonomy-mps-dual-lab-${expected_job_id}.XXXXXX', text)
        self.assertIn("grasp_dual_h100_template_lpt_b_gate.py run", text)
        self.assertNotIn("sbatch", text)
        self.assertNotIn("srun", text)
        self.assertTrue(Path(gate.RUNTIME_LAUNCHER).is_file())


if __name__ == "__main__":
    unittest.main()
