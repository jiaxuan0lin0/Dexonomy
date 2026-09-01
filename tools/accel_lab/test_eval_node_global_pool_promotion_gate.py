from pathlib import Path
import unittest

from tools.accel_lab import eval_node_global_pool_promotion_gate as gate


class EvalNodeGlobalPoolPromotionGateTest(unittest.TestCase):
    def test_persistent_gate_uses_fastest_a_slowest_b_and_both_drift_caps(self) -> None:
        audit = gate.persistent_abba_performance_audit(
            [100.0, 105.0, 98.0, 102.0],
            [70.0, 72.0, 71.0, 69.0],
            raw_exact=True,
            error_count=0,
        )
        self.assertAlmostEqual(audit["conservative_speedup"], 98.0 / 72.0)
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["pass_order"], list(gate.PERSISTENT_PASS_ORDER))

        unstable_b = gate.persistent_abba_performance_audit(
            [100.0, 105.0, 98.0, 102.0],
            [40.0, 60.0, 41.0, 59.0],
            raw_exact=True,
            error_count=0,
        )
        self.assertFalse(unstable_b["stability_passed"])
        self.assertFalse(unstable_b["passed"])

    def test_twenty_percent_and_speedup_floors_cannot_be_relaxed(self) -> None:
        with self.assertRaisesRegex(gate.GateError, "20%"):
            gate.persistent_abba_performance_audit(
                [1.0] * 4,
                [0.5] * 4,
                raw_exact=True,
                error_count=0,
                maximum_drift=0.21,
            )
        with self.assertRaisesRegex(gate.GateError, "1.20"):
            gate.persistent_abba_performance_audit(
                [1.0] * 4,
                [0.5] * 4,
                raw_exact=True,
                error_count=0,
                minimum_speedup=1.19,
            )

    def test_dominance_is_not_a_single_run_or_candidate_drift_waiver(self) -> None:
        base = {
            "a_seconds": [100.0, 140.0],
            "b_seconds": [40.0, 42.0],
            "raw_exact": True,
            "error_count": 0,
            "schedule_no_oracle": True,
            "same_node": True,
            "baseline_io_instability_evidence": True,
        }
        two = gate.dominance_evidence_audit(
            [{**base, "bracket_id": "one"}, {**base, "bracket_id": "two"}]
        )
        self.assertFalse(two["passed"])
        self.assertEqual(two["minimum_brackets"], 3)

        three = gate.dominance_evidence_audit(
            [
                {**base, "bracket_id": "one"},
                {**base, "bracket_id": "two"},
                {**base, "bracket_id": "three"},
            ]
        )
        self.assertTrue(three["passed"])

        bad_candidate = dict(base)
        bad_candidate["b_seconds"] = [30.0, 40.0]
        failed = gate.dominance_evidence_audit(
            [
                {**base, "bracket_id": "one"},
                {**base, "bracket_id": "two"},
                {**bad_candidate, "bracket_id": "three"},
            ]
        )
        self.assertFalse(failed["passed"])
        self.assertFalse(failed["brackets"][2]["b_drift_passed"])

    def test_current_r1_r3_evidence_is_explicitly_not_promotable(self) -> None:
        r1 = gate._load_report(gate.DEFAULT_R1_REPORT)
        r3 = gate._load_report(gate.DEFAULT_R3_REPORT)
        decision = gate.historical_decision(r1, r3)
        self.assertFalse(decision["promotion_ready"])
        self.assertEqual(decision["decision"], "do_not_promote_yet")
        envelope = decision["historical_envelope"]
        self.assertAlmostEqual(
            envelope["minimum_same_run_conservative_speedup"],
            2.594745803387917,
        )
        self.assertAlmostEqual(
            envelope["maximum_same_run_conservative_speedup"],
            4.502863347950214,
        )
        self.assertAlmostEqual(
            envelope["b_cross_run_drift_fraction"], 3.1729736085861786
        )
        # The candidate's actual 30 scene-chunk tasks are stable; the 317%
        # wall drift is outside task execution (chiefly pool/import startup).
        self.assertLess(envelope["b_group_work_cross_run_drift_fraction"], 0.06)
        self.assertLess(envelope["fastest_a_over_slowest_b"], 1.0)

    def test_amdahl_quantifies_eval_and_full_epoch_gain(self) -> None:
        audit = gate.amdahl_audit(2.594745803387917)
        self.assertAlmostEqual(audit["full_epoch_speedup"], 1.091210329933846)
        self.assertAlmostEqual(
            audit["full_epoch_infinite_eval_upper_bound"], 1.1574074074074074
        )

    def test_offline_source_has_no_cluster_or_production_mutation(self) -> None:
        source = Path(gate.__file__).read_text(encoding="utf-8")
        self.assertNotIn("sbatch", source)
        self.assertNotIn("srun", source)
        self.assertNotIn("subprocess", source)
        self.assertNotIn("multiprocessing", source)
        self.assertNotIn("git ", source)
        self.assertNotIn("write_text", source)
        self.assertNotIn("write_bytes", source)


if __name__ == "__main__":
    unittest.main()
