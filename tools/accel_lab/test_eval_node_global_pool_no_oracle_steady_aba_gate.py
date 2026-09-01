from pathlib import Path
import unittest
import uuid

import numpy as np

from tools.accel_lab import eval_node_global_pool_no_oracle_steady_aba_gate as gate


def _result(identity: str, *, total: float = 1.0) -> dict:
    return {
        "input_relative": identity,
        "family_id": identity.split("/", 1)[0],
        "scene_path": "/immutable/scene.json",
        "success": True,
        "state_qpos": np.array([[0.0, 1.0]], dtype=np.float64),
        "control_qpos": np.array([[2.0]], dtype=np.float64),
        "trace_event_kind": ("reset_qpos", "step_sim"),
        "trace_state_qpos": np.array([[0.0], [1.0]], dtype=np.float64),
        "trace_state_qvel": np.array([[0.0], [1.0]], dtype=np.float64),
        "trace_control": np.array([[2.0], [3.0]], dtype=np.float64),
        "error": None,
        "timings": {"total_seconds": total, "model_seconds": total / 2.0},
    }


def _clone(result: dict) -> dict:
    clone = dict(result)
    for field in gate.r1.base.ARRAY_FIELDS:
        clone[field] = result[field].copy()
    clone["trace_event_kind"] = tuple(result["trace_event_kind"])
    clone["timings"] = dict(result["timings"])
    return clone


class EvalNodeGlobalPoolNoOracleSteadyAbaGateTest(unittest.TestCase):
    def test_timing_summary_reports_observer_data_only(self) -> None:
        results = [_result("family/a.npy", total=1.0), _result("family/b.npy", total=3.0)]
        summary = gate.summarize_result_timings(results)
        self.assertEqual(summary["record_count"], 2)
        self.assertEqual(summary["fields"]["total_seconds"]["sum"], 4.0)
        self.assertEqual(summary["fields"]["total_seconds"]["mean"], 2.0)
        self.assertEqual(summary["fields"]["total_seconds"]["median"], 2.0)
        self.assertEqual(summary["fields"]["total_seconds"]["p95"], 3.0)

    def test_five_pass_audit_requires_raw_exact_128_records(self) -> None:
        a0 = [_result(f"family/item-{index:03d}.npy") for index in range(128)]
        b0 = [_clone(result) for result in a0]
        a1 = [_clone(result) for result in a0]
        b1 = [_clone(result) for result in a0]
        a2 = [_clone(result) for result in a0]
        audit = gate.first_use_and_steady_audit(a0, b0, a1, b1, a2)
        self.assertTrue(audit["all_exact"])
        self.assertTrue(audit["all_comparisons_cover_128"])
        self.assertEqual(len(audit["comparisons"]), 5)

        b1[9]["trace_state_qvel"][0, 0] = -0.0
        audit = gate.first_use_and_steady_audit(a0, b0, a1, b1, a2)
        self.assertFalse(audit["all_exact"])

    def test_regime_report_separates_unmeasured_first_use_from_steady(self) -> None:
        def summary(seconds: float) -> dict:
            return {"wall_seconds": seconds}

        report = gate.regime_timing_report(
            a0_summary=summary(83.0),
            b0_summary=summary(22.0),
            a1_summary=summary(53.0),
            b1_summary=summary(20.0),
            a2_summary=summary(52.0),
        )
        self.assertFalse(report["first_use_warmup"]["included_in_performance_gate"])
        self.assertTrue(report["steady_measured"]["included_in_performance_gate"])
        self.assertAlmostEqual(report["cold_to_steady"]["a0_over_faster_steady_a"], 83 / 52)

    def test_twenty_percent_drift_cap_is_fixed_not_a_cli_option(self) -> None:
        self.assertEqual(gate.MAXIMUM_A_DRIFT, 0.20)
        parser = gate._build_parser()
        option_strings = {
            option
            for action in parser._actions
            for option in action.option_strings
        }
        self.assertNotIn("--max-a-drift", option_strings)
        unstable = gate.r1.performance_audit(
            80.0,
            20.0,
            50.0,
            minimum_speedup=1.2,
            maximum_a_drift=gate.MAXIMUM_A_DRIFT,
        )
        self.assertFalse(unstable["drift_passed"])
        self.assertFalse(unstable["passed"])

    def test_output_guard_is_fresh_and_lab_only(self) -> None:
        with self.assertRaisesRegex(gate.GateError, "must be fresh under"):
            gate.validate_fresh_run_root(gate.REPO_ROOT / "output/production/x")
        with self.assertRaisesRegex(gate.GateError, "must be a child"):
            gate.validate_fresh_run_root(gate.SAFE_OUTPUT_ROOT)
        fresh = gate.SAFE_OUTPUT_ROOT / f"unit-{uuid.uuid4().hex}"
        self.assertEqual(gate.validate_fresh_run_root(fresh), fresh.resolve())
        self.assertFalse(fresh.exists())

    def test_source_keeps_plan_pre_a0_and_no_slurm_or_git_actions(self) -> None:
        source = Path(gate.__file__).read_text(encoding="utf-8")
        self.assertIn("plan_frozen_before_a0", source)
        self.assertIn("schedule_uses_future_oracle", source)
        self.assertIn("included_in_performance_gate", source)
        self.assertNotIn("sbatch", source)
        self.assertNotIn("srun", source)
        self.assertNotIn("git ", source)
        self.assertIn('os.environ["CUDA_VISIBLE_DEVICES"] = ""', source)


if __name__ == "__main__":
    unittest.main()
