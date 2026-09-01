from pathlib import Path
import tempfile
import unittest

from tools.accel_lab import grasp_event_pipeline_gate as gate


class GraspEventPipelineGateTest(unittest.TestCase):
    def test_two_lane_mutable_owners_are_pairwise_distinct(self) -> None:
        report = gate.validate_ownership(gate.make_ownership(2))
        self.assertTrue(report["passed"])
        self.assertTrue(report["checks"]["immutable_mesh_may_be_shared"])
        for field in gate.MUTABLE_OWNER_FIELDS:
            self.assertTrue(report["checks"][f"{field}_pairwise_distinct"])

    def test_two_lane_alias_fails_closed_for_every_mutable_owner(self) -> None:
        for field in gate.MUTABLE_OWNER_FIELDS:
            with self.subTest(field=field):
                with self.assertRaisesRegex(gate.GateError, field):
                    gate.validate_ownership(
                        gate.make_ownership(2, alias_field=field)
                    )

    def test_four_lane_five_step_event_trace_is_raw_exact(self) -> None:
        scalar_states, scalar_trace = gate.run_scalar_fixture()
        event_states, event_trace, diagnostics = gate.run_event_fixture()
        self.assertTrue(
            gate.raw_fixture_equal(
                scalar_states, scalar_trace, event_states, event_trace
            )
        )
        expected = (
            gate.PIPELINE_LANES
            * gate.ADMM_STEPS
            * len(gate.RAW_BOUNDARY_FIELDS)
        )
        self.assertEqual(scalar_trace.row_count(), expected)
        self.assertEqual(event_trace.row_count(), expected)
        self.assertFalse(diagnostics["fault_used"])

    def test_every_required_raw_field_is_present_at_every_step(self) -> None:
        _, trace, _ = gate.run_event_fixture()
        rows = {
            (row["lane"], row["step"], row["phase"]): row["fields"]
            for row in trace.payload()
        }
        for lane in range(gate.PIPELINE_LANES):
            for step in range(gate.ADMM_STEPS):
                for phase, fields in gate.RAW_BOUNDARY_FIELDS.items():
                    actual = rows[(lane, step, phase)]
                    self.assertEqual(set(actual), set(fields))
                    for value in actual.values():
                        self.assertEqual(len(value["sha256"]), 64)
                        self.assertGreater(value["nbytes"], 0)

    def test_single_lane_fault_discards_partial_trace_and_retries_only_lane(self) -> None:
        scalar_states, scalar_trace = gate.run_scalar_fixture()
        states, trace, diagnostics = gate.run_event_fixture(inject_fault=True)
        self.assertTrue(
            gate.raw_fixture_equal(scalar_states, scalar_trace, states, trace)
        )
        self.assertTrue(diagnostics["fault_used"])
        self.assertTrue(diagnostics["other_lanes_unaffected"])
        self.assertEqual(diagnostics["lane_fallback_counts"], [0, 1, 0, 0])

    def test_aba_uses_faster_current_mps_bracket_and_108_threshold(self) -> None:
        passed = gate.performance_decision(
            current_mps_before_seconds=10.9,
            event_pipeline_seconds=9.9,
            current_mps_after_seconds=10.8,
            raw_exact=True,
            fast_path_exercised=True,
        )
        self.assertTrue(passed["passed"])
        self.assertGreaterEqual(passed["conservative_speedup"], 1.08)
        failed = gate.performance_decision(
            current_mps_before_seconds=10.2,
            event_pipeline_seconds=10.0,
            current_mps_after_seconds=10.3,
            raw_exact=True,
            fast_path_exercised=True,
        )
        self.assertFalse(failed["passed"])
        self.assertTrue(failed["stop_without_100_steps"])

    def test_non_exact_or_unexercised_fast_path_cannot_pass_performance(self) -> None:
        for raw_exact, exercised in ((False, True), (True, False)):
            decision = gate.performance_decision(
                current_mps_before_seconds=20,
                event_pipeline_seconds=1,
                current_mps_after_seconds=20,
                raw_exact=raw_exact,
                fast_path_exercised=exercised,
            )
            self.assertFalse(decision["passed"])

    def test_static_source_and_real_p15_cpu_work_audits_pass(self) -> None:
        report = gate.static_report()
        self.assertTrue(report["passed"])
        cpu = report["cpu_work_audit"]
        self.assertAlmostEqual(
            cpu["unchanged_cpu_work_speedup_ceiling"],
            1.0 / 0.8766584948577564,
        )
        self.assertGreater(cpu["already_cached"]["constraint_hits"], 30_000)
        self.assertEqual(cpu["already_cached"]["warp_mesh_builds"], 15)

    def test_cpu_fixture_report_passes(self) -> None:
        report, traces = gate.cpu_fixture_report()
        self.assertTrue(report["passed"])
        self.assertEqual(
            traces["scalar"], traces["event"]
        )
        self.assertEqual(
            traces["scalar"], traces["fault_recovery"]
        )

    def test_fresh_output_boundary_refuses_existing_or_non_lab_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(gate.GateError, "fresh child"):
                gate.validate_fresh_lab_root(Path(temporary) / "new")
            allowed = gate.SAFE_OUTPUT_PARENT / "unit-test-existing"
            allowed.mkdir(parents=True, exist_ok=True)
            try:
                with self.assertRaisesRegex(gate.GateError, "refusing to reuse"):
                    gate.validate_fresh_lab_root(allowed)
            finally:
                allowed.rmdir()

    def test_launcher_is_cpu_only_and_never_submits(self) -> None:
        launcher = (
            gate.REPO_ROOT
            / "tools/accel_lab/run_grasp_event_pipeline_cpu_gate.sh"
        ).read_text(encoding="utf-8")
        self.assertIn('export CUDA_VISIBLE_DEVICES=""', launcher)
        self.assertNotIn("sbatch", launcher)
        self.assertNotIn("srun", launcher)


if __name__ == "__main__":
    unittest.main()
