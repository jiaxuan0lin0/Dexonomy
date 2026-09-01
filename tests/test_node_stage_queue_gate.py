from pathlib import Path
import tempfile
import unittest

from tools.accel_lab import node_stage_queue_gate as gate


class NodeStageQueueGateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.families = gate.make_family_specs(
            family_count=2,
            init_hours=3.266,
            grasp_hours=13.572,
            eval_hours=3.242,
            publish_hours=1.950,
            gpu_stage_cpu_tokens=15,
            eval_n_worker=14,
            publish_cpu_tokens=1,
        )
        self.capacity = gate.Capacity(gpu_tokens=1, cpu_tokens=60)

    def test_eval_admission_is_real_three_times_worker_count(self) -> None:
        self.assertEqual(gate.eval_cpu_tokens(14), 42)
        self.assertEqual(gate.eval_cpu_tokens(1), 1)
        self.assertEqual(gate.eval_cpu_tokens(14, debug_view=True), 1)
        self.assertEqual(self.families[0].stages[2].cpu_tokens, 42)
        schedule = gate.plan_stage_queue(self.families, self.capacity)
        gate.validate_schedule(schedule, self.families, self.capacity)
        self.assertEqual(schedule.max_gpu_tokens, 1)
        # family A eval (42) overlaps family B GPU stage (15).
        self.assertEqual(schedule.max_cpu_tokens, 57)

    def test_two_family_queue_has_expected_order_wall_and_amdahl_gain(self) -> None:
        serial = gate.plan_serial(self.families)
        queued = gate.plan_stage_queue(self.families, self.capacity)
        self.assertAlmostEqual(serial.makespan_seconds / 3600.0, 44.060, places=9)
        self.assertAlmostEqual(queued.makespan_seconds / 3600.0, 38.868, places=9)
        self.assertAlmostEqual(
            serial.makespan_seconds / queued.makespan_seconds,
            44.060 / 38.868,
            places=12,
        )
        for family in self.families:
            items = sorted(
                (item for item in queued.intervals if item.family_id == family.family_id),
                key=lambda item: item.stage_index,
            )
            self.assertEqual(tuple(item.stage.name for item in items), gate.STAGE_ORDER)
            for left, right in zip(items, items[1:]):
                self.assertGreaterEqual(right.start_seconds, left.end_seconds)

    def test_cpu_admission_blocks_eval_plus_gpu_when_budget_is_too_small(self) -> None:
        schedule = gate.plan_stage_queue(
            self.families, gate.Capacity(gpu_tokens=1, cpu_tokens=56)
        )
        for left in schedule.intervals:
            for right in schedule.intervals:
                if left.family_id == right.family_id:
                    continue
                stages = {left.stage.name, right.stage.name}
                if "eval" not in stages:
                    continue
                other = right if left.stage.name == "eval" else left
                if other.stage.gpu_tokens:
                    self.assertEqual(gate.interval_overlap_seconds(left, right), 0.0)
        self.assertLessEqual(schedule.max_cpu_tokens, 56)

    def test_stage_larger_than_node_capacity_fails_before_scheduling(self) -> None:
        with self.assertRaisesRegex(gate.GateError, "requests 42 CPU tokens"):
            gate.plan_stage_queue(
                self.families, gate.Capacity(gpu_tokens=1, cpu_tokens=41)
            )

    def test_serial_queue_and_crash_resume_outputs_are_byte_exact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            serial_root = root / "serial"
            queued_root = root / "queued"
            recovery_root = root / "recovery"
            serial = gate.plan_serial(self.families)
            queued = gate.plan_stage_queue(self.families, self.capacity)
            gate.execute_fixture(serial_root, self.families, serial)
            gate.execute_fixture(queued_root, self.families, queued)

            crash_point = "family_00:eval:after_output_before_commit"
            with self.assertRaisesRegex(gate.InjectedCrash, crash_point):
                gate.execute_fixture(
                    recovery_root,
                    self.families,
                    queued,
                    crash_point=crash_point,
                )
            incomplete, _ = gate.inspect_fixture(recovery_root, self.families)
            self.assertEqual(incomplete["family_00"], 2)
            gate.resume_fixture(recovery_root, self.families, self.capacity)

            serial_bytes = gate._tree_snapshot(serial_root / "families")
            self.assertEqual(
                gate._tree_snapshot(queued_root / "families"), serial_bytes
            )
            self.assertEqual(
                gate._tree_snapshot(recovery_root / "families"), serial_bytes
            )

    def test_resume_repairs_publish_commit_checkpoint_crash_window(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "recovery"
            queued = gate.plan_stage_queue(self.families, self.capacity)
            crash_point = "family_00:publish:after_commit_before_checkpoint"
            with self.assertRaisesRegex(gate.InjectedCrash, crash_point):
                gate.execute_fixture(
                    root,
                    self.families,
                    queued,
                    crash_point=crash_point,
                )
            completed, _ = gate.inspect_fixture(root, self.families)
            self.assertEqual(completed["family_00"], 4)
            self.assertFalse(
                (root / "families/family_00/checkpoint.json").exists()
            )
            gate.resume_fixture(root, self.families, self.capacity)
            self.assertTrue(
                (root / "families/family_00/checkpoint.json").is_file()
            )
            completed, _ = gate.inspect_fixture(root, self.families)
            self.assertEqual(completed, {"family_00": 4, "family_01": 4})

    def test_cli_refuses_existing_or_non_lab_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(gate.GateError, "refusing to reuse"):
                gate.validate_fresh_lab_root(Path(temporary))
        with self.assertRaisesRegex(gate.GateError, "must be fresh under"):
            gate.validate_fresh_lab_root(
                gate.REPO_ROOT / "output/production/do-not-touch"
            )

    def test_fresh_launcher_is_cpu_only_and_never_submits(self) -> None:
        launcher = (
            gate.REPO_ROOT
            / "tools/accel_lab/run_node_stage_queue_cpu_gate.sh"
        ).read_text(encoding="utf-8")
        self.assertIn('export CUDA_VISIBLE_DEVICES=""', launcher)
        self.assertNotIn("sbatch", launcher)
        self.assertNotIn("srun", launcher)


if __name__ == "__main__":
    unittest.main()
