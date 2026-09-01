import unittest

from tools.accel_lab import grasp_lane_pipeline_model as model


class GraspLanePipelineModelTest(unittest.TestCase):
    def setUp(self) -> None:
        self.stages = (
            model.Stage("gpu_front", "gpu", 1.0),
            model.Stage("clarabel", "cpu", 3.0),
            model.Stage("gpu_tail", "gpu", 1.0),
            model.Stage("mujoco", "cpu", 2.0),
        )

    def test_one_lane_is_exact_serial_sum(self) -> None:
        result = model.simulate(
            self.stages,
            lane_count=1,
            step_count=3,
            cpu_workers=8,
            gpu_slots=1,
        )
        self.assertEqual(result.makespan_ms, 21.0)
        self.assertEqual(len(result.intervals), 12)

    def test_lanes_overlap_but_each_lane_signature_is_immutable(self) -> None:
        result = model.simulate(
            self.stages,
            lane_count=8,
            step_count=10,
            cpu_workers=8,
            gpu_slots=1,
        )
        model.validate(result, self.stages)
        self.assertLess(result.makespan_ms, 8 * 10 * 7.0)
        self.assertEqual(model._peak(result.intervals, "gpu"), 1)
        self.assertLessEqual(model._peak(result.intervals, "cpu"), 8)

    def test_resource_bound_is_minimum_of_gpu_and_cpu_capacity(self) -> None:
        rate = model.resource_bound_samples_per_second(
            self.stages,
            step_count=100,
            cpu_workers=5,
            gpu_slots=1,
        )
        # GPU: 500 steps/s, CPU: 1000 steps/s, hence 5 samples/s.
        self.assertEqual(rate, 5.0)

    def test_actual_reports_produce_two_attribution_envelopes(self) -> None:
        report = model.load_json(model.DEFAULT_BREAKDOWN)
        envelopes = model.extract_stage_envelopes(report)
        self.assertEqual(
            set(envelopes),
            {
                "optimistic_no_separate_dual_device_charge",
                "conservative_full_dual_proxy_device_charge",
            },
        )
        for stages in envelopes.values():
            self.assertGreater(sum(item.duration_ms for item in stages), 0.0)
            self.assertIn("fresh_cpu_clarabel", {item.name for item in stages})

    def test_p16_observed_throughput_is_per_gpu(self) -> None:
        report = model.load_json(model.DEFAULT_P16)
        rate = model.observed_p16_samples_per_second_per_gpu(report)
        self.assertAlmostEqual(rate, 25.71676221200914 / 4.0, places=12)

    def test_h100_p15_cpu_work_conservation_bound(self) -> None:
        report = model.load_json(model.DEFAULT_H100_P15)
        values = model.h100_p15_reference(report)
        self.assertAlmostEqual(values["samples_per_second"], 8.484930857054684)
        self.assertAlmostEqual(
            values["unchanged_cpu_work_speedup_ceiling"],
            1.0 / 0.8766584948577564,
        )

    def test_amdahl_bound_includes_non_grasp_stages(self) -> None:
        stages = {"init": 3.744, "grasp": 10.091, "eval": 2.393, "publish": 1.847}
        candidate, speedup = model.amdahl_epoch_hours(stages, 10.0)
        self.assertAlmostEqual(candidate, 8.9931, places=6)
        self.assertAlmostEqual(speedup, 18.075 / 8.9931, places=6)
        infinite_candidate, infinite_speedup = model.amdahl_epoch_hours(
            stages, float("inf")
        )
        self.assertAlmostEqual(infinite_candidate, 7.984, places=6)
        self.assertAlmostEqual(infinite_speedup, 18.075 / 7.984, places=6)


if __name__ == "__main__":
    unittest.main()
