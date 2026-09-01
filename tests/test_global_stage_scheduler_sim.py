from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO / "tools/accel_lab/global_stage_scheduler_sim.py"
SPEC = importlib.util.spec_from_file_location("global_stage_scheduler_sim", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
sim = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = sim
SPEC.loader.exec_module(sim)


class GlobalStageSchedulerSimulationTest(unittest.TestCase):
    def _calibration(self):
        def obs(ordinal, epoch, values, output):
            return sim.Observation(
                family_ordinal=ordinal,
                family_name=f"family_{ordinal}",
                internal_index=ordinal,
                epoch=epoch,
                status="completed" if epoch == 0 else "running",
                processes_per_grasp_gpu=24,
                init_workers=28,
                eval_workers=28,
                init_compute=values[0],
                init_commit_gap=values[1],
                grasp_compute=values[2],
                grasp_commit_gap=values[3],
                eval_compute=values[4],
                post_commit=values[5] if epoch == 0 else None,
                init_count=341820,
                grasp_output_count=output,
                success_count=100,
                published_delta=100,
                storage_summary_present=False,
            )

        observations = (
            obs(24, 0, (2 * 3600, 60, 3 * 3600, 120, 1 * 3600, 600), 100),
            obs(25, 0, (4 * 3600, 120, 7 * 3600, 240, 2 * 3600, 1800), 200),
            obs(24, 1, (3 * 3600, 60, 4.5 * 3600, 120, 4 * 3600, 0), 400),
        )
        return sim.calibrate_h100(observations)

    def test_timestamp_reader_skips_blank_prefix(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "stage.log"
            path.write_text("\n[2026-08-26 14:08:09] stage\n", encoding="utf-8")
            self.assertEqual(sim._first_log_timestamp(path), 1787724489.0)

    def test_calibration_hits_both_nc_anchors(self):
        calibration = self._calibration()
        nc3 = calibration.predict_components(3)
        nc15 = calibration.predict_components(15)
        self.assertAlmostEqual(nc3["init_compute"], 2 * 3600)
        self.assertAlmostEqual(nc15["init_compute"], 4 * 3600)
        self.assertAlmostEqual(nc3["grasp_compute"], 3 * 3600)
        self.assertAlmostEqual(nc15["grasp_compute"], 7 * 3600)
        self.assertEqual(calibration.epoch1_output_scale, 4.0)

    def test_global_schedule_keeps_all_33x10_dependencies(self):
        calibration = self._calibration()
        families = sim.project_families(
            calibration, cpu_growth_scale=4.0, grow_gpu_after_epoch0=True
        )
        capacity = sim.Capacity(2, 60.0, 2, 10.8, 18.0)
        fixed = sim.plan_fixed_lanes(families, capacity)
        queued = sim.plan_global_queue(families, capacity)
        self.assertEqual(len(fixed.intervals), 33 * 10 * 2)
        self.assertEqual(len(queued.intervals), 33 * 10 * 2)
        self.assertLessEqual(queued.peak_gpu_tokens, 2)
        self.assertLessEqual(queued.peak_cpu_cores, 60.0)
        self.assertGreater(fixed.makespan_seconds, queued.makespan_seconds)

    def test_sixty_cpu_limits_six_gpu_admission(self):
        calibration = self._calibration()
        families = sim.project_families(
            calibration, cpu_growth_scale=4.0, grow_gpu_after_epoch0=True
        )
        capacity = sim.Capacity(6, 60.0, 3, 10.8, 18.0)
        queued = sim.plan_global_queue(families, capacity)
        self.assertLessEqual(queued.peak_cpu_cores, 60.0)
        # Six p40-equivalent GPU stages would request 64.8 effective cores.
        self.assertLess(queued.peak_gpu_tokens, 6)

    def test_trace_extractor_reads_only_expected_direct_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "campaign"
            family = root / "families/00_fixture"
            epoch = family / "epochs/epoch_00"
            (family / ".whole-family-shard.json").parent.mkdir(parents=True)
            (family / ".whole-family-shard.json").write_text(
                json.dumps(
                    {
                        "families": [
                            {
                                "selected": True,
                                "ordinal": 0,
                                "internal_index": 10,
                                "name": "1_Large_Diameter",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (family / ".epoch-pipeline.json").write_text(
                json.dumps(
                    {
                        "execution": {
                            "processes_per_grasp_gpu": 24,
                            "init_workers": 28,
                            "eval_workers": 28,
                        }
                    }
                ),
                encoding="utf-8",
            )

            def write_json(relative, value):
                path = epoch / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value), encoding="utf-8")

            def write_log(relative, stamp):
                path = epoch / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"\n[{stamp}] fixture\n", encoding="utf-8")

            start = "2026-08-26 10:00:00"
            write_log("orchestrator_logs/init_10.log", start)
            write_json("stage_markers/init/template_10.json", {"completed_at": 1787709700})
            write_log("orchestrator_logs/grasp_barrier.log", "2026-08-26 10:02:00")
            write_json(
                "grasp_data/wave_000000/.grasp-complete.json",
                {"completed_at": 1787709900, "output_count": 7},
            )
            write_log("orchestrator_logs/eval_barrier.log", "2026-08-26 10:06:00")
            write_json(
                "grasp_data/wave_000000/.eval-complete.json",
                {"completed_at": 1787710100},
            )
            write_json(
                "checkpoint.json",
                {
                    "status": "completed",
                    "completed_at": 1787710200,
                    "counts": {
                        "init": 10,
                        "success": 5,
                        "published_templates_delta": 5,
                    },
                },
            )
            rows = sim.extract_observations(root)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].grasp_output_count, 7)
            self.assertTrue(rows[0].complete_components())


if __name__ == "__main__":
    unittest.main()
