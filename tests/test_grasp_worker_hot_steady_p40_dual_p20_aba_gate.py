from collections import Counter
import inspect
from pathlib import Path
import tempfile
import unittest

from tools.accel_lab import (
    grasp_worker_hot_steady_p40_dual_p20_aba_gate as gate,
)


class HotSteadyP40DualP20StaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inventory = gate.base.load_real_inventory()

    def test_frozen_real_inventory_is_330_records_and_33_templates(self) -> None:
        self.assertEqual(len(self.inventory.refs), 330)
        self.assertEqual(len(self.inventory.template_names), 33)
        self.assertEqual(
            Counter(self.inventory.nc_by_path.values()),
            Counter(gate.base.OFFICIAL_NC_MIX),
        )

    def test_canonical_forty_chunks_are_exact_ordered_cover(self) -> None:
        chunks = gate._canonical_chunks(self.inventory)
        self.assertEqual(len(chunks), 40)
        self.assertEqual(Counter(map(len, chunks)), Counter({9: 10, 8: 30}))
        self.assertEqual(
            tuple(ref for chunk in chunks for ref in chunk), self.inventory.refs
        )
        self.assertEqual(
            len({ref.logical_path for chunk in chunks for ref in chunk}), 330
        )

    def test_every_mode_has_same_40_processes_tasks_and_chunks(self) -> None:
        specs = gate.mode_specs()
        self.assertEqual([spec.label for spec in specs], list(gate.MODE_ORDER))
        self.assertEqual([spec.total_workers for spec in specs], [40, 40, 40])
        for spec in specs:
            flattened = [
                ordinal
                for lane in spec.chunk_ordinals_by_lane
                for ordinal in lane
            ]
            self.assertEqual(len(flattened), 40)
            self.assertEqual(set(flattened), set(range(40)))
            self.assertEqual(sum(spec.cpu_widths), 60)
        self.assertEqual(specs[0].workers_per_lane, (40,))
        self.assertEqual(specs[1].workers_per_lane, (20, 20))
        self.assertEqual(specs[2].workers_per_lane, (40,))
        self.assertEqual(specs[1].chunk_ordinals_by_lane[0], tuple(range(0, 40, 2)))
        self.assertEqual(specs[1].chunk_ordinals_by_lane[1], tuple(range(1, 40, 2)))

    def test_plan_proves_same_work_and_real_nc_accounting(self) -> None:
        report = gate.chunk_plan_report(self.inventory)
        self.assertTrue(report["passed"])
        self.assertEqual(report["chunk_size_histogram"], {"8": 30, "9": 10})
        self.assertEqual(
            [(row["total_workers"], row["total_tasks"], row["allocated_cpus"])
             for row in report["modes"]],
            [(40, 40, 60), (40, 40, 60), (40, 40, 60)],
        )
        dual = report["modes"][1]
        self.assertEqual([lane["record_count"] for lane in dual["lanes"]], [165, 165])

    def test_runtime_delta_is_recursive_and_does_not_hide_zero_misses(self) -> None:
        before = {
            "counts": {"qp_call_count": 10, "cache_miss": 2},
            "timings_seconds": {"qp_seconds": 1.5},
            "histograms": {"nc": {"16": 2}},
            "float_stats": {"value": {"count": 2, "sum": 3.0, "min": 1.0, "max": 2.0}},
            "mesh_cache_entries": 1,
        }
        after = {
            "counts": {"qp_call_count": 20, "cache_miss": 2},
            "timings_seconds": {"qp_seconds": 2.25},
            "histograms": {"nc": {"16": 4}},
            "float_stats": {"value": {"count": 4, "sum": 7.0, "min": 1.0, "max": 2.5}},
            "mesh_cache_entries": 1,
        }
        delta = gate._runtime_delta(before, after)
        self.assertEqual(delta["counts"], {"qp_call_count": 10})
        self.assertNotIn("cache_miss", delta["counts"])
        self.assertEqual(delta["timings_seconds"], {"qp_seconds": 0.75})
        self.assertEqual(delta["histograms"], {"nc": {"16": 2}})
        self.assertEqual(delta["float_stats"]["value"]["count"], 2)

    def test_aggregate_requires_real_warm_fills_and_timed_hits(self) -> None:
        spec = gate.mode_specs()[0]
        reports = []
        sizes = [9] * 10 + [8] * 30
        for ordinal, size in enumerate(sizes):
            reports.append(
                {
                    "pid": 1000 + ordinal,
                    "gpu_id": 0,
                    "chunk_ordinal": ordinal,
                    "passed": True,
                    "timed_wall_seconds": 1.0,
                    "timed_cpu_seconds": 0.5,
                    "maximum_rss_kib": 100,
                    "warm_runtime_delta": {
                        "counts": {
                            "input_wall_logical_count": size,
                            "qp_call_count": size * 100,
                            "cache_miss": 1,
                            "wp_mesh_build_count": 1,
                            "mujoco_model_cache_miss_count": 1,
                            "qp_cuda_graph_cache_miss_count": 1,
                            "qp_batch2_graph_cache_miss_count": 1,
                        },
                        "timings_seconds": {},
                    },
                    "timed_runtime_delta": {
                        "counts": {
                            "input_wall_logical_count": size,
                            "qp_call_count": size * 100,
                            "successful_grasp_count": 101 if ordinal == 0 else 0,
                            "cache_hit": size,
                            "mujoco_model_cache_hit_count": size,
                            "qp_cuda_graph_cache_hit_count": size * 100,
                            "qp_batch2_graph_cache_hit_count": 1,
                        },
                        "timings_seconds": {},
                    },
                }
            )
        result = gate._aggregate_worker_reports(reports, spec)
        self.assertTrue(result["passed"], result["checks"])
        reports[0]["warm_runtime_delta"]["counts"].pop(
            "qp_cuda_graph_cache_miss_count"
        )
        reports[1]["warm_runtime_delta"]["counts"].pop(
            "qp_cuda_graph_cache_miss_count"
        )
        # Other workers still prove capture, so remove it from every worker.
        for report in reports[2:]:
            report["warm_runtime_delta"]["counts"].pop(
                "qp_cuda_graph_cache_miss_count"
            )
        self.assertFalse(gate._aggregate_worker_reports(reports, spec)["passed"])

    def test_performance_summary_uses_faster_a_and_strict_ten_percent_drift(self) -> None:
        reports = {
            "single_before": {"timed_wall_seconds": 20.0},
            "dual": {"timed_wall_seconds": 12.0},
            "single_after": {"timed_wall_seconds": 21.0},
        }
        result = gate.performance_summary(reports)
        self.assertTrue(result["single_bracket_drift_at_most_10_percent"])
        self.assertAlmostEqual(
            result["conservative_dual_speedup_vs_faster_single"], 20.0 / 12.0
        )
        reports["single_after"]["timed_wall_seconds"] = 22.01
        self.assertFalse(
            gate.performance_summary(reports)[
                "single_bracket_drift_at_most_10_percent"
            ]
        )

    def test_warm_and_timed_configs_are_semantically_identical(self) -> None:
        spec = gate.mode_specs()[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            warm_root = root / "warm"
            timed_root = root / "timed"
            warm = gate._make_phase_config(spec, warm_root)
            timed = gate._make_phase_config(spec, timed_root)
            self.assertEqual(
                gate._normalize_config(warm, warm_root),
                gate._normalize_config(timed, timed_root),
            )
            self.assertEqual(warm["n_worker"], 40)
            self.assertEqual(warm["op"]["grasp"]["gpus"], [0, 1])
            self.assertEqual(warm["op"]["grasp"]["process_per_gpu"], 20)
            self.assertEqual(warm["op"]["grasp"]["step"], 100)
            self.assertEqual(warm["op"]["grasp"]["qp_backend"], "clarabel_cpu")

    def test_worker_source_has_parent_barrier_after_warm_before_timed(self) -> None:
        source = inspect.getsource(gate._hot_chunk_worker)
        warm_call = source.index("make_chunk(task.warm_config)")
        barrier_put = source.index("_WORKER_WARM_READY_QUEUE.put")
        barrier_wait = source.index("_WORKER_TIMED_RELEASE_EVENT.wait")
        timed_call = source.index("task.timed_config")
        self.assertLess(warm_call, barrier_put)
        self.assertLess(barrier_put, barrier_wait)
        self.assertLess(barrier_wait, timed_call)
        for field in gate.TIMED_ZERO_MISS_FIELDS:
            self.assertIn(field, gate.TIMED_ZERO_MISS_FIELDS)

    def test_parent_starts_telemetry_only_after_all_workers_are_warm(self) -> None:
        source = inspect.getsource(gate._run_mode)
        warm_barrier = source.index("group.wait_warm_barrier()")
        sampler_start = source.index("sampler.start()")
        timed_clock = source.index("timed_start_monotonic = time.monotonic()")
        timed_release = source.index("group.timed_release_event.set()")
        self.assertLess(warm_barrier, sampler_start)
        self.assertLess(sampler_start, timed_clock)
        self.assertLess(timed_clock, timed_release)

    def test_scientific_done_endpoint_excludes_sidecar_and_pool_result_ipc(self) -> None:
        worker = inspect.getsource(gate._hot_chunk_worker)
        done_put = worker.index("_WORKER_TIMED_DONE_QUEUE.put")
        runtime_audit = worker.index("timed_after = _runtime_snapshot")
        sidecar = worker.rindex("base._write_json_fresh")
        self.assertLess(done_put, runtime_audit)
        self.assertLess(runtime_audit, sidecar)
        parent = inspect.getsource(gate._run_mode)
        endpoint = parent.index("group.wait_timed_done()")
        telemetry_finish = parent.index("raw_summary = sampler.finish()")
        pool_result = parent.index("result.get(timeout=timeout_seconds)")
        self.assertLess(endpoint, telemetry_finish)
        self.assertLess(telemetry_finish, pool_result)

    def test_nvml_report_excludes_samples_outside_timed_window(self) -> None:
        class Sampler:
            expected_uuid = "GPU-fixed"
            interval = 0.25
            samples = [
                {"monotonic_seconds": timestamp,
                 "gpu_util_percent": utilization,
                 "memory_util_percent": utilization,
                 "memory_used_mib": utilization,
                 "power_watts": utilization}
                for timestamp, utilization in (
                    (9.9, 99.0), (10.0, 10.0), (10.5, 20.0), (11.0, 30.0),
                    (11.1, 99.0)
                )
            ]

        report = gate._timed_nvml_window_report(
            Sampler(), {"sample_count": 5, "errors": []}, 10.0, 11.0
        )
        self.assertEqual(report["sample_count"], 3)
        self.assertEqual(report["gpu_util_percent"]["mean"], 20.0)
        self.assertEqual(report["gpu_util_percent"]["max"], 30.0)

    def test_static_report_passes_without_runtime_authority(self) -> None:
        report = gate.static_report()
        self.assertTrue(report["passed"])
        self.assertFalse(report["authorized_now"])
        self.assertEqual(report["allocation"]["job_id"], "62495")
        self.assertEqual(report["allocation"]["cpus"], 60)
        self.assertEqual(report["allocation"]["memory"], "500G")
        self.assertEqual(report["scientific_contract"]["admm_steps_per_record"], 100)
        self.assertFalse(report["scientific_contract"]["early_stopping"])

    def test_runtime_gate_rejects_any_other_gpu_pair_before_slurm_probe(self) -> None:
        with self.assertRaisesRegex(gate.GateError, "GPU UUID order is frozen"):
            gate._runtime_environment_gate(("GPU-a", "GPU-b"))

    def test_fresh_root_gate_refuses_existing_and_outside_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(gate.GateError, "fresh child"):
                gate.validate_fresh_lab_root(Path(directory) / "candidate")
        existing = gate.SAFE_OUTPUT_PARENT / "unit-test-existing"
        existing.mkdir(parents=True, exist_ok=False)
        try:
            with self.assertRaisesRegex(gate.GateError, "refusing to reuse"):
                gate.validate_fresh_lab_root(existing)
        finally:
            existing.rmdir()

    def test_launcher_is_exact_allocation_private_mps_trap_and_never_submits(self) -> None:
        text = gate.RUNTIME_LAUNCHER.read_text(encoding="utf-8")
        self.assertIn("readonly expected_job_id=62495", text)
        self.assertIn("GPU-b9daad50-667a-1c57-34cf-c9fe27091507", text)
        self.assertIn("GPU-72c40760-0a8c-35d5-450a-de42413b0031", text)
        self.assertIn("cpu=60", text)
        self.assertIn("mem=500G", text)
        self.assertIn("gres/gpu=2", text)
        self.assertIn("mktemp -d", text)
        self.assertIn("dexonomy-mps-dual-lab-${expected_job_id}.", text)
        self.assertIn("trap cleanup EXIT", text)
        self.assertIn("trap 'signal_exit 130' INT", text)
        self.assertIn("trap 'signal_exit 143' TERM", text)
        self.assertIn('nvidia-cuda-mps-control <<<"quit"', text)
        self.assertIn("timeout 15s nvidia-cuda-mps-control", text)
        self.assertIn('rm -rf -- "$mps_pipe"', text)
        self.assertIn("nvidia-cuda-mps-control -d", text)
        self.assertNotIn("sbatch", text)
        self.assertNotIn("srun", text)
        self.assertNotIn("exec ", text)


if __name__ == "__main__":
    unittest.main()
