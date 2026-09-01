from collections import Counter
import inspect
from pathlib import Path
import tempfile
import unittest

from tools.accel_lab import grasp_worker_hot_steady_dual_p40_gate as gate


class DualP40HotSteadyStaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inventory = gate.base.load_real_inventory()

    def test_completed_authority_report_and_both_a_trees_are_sha_locked(self) -> None:
        report = gate.authority_report_gate()
        self.assertTrue(report["passed"])
        self.assertEqual(
            report["report_sha256"], gate.EXPECTED_AUTHORITY_REPORT_SHA256
        )
        self.assertEqual(report["a1_tree_sha256"], report["a2_tree_sha256"])
        self.assertEqual(report["a1_npy_count"], 101)
        self.assertEqual(report["a2_npy_count"], 101)
        self.assertLessEqual(report["a_drift_fraction"], 0.10)
        self.assertAlmostEqual(report["a1_wall_seconds"], 22.747511168941855)
        self.assertAlmostEqual(report["a2_wall_seconds"], 22.98111816868186)

    def test_80_chunks_are_exact_ordered_nonempty_cover(self) -> None:
        chunks = gate.canonical_chunks(self.inventory)
        self.assertEqual(len(chunks), 80)
        self.assertEqual(Counter(map(len, chunks)), Counter({5: 10, 4: 70}))
        self.assertEqual(
            tuple(ref for chunk in chunks for ref in chunk), self.inventory.refs
        )
        self.assertEqual(
            len({ref.logical_path for chunk in chunks for ref in chunk}), 330
        )

    def test_even_odd_lanes_are_40_workers_and_165_records_each(self) -> None:
        report = gate.chunk_plan_report(self.inventory)
        self.assertTrue(report["passed"])
        self.assertEqual(report["workers"], 80)
        self.assertEqual(report["workers_per_gpu"], 40)
        self.assertEqual([lane["workers"] for lane in report["lanes"]], [40, 40])
        self.assertEqual([lane["tasks"] for lane in report["lanes"]], [40, 40])
        self.assertEqual([lane["records"] for lane in report["lanes"]], [165, 165])
        self.assertEqual(
            report["lanes"][0]["chunk_ordinals"], list(range(0, 80, 2))
        )
        self.assertEqual(
            report["lanes"][1]["chunk_ordinals"], list(range(1, 80, 2))
        )

    def test_warm_and_timed_configs_are_same_exact_100_step_profile(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            warm_root = root / "warm"
            timed_root = root / "timed"
            warm = gate._make_config(warm_root)
            timed = gate._make_config(timed_root)
            self.assertEqual(
                gate._normalize_config(warm, warm_root),
                gate._normalize_config(timed, timed_root),
            )
            grasp = warm["op"]["grasp"]
            self.assertEqual(warm["n_worker"], 80)
            self.assertEqual(grasp["gpus"], [0, 1])
            self.assertEqual(grasp["process_per_gpu"], 40)
            self.assertEqual(grasp["step"], 100)
            self.assertEqual(grasp["qp_backend"], "clarabel_cpu")
            self.assertEqual(grasp["runtime_backend"], "exact_cache")

    def test_task_builder_preserves_canonical_chunks_on_two_lanes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            warm = gate._make_config(root / "warm")
            timed = gate._make_config(root / "timed")
            lanes = gate._make_tasks(warm, timed, root / "sidecars", 10)
        self.assertEqual([len(lane) for lane in lanes], [40, 40])
        self.assertEqual(
            [task.chunk_ordinal for task in lanes[0]], list(range(0, 80, 2))
        )
        self.assertEqual(
            [task.chunk_ordinal for task in lanes[1]], list(range(1, 80, 2))
        )
        self.assertEqual(
            sum(len(task.refs) for lane in lanes for task in lane), 330
        )
        self.assertTrue(all(len(task.refs) in (4, 5) for lane in lanes for task in lane))

    @staticmethod
    def _synthetic_reports(cpu_seconds: float = 5.0):
        reports = []
        sizes = [5] * 10 + [4] * 70
        for ordinal, size in enumerate(sizes):
            reports.append(
                {
                    "pid": 1000 + ordinal,
                    "gpu_id": ordinal % 2,
                    "chunk_ordinal": ordinal,
                    "record_count": size,
                    "passed": True,
                    "timed_cpu_seconds": cpu_seconds,
                    "maximum_rss_kib": 1600000,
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
        return reports

    def test_aggregate_proves_hot_cache_and_cpu_not_oversubscribed(self) -> None:
        report = gate.aggregate_worker_reports(
            self._synthetic_reports(cpu_seconds=5.0), timed_wall=20.0
        )
        self.assertTrue(report["passed"], report["checks"])
        self.assertAlmostEqual(report["effective_cpu_cores"], 20.0)
        self.assertAlmostEqual(report["timed_cpu_fraction_of_60"], 1 / 3)
        self.assertEqual(report["timed_zero_miss_counts"], {
            field: 0 for field in gate.TIMED_ZERO_MISS_FIELDS
        })

    def test_aggregate_rejects_actual_cpu_oversubscription(self) -> None:
        report = gate.aggregate_worker_reports(
            self._synthetic_reports(cpu_seconds=15.0), timed_wall=20.0
        )
        self.assertFalse(report["passed"])
        self.assertFalse(report["checks"]["total_cpu_below_90pct_of_60"])

    def test_scientific_timer_ends_before_metrics_sidecar_and_pool_ipc(self) -> None:
        worker = inspect.getsource(gate._hot_worker)
        done = worker.index("_WORKER_TIMED_DONE_QUEUE.put")
        delta = worker.index("timed_delta = authority_gate._runtime_delta")
        sidecar = worker.rindex("base._write_json_fresh")
        self.assertLess(done, delta)
        self.assertLess(delta, sidecar)
        parent = inspect.getsource(gate.run_runtime)
        endpoint = parent.index("group.wait_timed_done()")
        sampler_finish = parent.index("raw = sampler.finish()")
        pool_ipc = parent.index("result.get(timeout=float(args.timeout))")
        self.assertLess(endpoint, sampler_finish)
        self.assertLess(sampler_finish, pool_ipc)

    def test_static_report_freezes_resource_and_promotion_thresholds(self) -> None:
        report = gate.static_report()
        self.assertTrue(report["passed"])
        self.assertFalse(report["authorized_now"])
        self.assertEqual(report["allocation"], {
            "job_id": "62495",
            "node": "crane5",
            "gpu_uuids": list(gate.EXPECTED_GPU_UUIDS),
            "gpus": 2,
            "cpus": 60,
            "memory": "500G",
        })
        self.assertEqual(
            report["candidate"]["minimum_speedup_vs_faster_authority_a"], 1.5
        )
        self.assertEqual(report["candidate"]["maximum_total_cpu_fraction_of_60"], 0.9)
        self.assertEqual(report["candidate"]["admm_steps"], 100)
        self.assertFalse(report["candidate"]["early_stopping"])
        self.assertEqual(report["resource_projection"]["projected_host_worker_rss_gib"], 128.0)

    def test_fresh_output_gate_refuses_existing_and_outside_paths(self) -> None:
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

    def test_launcher_is_fixed_private_mps_fail_closed_and_never_submits(self) -> None:
        text = gate.RUNTIME_LAUNCHER.read_text(encoding="utf-8")
        self.assertIn("readonly expected_job_id=62495", text)
        self.assertIn("GPU-b9daad50-667a-1c57-34cf-c9fe27091507", text)
        self.assertIn("GPU-72c40760-0a8c-35d5-450a-de42413b0031", text)
        self.assertIn("cpu=60", text)
        self.assertIn("mem=500G", text)
        self.assertIn("gres/gpu=2", text)
        self.assertIn("dexonomy-mps-dual-lab-${expected_job_id}.dual-p40.", text)
        self.assertIn("timeout 15s nvidia-cuda-mps-control", text)
        self.assertIn("mps_safe_to_remove", text)
        self.assertIn("trap 'signal_exit 130' INT", text)
        self.assertIn("trap 'signal_exit 143' TERM", text)
        self.assertNotIn("sbatch", text)
        self.assertNotIn("srun", text)
        self.assertNotIn("exec ", text)


if __name__ == "__main__":
    unittest.main()
