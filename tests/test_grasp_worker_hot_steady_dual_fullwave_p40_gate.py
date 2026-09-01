from collections import Counter
import inspect
import os
from pathlib import Path
import tempfile
import unittest

from tools.accel_lab import (
    grasp_worker_hot_steady_dual_fullwave_p40_gate as gate,
)


class DualFullWaveP40StaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inventory = gate.base.load_real_inventory()

    def test_completed_authority_report_trees_and_sources_are_frozen(self) -> None:
        report = gate.authority_report_gate()
        self.assertTrue(report["passed"])
        self.assertEqual(
            report["report_sha256"], gate.EXPECTED_AUTHORITY_REPORT_SHA256
        )
        self.assertEqual(
            report["a1_tree_sha256"], gate.EXPECTED_AUTHORITY_A1_TREE_SHA256
        )
        self.assertEqual(report["a1_tree_sha256"], report["a2_tree_sha256"])
        self.assertEqual((report["a1_npy_count"], report["a2_npy_count"]), (101, 101))
        self.assertLessEqual(report["a_drift_fraction"], 0.10)
        self.assertEqual(
            report["frozen_sources"]["observed"],
            gate.EXPECTED_FROZEN_SOURCE_SHA256,
        )

    def test_each_gpu_repeats_complete_authority_40_chunk_wave(self) -> None:
        chunks = gate.canonical_chunks(self.inventory)
        self.assertEqual(len(chunks), 40)
        self.assertEqual(Counter(map(len, chunks)), Counter({9: 10, 8: 30}))
        plan = gate.chunk_plan_report(self.inventory)
        self.assertTrue(plan["passed"], plan["checks"])
        self.assertEqual(
            plan["canonical_record_order_sha256"],
            gate.EXPECTED_CANONICAL_RECORD_ORDER_SHA256,
        )
        self.assertEqual(
            plan["canonical_chunk_digests_sha256"],
            gate.EXPECTED_CANONICAL_CHUNK_DIGESTS_SHA256,
        )
        for lane in plan["lanes"]:
            self.assertEqual(lane["workers"], 40)
            self.assertEqual(lane["records"], 330)
            self.assertEqual(lane["chunk_ordinals"], list(range(40)))
        self.assertEqual(sum(lane["records"] for lane in plan["lanes"]), 660)

    def test_each_lane_has_independent_p40_single_device_configs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hashes = []
            for lane_id in (0, 1):
                warm_root = root / f"gpu{lane_id}/warm"
                timed_root = root / f"gpu{lane_id}/timed"
                warm = gate._make_lane_config(warm_root)
                timed = gate._make_lane_config(timed_root)
                self.assertEqual(
                    gate._normalize_config(warm, warm_root),
                    gate._normalize_config(timed, timed_root),
                )
                grasp = warm["op"]["grasp"]
                self.assertEqual(warm["n_worker"], 40)
                self.assertEqual(grasp["gpus"], [0])
                self.assertEqual(grasp["process_per_gpu"], 40)
                self.assertEqual(grasp["step"], 100)
                self.assertEqual(grasp["qp_backend"], "clarabel_cpu")
                self.assertEqual(grasp["runtime_backend"], "exact_cache")
                hashes.append(gate._normalize_config(warm, warm_root))
        self.assertEqual(hashes[0], hashes[1])

    def test_task_builder_duplicates_full_wave_not_shards_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            configs = []
            sidecars = []
            for lane_id in (0, 1):
                configs.append(
                    (
                        gate._make_lane_config(root / f"gpu{lane_id}/warm"),
                        gate._make_lane_config(root / f"gpu{lane_id}/timed"),
                    )
                )
                sidecars.append(root / f"gpu{lane_id}/sidecars")
            lanes = gate._make_tasks(configs, sidecars, 10)
        self.assertEqual([len(lane) for lane in lanes], [40, 40])
        self.assertEqual(
            [[task.chunk_ordinal for task in lane] for lane in lanes],
            [list(range(40)), list(range(40))],
        )
        self.assertEqual([sum(len(task.refs) for task in lane) for lane in lanes], [330, 330])
        self.assertTrue(all(task.device_id == 0 for lane in lanes for task in lane))
        self.assertTrue(
            all(
                f"gpu{task.lane_id}" in task.sidecar_path
                for lane in lanes
                for task in lane
            )
        )

    @staticmethod
    def _synthetic_reports(cpu_seconds: float = 5.0, rss_kib: int = 1_600_000):
        reports = []
        sizes = [9] * 10 + [8] * 30
        for lane_id in (0, 1):
            for ordinal, size in enumerate(sizes):
                reports.append(
                    {
                        "pid": 1000 + lane_id * 100 + ordinal,
                        "lane_id": lane_id,
                        "chunk_ordinal": ordinal,
                        "record_count": size,
                        "passed": True,
                        "timed_cpu_seconds": cpu_seconds,
                        "maximum_rss_kib": rss_kib,
                        "warm_runtime_delta": {
                            "counts": {
                                "input_wall_logical_count": size,
                                "qp_call_count": size * 100,
                                "cache_miss": 1,
                                "wp_mesh_build_count": 1,
                                "mujoco_model_cache_miss_count": 1,
                                "qp_cuda_graph_cache_miss_count": 1,
                                "qp_batch2_graph_cache_miss_count": 1,
                            }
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
                            }
                        },
                    }
                )
        return reports

    def test_aggregate_proves_two_complete_waves_and_cpu_memory_headroom(self) -> None:
        report = gate.aggregate_worker_reports(
            self._synthetic_reports(), timed_wall=20.0
        )
        self.assertTrue(report["passed"], report["checks"])
        self.assertEqual(report["timed_counts"]["input_wall_logical_count"], 660)
        self.assertEqual(report["timed_counts"]["qp_call_count"], 66000)
        self.assertEqual(report["timed_counts"]["successful_grasp_count"], 202)
        self.assertEqual([report["lanes"][str(i)]["records"] for i in (0, 1)], [330, 330])
        self.assertAlmostEqual(report["effective_cpu_cores"], 20.0)
        self.assertAlmostEqual(report["timed_cpu_fraction_of_60"], 1 / 3)

    def test_aggregate_rejects_cpu_or_host_memory_oversubscription(self) -> None:
        cpu = gate.aggregate_worker_reports(
            self._synthetic_reports(cpu_seconds=15.0), timed_wall=20.0
        )
        self.assertFalse(cpu["passed"])
        self.assertFalse(cpu["checks"]["total_cpu_below_90pct_of_60"])
        memory = gate.aggregate_worker_reports(
            self._synthetic_reports(rss_kib=6_100_000), timed_wall=20.0
        )
        self.assertFalse(memory["passed"])
        self.assertFalse(
            memory["checks"]["conservative_host_rss_sum_below_450_gib"]
        )

    def test_throughput_speedup_uses_660_over_330(self) -> None:
        authority = gate.authority_report_gate()
        report = gate.performance_summary(authority, 23.0, [22.8, 23.0])
        expected = (660 / 23.0) / (330 / authority["faster_a_wall_seconds"])
        self.assertAlmostEqual(
            report["conservative_speedup_vs_faster_authority_a"], expected
        )
        self.assertAlmostEqual(
            report["conservative_speedup_vs_faster_authority_a"],
            2 * authority["faster_a_wall_seconds"] / 23.0,
        )

    def test_worker_selects_private_mps_before_cuda_and_timer_excludes_audit(self) -> None:
        initializer = inspect.getsource(gate._worker_initializer)
        namespace = initializer.index('os.environ["CUDA_MPS_PIPE_DIRECTORY"]')
        torch_import = initializer.index("import torch")
        dexonomy_import = initializer.index("from dexonomy.op import gen_grasp_admm")
        self.assertLess(namespace, torch_import)
        self.assertLess(namespace, dexonomy_import)
        worker = inspect.getsource(gate._hot_worker)
        endpoint = worker.index("_WORKER_TIMED_DONE_QUEUE.put")
        delta = worker.index("timed_delta = authority_gate._runtime_delta")
        sidecar = worker.rindex("base._write_json_fresh")
        self.assertLess(endpoint, delta)
        self.assertLess(delta, sidecar)
        parent = inspect.getsource(gate.run_runtime)
        parent_endpoint = parent.index("group.wait_timed_done()")
        pool_ipc = parent.index("result.get(timeout=float(args.timeout))")
        self.assertLess(parent_endpoint, pool_ipc)

    def test_mps_pid_parser_is_strict(self) -> None:
        self.assertEqual(gate._parse_pid_lines("123\n 456 \n"), (123, 456))
        self.assertEqual(gate._parse_pid_lines("server 123\nerror\n"), ())

    def test_mps_log_client_attestation_requires_exact_live_pid_set(self) -> None:
        expected = {os.getpid()}
        with tempfile.TemporaryDirectory() as directory:
            pipe = Path(directory) / "pipe"
            log = Path(directory) / "log"
            pipe.mkdir()
            log.mkdir()
            (log / "control.log").write_text(
                f"NEW CLIENT {os.getpid()} from user 1: Server already exists\n"
            )
            (log / "server.log").write_text("Worker created\n")
            original = gate.WORKERS_PER_GPU
            gate.WORKERS_PER_GPU = 1
            try:
                report = gate._mps_log_client_attestation(pipe, expected)
                self.assertTrue(report["passed"], report)
                (log / "control.log").write_text(
                    "NEW CLIENT 99999999 from user 1: Server already exists\n"
                )
                report = gate._mps_log_client_attestation(pipe, expected)
                self.assertFalse(report["passed"])
            finally:
                gate.WORKERS_PER_GPU = original

    def test_static_contract_freezes_two_private_servers_and_thresholds(self) -> None:
        report = gate.static_report()
        self.assertTrue(report["passed"])
        self.assertFalse(report["authorized_now"])
        candidate = report["candidate"]
        self.assertTrue(candidate["separate_private_mps_daemon_per_gpu"])
        self.assertTrue(candidate["separate_output_roots_per_gpu_and_phase"])
        self.assertEqual(candidate["workers_per_gpu"], 40)
        self.assertEqual(candidate["total_record_executions"], 660)
        self.assertEqual(candidate["admm_steps"], 100)
        self.assertFalse(candidate["early_stopping"])
        self.assertEqual(candidate["minimum_speedup_vs_faster_authority_a"], 1.5)
        self.assertEqual(candidate["maximum_gpu_memory_mib_each"], 75 * 1024)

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

    def test_launcher_owns_two_daemons_and_never_submits(self) -> None:
        text = gate.RUNTIME_LAUNCHER.read_text(encoding="utf-8")
        self.assertIn("dexonomy-mps-dual-fullwave-lab-${expected_job_id}.gpu0.", text)
        self.assertIn("dexonomy-mps-dual-fullwave-lab-${expected_job_id}.gpu1.", text)
        self.assertIn("DEXONOMY_MPS_PIPE_GPU0", text)
        self.assertIn("DEXONOMY_MPS_PIPE_GPU1", text)
        self.assertIn("unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY", text)
        self.assertEqual(text.count("nvidia-cuda-mps-control -d"), 2)
        self.assertIn("for lane in 1 0", text)
        self.assertIn('timeout 15s nvidia-cuda-mps-control <<<"quit"', text)
        self.assertIn("cpu=60", text)
        self.assertIn("mem=500G", text)
        self.assertIn("gres/gpu=2", text)
        self.assertNotIn("sbatch", text)
        self.assertNotIn("srun", text)
        self.assertNotIn("exec ", text)


if __name__ == "__main__":
    unittest.main()
