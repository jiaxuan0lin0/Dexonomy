from collections import Counter
import inspect
from pathlib import Path
import tempfile
import unittest

from tools.accel_lab import (
    grasp_worker_hot_steady_mps_active10_p40_screen as gate,
)


class MpsActive10P40ScreenStaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inventory = gate.base.load_real_inventory()

    def test_completed_authority_hashes_and_exact_a_trees_are_frozen(self) -> None:
        report = gate.authority_report_gate()
        self.assertTrue(report["passed"])
        self.assertEqual(
            report["report_sha256"], gate.EXPECTED_AUTHORITY_REPORT_SHA256
        )
        self.assertEqual(report["a1_tree_sha256"], report["a2_tree_sha256"])
        self.assertEqual(report["a1_npy_count"], 101)
        self.assertEqual(report["a2_npy_count"], 101)
        self.assertAlmostEqual(report["faster_a_wall_seconds"], 22.747511168941855)

    def test_reuses_authority_forty_canonical_chunks_unchanged(self) -> None:
        chunks = gate.canonical_chunks(self.inventory)
        authority_chunks = gate.authority_gate._canonical_chunks(self.inventory)
        self.assertEqual(chunks, authority_chunks)
        self.assertEqual(len(chunks), 40)
        self.assertEqual(Counter(map(len, chunks)), Counter({9: 10, 8: 30}))
        self.assertEqual(
            tuple(ref for chunk in chunks for ref in chunk), self.inventory.refs
        )
        self.assertEqual(len({ref.logical_path for chunk in chunks for ref in chunk}), 330)

    def test_chunk_plan_is_one_exact_ordered_cover(self) -> None:
        report = gate.chunk_plan_report(self.inventory)
        self.assertTrue(report["passed"])
        self.assertEqual(report["records"], 330)
        self.assertEqual(report["templates"], 33)
        self.assertEqual(report["workers"], 40)
        self.assertEqual(report["chunk_size_histogram"], {"8": 30, "9": 10})
        self.assertEqual(len(report["canonical_chunk_path_sha256"]), 40)
        self.assertEqual(len(set(report["canonical_chunk_path_sha256"])), 40)

    def test_candidate_is_single_gpu_p40_100_steps_without_early_stop(self) -> None:
        self.assertEqual(gate.SPEC.gpu_ids, (0,))
        self.assertEqual(gate.SPEC.workers_per_lane, (40,))
        self.assertEqual(gate.SPEC.chunk_ordinals_by_lane, (tuple(range(40)),))
        self.assertEqual(gate.SPEC.cpu_widths, (60,))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            warm, timed, hashes = gate._make_configs(root / "warm", root / "timed")
        self.assertEqual(hashes["warm"], hashes["timed"])
        for config in (warm, timed):
            grasp = config["op"]["grasp"]
            self.assertEqual(config["n_worker"], 40)
            self.assertEqual(grasp["gpus"], [0])
            self.assertEqual(grasp["process_per_gpu"], 40)
            self.assertEqual(grasp["step"], 100)
            self.assertEqual(grasp["qp_backend"], "clarabel_cpu")

    def test_static_report_is_screen_only_and_requires_ten_percent(self) -> None:
        report = gate.static_report()
        self.assertTrue(report["passed"])
        self.assertFalse(report["authorized_now"])
        self.assertEqual(
            gate.EXPECTED_GPU_UUID,
            "GPU-72c40760-0a8c-35d5-450a-de42413b0031",
        )
        self.assertEqual(report["allocation"]["gpu_uuid"], gate.EXPECTED_GPU_UUID)
        self.assertTrue(report["candidate"]["screen_only"])
        self.assertEqual(report["candidate"]["mps_active_thread_percentage"], 10)
        self.assertEqual(report["candidate"]["baseline_h100_sm_count"], 114)
        self.assertEqual(report["candidate"]["expected_active_sm_range_inclusive"], [10, 10])
        self.assertEqual(gate.EXPECTED_ACTIVE_SM_COUNT, 10)
        self.assertEqual(gate.MAXIMUM_ACTIVE_SM_COUNT, 10)
        self.assertEqual(report["candidate"]["minimum_screen_speedup"], 1.05)
        self.assertFalse(report["candidate"]["early_stopping"])

    def test_worker_checks_active_limit_before_context_and_dual_sm_authority(self) -> None:
        source = inspect.getsource(gate._worker_initializer)
        env_check = source.index('CUDA_MPS_ACTIVE_THREAD_PERCENTAGE") != "10"')
        torch_import = source.index("import torch")
        context_create = source.index("grasp.init_worker(0, True)")
        runtime_sm = source.index("_cuda_multiprocessor_count(0)")
        torch_sm = source.index("props.multi_processor_count")
        probe_equality_gate = source.index("== int(expected_active_sm_count)")
        rounded_partition_gate = source.index(
            "runtime_sm != EXPECTED_ACTIVE_SM_COUNT"
        )
        self.assertLess(env_check, torch_import)
        self.assertLess(torch_import, context_create)
        self.assertLess(context_create, runtime_sm)
        self.assertLess(runtime_sm, probe_equality_gate)
        self.assertLess(torch_sm, probe_equality_gate)
        self.assertLess(probe_equality_gate, rounded_partition_gate)
        self.assertIn("cuda_dev_attr_multi_processor_count", source)
        self.assertIn("torch_multi_processor_count", source)

    def test_probe_and_all_workers_share_hardware_rounded_ten_sms(self) -> None:
        probe = inspect.getsource(gate._cuda_client_probe)
        pool = inspect.getsource(gate._Mps10Pool)
        runtime = inspect.getsource(gate.run_runtime)
        self.assertIn("== EXPECTED_ACTIVE_SM_COUNT", probe)
        self.assertIn("< BASELINE_H100_SM_COUNT", probe)
        self.assertIn("== int(expected_active_sm_count)", pool)
        self.assertIn("== EXPECTED_ACTIVE_SM_COUNT", pool)
        self.assertIn('cuda_probe["cuda_dev_attr_multi_processor_count"]', runtime)

    def test_direct_cuda_attribute_is_cudaDevAttrMultiProcessorCount(self) -> None:
        self.assertEqual(gate.CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT, 16)
        source = inspect.getsource(gate._cuda_multiprocessor_count)
        self.assertIn("cudaDeviceGetAttribute", source)
        self.assertIn("CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT", source)
        self.assertIn("ctypes.byref(result)", source)

    def test_same_forty_pid_identity_is_checked_across_all_phases(self) -> None:
        warm = inspect.getsource(gate._Mps10Pool.wait_warm_barrier)
        timed = inspect.getsource(gate._Mps10Pool.wait_timed_done)
        runtime = inspect.getsource(gate.run_runtime)
        self.assertIn('set(self.startup_report["worker_pids"])', warm)
        self.assertIn('set(self.startup_report["worker_pids"])', timed)
        self.assertIn('"same_40_pids_warm_and_timed"', runtime)

    def test_parent_times_only_after_warm_barrier(self) -> None:
        source = inspect.getsource(gate.run_runtime)
        warm = source.index("group.wait_warm_barrier()")
        telemetry = source.index("sampler.start()")
        clock = source.index("timed_start = time.monotonic()")
        release = source.index("group.timed_release_event.set()")
        endpoint = source.index("group.wait_timed_done()")
        result_ipc = source.index("async_result.get")
        self.assertLess(warm, telemetry)
        self.assertLess(telemetry, clock)
        self.assertLess(clock, release)
        self.assertLess(release, endpoint)
        self.assertLess(endpoint, result_ipc)

    def test_runtime_compares_warm_and_timed_to_both_a_authorities(self) -> None:
        source = inspect.getsource(gate.run_runtime)
        self.assertIn('(\"authority_a1\", AUTHORITY_A1_ROOT)', source)
        self.assertIn('(\"authority_a2\", AUTHORITY_A2_ROOT)', source)
        self.assertIn('(\"warm\", warm_root)', source)
        self.assertIn('(\"timed\", timed_root)', source)
        self.assertIn('comparisons["candidate_warm_vs_timed"]', source)
        self.assertIn("raw_exact = all", source)

    def test_fresh_root_refuses_outside_and_existing_paths(self) -> None:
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

    def test_launcher_sets_active_limit_before_daemon_and_clients(self) -> None:
        text = gate.RUNTIME_LAUNCHER.read_text(encoding="utf-8")
        first_export = text.index(
            'export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="$active_thread_percentage"'
        )
        daemon = text.index("nvidia-cuda-mps-control -d")
        client_comment = text.index("Every probe, forkserver and worker")
        second_export = text.index(
            'export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="$active_thread_percentage"',
            first_export + 1,
        )
        self.assertLess(first_export, daemon)
        self.assertLess(daemon, client_comment)
        self.assertLess(client_comment, second_export)
        self.assertIn("readonly expected_job_id=62495", text)
        self.assertIn(gate.EXPECTED_GPU_UUID, text)
        self.assertIn("cpu=60", text)
        self.assertIn("mem=500G", text)
        self.assertIn("gres/gpu=1", text)
        self.assertIn("mktemp -d", text)
        self.assertIn("trap cleanup EXIT", text)
        self.assertIn('timeout 15s nvidia-cuda-mps-control <<<"quit"', text)
        self.assertNotIn("sbatch", text)
        self.assertNotIn("srun", text)
        self.assertNotIn("exec ", text)


if __name__ == "__main__":
    unittest.main()
