from collections import Counter
import inspect
import json
from pathlib import Path
import tempfile
import unittest

from tools.accel_lab import (
    grasp_worker_hot_steady_deferred_metrics_p40_screen as gate,
)


class _FakeRuntime:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.backend = "warp_raw"
        self.cache_size = 32
        self.cache = {}
        self.counts = {}
        self.timings = {}
        self.histograms = {}
        self.float_stats = {}
        self.dtypes = {}
        self.physical_flushes = 0

    def flush(self) -> None:
        self.physical_flushes += 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "pid": 1,
            "backend": self.backend,
            "cache_limit": self.cache_size,
            "counts": self.counts,
            "timings_seconds": self.timings,
            "histograms": self.histograms,
            "float_stats": self.float_stats,
            "dtypes": self.dtypes,
        }
        self.path.write_text(json.dumps(payload), encoding="utf-8")


class DeferredMetricsP40ScreenStaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inventory = gate.base.load_real_inventory()

    def test_completed_authority_and_both_a_trees_are_hash_locked(self) -> None:
        report = gate.authority_report_gate()
        self.assertTrue(report["passed"])
        self.assertEqual(
            report["report_sha256"], gate.EXPECTED_AUTHORITY_REPORT_SHA256
        )
        self.assertEqual(
            report["a1_tree_sha256"], gate.EXPECTED_AUTHORITY_A1_TREE_SHA256
        )
        self.assertEqual(report["a1_tree_sha256"], report["a2_tree_sha256"])
        self.assertEqual(report["a1_npy_count"], 101)
        self.assertEqual(report["a2_npy_count"], 101)
        self.assertAlmostEqual(report["faster_a_wall_seconds"], 22.747511168941855)

    def test_authority_cumulative_metrics_semantics_are_independently_frozen(self) -> None:
        report = gate.authority_metrics_gate()
        self.assertTrue(report["passed"])
        self.assertTrue(all(report["checks"].values()))
        self.assertEqual(
            report["semantic_sha256"]["a1_warm"],
            gate.EXPECTED_AUTHORITY_WARM_METRICS_SHA256,
        )
        self.assertEqual(
            report["semantic_sha256"]["a1_timed"],
            gate.EXPECTED_AUTHORITY_TIMED_METRICS_SHA256,
        )
        self.assertEqual(
            report["semantic_sha256"]["a1_warm"],
            report["semantic_sha256"]["a2_warm"],
        )
        self.assertEqual(
            report["semantic_sha256"]["a1_timed"],
            report["semantic_sha256"]["a2_timed"],
        )
        warm = report["warm_counts"]
        timed = report["timed_counts"]
        self.assertEqual(warm["input_wall_logical_count"], 330)
        self.assertEqual(warm["qp_call_count"], 33000)
        self.assertEqual(warm["successful_grasp_count"], 101)
        self.assertEqual(warm["grasp_batch2_physical_pair_count"], 49)
        self.assertEqual(timed["input_wall_logical_count"], 660)
        self.assertEqual(timed["qp_call_count"], 66000)
        self.assertEqual(timed["successful_grasp_count"], 202)
        self.assertEqual(timed["grasp_batch2_physical_pair_count"], 98)
        self.assertIn("qp_nc", report["histogram_fields"])
        self.assertIn("qp_G", report["dtype_fields"])

    def test_reuses_exact_authority_forty_chunks_and_all_330_records(self) -> None:
        chunks = gate.canonical_chunks(self.inventory)
        authority_chunks = gate.authority_gate._canonical_chunks(self.inventory)
        self.assertEqual(chunks, authority_chunks)
        self.assertEqual(len(chunks), 40)
        self.assertEqual(Counter(map(len, chunks)), Counter({9: 10, 8: 30}))
        self.assertEqual(
            tuple(ref for chunk in chunks for ref in chunk), self.inventory.refs
        )
        self.assertEqual(
            len({ref.logical_path for chunk in chunks for ref in chunk}), 330
        )

    def test_candidate_is_full_single_h100_p40_clarabel_100_steps(self) -> None:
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

    def test_static_contract_counts_deferred_and_physical_flushes(self) -> None:
        report = gate.static_report()
        self.assertTrue(report["passed"])
        self.assertFalse(report["authorized_now"])
        self.assertEqual(
            report["allocation"]["gpu_uuid"],
            "GPU-72c40760-0a8c-35d5-450a-de42413b0031",
        )
        candidate = report["candidate"]
        self.assertEqual(candidate["deferred_scalar_or_b2_flush_calls_per_phase"], 281)
        self.assertEqual(candidate["physical_runtime_flushes_per_phase"], 40)
        self.assertEqual(
            candidate["maximum_physical_runtime_flushes_per_worker_per_phase"], 1
        )
        self.assertTrue(candidate["physical_flush_inside_candidate_wall"])
        self.assertTrue(candidate["cumulative_metrics_semantics_exact_vs_authority"])
        self.assertEqual(candidate["minimum_screen_speedup"], 1.05)
        self.assertFalse(candidate["early_stopping"])

    def test_helper_defers_many_logical_calls_and_physically_flushes_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runtime_metrics" / "worker-1.json"
            runtime = _FakeRuntime(path)

            def operation():
                for _ in range(7):
                    runtime.flush()
                runtime.counts["input_wall_logical_count"] = 8
                runtime.counts["grasp_batch2_physical_pair_count"] = 1
                return "result"

            result, audit = gate._execute_chunk_with_deferred_metrics(
                runtime, operation, lambda: None, path
            )
            self.assertEqual(result, "result")
            self.assertEqual(audit["deferred_logical_flush_calls"], 7)
            self.assertEqual(audit["physical_flush_attempts"], 1)
            self.assertEqual(audit["physical_flush_successes"], 1)
            self.assertEqual(runtime.physical_flushes, 1)
            self.assertNotIn("flush", runtime.__dict__)
            self.assertTrue(path.is_file())
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8"))["counts"], runtime.counts
            )

    def test_helper_restores_and_flushes_in_finally_on_operation_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runtime_metrics" / "worker-1.json"
            runtime = _FakeRuntime(path)

            def operation():
                runtime.flush()
                runtime.flush()
                raise ValueError("synthetic failure")

            with self.assertRaisesRegex(ValueError, "synthetic failure"):
                gate._execute_chunk_with_deferred_metrics(
                    runtime, operation, lambda: None, path
                )
            self.assertEqual(runtime.physical_flushes, 1)
            self.assertNotIn("flush", runtime.__dict__)
            self.assertTrue(path.is_file())

    def test_phase_gate_derives_flush_count_from_scalar_and_b2_accounting(self) -> None:
        delta = {
            "counts": {
                "input_wall_logical_count": 9,
                "grasp_batch2_physical_pair_count": 2,
                "qp_batch2_logical_input_count": 4,
            }
        }
        flush = {
            "deferred_logical_flush_calls": 7,
            "physical_flush_attempts": 1,
            "physical_flush_successes": 1,
            "physical_flush_ended_perf_counter": 3.0,
            "physical_flush_seconds": 0.1,
            "runtime_instance_flush_restored": True,
            "metrics_file_preexisting": False,
            "metrics_path": "/fresh/worker-1.json",
        }
        materialization = {"passed": True}
        report = gate._phase_flush_report(delta, flush, materialization, 3.1)
        self.assertTrue(report["passed"])
        self.assertEqual(report["expected_deferred_calls"], 7)
        self.assertTrue(
            report["checks"]["physical_flush_inside_candidate_wall"]
        )

    def test_worker_timer_endpoint_is_after_physical_flush_before_json_audit(self) -> None:
        helper = inspect.getsource(gate._execute_chunk_with_deferred_metrics)
        restore = helper.index('del runtime.__dict__["flush"]')
        physical = helper.index("original_flush()")
        physical_end = helper.index("physical_ended = time.perf_counter()")
        self.assertLess(restore, physical)
        self.assertLess(physical, physical_end)

        worker = inspect.getsource(gate._hot_chunk_worker)
        call = worker.index("timed_results, timed_flush = _execute_chunk_with_deferred_metrics")
        endpoint = worker.index("endpoint_perf_counter = time.perf_counter()")
        queue_endpoint = worker.index("_WORKER_TIMED_DONE_QUEUE.put")
        materialization = worker.index("timed_materialized = _runtime_materialization_report")
        sidecar = worker.index(
            "base._write_json_fresh(Path(task.sidecar_path), final)", materialization
        )
        self.assertLess(call, endpoint)
        self.assertLess(endpoint, queue_endpoint)
        self.assertLess(queue_endpoint, materialization)
        self.assertLess(materialization, sidecar)

    def test_only_worker_instance_is_shadowed_not_runtime_class_or_source(self) -> None:
        source = Path(gate.__file__).read_text(encoding="utf-8")
        helper = inspect.getsource(gate._execute_chunk_with_deferred_metrics)
        self.assertIn("runtime.flush = deferred_flush", helper)
        self.assertIn('del runtime.__dict__["flush"]', helper)
        self.assertNotIn("WorkerMeshQueryRuntime.flush =", source)
        self.assertNotIn("setattr(grasp", source)
        self.assertNotIn("apply_patch", source)

    def test_runtime_compares_both_candidate_phases_to_both_a_trees(self) -> None:
        source = inspect.getsource(gate.run_runtime)
        self.assertIn('(\"authority_a1\", AUTHORITY_A1_ROOT)', source)
        self.assertIn('(\"authority_a2\", AUTHORITY_A2_ROOT)', source)
        self.assertIn('(\"warm\", warm_root)', source)
        self.assertIn('(\"timed\", timed_root)', source)
        self.assertIn('comparisons[\"candidate_warm_vs_timed\"]', source)
        self.assertIn("raw_exact = all", source)
        self.assertIn("_metrics_semantic_comparison", source)
        self.assertIn("AUTHORITY_A1_WARM_ROOT", source)
        self.assertIn("AUTHORITY_A2_WARM_ROOT", source)

    def test_runtime_has_resource_uuid_cleanup_and_immutability_gates(self) -> None:
        initializer = inspect.getsource(gate._worker_initializer)
        runtime = inspect.getsource(gate.run_runtime)
        pool = inspect.getsource(gate._SingleP40Pool)
        self.assertIn("torch.cuda.device_count() != 1", initializer)
        self.assertIn("_WORKER_EXPECTED_UUID", initializer)
        self.assertIn("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", initializer)
        self.assertIn("all_worker_processes_reaped", pool)
        self.assertIn("worker_processes_reaped_after_pool_close", runtime)
        self.assertIn("immutable_before", runtime)
        self.assertIn("immutable_after", runtime)
        self.assertIn("packed_raw_sha256", runtime)
        self.assertIn("authority_a1_metrics", runtime)
        self.assertIn("inputs_templates_sources_authorities_immutable", runtime)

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

    def test_launcher_is_pinned_private_full_h100_mps_and_cleans_up(self) -> None:
        text = gate.RUNTIME_LAUNCHER.read_text(encoding="utf-8")
        self.assertIn("readonly expected_job_id=62495", text)
        self.assertIn(gate.EXPECTED_GPU_UUID, text)
        self.assertIn("cpu=60", text)
        self.assertIn("mem=500G", text)
        self.assertIn("gres/gpu=1", text)
        self.assertIn("mktemp -d", text)
        self.assertIn("unset CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", text)
        self.assertIn("nvidia-cuda-mps-control -d", text)
        self.assertIn("trap cleanup EXIT", text)
        self.assertIn('timeout 15s nvidia-cuda-mps-control <<<"quit"', text)
        self.assertIn("private MPS pipe cleanup was incomplete", text)
        self.assertNotIn("sbatch", text)
        self.assertNotIn("srun", text)
        self.assertNotIn("exec ", text)


if __name__ == "__main__":
    unittest.main()
