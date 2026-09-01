from collections import Counter
import inspect
import json
import os
from pathlib import Path
import tempfile
import unittest

from tools.accel_lab import (
    grasp_worker_hot_steady_deferred_metrics_p40_aba_gate as gate,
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
            "pid": os.getpid(),
            "backend": self.backend,
            "cache_limit": self.cache_size,
            "counts": self.counts,
            "timings_seconds": self.timings,
            "histograms": self.histograms,
            "float_stats": self.float_stats,
            "dtypes": self.dtypes,
        }
        self.path.write_text(json.dumps(payload), encoding="utf-8")


class DeferredMetricsP40SamePidABATest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inventory = gate.base.load_real_inventory()

    def test_frozen_screen_is_passed_raw_exact_and_hash_locked(self) -> None:
        report = gate.screen_evidence_gate()
        self.assertTrue(report["passed"])
        self.assertTrue(all(report["checks"].values()))
        self.assertEqual(
            report["report_sha256"], gate.EXPECTED_SCREEN_REPORT_SHA256
        )
        self.assertEqual(report["timed_seconds"], 8.975838912650943)
        self.assertEqual(report["speedup_vs_frozen_a"], 2.534304747479426)
        self.assertTrue(report["timed_scientific_comparison"]["exact"])

    def test_static_contract_is_same_pid_warm_a1_b_a2(self) -> None:
        report = gate.static_report()
        self.assertTrue(report["passed"])
        self.assertFalse(report["authorized_now"])
        candidate = report["candidate"]
        self.assertEqual(candidate["phase_order"], ["warm", "a1", "b", "a2"])
        self.assertTrue(candidate["same_pid_sequence"])
        self.assertEqual(candidate["persistent_workers"], 40)
        self.assertEqual(candidate["records_per_phase"], 330)
        self.assertEqual(candidate["admm_steps"], 100)
        self.assertFalse(candidate["early_stopping"])
        self.assertEqual(candidate["ordinary_physical_flushes_per_a_phase"], 281)
        self.assertEqual(candidate["deferred_logical_flushes_in_b"], 281)
        self.assertEqual(candidate["deferred_physical_flushes_in_b"], 40)
        self.assertEqual(candidate["maximum_a_drift_fraction"], 0.10)
        self.assertEqual(candidate["minimum_confirmed_speedup_vs_faster_a"], 1.50)

    def test_allocation_is_crane5_gpu1_uuid_60cpu_p40(self) -> None:
        allocation = gate.static_report()["allocation"]
        self.assertEqual(allocation["job_id"], "62495")
        self.assertEqual(allocation["node"], "crane5")
        self.assertEqual(allocation["cpus"], 60)
        self.assertEqual(allocation["gpus"], 1)
        self.assertEqual(allocation["parent_allocation_gpu_ordinal"], 1)
        self.assertEqual(
            allocation["gpu_uuid"],
            "GPU-72c40760-0a8c-35d5-450a-de42413b0031",
        )
        self.assertEqual(gate.SPEC.workers_per_lane, (40,))

    def test_reuses_all_330_records_in_same_40_canonical_chunks(self) -> None:
        chunks = gate.canonical_chunks(self.inventory)
        authority = gate.authority_gate._canonical_chunks(self.inventory)
        self.assertEqual(chunks, authority)
        self.assertEqual(len(chunks), 40)
        self.assertEqual(Counter(map(len, chunks)), Counter({9: 10, 8: 30}))
        self.assertEqual(
            tuple(ref for chunk in chunks for ref in chunk), self.inventory.refs
        )
        self.assertEqual(
            len({ref.logical_path for chunk in chunks for ref in chunk}), 330
        )

    def test_four_configs_are_scientifically_identical_and_independently_rooted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            roots = {phase: root / phase for phase in gate.PHASE_ORDER}
            configs, hashes = gate._make_configs(roots)
        self.assertEqual(len(set(hashes.values())), 1)
        self.assertEqual(set(configs), set(gate.PHASE_ORDER))
        self.assertEqual(
            len(
                {
                    config["op"]["grasp"]["runtime_metrics_dir"]
                    for config in configs.values()
                }
            ),
            4,
        )
        for config in configs.values():
            grasp = config["op"]["grasp"]
            self.assertEqual(config["n_worker"], 40)
            self.assertEqual(grasp["gpus"], [0])
            self.assertEqual(grasp["process_per_gpu"], 40)
            self.assertEqual(grasp["step"], 100)
            self.assertEqual(grasp["qp_backend"], "clarabel_cpu")

    def test_tasks_bind_one_chunk_and_all_four_configs_to_each_worker(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            configs, _ = gate._make_configs(
                {phase: root / phase for phase in gate.PHASE_ORDER}
            )
            tasks = gate._make_tasks(configs, root / "sidecars", 123.0)
        self.assertEqual(len(tasks), 40)
        self.assertEqual({task.chunk_ordinal for task in tasks}, set(range(40)))
        self.assertTrue(all(task.configs is configs for task in tasks))
        self.assertTrue(all(len(task.refs) in (8, 9) for task in tasks))
        self.assertEqual(sum(len(task.refs) for task in tasks), 330)

    def test_ordinary_helper_observes_and_executes_every_logical_flush(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics" / "worker.json"
            runtime = _FakeRuntime(path)

            def operation():
                for _ in range(7):
                    runtime.flush()
                return "ordinary"

            result, report = gate._execute_chunk_with_flush_mode(
                runtime, operation, lambda: None, path, "ordinary"
            )
            self.assertEqual(result, "ordinary")
            self.assertEqual(report["logical_flush_calls"], 7)
            self.assertEqual(report["deferred_logical_flush_calls"], 0)
            self.assertEqual(report["physical_flush_attempts"], 7)
            self.assertEqual(report["physical_flush_successes"], 7)
            self.assertEqual(runtime.physical_flushes, 7)
            self.assertNotIn("flush", runtime.__dict__)

    def test_deferred_helper_observes_many_calls_and_flushes_once_in_wall(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics" / "worker.json"
            runtime = _FakeRuntime(path)

            def operation():
                for _ in range(7):
                    runtime.flush()
                return "deferred"

            result, report = gate._execute_chunk_with_flush_mode(
                runtime, operation, lambda: None, path, "deferred"
            )
            endpoint = report["last_physical_flush_ended_perf_counter"] + 0.01
            self.assertEqual(result, "deferred")
            self.assertEqual(report["logical_flush_calls"], 7)
            self.assertEqual(report["deferred_logical_flush_calls"], 7)
            self.assertEqual(report["physical_flush_attempts"], 1)
            self.assertEqual(report["physical_flush_successes"], 1)
            self.assertLessEqual(
                report["last_physical_flush_ended_perf_counter"], endpoint
            )
            self.assertEqual(runtime.physical_flushes, 1)
            self.assertNotIn("flush", runtime.__dict__)
            self.assertTrue(path.is_file())

    def test_deferred_helper_restores_and_final_flushes_on_operation_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics" / "worker.json"
            runtime = _FakeRuntime(path)

            def operation():
                runtime.flush()
                runtime.flush()
                raise ValueError("synthetic failure")

            with self.assertRaisesRegex(ValueError, "synthetic failure"):
                gate._execute_chunk_with_flush_mode(
                    runtime, operation, lambda: None, path, "deferred"
                )
            self.assertEqual(runtime.physical_flushes, 1)
            self.assertNotIn("flush", runtime.__dict__)
            self.assertTrue(path.is_file())

    def test_flush_phase_gate_distinguishes_ordinary_and_deferred(self) -> None:
        delta = {
            "counts": {
                "input_wall_logical_count": 9,
                "grasp_batch2_physical_pair_count": 2,
                "qp_batch2_logical_input_count": 4,
            }
        }
        common = {
            "logical_flush_calls": 7,
            "last_physical_flush_ended_perf_counter": 3.0,
            "physical_flush_seconds": 0.1,
            "runtime_instance_flush_restored": True,
            "metrics_file_preexisting": False,
            "metrics_path": "/fresh/worker.json",
        }
        ordinary = gate._phase_flush_report(
            delta,
            {
                **common,
                "flush_mode": "ordinary",
                "deferred_logical_flush_calls": 0,
                "physical_flush_attempts": 7,
                "physical_flush_successes": 7,
            },
            {"passed": True},
            3.1,
        )
        deferred = gate._phase_flush_report(
            delta,
            {
                **common,
                "flush_mode": "deferred",
                "deferred_logical_flush_calls": 7,
                "physical_flush_attempts": 1,
                "physical_flush_successes": 1,
            },
            {"passed": True},
            3.1,
        )
        self.assertTrue(ordinary["passed"])
        self.assertTrue(deferred["passed"])
        self.assertEqual(ordinary["expected_physical_flushes"], 7)
        self.assertEqual(deferred["expected_physical_flushes"], 1)

    def test_worker_endpoint_follows_final_flush_and_precedes_metrics_audit(self) -> None:
        helper = inspect.getsource(gate._execute_chunk_with_flush_mode)
        restore = helper.index('del runtime.__dict__["flush"]')
        final_flush = helper.rindex("original_flush()")
        final_end = helper.rindex("last_physical_ended = ended")
        self.assertLess(restore, final_flush)
        self.assertLess(final_flush, final_end)

        phase = inspect.getsource(gate._run_worker_phase)
        execute = phase.index("results, flush = _execute_chunk_with_flush_mode")
        endpoint = phase.index("endpoint_perf = time.perf_counter()", execute)
        materialize = phase.index("materialized = _runtime_materialization_report")
        self.assertLess(execute, endpoint)
        self.assertLess(endpoint, materialize)

    def test_worker_sequences_same_task_in_fixed_order_with_parent_barriers(self) -> None:
        source = inspect.getsource(gate._hot_aba_worker)
        self.assertIn("for phase in PHASE_ORDER", source)
        self.assertIn("_WORKER_RELEASE_EVENTS.get(phase)", source)
        self.assertIn("_run_worker_phase(task, phase)", source)
        self.assertIn("_WORKER_PHASE_QUEUES.get(phase)", source)
        pool = inspect.getsource(gate._SamePidABAPool.wait_phase)
        self.assertIn("same_startup_pids", pool)
        self.assertIn("same_pid_chunk_mapping_as_warm", pool)
        self.assertIn("one_chunk_per_pid", pool)

    def test_linear_cumulative_metrics_formula(self) -> None:
        warm = {"a": 10, "b": 3}
        timed = {"a": 15, "b": 7, "c": 2}
        self.assertEqual(
            gate._linear_map(warm, timed, 0), {"a": 10, "b": 3, "c": 0}
        )
        self.assertEqual(
            gate._linear_map(warm, timed, 2), {"a": 20, "b": 11, "c": 4}
        )
        hist = gate._linear_histograms(
            {"nc": {"4": 10}}, {"nc": {"4": 20, "8": 2}}, 3
        )
        self.assertEqual(hist, {"nc": {"4": 40, "8": 6}})

    def test_cumulative_metrics_gate_covers_a1_b_a2_counts_histograms_dtypes(self) -> None:
        source = inspect.getsource(gate.cumulative_metrics_gate)
        self.assertIn("for hot_passes, phase in enumerate(PHASE_ORDER)", source)
        self.assertIn('"cumulative_counts_exact"', source)
        self.assertIn('"cumulative_histograms_exact"', source)
        self.assertIn('"dtype_signatures_not_lost"', source)
        self.assertIn('phases["b"]["passed"]', source)
        self.assertIn('phases["a2"]["passed"]', source)

    def test_performance_uses_faster_a_and_fixed_strict_thresholds(self) -> None:
        passed = gate.performance_audit(24.0, 9.0, 25.0)
        self.assertTrue(passed["passed"])
        self.assertAlmostEqual(passed["confirmed_speedup_vs_faster_a"], 24 / 9)
        self.assertAlmostEqual(
            passed["a_bracket_drift_fraction_vs_faster_a"], 1 / 24
        )
        drifted = gate.performance_audit(20.0, 8.0, 23.0)
        self.assertFalse(drifted["passed"])
        too_slow = gate.performance_audit(20.0, 14.0, 20.5)
        self.assertFalse(too_slow["passed"])
        parser_source = inspect.getsource(gate.parse_args)
        self.assertNotIn("--minimum-speedup", parser_source)
        self.assertNotIn("--max-a-drift", parser_source)
        self.assertNotIn("--steps", parser_source)
        self.assertNotIn("--workers", parser_source)

    def test_runtime_compares_all_three_roots_to_both_authorities_and_each_other(self) -> None:
        source = inspect.getsource(gate.run_runtime)
        self.assertIn("for phase in TIMED_PHASES", source)
        self.assertIn('(\"authority_a1\", AUTHORITY_A1_ROOT)', source)
        self.assertIn('(\"authority_a2\", AUTHORITY_A2_ROOT)', source)
        self.assertIn('((\"a1\", \"b\"), (\"a1\", \"a2\"), (\"b\", \"a2\"))', source)
        self.assertIn("raw_exact = all", source)
        self.assertIn("cumulative_metrics_gate", source)

    def test_runtime_has_zero_miss_immutability_and_cleanup_fail_closed(self) -> None:
        runtime = inspect.getsource(gate.run_runtime)
        pool = inspect.getsource(gate._SamePidABAPool)
        initializer = inspect.getsource(gate._worker_initializer)
        self.assertIn("all_timed_cache_misses_zero", runtime)
        self.assertIn("immutable_before", runtime)
        self.assertIn("immutable_after", runtime)
        self.assertIn("templates_sources_authorities_screen_immutable", runtime)
        self.assertIn("worker_processes_reaped_after_pool_close", runtime)
        self.assertIn("all_worker_processes_reaped", pool)
        self.assertIn("self.pool.terminate()", pool)
        self.assertIn("torch.cuda.device_count() != 1", initializer)
        self.assertIn("_WORKER_EXPECTED_UUID", initializer)
        self.assertIn("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", initializer)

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
