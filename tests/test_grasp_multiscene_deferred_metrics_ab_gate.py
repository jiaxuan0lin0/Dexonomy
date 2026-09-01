import inspect
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

from tools.accel_lab import grasp_multiscene_deferred_metrics_ab_gate as gate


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
            "flush_ordinal": self.physical_flushes,
            "counts": self.counts,
        }
        self.path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _metric_payload(pid: int, *, timing_scale: float, memory: int) -> dict:
    return {
        "schema_version": 1,
        "pid": pid,
        "backend": "warp_raw",
        "cache_limit": 32,
        "cache_entries": 2,
        "cache_tensor_bytes": 1234,
        "counts": {
            "input_wall_logical_count": 9,
            "qp_call_count": 900,
            "qp_batch2_logical_input_count": 9,
            "successful_grasp_count": 4 if pid == 101 else 5,
        },
        "timings_seconds": {
            "input_wall_seconds": 1.0 * timing_scale,
            "qp_total_seconds": 0.5 * timing_scale,
        },
        "histograms": {"qp_nc": {"16": 900}},
        "float_stats": {
            "qp_constraint_count": {
                "count": 900,
                "sum": 36000.0,
                "min": 40.0,
                "max": 40.0,
            }
        },
        "query_per_grasp": 200.0,
        "cache_hit_rate": 0.5,
        "dtypes": {
            "qp_G": [
                {
                    "type": "Tensor",
                    "dtype": "torch.float64",
                    "device": "cuda:0",
                    "shape": [40, 18],
                }
            ]
        },
        "torch_cuda_memory_allocated": memory,
        "torch_cuda_memory_reserved": memory + 100,
        "torch_cuda_max_memory_allocated": memory + 200,
    }


class MultiSceneDeferredMetricsABGateStaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inventory = gate.load_small_inventory()

    def test_small_inventory_is_three_real_scenes_six_records_each(self) -> None:
        inventory = self.inventory
        self.assertEqual(len(inventory.scenes), 3)
        self.assertEqual(
            tuple(scene.scene_key for scene in inventory.scenes),
            gate.EXPECTED_SCENE_KEYS,
        )
        self.assertEqual([len(scene.refs) for scene in inventory.scenes], [6, 6, 6])
        self.assertEqual(len(inventory.relative_paths), 18)
        self.assertEqual(len(set(inventory.relative_paths)), 18)
        self.assertEqual(
            inventory.path_order_sha256, gate.EXPECTED_INPUT_PATH_ORDER_SHA256
        )
        self.assertEqual(
            inventory.raw_input_tree_sha256, gate.EXPECTED_RAW_INPUT_TREE_SHA256
        )
        self.assertEqual(
            [[path.rsplit("/", 1)[-1] for path in scene.relative_paths]
             for scene in inventory.scenes],
            [
                [f"0_{index}_grasp.npy" for index in range(80, 86)],
                [f"0_{index}_grasp.npy" for index in range(50, 56)],
                [f"0_{index}_grasp.npy" for index in range(0, 6)],
            ],
        )

    def test_assignment_has_two_persistent_tasks_and_three_whole_scenes(self) -> None:
        report = gate.assignment_report()
        self.assertTrue(report["passed"])
        self.assertEqual(report["worker_scene_indices"], [[0, 2], [1]])
        self.assertTrue(all(report["checks"].values()))

    def test_static_report_inherits_frozen_deferred_authority(self) -> None:
        report = gate.static_report()
        self.assertTrue(report["passed"])
        self.assertFalse(report["authorized_now"])
        self.assertTrue(all(report["checks"].values()))
        inherited = report["inherited_deferred_authority"]
        self.assertTrue(inherited["static_passed"])
        self.assertEqual(
            inherited["actual_sha256"], gate.EXPECTED_DEFERRED_AUTHORITY_SHA256
        )
        candidate = report["candidate"]
        self.assertEqual(candidate["normal_physical_flushes_expected"], 9)
        self.assertEqual(candidate["candidate_deferred_logical_calls_expected"], 9)
        self.assertEqual(candidate["candidate_physical_flushes_expected"], 3)
        self.assertEqual(candidate["candidate_physical_flushes_per_scene_chunk"], 1)
        self.assertEqual(candidate["admm_steps"], 100)
        self.assertFalse(candidate["early_stopping"])
        self.assertTrue(
            candidate[
                "matched_reset_explicitly_clears_process_constraint_cache"
            ]
        )

    def test_previous_three_files_remain_frozen(self) -> None:
        files = {
            gate.REPOSITORY
            / "tools/accel_lab/grasp_worker_hot_steady_deferred_metrics_p40_screen.py": (
                "3f9b4487a871f5f14d38addb2ebc1cff738269aaf07a528d396cb323dc12d0eb"
            ),
            gate.REPOSITORY
            / "tools/accel_lab/run_grasp_worker_hot_steady_deferred_metrics_p40_screen.sh": (
                "4e5036c3d95967ff4d64d10dfda8b160e2ad717a21da09f4868c676b43fd8ea3"
            ),
            gate.REPOSITORY
            / "tests/test_grasp_worker_hot_steady_deferred_metrics_p40_screen.py": (
                "3750107d996b87831ecc7e93d5723fe2bf22f58b757f29d5fca7eb2492b98f33"
            ),
        }
        for path, expected in files.items():
            self.assertEqual(gate._sha256_file(path), expected)

    def test_normal_and_candidate_configs_are_scientifically_identical(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            normal, candidate, hashes = gate.make_configs(
                root / "normal", root / "candidate"
            )
        self.assertEqual(hashes["normal"], hashes["candidate"])
        for config in (normal, candidate):
            grasp = config["op"]["grasp"]
            self.assertEqual(config["n_worker"], 2)
            self.assertEqual(grasp["gpus"], [0])
            self.assertEqual(grasp["process_per_gpu"], 2)
            self.assertEqual(grasp["worker_pool_mode"], "isolated_per_gpu")
            self.assertEqual(grasp["mesh_task_schedule"], "scene_local")
            self.assertEqual(grasp["qp_backend"], "clarabel_cpu")
            self.assertEqual(grasp["step"], 100)

    def test_normal_helper_observes_every_physical_flush_without_suppressing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runtime_metrics" / "worker-1.json"
            runtime = _FakeRuntime(path)

            def operation():
                for index in range(3):
                    runtime.counts["input"] = index + 1
                    runtime.flush()
                return "normal"

            result, audit, error = gate._execute_with_observed_normal_flush(
                runtime, operation, lambda: None, path
            )
            self.assertEqual(result, "normal")
            self.assertIsNone(error)
            self.assertEqual(audit["logical_flush_calls"], 3)
            self.assertEqual(audit["physical_flush_calls"], 3)
            self.assertEqual(runtime.physical_flushes, 3)
            self.assertNotIn("flush", runtime.__dict__)
            self.assertTrue(path.is_file())

    def test_candidate_helper_allows_repeated_scene_replacement_one_flush_each(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runtime_metrics" / "worker-1.json"
            runtime = _FakeRuntime(path)

            def first_scene():
                runtime.counts["input"] = 6
                for _ in range(3):
                    runtime.flush()
                return "first"

            first, audit1, error1 = gate._execute_with_deferred_scene_flush(
                runtime, first_scene, lambda: None, path
            )
            self.assertEqual(first, "first")
            self.assertIsNone(error1)
            self.assertEqual(audit1["deferred_logical_flush_calls"], 3)
            self.assertEqual(audit1["physical_flush_successes"], 1)
            self.assertIsNone(audit1["metrics_sha256_before"])
            self.assertTrue(audit1["metrics_file_created_or_replaced"])

            def second_scene():
                runtime.counts["input"] = 12
                for _ in range(3):
                    runtime.flush()
                return "second"

            second, audit2, error2 = gate._execute_with_deferred_scene_flush(
                runtime, second_scene, lambda: None, path
            )
            self.assertEqual(second, "second")
            self.assertIsNone(error2)
            self.assertEqual(audit2["deferred_logical_flush_calls"], 3)
            self.assertEqual(audit2["physical_flush_successes"], 1)
            self.assertIsNotNone(audit2["metrics_sha256_before"])
            self.assertTrue(audit2["metrics_file_created_or_replaced"])
            self.assertTrue(audit2["physical_flush_inside_scene_wall"])
            self.assertEqual(runtime.physical_flushes, 2)
            self.assertNotIn("flush", runtime.__dict__)

    def test_candidate_exception_path_restores_and_physically_flushes_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runtime_metrics" / "worker-1.json"
            runtime = _FakeRuntime(path)

            def operation():
                runtime.counts["exception_marker"] = 1
                runtime.flush()
                runtime.flush()
                raise gate.ExpectedDeferredProbeError("expected deferred finally probe")

            result, audit, error = gate._execute_with_deferred_scene_flush(
                runtime, operation, lambda: None, path
            )
            self.assertIsNone(result)
            self.assertEqual(
                error,
                "ExpectedDeferredProbeError: expected deferred finally probe",
            )
            self.assertEqual(audit["deferred_logical_flush_calls"], 2)
            self.assertEqual(audit["physical_flush_attempts"], 1)
            self.assertEqual(audit["physical_flush_successes"], 1)
            self.assertTrue(audit["physical_flush_inside_scene_wall"])
            self.assertEqual(runtime.physical_flushes, 1)
            self.assertNotIn("flush", runtime.__dict__)
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8"))["counts"][
                    "exception_marker"
                ],
                1,
            )

    def test_candidate_final_flush_precedes_scene_endpoint(self) -> None:
        source = inspect.getsource(gate._execute_with_deferred_scene_flush)
        restore = source.index('del runtime.__dict__["flush"]')
        physical = source.index("original_flush()")
        physical_end = source.index("physical_ended = time.perf_counter()")
        endpoint = source.index("endpoint = time.perf_counter()")
        self.assertLess(restore, physical)
        self.assertLess(physical, physical_end)
        self.assertLess(physical_end, endpoint)

    def test_matched_reset_explicitly_clears_process_constraint_cache(self) -> None:
        from dexonomy.qp import qp_single

        runtime = types.SimpleNamespace(
            cache={},
            counts={},
            timings={},
            histograms={},
            float_stats={},
            dtypes={},
        )
        fake_grasp = types.SimpleNamespace(
            _ISOLATED_WORKER_GPU_ID=0,
            _MUJOCO_MODEL_CACHE={},
            init_worker=mock.Mock(),
            mesh_query_runtime=mock.Mock(return_value=runtime),
        )
        previous = dict(qp_single._PROCESS_CONSTRAINT_CACHE)
        try:
            qp_single._PROCESS_CONSTRAINT_CACHE.clear()
            qp_single._PROCESS_CONSTRAINT_CACHE[("cuda:0", 16)] = object()
            report = gate._matched_process_scientific_reset(fake_grasp)
            self.assertTrue(report["passed"])
            self.assertEqual(
                report["process_constraint_entries_before_explicit_clear"], 1
            )
            self.assertEqual(
                report["process_constraint_entries_after_explicit_clear"], 0
            )
            self.assertEqual(qp_single._PROCESS_CONSTRAINT_CACHE, {})
            fake_grasp.init_worker.assert_called_once_with(0, True)
        finally:
            qp_single._PROCESS_CONSTRAINT_CACHE.clear()
            qp_single._PROCESS_CONSTRAINT_CACHE.update(previous)

    def test_cumulative_metrics_compare_all_deterministic_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            normal = root / "normal/runtime_metrics"
            candidate = root / "candidate/runtime_metrics"
            normal.mkdir(parents=True)
            candidate.mkdir(parents=True)
            for pid in (101, 202):
                left = _metric_payload(pid, timing_scale=1.0, memory=1000 + pid)
                right = _metric_payload(pid, timing_scale=0.7, memory=2000 + pid)
                (normal / f"worker-{pid}.json").write_text(
                    json.dumps(left), encoding="utf-8"
                )
                (candidate / f"worker-{pid}.json").write_text(
                    json.dumps(right), encoding="utf-8"
                )
            report = gate.compare_cumulative_metrics(root / "normal", root / "candidate")
        self.assertTrue(report["passed"])
        self.assertTrue(report["checks"]["aggregate_counts_exact"])
        self.assertEqual(report["normal_counts"]["input_wall_logical_count"], 18)
        self.assertEqual(report["normal_counts"]["qp_call_count"], 1800)
        self.assertTrue(
            all(
                row["checks"]["all_deterministic_cumulative_fields_exact"]
                for row in report["workers"]
            )
        )
        self.assertIn("timings_seconds", report["volatile_policy"]["numeric_values_not_compared"])

    def test_runtime_uses_native_scene_chunks_barrier_reset_exactness_and_cleanup(self) -> None:
        worker = inspect.getsource(gate._ab_worker)
        build = inspect.getsource(gate._build_chunk)
        runtime = inspect.getsource(gate.run_runtime)
        pool = inspect.getsource(gate._PersistentABPool)
        self.assertIn("grasp.SceneTaskChunk", build)
        self.assertIn("grasp._isolated_scene_chunk_worker", inspect.getsource(gate._run_worker_mode))
        self.assertIn("_BASELINE_READY_QUEUE.put", worker)
        self.assertIn("_CANDIDATE_RELEASE_EVENT.wait", worker)
        self.assertEqual(
            worker.count("_matched_process_scientific_reset(grasp)"), 2
        )
        reset = inspect.getsource(gate._matched_process_scientific_reset)
        self.assertIn("grasp.init_worker(0, True)", reset)
        self.assertIn("qp_single._PROCESS_CONSTRAINT_CACHE.clear()", reset)
        self.assertIn(
            '"process_constraint_cache_empty_after_explicit_clear"', reset
        )
        self.assertIn("paired_scene_checks", worker)
        self.assertIn("_run_expected_exception_probe", worker)
        self.assertIn("_compare_scientific_outputs", runtime)
        self.assertIn("compare_cumulative_metrics", runtime)
        self.assertIn("immutable_before", runtime)
        self.assertIn("immutable_after", runtime)
        self.assertIn("all_worker_processes_reaped", pool)

    def test_fresh_root_rejects_outside_and_existing_paths(self) -> None:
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

    def test_launcher_pins_uuid_resources_private_mps_and_cleanup(self) -> None:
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
