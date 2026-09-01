from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

import numpy as np
from omegaconf import OmegaConf

from tools import check_grasp_scene_local_64_candidate_workers_exact as gate


class GraspSceneLocal64CandidateWorkersExactTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_config_uses_dynamic_four_gpu_worker_count_and_fixed_profile(self):
        profile = self.root / "profile.yaml"
        profile.write_text("op:\n  grasp: {}\n", encoding="utf-8")
        input_root = self.root / "input"
        input_root.mkdir()
        _cfg, resolved = gate._candidate_config(
            profile, input_root, self.root / "candidate", 16
        )
        self.assertEqual(resolved["n_worker"], 64)
        self.assertEqual(resolved["op"]["grasp"]["gpus"], [0, 1, 2, 3])
        self.assertEqual(resolved["op"]["grasp"]["process_per_gpu"], 16)
        self.assertEqual(resolved["op"]["grasp"]["step"], 100)
        self.assertEqual(
            resolved["op"]["grasp"]["mesh_task_schedule"], "scene_local"
        )
        self.assertEqual(
            resolved["op"]["grasp"]["scene_test_target_tasks_per_worker"], 0
        )

    def test_reference_must_be_passing_four_gpu_p12_candidate(self):
        input_root = self.root / "input"
        input_root.mkdir()
        profile = self.root / "profile.yaml"
        profile.write_text("fixture\n", encoding="utf-8")
        artifact = self.root / "reference"
        (artifact / "batch2" / "grasp_data").mkdir(parents=True)
        report = {
            "all_exact": True,
            "input_root": str(input_root.resolve()),
            "profile_config": str(profile.resolve()),
            "execution_profile": {
                "gpus": [0, 1, 2, 3],
                "process_per_gpu": 12,
                "step": 100,
            },
            "input_inventory": {"input_count": 21120},
            "candidate": {"physical_wall_seconds": 725.0},
        }
        gate._write_json_atomic(artifact / "report.json", report)
        resolved = gate._resolve_reference(artifact, input_root, profile)
        self.assertEqual(resolved[1], (artifact / "batch2").resolve())
        self.assertEqual(resolved[3], 725.0)

        report["execution_profile"]["process_per_gpu"] = 16
        gate._write_json_atomic(artifact / "report.json", report)
        with self.assertRaisesRegex(RuntimeError, "P12"):
            gate._resolve_reference(artifact, input_root, profile)

    def test_candidate_gate_requires_exactly_four_times_processes_workers(self):
        cfg = OmegaConf.create({"log_path": str(self.root / "path_log.txt")})
        inventory = SimpleNamespace()
        metrics = {
            "passed": True,
            "worker_file_count": 64,
            "unique_worker_pid_count": 64,
            "counts": {"input_wall_logical_count": 21120},
        }
        module = SimpleNamespace(
            _operate_scene_local_grasp=lambda *_args, **_kwargs: 21120
        )
        with (
            mock.patch.object(gate, "_validate_path_log", return_value={"passed": True}),
            mock.patch.object(gate, "_aggregate_worker_metrics", return_value=metrics),
        ):
            result = gate._run_candidate(
                module, cfg, self.root / "candidate", inventory, 16
            )
        self.assertTrue(result["logical_input_exactly_once"])
        self.assertEqual(result["worker_count"]["expected"], 64)
        self.assertTrue(result["worker_count"]["exact"])

        metrics["worker_file_count"] = 63
        with (
            mock.patch.object(gate, "_validate_path_log", return_value={"passed": True}),
            mock.patch.object(gate, "_aggregate_worker_metrics", return_value=metrics),
        ):
            result = gate._run_candidate(
                module, cfg, self.root / "candidate", inventory, 16
            )
        self.assertFalse(result["worker_count"]["exact"])

    def test_complete_tree_compare_checks_paths_raw_bytes_and_nested_values(self):
        reference = self.root / "reference"
        candidate = self.root / "candidate"
        for root in (reference, candidate):
            (root / "grasp_data" / "family" / "scene").mkdir(parents=True)
            (root / "debug").mkdir(parents=True)
            np.save(
                root / "grasp_data" / "family" / "scene" / "000.npy",
                {"grasp_qpos": np.asarray([1.0, 2.0]), "value": np.int64(3)},
                allow_pickle=True,
            )
            (root / "debug" / "trace.bin").write_bytes(b"same-debug")
        exact = gate._compare_candidate_trees(reference, candidate)
        self.assertTrue(exact["exact"])
        self.assertTrue(exact["output_relative_paths_equal"])
        self.assertTrue(exact["raw_output_npy_bytes_equal"])
        self.assertTrue(exact["recursive_nested_atol0_rtol0"])

        np.save(
            candidate / "grasp_data" / "family" / "scene" / "000.npy",
            {"grasp_qpos": np.asarray([1.0, 2.5]), "value": np.int64(3)},
            allow_pickle=True,
        )
        changed = gate._compare_candidate_trees(reference, candidate)
        self.assertFalse(changed["exact"])
        self.assertFalse(changed["raw_output_npy_bytes_equal"])
        self.assertFalse(changed["recursive_nested_atol0_rtol0"])


if __name__ == "__main__":
    unittest.main()
