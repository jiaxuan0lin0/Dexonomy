import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from omegaconf import OmegaConf

import dexonomy.op.gen_grasp_admm as grasp_module
from tools.check_grasp_scene_local_64_ab_exact import (
    GPU_IDS,
    PROCESS_PER_GPU,
    _aggregate_worker_metrics,
    _compare_complete_trees,
    _full_mode_config,
    _inventory_normal_scenes,
    _run_operate_mode,
    _validate_path_log,
)


class SceneLocal64InventoryTest(unittest.TestCase):
    def test_inventory_and_path_log_preserve_complete_canonical_scene_blocks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "init"
            for template in ("template-a", "template-b", "template-c"):
                for scene in ("scene-0", "scene-1"):
                    leaf = root / template / scene
                    leaf.mkdir(parents=True, exist_ok=True)
                    (leaf / "0.npy").touch()
            with mock.patch.object(
                np,
                "load",
                side_effect=AssertionError("inventory decoded an input"),
            ):
                inventory = _inventory_normal_scenes(
                    root, expected_scenes=2, expected_records_per_scene=3
                )
            self.assertEqual(len(inventory.scene_by_path), 6)
            log = Path(directory) / "path_log.txt"
            reversed_scene_blocks = tuple(
                path
                for scene in reversed(inventory.ordered_scenes)
                for path in inventory.paths_by_scene[scene]
            )
            log.write_text("\n".join(reversed_scene_blocks) + "\n")
            result = _validate_path_log(log, inventory)
            self.assertTrue(result["passed"], result["errors"])
            self.assertEqual(result["complete_scene_blocks"], 2)
            self.assertTrue(result["set_equals_normal_input_tree"])


class SceneLocal64DispatchTest(unittest.TestCase):
    def test_baseline_injects_scalar_worker_candidate_uses_default(self):
        default_worker = object()
        scalar_worker = object()
        observed = []

        def pools(*args, worker_fn=default_worker, **kwargs):
            observed.append(worker_fn)
            return 7

        module = types.SimpleNamespace(
            _run_scene_local_gpu_pools=pools,
            _isolated_scene_chunk_scalar_oracle_worker=scalar_worker,
        )

        def operate(_cfg, _cfg_dict, *, process_per_gpu):
            self.assertEqual(process_per_gpu, PROCESS_PER_GPU)
            return module._run_scene_local_gpu_pools((), (), process_per_gpu)

        module._operate_scene_local_grasp = operate
        self.assertEqual(
            _run_operate_mode("baseline_scalar_oracle", module, {}, {}), 7
        )
        self.assertIs(module._run_scene_local_gpu_pools, pools)
        self.assertEqual(
            _run_operate_mode("candidate_default", module, {}, {}), 7
        )
        self.assertEqual(observed, [scalar_worker, default_worker])


class SceneLocal64MetricsAndCompareTest(unittest.TestCase):
    def test_worker_metrics_are_summed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(2):
                (root / f"worker-{index}.json").write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "pid": 100 + index,
                            "counts": {"input_wall_logical_count": index + 2},
                            "timings_seconds": {"input_wall_seconds": index + 0.5},
                            "histograms": {"nc": {"6": index + 1}},
                            "float_stats": {},
                        }
                    )
                )
            result = _aggregate_worker_metrics(root)
            self.assertTrue(result["passed"])
            self.assertEqual(result["worker_file_count"], 2)
            self.assertEqual(result["counts"]["input_wall_logical_count"], 5)
            self.assertEqual(result["timings_seconds"]["input_wall_seconds"], 2.0)
            self.assertEqual(result["histograms"]["nc"]["6"], 3)

    def test_complete_tree_comparison_reads_raw_and_nested_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            value = {"nested": {"value": np.asarray([1.0], dtype=np.float64)}}
            for mode in ("serial", "batch2"):
                grasp = root / mode / "grasp_data" / "template" / "scene"
                debug = root / mode / "debug" / "template" / "scene"
                grasp.mkdir(parents=True)
                debug.mkdir(parents=True)
                np.save(grasp / "0.npy", value)
                (debug / "0.txt").write_bytes(b"exact-debug")
            result = _compare_complete_trees(root)
            self.assertTrue(result["exact"])
            self.assertTrue(result["raw_output_npy_bytes_equal"])
            self.assertTrue(result["recursive_nested_atol0_rtol0"])
            self.assertTrue(result["full_raw_file_read_was_not_skipped"])


class SceneLocal64ConfigTest(unittest.TestCase):
    def test_config_is_fixed_four_gpu_p12_whole_scene_step100_normal_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile = root / "profile.yaml"
            OmegaConf.save(
                OmegaConf.create(
                    {
                        "hand_name": "sharpa",
                        "op_name": "grasp_admm",
                        "strict_worker_errors": True,
                        "legacy_api": False,
                        "tmpl_upd_mode": "hybrid",
                        "op": {"grasp": {}},
                    }
                ),
                profile,
            )
            input_root = root / "input"
            input_root.mkdir()
            cfg, resolved = _full_mode_config(
                profile, input_root, root / "output"
            )
            grasp = resolved["op"]["grasp"]
            self.assertEqual(tuple(grasp["gpus"]), GPU_IDS)
            self.assertEqual(grasp["process_per_gpu"], 12)
            self.assertEqual(grasp["mesh_task_schedule"], "scene_local")
            self.assertEqual(grasp["scene_test_target_tasks_per_worker"], 0)
            self.assertIsNone(grasp["packed_input_manifest"])
            self.assertEqual(grasp["step"], 100)
            self.assertIsNotNone(
                grasp_module._batch2_scene_config_signature(
                    ("/input/template/scene/0.npy", resolved, 0)
                )
            )
            self.assertEqual(cfg.op.grasp.process_per_gpu, 12)


if __name__ == "__main__":
    unittest.main()
