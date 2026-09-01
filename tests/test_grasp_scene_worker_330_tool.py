import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from omegaconf import OmegaConf

import dexonomy.op.gen_grasp_admm as grasp_module
from tools.check_grasp_scene_worker_330_exact import (
    EXPECTED_SCENE_INPUTS,
    _CandidateDispatchTracker,
    _PhysicalInputLoadTracker,
    _accounting_gate,
    _complete_scene_filename_major,
    _prepare_artifact_root,
    _run_mode_worker,
    _scene_config_dict,
)


class SceneWorker330SelectionTest(unittest.TestCase):
    def test_complete_scene_uses_production_filename_major_order_without_decode(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "init"
            templates = [f"template-{index:02d}" for index in range(33)]
            filenames = [f"0_{index:02d}_grasp.npy" for index in range(10)]
            for template in templates:
                scene = root / template / "object" / "floating" / "scale001"
                scene.mkdir(parents=True)
                for filename in filenames:
                    (scene / filename).touch()

            with mock.patch.object(
                np,
                "load",
                side_effect=AssertionError("scene selection decoded an input"),
            ):
                scene_key, paths = _complete_scene_filename_major(root)

            expected = tuple(
                str(
                    (
                        root
                        / template
                        / "object"
                        / "floating"
                        / "scale001"
                        / filename
                    ).resolve()
                )
                for filename in filenames
                for template in templates
            )
            self.assertEqual(scene_key, ("object", "floating", "scale001"))
            self.assertEqual(len(paths), EXPECTED_SCENE_INPUTS)
            self.assertEqual(paths, expected)

    def test_artifact_root_must_be_fresh(self):
        with tempfile.TemporaryDirectory() as directory:
            existing = Path(directory) / "existing"
            existing.mkdir()
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                _prepare_artifact_root(existing)
            fresh = Path(directory) / "fresh"
            self.assertEqual(_prepare_artifact_root(fresh), fresh.resolve())
            self.assertTrue(fresh.is_dir())


class SceneWorker330ExecutionTest(unittest.TestCase):
    def test_mode_dispatch_calls_only_named_scene_workers_with_same_chunk(self):
        chunk = object()
        module = types.SimpleNamespace(
            _isolated_scene_chunk_scalar_oracle_worker=mock.Mock(
                return_value=["baseline"]
            ),
            _isolated_scene_chunk_worker=mock.Mock(return_value=["candidate"]),
        )
        self.assertEqual(
            _run_mode_worker("baseline_scalar_oracle", module, chunk),
            ["baseline"],
        )
        module._isolated_scene_chunk_scalar_oracle_worker.assert_called_once_with(
            chunk
        )
        module._isolated_scene_chunk_worker.assert_not_called()

        self.assertEqual(
            _run_mode_worker("candidate_default", module, chunk),
            ["candidate"],
        )
        module._isolated_scene_chunk_worker.assert_called_once_with(chunk)

    def test_physical_input_tracker_counts_only_target_reads_and_restores_numpy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            targets = tuple(str(root / f"target-{index}.npy") for index in range(2))
            other = root / "other.npy"
            for index, path in enumerate((*targets, str(other))):
                np.save(path, {"index": index})

            original = np.load
            tracker = _PhysicalInputLoadTracker(targets)
            tracker.install()
            try:
                for path in targets:
                    np.load(path, allow_pickle=True).item()
                np.load(other, allow_pickle=True).item()
            finally:
                tracker.restore()
            report = tracker.report()
            self.assertIs(np.load, original)
            self.assertEqual(report["physical_load_call_count"], 2)
            self.assertEqual(report["unique_physically_loaded_count"], 2)
            self.assertEqual(report["minimum_loads_per_input"], 1)
            self.assertEqual(report["maximum_loads_per_input"], 1)
            self.assertGreaterEqual(report["physical_input_load_seconds"], 0.0)

    def test_candidate_tracker_reports_actual_pairs_and_odd_scalar_tail(self):
        def count(data):
            return len(data["hand_cbody"])

        module = types.SimpleNamespace()
        module._preloaded_grasp_record = lambda param: param[3]
        module._grasp_record_contact_count = count
        module._batch2_scene_compatibility_key = lambda param, record: (
            "profile",
            count(record.data),
        )
        original_batch = mock.Mock(return_value=["a", "b"])
        original_scalar = mock.Mock(return_value="c")
        module._batch2_grasp = original_batch
        module._scene_scalar_grasp = original_scalar
        records = [
            types.SimpleNamespace(data={"hand_cbody": ["x"] * 6})
            for _ in range(3)
        ]
        params = tuple((str(index), {}, 0, record) for index, record in enumerate(records))

        tracker = _CandidateDispatchTracker(module)
        tracker.install()
        try:
            self.assertEqual(module._batch2_grasp(params[:2]), ["a", "b"])
            self.assertEqual(module._scene_scalar_grasp(params[2]), "c")
        finally:
            tracker.restore()
        report = tracker.report()
        self.assertIs(module._batch2_grasp, original_batch)
        self.assertIs(module._scene_scalar_grasp, original_scalar)
        self.assertEqual(report["dynamic_pair_count"], 1)
        self.assertEqual(report["odd_scalar_count"], 1)
        self.assertEqual(report["incompatible_scalar_count"], 0)
        self.assertEqual(report["accounted_logical_input_count"], 3)
        self.assertEqual(report["pair_count_by_nc"], {"6": 1})
        self.assertEqual(report["odd_scalar_count_by_nc"], {"6": 1})

    def test_accounting_gate_requires_canonical_order_and_exactly_once(self):
        paths = tuple(f"/input/{index}.npy" for index in range(330))
        baseline = {
            "returned": list(paths),
            "input_loads": {"exactly_once": True},
            "input_wall_logical_count": 330,
        }
        candidate = {
            "returned": list(paths),
            "input_loads": {"exactly_once": True},
            "input_wall_logical_count": 330,
            "dispatch": {
                "accounted_logical_input_count": 330,
                "incompatible_scalar_count": 0,
            },
        }
        self.assertTrue(_accounting_gate(baseline, candidate, paths)["passed"])
        candidate["returned"] = list(reversed(paths))
        result = _accounting_gate(baseline, candidate, paths)
        self.assertFalse(result["passed"])
        self.assertFalse(result["candidate_returned_canonical_order"])


class SceneWorker330ConfigTest(unittest.TestCase):
    def test_gate_forces_step100_validated_profile_and_distinct_metrics_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile = root / "profile.yaml"
            OmegaConf.save(
                OmegaConf.create(
                    {
                        "hand_name": "sharpa",
                        "op_name": "grasp_admm",
                        "strict_worker_errors": False,
                        "legacy_api": True,
                        "tmpl_upd_mode": "real",
                        "op": {"grasp": {}},
                    }
                ),
                profile,
            )
            input_root = root / "input"
            input_root.mkdir()
            first_root = root / "first"
            second_root = root / "second"
            first = _scene_config_dict(profile, input_root, first_root, 2)
            second = _scene_config_dict(profile, input_root, second_root, 2)

            grasp = first["op"]["grasp"]
            self.assertEqual(grasp["step"], 100)
            self.assertEqual(grasp["step_obj"], 1)
            self.assertEqual(grasp["step_hand"], 1)
            self.assertEqual(grasp["substep"], 10)
            self.assertEqual(grasp["runtime_backend"], "exact_cache")
            self.assertEqual(grasp["mesh_query_backend"], "warp_raw")
            self.assertEqual(grasp["mujoco_model_backend"], "scene_cache")
            self.assertEqual(first["tmpl_upd_mode"], "hybrid")
            self.assertFalse(first["legacy_api"])
            self.assertNotEqual(
                first["op"]["grasp"]["runtime_metrics_dir"],
                second["op"]["grasp"]["runtime_metrics_dir"],
            )
            self.assertIsNotNone(
                grasp_module._batch2_scene_config_signature(
                    ("/input/template/scene/0.npy", first, 2)
                )
            )


if __name__ == "__main__":
    unittest.main()
