import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from dexonomy.data import hand_loader


class _FakeVisEnv:
    def __init__(self, hand_cfg):
        self.hand_cfg = hand_cfg

    def get_body_id(self, name):
        return 0

    def forward_kinematics(self, qpos):
        return np.eye(3, dtype=np.float32)[None], np.zeros((1, 3), np.float32)


def _template_data(name, n_evo, marker):
    # Different non-collinear normals make the deterministic contact choice
    # observable in rot_c2h/hand_cpn_c.
    contacts = np.array(
        [
            [0.01 + marker, 0.00, 0.00, 1.0, 0.0, 0.0],
            [0.00, 0.02 + marker, 0.00, 0.0, 1.0, 0.0],
            [0.00, 0.00, 0.03 + marker, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return {
        "tmpl_name": name,
        "hand_cbody": ["body"],
        "required_cbody": [["body"]],
        "grasp_qpos": np.array(
            [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, marker]],
            dtype=np.float32,
        ),
        "hand_cpn_w": contacts,
        "n_evo": np.array([n_evo], dtype=np.float32),
    }


def _save_template(path, name, n_evo, marker):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, _template_data(name, n_evo, marker))


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DeterministicHandTemplateLoaderTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.name = "template"
        self.init_dir = self.root / "initial"
        self.snapshot0 = self.root / "snapshot_00"
        self.snapshot1 = self.root / "snapshot_01"
        self.published = self.root / "published_new_tmpl"
        self.skeleton = self.root / "skeleton.yaml"
        self.skeleton.write_text("unused by mocked loader\n")

        _save_template(self.init_dir / f"{self.name}.npy", self.name, 0, 0.0)
        _save_template(
            self.snapshot0 / self.name / "scene_z" / "z.npy",
            self.name,
            1,
            0.1,
        )
        for index, relative in enumerate(
            ["scene_c/c.npy", "scene_a/a.npy", "scene_d/d.npy", "scene_b/b.npy"]
        ):
            _save_template(
                self.snapshot1 / self.name / relative,
                self.name,
                1 + index % 2,
                0.2 + index / 10,
            )
        # Epoch 1 contains all templates through epoch 0 plus its new records.
        inherited = self.snapshot1 / self.name / "scene_z" / "z.npy"
        inherited.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(
            os.path.relpath(
                self.snapshot0 / self.name / "scene_z" / "z.npy",
                inherited.parent,
            ),
            inherited,
        )
        os.symlink(self.snapshot0.name, self.published)

        self.patchers = [
            mock.patch.object(hand_loader, "MuJoCo_VisEnv", _FakeVisEnv),
            mock.patch.object(hand_loader, "HandCfg", lambda xml_path: xml_path),
            mock.patch.object(
                hand_loader,
                "load_yaml",
                lambda path: {"body": [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]]},
            ),
        ]
        for patcher in self.patchers:
            patcher.start()

    def tearDown(self):
        for patcher in reversed(self.patchers):
            patcher.stop()
        self.temp_dir.cleanup()

    def _loader(self, max_buffer=1024, seed=12):
        return hand_loader.HandTemplateLoader(
            xml_path="unused.xml",
            skt_path=str(self.skeleton),
            tmpl_name=self.name,
            init_tmpl_dir=str(self.init_dir),
            new_tmpl_dir=str(self.published),
            max_data_buffer=max_buffer,
            n_worker=8,
            deterministic_snapshot=True,
            deterministic_seed=seed,
        )

    def _activate(self, snapshot):
        replacement = self.root / ".published.next"
        os.symlink(snapshot.name, replacement)
        os.replace(replacement, self.published)

    def test_snapshot_is_synchronous_and_new_epoch_isolation_is_strict(self):
        first = self._loader()
        self.assertIsNone(first.consumer_pool)
        self.assertIsNone(first.producer_thread)
        self.assertFalse(first.running)
        self.assertEqual(len(first.data_buffer["hand_path"]), 2)

        first_paths_before = tuple(first.data_buffer["hand_path"])
        self._activate(self.snapshot1)
        # An active publication change cannot leak into an existing loader.
        self.assertEqual(tuple(first.data_buffer["hand_path"]), first_paths_before)

        second = self._loader()
        second_relative = [
            os.path.relpath(path, self.snapshot1).replace(os.sep, "/")
            for path in second.data_buffer["hand_path"][1:]
        ]
        self.assertEqual(second_relative, sorted(second_relative))
        self.assertEqual(len(second_relative), 5)
        # Evolution metadata is carried through unchanged.  Eligibility remains
        # the evaluator/publisher's max_evo responsibility, as in legacy mode.
        for path, actual in zip(
            second.data_buffer["hand_path"], second.data_buffer["n_evo"]
        ):
            expected = np.load(path, allow_pickle=True).item()["n_evo"]
            self.assertTrue(np.array_equal(expected, actual.numpy()))

    def test_feature_is_additive_and_legacy_mode_remains_the_default(self):
        loader = hand_loader.HandTemplateLoader(
            xml_path="unused.xml",
            skt_path=str(self.skeleton),
            tmpl_name=self.name,
            init_tmpl_dir=str(self.init_dir),
            new_tmpl_dir=None,
            n_worker=1,
        )
        try:
            self.assertFalse(loader.deterministic_snapshot)
            self.assertIsNotNone(loader.consumer_pool)
            self.assertIsNotNone(loader.producer_thread)
            self.assertTrue(loader.running)
            sample = loader.get_batched_data(torch.Size([2]), torch.device("cpu"))
            self.assertEqual(sample["grasp_qpos"].shape[0], 2)
        finally:
            loader.stop()

    def test_bounded_reservoir_is_reproducible_and_pins_initial_template(self):
        self._activate(self.snapshot1)
        np.random.seed(1)
        torch.manual_seed(1)
        first = self._loader(max_buffer=3, seed=97)
        np.random.seed(999)
        torch.manual_seed(999)
        second = self._loader(max_buffer=3, seed=97)

        self.assertEqual(len(first.data_buffer["hand_path"]), 3)
        self.assertEqual(first.snapshot_path_list, second.snapshot_path_list)
        self.assertEqual(
            first.data_buffer["hand_path"][0],
            str(self.init_dir / f"{self.name}.npy"),
        )
        for key in first.data_buffer:
            left = first.data_buffer[key]
            right = second.data_buffer[key]
            self.assertEqual(len(left), len(right))
            for left_item, right_item in zip(left, right):
                if isinstance(left_item, torch.Tensor):
                    self.assertTrue(torch.equal(left_item, right_item), key)
                else:
                    self.assertEqual(left_item, right_item)

    def test_sampling_is_stateless_from_global_rng_and_resume_order(self):
        self._activate(self.snapshot1)
        loader = self._loader(max_buffer=6, seed=1234)
        expected = loader.get_batched_data(
            torch.Size([32, 8]), torch.device("cpu"), sample_key="epoch=2\0batch=A"
        )

        # Consume unrelated global RNG and another loader sample.  Replaying the
        # same logical batch must still choose exactly the same templates.
        torch.randint(0, 100, (1000,))
        loader.get_batched_data(
            torch.Size([32, 8]), torch.device("cpu"), sample_key="epoch=2\0batch=B"
        )
        actual = loader.get_batched_data(
            torch.Size([32, 8]), torch.device("cpu"), sample_key="epoch=2\0batch=A"
        )
        for key, value in expected.items():
            if isinstance(value, torch.Tensor):
                self.assertTrue(torch.equal(value, actual[key]), key)

        with self.assertRaisesRegex(ValueError, "stable sample_key"):
            loader.get_batched_data(torch.Size([1]), torch.device("cpu"))

    def test_loading_and_sampling_do_not_modify_template_files(self):
        self._activate(self.snapshot1)
        files = [self.init_dir / f"{self.name}.npy", *self.snapshot1.rglob("*.npy")]
        before = {str(path): _sha256(path) for path in files}
        loader = self._loader(max_buffer=6)
        loader.get_batched_data(
            torch.Size([10, 10]), torch.device("cpu"), sample_key="read-only"
        )
        after = {str(path): _sha256(path) for path in files}
        self.assertEqual(before, after)

    def test_invalid_buffer_and_bad_snapshot_data_fail_fast(self):
        with self.assertRaisesRegex(ValueError, "max_data_buffer"):
            self._loader(max_buffer=0)

        self._activate(self.snapshot1)
        bad_path = self.snapshot1 / self.name / "bad" / "bad.npy"
        _save_template(bad_path, "different-template", 1, 0.9)
        with self.assertRaisesRegex(RuntimeError, "synchronously load"):
            self._loader()


if __name__ == "__main__":
    unittest.main()
