import hashlib
import os
from pathlib import Path
import sys
import tempfile
import types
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
    return {
        "tmpl_name": name,
        "hand_cbody": ["body"],
        "required_cbody": [["body"]],
        "grasp_qpos": np.array(
            [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, marker]], dtype=np.float32
        ),
        "hand_cpn_w": np.array(
            [
                [0.01, 0.00, 0.00, 1.0, 0.0, 0.0],
                [0.00, 0.02, 0.00, 0.0, 1.0, 0.0],
                [0.00, 0.00, 0.03, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        ),
        "n_evo": np.array([n_evo], dtype=np.float32),
    }


class _FakeCatalogReader:
    catalogs = {}
    closed = []

    def __init__(self, path):
        self.path = os.fspath(path)
        self._records = self.catalogs[self.path]
        self.record_count = len(self._records)

    def iter_refs(self):
        for index in range(self.record_count):
            yield {
                "logical_path": f"template/epoch/record-{index:04d}.npy",
                "index": index,
            }

    def load_dict(self, ref):
        # Return a fresh mapping as a real exact-record decoder would.
        return dict(self._records[ref["index"]])

    def close(self):
        self.closed.append(self.path)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class HandTemplateLoaderCatalogTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.name = "template"
        self.init_dir = self.root / "initial"
        self.init_dir.mkdir()
        self.init_path = self.init_dir / f"{self.name}.npy"
        np.save(self.init_path, _template_data(self.name, 0, -1.0))
        self.skeleton = self.root / "skeleton.yaml"
        self.skeleton.write_text("read-only skeleton\n")
        self.catalog_path = self.root / "templates.catalog"
        self.catalog_path.write_bytes(b"immutable catalog sentinel\n")
        self.snapshot = self.root / "snapshot"

        # Deliberately exceed the legacy 1,024-template cache limit.
        _FakeCatalogReader.catalogs[str(self.catalog_path)] = [
            _template_data(self.name, 1 + index % 2, float(index))
            for index in range(1100)
        ]
        _FakeCatalogReader.closed.clear()
        snapshot_record = self.snapshot / "template/epoch/record-0000.npy"
        snapshot_record.parent.mkdir(parents=True)
        np.save(snapshot_record, _FakeCatalogReader.catalogs[str(self.catalog_path)][0])
        fake_catalog_module = types.ModuleType("dexonomy.util.template_catalog")
        fake_catalog_module.TemplateCatalogReader = _FakeCatalogReader
        self.patchers = [
            mock.patch.object(hand_loader, "MuJoCo_VisEnv", _FakeVisEnv),
            mock.patch.object(hand_loader, "HandCfg", lambda xml_path: xml_path),
            mock.patch.object(
                hand_loader,
                "load_yaml",
                lambda path: {"body": [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]]},
            ),
            mock.patch.dict(
                sys.modules,
                {"dexonomy.util.template_catalog": fake_catalog_module},
            ),
        ]
        for patcher in self.patchers:
            patcher.start()

    def tearDown(self):
        for patcher in reversed(self.patchers):
            patcher.stop()
        _FakeCatalogReader.catalogs.pop(str(self.catalog_path), None)
        self.temp_dir.cleanup()

    def _loader(self, seed=77):
        return hand_loader.HandTemplateLoader(
            xml_path="unused.xml",
            skt_path=str(self.skeleton),
            tmpl_name=self.name,
            init_tmpl_dir=str(self.init_dir),
            new_tmpl_dir=None,
            # Catalog mode must ignore this legacy cache bound.
            max_data_buffer=4,
            n_worker=8,
            deterministic_snapshot=True,
            deterministic_seed=seed,
            template_catalog_path=str(self.catalog_path),
        )

    def test_full_catalog_forms_contiguous_bank_and_samples_above_1023(self):
        before = {
            path: _sha256(path)
            for path in (self.init_path, self.skeleton, self.catalog_path)
        }
        loader = self._loader()

        self.assertTrue(loader.catalog_mode)
        self.assertIsNone(loader.consumer_pool)
        self.assertFalse(loader.running)
        self.assertEqual(loader.catalog_candidate_count, 1100)
        self.assertEqual(loader.catalog_loaded_count, 1100)
        self.assertEqual(loader.template_candidate_count, 1101)
        self.assertEqual(loader.template_loaded_count, 1101)
        self.assertEqual(loader.catalog_bank["grasp_qpos"].shape, (1101, 8))
        for value in loader.catalog_bank.values():
            self.assertTrue(value.is_contiguous())

        first = loader.get_batched_data(
            torch.Size([16, 1024]), torch.device("cpu"), sample_key="epoch=1/batch=A"
        )
        # The final qpos element is the record marker.  Seeing a value above
        # 1023 proves randint/gather spans the complete catalog, not a 1024 cap.
        self.assertGreater(float(first["grasp_qpos"][..., -1].max()), 1023.0)
        self.assertEqual(first["grasp_qpos"].shape, (16, 1024, 8))

        # Sampling is replayable and independent of unrelated global RNG use.
        torch.randint(0, 1000, (1000,))
        second = loader.get_batched_data(
            torch.Size([16, 1024]), torch.device("cpu"), sample_key="epoch=1/batch=A"
        )
        for key, value in first.items():
            if isinstance(value, torch.Tensor):
                self.assertTrue(torch.equal(value, second[key]), key)

        after = {
            path: _sha256(path)
            for path in (self.init_path, self.skeleton, self.catalog_path)
        }
        self.assertEqual(before, after)
        self.assertEqual(_FakeCatalogReader.closed, [str(self.catalog_path)])

    def test_catalog_sampling_requires_a_stable_key(self):
        loader = self._loader()
        with self.assertRaisesRegex(ValueError, "stable sample_key"):
            loader.get_batched_data(torch.Size([1]), torch.device("cpu"))

    def test_catalog_preprocessing_is_bitwise_equal_to_snapshot(self):
        catalog_loader = self._loader(seed=991)
        snapshot_loader = hand_loader.HandTemplateLoader(
            xml_path="unused.xml",
            skt_path=str(self.skeleton),
            tmpl_name=self.name,
            init_tmpl_dir=str(self.init_dir),
            new_tmpl_dir=str(self.snapshot),
            max_data_buffer=2,
            n_worker=1,
            deterministic_snapshot=True,
            deterministic_seed=991,
        )

        # Index zero is the original template in both modes; index one is the
        # same evolved template addressed by the same snapshot logical path.
        for key in ("rot_c2h", "trans_c2h", "hand_cpn_c"):
            self.assertTrue(
                torch.equal(
                    catalog_loader.catalog_bank[key][1],
                    snapshot_loader.data_buffer[key][1],
                ),
                key,
            )


if __name__ == "__main__":
    unittest.main()
