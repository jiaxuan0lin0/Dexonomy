import copy
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from omegaconf import OmegaConf

import dexonomy.op.gen_grasp_admm as grasp_module
import dexonomy.util.packed_dataset as packed_module
from dexonomy.util.packed_dataset import (
    PackedDatasetManifest,
    PackedInputError,
    load_packed_record,
    logical_input_path,
    reset_packed_reader_cache,
)
from tools.production.exact_npy_dataset import (
    build_dataset,
    create_bundle_shards,
)
from tools.production.exact_npy_pack import PackReader


class PackedGraspInputTest(unittest.TestCase):
    def tearDown(self):
        reset_packed_reader_cache()

    def make_source(self, root, count=7):
        source = root / "source"
        expected = {}
        for index in range(count):
            path = source / f"template-{index % 2}" / "scene" / f"{index:03d}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            value = {
                "grasp_qpos": (np.arange(29, dtype=np.float32) + index)[None],
                "obj_cpn_w": np.full((2, 6), index, dtype=np.float32),
                "scene_path": np.str_(f"scene/{index}.npy"),
                "meta": {"index": index},
            }
            np.save(path, value)
            expected[path.relative_to(source).as_posix()] = value
        return source, expected

    def make_operate_cfg(self, root, manifest):
        save_root = root / "run"
        log_path = save_root / "log" / "path_log.txt"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        return OmegaConf.create(
            {
                "n_worker": 1,
                "strict_worker_errors": True,
                "skip_done": True,
                "debug_view": False,
                "debug_name": "",
                "legacy_api": False,
                "init_dir": str(save_root / "init_data"),
                "grasp_dir": str(save_root / "grasp_data"),
                "debug_dir": str(save_root / "debug"),
                "log_path": str(log_path),
                "op": {
                    "grasp": {
                        "device": "cpu",
                        "packed_input_manifest": str(manifest),
                        "packed_reader_cache_size": 2,
                        "mesh_task_schedule": "unordered",
                        "worker_pool_mode": "reference",
                    }
                },
            }
        )

    def test_packed_load_matches_file_bytes_values_and_reserialization(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, expected = self.make_source(root)
            hashes_before = {
                relative: hashlib.sha256((source / relative).read_bytes()).hexdigest()
                for relative in expected
            }
            dataset_root = root / "dataset"
            build_dataset(source, dataset_root, chunk_records=2)
            records = list(
                PackedDatasetManifest(dataset_root / "manifest.json").iter_record_refs()
            )
            self.assertEqual(len(records), len(expected))
            self.assertEqual(len({record.logical_path for record in records}), len(records))
            for record in records:
                packed = load_packed_record(record, cache_size=2)
                normal = np.load(source / record.logical_path, allow_pickle=True).item()
                self.assertEqual(tuple(packed), tuple(normal))
                for key in normal:
                    if isinstance(normal[key], np.ndarray):
                        np.testing.assert_array_equal(packed[key], normal[key])
                        self.assertEqual(packed[key].dtype, normal[key].dtype)
                    else:
                        self.assertEqual(packed[key], normal[key])
                packed_bytes = io.BytesIO()
                normal_bytes = io.BytesIO()
                np.save(packed_bytes, packed)
                np.save(normal_bytes, normal)
                self.assertEqual(packed_bytes.getvalue(), normal_bytes.getvalue())
            self.assertEqual(
                hashes_before,
                {
                    relative: hashlib.sha256((source / relative).read_bytes()).hexdigest()
                    for relative in expected
                },
            )

    def test_reader_cache_is_bounded_and_closes_evictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, _ = self.make_source(root, count=6)
            dataset_root = root / "dataset"
            build_dataset(source, dataset_root, chunk_records=2)
            records = list(
                PackedDatasetManifest(dataset_root / "manifest.json").iter_record_refs()
            )
            load_packed_record(records[0], cache_size=2)
            first_reader = packed_module._READER_CACHE.readers[records[0].bundle_path]
            load_packed_record(records[2], cache_size=2)
            second_reader = packed_module._READER_CACHE.readers[records[2].bundle_path]
            load_packed_record(records[4], cache_size=2)
            third_reader = packed_module._READER_CACHE.readers[records[4].bundle_path]
            self.assertTrue(first_reader.closed)
            self.assertFalse(second_reader.closed)
            self.assertFalse(third_reader.closed)
            self.assertEqual(len(packed_module._READER_CACHE.readers), 2)
            reset_packed_reader_cache()
            self.assertTrue(second_reader.closed)
            self.assertTrue(third_reader.closed)
            self.assertEqual(len(packed_module._READER_CACHE.readers), 0)

    def test_operate_skip_done_resume_has_no_missing_or_duplicate_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, expected = self.make_source(root, count=7)
            dataset_root = root / "dataset"
            build_dataset(source, dataset_root, chunk_records=2)
            cfg = self.make_operate_cfg(root, dataset_root / "manifest.json")
            expected_logical = {
                os.path.join(cfg.init_dir, *Path(relative).parts) for relative in expected
            }

            def fake_single(param):
                return logical_input_path(param[1].init_dir, param[0])

            with mock.patch.object(grasp_module, "_single_grasp", side_effect=fake_single) as run:
                grasp_module.operate_grasp_admm(cfg)
                self.assertEqual(run.call_count, len(expected))
            logged = Path(cfg.log_path).read_text().splitlines()
            self.assertEqual(len(logged), len(expected))
            self.assertEqual(set(logged), expected_logical)

            with mock.patch.object(grasp_module, "_single_grasp", side_effect=fake_single) as run:
                grasp_module.operate_grasp_admm(cfg)
                self.assertEqual(run.call_count, 0)
            self.assertEqual(Path(cfg.log_path).read_text().splitlines(), logged)

            Path(cfg.log_path).write_text("\n".join(logged[:3]) + "\n")
            with mock.patch.object(grasp_module, "_single_grasp", side_effect=fake_single) as run:
                grasp_module.operate_grasp_admm(cfg)
                self.assertEqual(run.call_count, len(expected) - 3)
            resumed = Path(cfg.log_path).read_text().splitlines()
            self.assertEqual(len(resumed), len(expected))
            self.assertEqual(len(set(resumed)), len(expected))
            self.assertEqual(set(resumed), expected_logical)

            cfg.strict_worker_errors = False
            with self.assertRaisesRegex(ValueError, "strict_worker_errors"):
                grasp_module.operate_grasp_admm(cfg)

    def test_normal_glob_mode_remains_available(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, expected = self.make_source(root, count=3)
            log_path = root / "log" / "path_log.txt"
            log_path.parent.mkdir()
            cfg = self.make_operate_cfg(root, manifest="unused")
            cfg.init_dir = str(source)
            cfg.log_path = str(log_path)
            cfg.op.grasp.packed_input_manifest = None
            with mock.patch.object(
                grasp_module, "_single_grasp", side_effect=lambda param: param[0]
            ) as run:
                grasp_module.operate_grasp_admm(cfg)
                self.assertEqual(run.call_count, len(expected))
            self.assertEqual(
                set(log_path.read_text().splitlines()),
                {str(source / relative) for relative in expected},
            )

    def test_missing_duplicate_and_corrupt_inputs_fail_fast(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, _ = self.make_source(root, count=5)
            dataset_root = root / "dataset"
            manifest = build_dataset(source, dataset_root, chunk_records=2)
            manifest_path = dataset_root / "manifest.json"

            duplicate = copy.deepcopy(manifest)
            duplicate["bundles"][1]["bundle_id"] = duplicate["bundles"][0]["bundle_id"]
            duplicate_path = root / "duplicate-manifest.json"
            duplicate_path.write_text(json.dumps(duplicate))
            with self.assertRaises(PackedInputError):
                PackedDatasetManifest(duplicate_path)

            missing_bundle = dataset_root / manifest["bundles"][-1]["path"]
            saved_missing = missing_bundle.read_bytes()
            missing_bundle.unlink()
            with self.assertRaises(PackedInputError):
                list(PackedDatasetManifest(manifest_path).iter_record_refs())
            missing_bundle.write_bytes(saved_missing)

            records = list(PackedDatasetManifest(manifest_path).iter_record_refs())
            corrupt_bundle = Path(records[0].bundle_path)
            with PackReader(corrupt_bundle) as reader:
                entry = reader.index["entries"][0]
                offset = entry["offset"] + min(32, entry["size"] - 1)
            with corrupt_bundle.open("r+b") as stream:
                stream.seek(offset)
                original = stream.read(1)
                stream.seek(offset)
                stream.write(bytes([original[0] ^ 1]))
                stream.flush()
                os.fsync(stream.fileno())
            reset_packed_reader_cache()
            strict_cfg = {
                "strict_worker_errors": True,
                "init_dir": str(root / "run" / "init_data"),
                "grasp_dir": str(root / "run" / "grasp_data"),
                "debug_dir": str(root / "run" / "debug"),
                "legacy_api": False,
                "op": {
                    "grasp": {
                        "device": "cpu",
                        "packed_reader_cache_size": 1,
                        "mujoco_model_backend": "fresh_compile",
                        "mujoco_model_cache_size": 8,
                    },
                    "pregrasp": {},
                },
            }
            with self.assertRaises(PackedInputError):
                grasp_module._single_grasp((records[0], strict_cfg))

    def test_runtime_shard_union_is_complete_and_disjoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, expected = self.make_source(root, count=9)
            dataset_root = root / "dataset"
            build_dataset(source, dataset_root, chunk_records=2)
            shard_root = root / "shards"
            create_bundle_shards(
                dataset_root / "manifest.json", shard_root, shard_count=2
            )
            unions = set()
            for index in range(2):
                records = list(
                    PackedDatasetManifest(
                        shard_root / f"shard-{index:03d}.json"
                    ).iter_record_refs()
                )
                current = {record.logical_path for record in records}
                self.assertTrue(unions.isdisjoint(current))
                unions.update(current)
            self.assertEqual(unions, set(expected))


if __name__ == "__main__":
    unittest.main()
