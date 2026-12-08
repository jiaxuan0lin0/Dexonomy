import copy
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.production.exact_npy_dataset import (
    DATASET_MANIFEST,
    ExactNpyDataset,
    build_dataset,
    create_bundle_shards,
    validate_dataset_manifest,
)
from tools.production.exact_npy_pack import (
    PackError,
    PackReader,
    create_bundle_from_records,
)


class OneShotFault:
    def __init__(self, point, ordinal=None):
        self.point = point
        self.ordinal = ordinal
        self.triggered = False

    def __call__(self, point, context):
        if self.triggered or point != self.point:
            return
        if self.ordinal is not None and context.get("bundle_ordinal") != self.ordinal:
            return
        self.triggered = True
        raise RuntimeError(f"injected at {point}")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ExactNpyDatasetTest(unittest.TestCase):
    def make_source(self, root, count=11):
        source = root / "source"
        expected = {}
        for index in range(count):
            # Exercise deterministic recursive ordering, not just one flat directory.
            path = source / f"template-{index % 3}" / f"scene-{index % 5}" / f"{index:03d}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            value = {
                "index": np.array([index], dtype=np.int32),
                "array": (np.arange(12, dtype=np.float32) + index).reshape(3, 4),
                "meta": {"name": f"sample-{index}"},
            }
            np.save(path, value)
            expected[path.relative_to(source).as_posix()] = value
        return source, expected

    def assert_values_equal(self, actual, expected):
        np.testing.assert_array_equal(actual["index"], expected["index"])
        np.testing.assert_array_equal(actual["array"], expected["array"])
        self.assertEqual(actual["meta"], expected["meta"])

    def assert_template_major_exact(self, source, dataset_root, manifest, expected):
        all_paths = []
        bundle_templates = []
        for entry in manifest["bundles"]:
            bundle = dataset_root / entry["path"]
            with PackReader(bundle, use_mmap=True) as reader:
                paths = reader.paths()
                templates = {Path(path).parts[0] for path in paths}
                self.assertEqual(len(templates), 1)
                template = next(iter(templates))
                self.assertEqual(Path(entry["first_path"]).parts[0], template)
                self.assertEqual(Path(entry["last_path"]).parts[0], template)
                self.assertLessEqual(len(paths), manifest["chunk_records"])
                self.assertEqual(paths, tuple(sorted(paths)))
                for logical_path in paths:
                    self.assertEqual(
                        reader.read_raw(logical_path),
                        (source / logical_path).read_bytes(),
                    )
                all_paths.extend(paths)
                bundle_templates.append(template)
        self.assertEqual(bundle_templates, sorted(bundle_templates))
        self.assertEqual(all_paths, sorted(expected))
        self.assertEqual(len(all_paths), len(set(all_paths)))
        for entry, next_entry in zip(manifest["bundles"], manifest["bundles"][1:]):
            if entry["record_count"] < manifest["chunk_records"]:
                self.assertNotEqual(
                    Path(entry["last_path"]).parts[0],
                    Path(next_entry["first_path"]).parts[0],
                )
        verify = ExactNpyDataset(dataset_root / DATASET_MANIFEST).verify(
            source_root=source, decode=True
        )
        self.assertTrue(verify["source_byte_equal"])

    def test_deterministic_multibundle_roundtrip_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, expected = self.make_source(root)
            hashes_before = {path: sha256(source / path) for path in expected}

            first_root = root / "dataset-a"
            first = build_dataset(source, first_root, chunk_records=3)
            self.assertEqual(first["bundle_count"], 5)
            self.assertEqual(
                [entry["record_count"] for entry in first["bundles"]],
                [3, 1, 3, 1, 3],
            )
            dataset = ExactNpyDataset(first_root / DATASET_MANIFEST)
            self.assertEqual(dataset.record_count, len(expected))
            seen = {}
            for logical_path, value in dataset:
                self.assertNotIn(logical_path, seen)
                self.assert_values_equal(value, expected[logical_path])
                seen[logical_path] = value
            self.assertEqual(set(seen), set(expected))
            verify = dataset.verify(source_root=source, decode=True)
            self.assertTrue(verify["source_byte_equal"])
            self.assert_template_major_exact(source, first_root, first, expected)
            for ordinal, entry in enumerate(first["bundles"]):
                self.assertEqual(
                    (first_root / entry["path"]).name,
                    f"bundle-{ordinal:06d}.dxnp",
                )

            second_root = root / "dataset-b"
            second = build_dataset(source, second_root, chunk_records=3)
            self.assertEqual(first["dataset_id"], second["dataset_id"])
            self.assertEqual(
                [entry["bundle_id"] for entry in first["bundles"]],
                [entry["bundle_id"] for entry in second["bundles"]],
            )
            for left, right in zip(first["bundles"], second["bundles"]):
                self.assertEqual(
                    (first_root / left["path"]).read_bytes(),
                    (second_root / right["path"]).read_bytes(),
                )
            self.assertEqual(
                hashes_before, {path: sha256(source / path) for path in expected}
            )
            with self.assertRaises(PackError):
                build_dataset(source, first_root, chunk_records=3, resume=False)
            resumed = build_dataset(source, first_root, chunk_records=3, resume=True)
            self.assertEqual(resumed, first)

    def test_atomic_faults_resume_from_only_committed_bundles(self):
        points = (
            "bundle_after_fsync",
            "bundle_after_publish",
            "dataset_after_bundle_commit",
            "dataset_before_manifest_publish",
            "dataset_after_manifest_publish",
        )
        for point in points:
            with self.subTest(point=point), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                source, expected = self.make_source(root, count=7)
                dataset_root = root / "dataset"
                fault = OneShotFault(
                    point,
                    ordinal=0 if point.startswith("bundle_") else None,
                )
                with self.assertRaises(RuntimeError):
                    build_dataset(
                        source,
                        dataset_root,
                        chunk_records=2,
                        fault_injector=fault,
                    )
                self.assertTrue(fault.triggered)
                if point == "bundle_after_fsync":
                    self.assertFalse(
                        (dataset_root / "bundles" / "bundle-000000.dxnp").exists()
                    )
                if point in (
                    "bundle_after_publish",
                    "dataset_after_bundle_commit",
                    "dataset_before_manifest_publish",
                    "dataset_after_manifest_publish",
                ):
                    self.assertTrue(
                        (dataset_root / "bundles" / "bundle-000000.dxnp").is_file()
                    )
                committed_hashes = {
                    path.name: sha256(path)
                    for path in (dataset_root / "bundles").glob("*.dxnp")
                }
                manifest = build_dataset(
                    source,
                    dataset_root,
                    chunk_records=2,
                    resume=True,
                )
                for name, digest in committed_hashes.items():
                    self.assertEqual(sha256(dataset_root / "bundles" / name), digest)
                self.assertEqual(manifest["record_count"], len(expected))
                self.assertEqual(
                    ExactNpyDataset(dataset_root / DATASET_MANIFEST).record_count,
                    len(expected),
                )
                self.assert_template_major_exact(
                    source, dataset_root, manifest, expected
                )
                clean = build_dataset(
                    source, root / "clean-dataset", chunk_records=2
                )
                self.assertEqual(manifest["dataset_id"], clean["dataset_id"])
                self.assertEqual(
                    [entry["bundle_id"] for entry in manifest["bundles"]],
                    [entry["bundle_id"] for entry in clean["bundles"]],
                )

    def test_partial_build_resumes_from_new_physical_root_with_stable_logical_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_a, expected = self.make_source(root, count=7)
            source_b = root / "replacement-source"
            for relative in expected:
                destination = source_b / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes((source_a / relative).read_bytes())
            logical_root = root / "persistent-run" / "epochs" / "epoch_00" / "init_data"
            dataset_root = root / "persistent-dataset"
            fault = OneShotFault("dataset_after_bundle_commit", ordinal=0)
            with self.assertRaises(RuntimeError):
                build_dataset(
                    source_a,
                    dataset_root,
                    chunk_records=2,
                    logical_source_root=logical_root,
                    fault_injector=fault,
                )
            first_bundle = dataset_root / "bundles" / "bundle-000000.dxnp"
            committed = (first_bundle.stat().st_ino, first_bundle.read_bytes())
            manifest = build_dataset(
                source_b,
                dataset_root,
                chunk_records=2,
                logical_source_root=logical_root,
                resume=True,
            )
            self.assertEqual(manifest["source_root"], str(logical_root.resolve()))
            self.assertEqual(
                committed,
                (first_bundle.stat().st_ino, first_bundle.read_bytes()),
            )
            self.assertEqual(
                dict(ExactNpyDataset(dataset_root / DATASET_MANIFEST).iter_raw()),
                {
                    relative: (source_a / relative).read_bytes()
                    for relative in expected
                },
            )
            clean_root = root / "clean-logical-dataset"
            clean = build_dataset(
                source_a,
                clean_root,
                chunk_records=2,
                logical_source_root=logical_root,
            )
            self.assertEqual(manifest, clean)
            self.assertEqual(
                (dataset_root / DATASET_MANIFEST).read_bytes(),
                (clean_root / DATASET_MANIFEST).read_bytes(),
            )
            for entry in manifest["bundles"]:
                self.assertEqual(
                    (dataset_root / entry["path"]).read_bytes(),
                    (clean_root / entry["path"]).read_bytes(),
                )

    def test_manifest_allows_only_template_tail_partial_bundles(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, _expected = self.make_source(root)
            manifest = build_dataset(source, root / "dataset", chunk_records=3)
            self.assertIs(validate_dataset_manifest(manifest), manifest)

            partial_boundaries = []
            for ordinal, (entry, next_entry) in enumerate(
                zip(manifest["bundles"], manifest["bundles"][1:])
            ):
                if entry["record_count"] < manifest["chunk_records"]:
                    partial_boundaries.append(ordinal)
                    self.assertNotEqual(
                        Path(entry["last_path"]).parts[0],
                        Path(next_entry["first_path"]).parts[0],
                    )
            self.assertEqual(partial_boundaries, [1, 3])

            same_template_partial = copy.deepcopy(manifest)
            same_template_partial["bundles"][0]["record_count"] = 2
            with self.assertRaisesRegex(PackError, "template boundary"):
                validate_dataset_manifest(same_template_partial)

    def test_writer_rejects_chunks_larger_than_8192_before_creating_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, _expected = self.make_source(root, count=1)
            dataset_root = root / "dataset"
            with self.assertRaisesRegex(PackError, "8192"):
                build_dataset(source, dataset_root, chunk_records=8193)
            self.assertFalse(dataset_root.exists())

    def test_corrupt_committed_bundle_is_rejected_and_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, _ = self.make_source(root, count=5)
            dataset_root = root / "dataset"
            manifest = build_dataset(source, dataset_root, chunk_records=2)
            bundle = dataset_root / manifest["bundles"][0]["path"]
            with PackReader(bundle) as reader:
                first = reader.index["entries"][0]
                corrupt_offset = first["offset"] + min(32, first["size"] - 1)
            with bundle.open("r+b") as stream:
                stream.seek(corrupt_offset)
                original = stream.read(1)
                stream.seek(corrupt_offset)
                stream.write(bytes([original[0] ^ 0x01]))
                stream.flush()
                os.fsync(stream.fileno())
            corrupted_bytes = bundle.read_bytes()
            with self.assertRaises(PackError):
                ExactNpyDataset(dataset_root / DATASET_MANIFEST).verify()
            with self.assertRaises(PackError):
                build_dataset(
                    source, dataset_root, chunk_records=2, resume=True
                )
            self.assertEqual(bundle.read_bytes(), corrupted_bytes)

    def test_finalized_dataset_does_not_grow_when_source_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, _ = self.make_source(root, count=5)
            dataset_root = root / "dataset"
            manifest = build_dataset(source, dataset_root, chunk_records=2)
            bundle_names_before = sorted(path.name for path in (dataset_root / "bundles").iterdir())
            manifest_bytes_before = (dataset_root / DATASET_MANIFEST).read_bytes()

            added = source / "zz-extra" / "extra.npy"
            added.parent.mkdir()
            np.save(added, {"index": np.array([999], dtype=np.int32)})
            with self.assertRaises(PackError):
                build_dataset(source, dataset_root, chunk_records=2, resume=True)
            self.assertEqual(
                sorted(path.name for path in (dataset_root / "bundles").iterdir()),
                bundle_names_before,
            )
            self.assertEqual(
                (dataset_root / DATASET_MANIFEST).read_bytes(), manifest_bytes_before
            )
            self.assertEqual(manifest["bundle_count"], len(bundle_names_before))

    def test_duplicate_records_and_bundle_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, _ = self.make_source(root, count=5)
            source_path = next(source.rglob("*.npy"))
            duplicate_output = root / "duplicate.dxnp"
            duplicate_records = [("same.npy", source_path), ("same.npy", source_path)]
            with self.assertRaises(PackError):
                create_bundle_from_records(duplicate_records, duplicate_output)
            self.assertFalse(duplicate_output.exists())

            dataset_root = root / "dataset"
            manifest = build_dataset(source, dataset_root, chunk_records=2)
            tampered = copy.deepcopy(manifest)
            tampered["bundles"][1]["bundle_id"] = tampered["bundles"][0]["bundle_id"]
            with self.assertRaises(PackError):
                validate_dataset_manifest(tampered)

    def test_bundle_shards_are_disjoint_and_cover_dataset(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, expected = self.make_source(root, count=13)
            dataset_root = root / "dataset"
            manifest = build_dataset(source, dataset_root, chunk_records=2)
            shard_root = root / "shards"
            summary = create_bundle_shards(
                dataset_root / DATASET_MANIFEST,
                shard_root,
                shard_count=3,
            )
            self.assertTrue(summary["valid_union"])
            self.assertEqual(summary["overlap_bundle_count"], 0)
            self.assertEqual(summary["union_bundle_count"], manifest["bundle_count"])

            all_paths = set()
            all_ordinals = set()
            for index in range(3):
                shard_path = shard_root / f"shard-{index:03d}.json"
                payload = json.loads(shard_path.read_text())
                selected = set(payload["bundle_ordinals"])
                self.assertTrue(all_ordinals.isdisjoint(selected))
                all_ordinals.update(selected)
                shard_paths = {logical_path for logical_path, _ in ExactNpyDataset(shard_path)}
                self.assertTrue(all_paths.isdisjoint(shard_paths))
                all_paths.update(shard_paths)
            self.assertEqual(all_ordinals, set(range(manifest["bundle_count"])))
            self.assertEqual(all_paths, set(expected))

            resumed = create_bundle_shards(
                dataset_root / DATASET_MANIFEST,
                shard_root,
                shard_count=3,
                resume=True,
            )
            self.assertEqual(resumed, summary)
            with self.assertRaises(PackError):
                create_bundle_shards(
                    dataset_root / DATASET_MANIFEST,
                    shard_root,
                    shard_count=3,
                    resume=False,
                )


if __name__ == "__main__":
    unittest.main()
