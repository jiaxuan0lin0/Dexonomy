import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import dexonomy.util.packed_dataset as packed_module
from dexonomy.op.gen_grasp_admm import _iter_normal_scene_units
from dexonomy.util.packed_dataset import (
    PackedBundleReader,
    PackedDatasetManifest,
    PackedInputError,
    PackedRecordRef,
)
from tools.production.exact_npy_pack import create_bundle_from_records


class PackedSceneCursorTest(unittest.TestCase):
    def _write_sources(self, root, logical_paths):
        source = root / "source"
        for ordinal, logical_path in enumerate(dict.fromkeys(logical_paths)):
            path = source.joinpath(*logical_path.split("/"))
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, {"ordinal": np.array([ordinal], dtype=np.int64)})
        return source

    def _build_chunks(self, root, chunks, *, chunk_records):
        logical_paths = [logical_path for chunk in chunks for logical_path in chunk]
        source = self._write_sources(root, logical_paths)
        dataset_root = root / "dataset"
        bundle_root = dataset_root / "bundles"
        bundle_root.mkdir(parents=True)
        entries = []
        for ordinal, chunk in enumerate(chunks):
            bundle_path = bundle_root / f"bundle-{ordinal:06d}.dxnp"
            summary = create_bundle_from_records(
                [(logical_path, source / logical_path) for logical_path in chunk],
                bundle_path,
            )
            entries.append(
                {
                    "ordinal": ordinal,
                    "path": f"bundles/bundle-{ordinal:06d}.dxnp",
                    "bundle_id": summary["bundle_id"],
                    "record_count": summary["record_count"],
                    "payload_bytes": summary["payload_bytes"],
                    "payload_sha256": summary["payload_sha256"],
                    "bundle_bytes": summary["bundle_bytes"],
                    "first_path": summary["first_path"],
                    "last_path": summary["last_path"],
                }
            )
        manifest = {
            "schema_version": packed_module.DATASET_SCHEMA_VERSION,
            "kind": packed_module.DATASET_KIND,
            "source_root": str(source.resolve()),
            "chunk_records": chunk_records,
            "bundle_count": len(entries),
            "record_count": sum(entry["record_count"] for entry in entries),
            "payload_bytes": sum(entry["payload_bytes"] for entry in entries),
            "bundles": entries,
            "identity_version": 2,
        }
        manifest["dataset_id"] = packed_module._json_sha256(
            packed_module._dataset_identity_payload(manifest)
        )
        manifest_path = dataset_root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return source, manifest_path, manifest

    def _build_template_major(self, root, records_by_template, *, chunk_records):
        chunks = []
        for template_name in sorted(records_by_template):
            records = sorted(records_by_template[template_name])
            self.assertTrue(
                all(path.split("/", 1)[0] == template_name for path in records)
            )
            chunks.extend(
                records[offset : offset + chunk_records]
                for offset in range(0, len(records), chunk_records)
            )
        return self._build_chunks(root, chunks, chunk_records=chunk_records)

    def test_equivalent_to_normal_scene_units_across_bundle_boundaries(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records_by_template = {}
            for template_index in range(3):
                template = f"tmpl-{template_index:02d}"
                records_by_template[template] = [
                    f"{template}/scene-0/{index:03d}.npy" for index in range(6)
                ] + [
                    f"{template}/scene-1/nested/{index:03d}.npy"
                    for index in range(2)
                ]
            source, manifest_path, _manifest = self._build_template_major(
                root, records_by_template, chunk_records=5
            )

            normal = list(
                _iter_normal_scene_units(
                    str(source), max_templates=3, max_records_per_scene=64
                )
            )
            dataset = PackedDatasetManifest(manifest_path)
            original_refs = set(dataset.iter_record_refs())
            with mock.patch.object(
                packed_module.np,
                "load",
                side_effect=AssertionError("scene cursor must not decode NPY"),
            ):
                packed = list(
                    dataset.iter_scene_units(
                        max_templates=3, max_records_per_scene=64
                    )
                )

            normal_shape = [
                (
                    unit.scene_key,
                    tuple(
                        Path(path).relative_to(source).as_posix()
                        for path in unit.input_sources
                    ),
                )
                for unit in normal
            ]
            packed_shape = [
                (
                    unit.scene_key,
                    tuple(record.logical_path for record in unit.input_sources),
                )
                for unit in packed
            ]
            self.assertEqual(packed_shape, normal_shape)
            self.assertEqual(
                [unit.scene_key for unit in packed],
                [("scene-0",), ("scene-1", "nested")],
            )
            self.assertEqual([len(unit.input_sources) for unit in packed], [18, 6])
            first_scene = packed[0]
            for template in records_by_template:
                template_refs = [
                    record
                    for record in first_scene.input_sources
                    if record.logical_path.startswith(template + "/")
                ]
                self.assertGreater(len({record.bundle_path for record in template_refs}), 1)
            all_refs = [record for unit in packed for record in unit.input_sources]
            self.assertTrue(all(isinstance(record, PackedRecordRef) for record in all_refs))
            self.assertEqual(len(all_refs), len(set(all_refs)))
            self.assertEqual(set(all_refs), original_refs)
            with self.assertRaisesRegex(PackedInputError, "refusing to split"):
                list(dataset.iter_scene_units(max_records_per_scene=17))

    def test_template_tail_partial_is_intentional_same_template_partial_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = {
                "tmpl-a": [f"tmpl-a/scene/{index:03d}.npy" for index in range(4)],
                "tmpl-b": [f"tmpl-b/scene/{index:03d}.npy" for index in range(2)],
            }
            _source, manifest_path, manifest = self._build_template_major(
                root, records, chunk_records=3
            )
            self.assertEqual(
                [entry["record_count"] for entry in manifest["bundles"]],
                [3, 1, 2],
            )
            dataset = PackedDatasetManifest(manifest_path)
            self.assertEqual(dataset.scene_layout().template_names, ("tmpl-a", "tmpl-b"))
            self.assertEqual(
                sum(len(unit.input_sources) for unit in dataset.iter_scene_units()), 6
            )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _source, manifest_path, _manifest = self._build_chunks(
                root,
                [
                    ["tmpl-a/scene/000.npy"],
                    ["tmpl-a/scene/001.npy", "tmpl-a/scene/002.npy"],
                ],
                chunk_records=3,
            )
            with self.assertRaisesRegex(PackedInputError, "same-template|template boundary"):
                PackedDatasetManifest(manifest_path)

    def test_rejects_mixed_malformed_duplicate_and_unsafe_layouts(self):
        with self.subTest("mixed-template-bundle"), tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _source, manifest_path, _manifest = self._build_chunks(
                root,
                [["tmpl-a/scene/000.npy", "tmpl-b/scene/000.npy"]],
                chunk_records=2,
            )
            with self.assertRaisesRegex(PackedInputError, "mixes templates"):
                PackedDatasetManifest(manifest_path).scene_layout()

        with self.subTest("leaf-and-parent-scene"), tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _source, manifest_path, _manifest = self._build_chunks(
                root,
                [["tmpl-a/scene/000.npy", "tmpl-a/scene/nested/000.npy"]],
                chunk_records=2,
            )
            with self.assertRaisesRegex(PackedInputError, "leaf scene directories"):
                list(PackedDatasetManifest(manifest_path).iter_scene_units())

        with self.subTest("malformed-depth"), tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _source, manifest_path, _manifest = self._build_chunks(
                root, [["tmpl-a/000.npy"]], chunk_records=1
            )
            with self.assertRaisesRegex(PackedInputError, "template/scene/file"):
                PackedDatasetManifest(manifest_path).scene_layout()

        with self.subTest("duplicate"), tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _source, manifest_path, _manifest = self._build_chunks(
                root,
                [["tmpl-a/scene/000.npy"], ["tmpl-a/scene/000.npy"]],
                chunk_records=1,
            )
            with self.assertRaisesRegex(PackedInputError, "duplicate"):
                PackedDatasetManifest(manifest_path)

        with self.subTest("unsafe"), tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _source, manifest_path, manifest = self._build_chunks(
                root, [["tmpl-a/scene/000.npy"]], chunk_records=1
            )
            unsafe = copy.deepcopy(manifest)
            unsafe["bundles"][0]["first_path"] = "../escape.npy"
            manifest_path.write_text(json.dumps(unsafe), encoding="utf-8")
            with self.assertRaisesRegex(PackedInputError, "unsafe logical path"):
                PackedDatasetManifest(manifest_path)

    def test_open_readers_are_bounded_by_templates_and_closed_on_early_exit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = {
                f"tmpl-{template:02d}": [
                    f"tmpl-{template:02d}/scene-{scene:02d}/{index:03d}.npy"
                    for scene in range(3)
                    for index in range(3)
                ]
                for template in range(5)
            }
            _source, manifest_path, _manifest = self._build_template_major(
                root, records, chunk_records=2
            )
            dataset = PackedDatasetManifest(manifest_path)
            original_reader = PackedBundleReader

            class TrackingReader(original_reader):
                active = 0
                maximum = 0

                def __init__(self, path):
                    super().__init__(path)
                    type(self).active += 1
                    type(self).maximum = max(type(self).maximum, type(self).active)

                def close(self):
                    was_open = not self.closed
                    super().close()
                    if was_open:
                        type(self).active -= 1

            with mock.patch.object(packed_module, "PackedBundleReader", TrackingReader):
                stream = dataset.iter_scene_units(max_templates=5)
                first = next(stream)
                self.assertEqual(first.scene_key, ("scene-00",))
                self.assertLessEqual(TrackingReader.maximum, 5)
                self.assertGreater(TrackingReader.active, 0)
                stream.close()
                self.assertEqual(TrackingReader.active, 0)

                TrackingReader.maximum = 0
                units = list(dataset.iter_scene_units(max_templates=5))
                self.assertEqual(len(units), 3)
                self.assertLessEqual(TrackingReader.maximum, 5)
                self.assertEqual(TrackingReader.active, 0)
            self.assertEqual(dataset.scene_layout(max_templates=5).reader_cache_size, 64)

    def test_reader_cache_recommendation_grows_above_64_templates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = {
                f"tmpl-{template:03d}": [
                    f"tmpl-{template:03d}/scene/000.npy"
                ]
                for template in range(65)
            }
            _source, manifest_path, _manifest = self._build_template_major(
                root, records, chunk_records=1
            )
            layout = PackedDatasetManifest(manifest_path).scene_layout(max_templates=65)
            self.assertEqual(len(layout.template_names), 65)
            self.assertEqual(layout.reader_cache_size, 65)


if __name__ == "__main__":
    unittest.main()
