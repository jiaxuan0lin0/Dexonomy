import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dexonomy.util.packed_dataset import PACK_HEADER
from dexonomy.util.template_catalog import (
    TemplateCatalogError,
    TemplateCatalogReader,
    TemplateRef,
    _canonical_json_bytes,
    _catalog_identity,
)
from tools.production.template_catalog import publish_template_epoch


class OneShotFault:
    def __init__(self, point):
        self.point = point
        self.triggered = False

    def __call__(self, point, _context):
        if not self.triggered and point == self.point:
            self.triggered = True
            raise RuntimeError(f"injected at {point}")


class TemplateCatalogTest(unittest.TestCase):
    @staticmethod
    def make_records(root, epoch, count, *, start=0):
        source = root / f"source-{epoch}"
        records = []
        expected = {}
        for offset in range(count):
            index = start + offset
            path = source / f"record-{index:03d}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            value = {
                "index": np.array([index], dtype=np.int64),
                "qpos": np.arange(12, dtype=np.float32) + index,
                "epoch": epoch,
            }
            np.save(path, value)
            logical_path = f"epoch-{epoch}/record-{index:03d}.npy"
            records.append((logical_path, path))
            expected[logical_path] = (value, path.read_bytes())
        return records, expected

    @staticmethod
    def immutable_facts(paths):
        return {
            path: (
                path.stat().st_ino,
                path.stat().st_size,
                path.stat().st_mtime_ns,
                path.read_bytes(),
            )
            for path in paths
        }

    @staticmethod
    def rewrite_catalog(path, mutator):
        value = json.loads(path.read_text(encoding="utf-8"))
        mutator(value)
        value["catalog_id"] = _catalog_identity(value)
        path.write_bytes(_canonical_json_bytes(value))

    def test_epoch_delta_preserves_old_bundles_and_all_eight_are_accessible(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            catalog_root = work / "catalog"
            records0, expected0 = self.make_records(work, 0, 5)
            catalog0 = publish_template_epoch(
                catalog_root, 0, records0, chunk_records=3
            )
            epoch0_bundles = sorted(
                (catalog_root / "bundles" / "epoch-000000").glob("*.dxnp")
            )
            self.assertEqual(len(epoch0_bundles), 2)
            old_facts = self.immutable_facts(epoch0_bundles)

            records1, expected1 = self.make_records(work, 1, 3, start=5)
            catalog1 = publish_template_epoch(
                catalog_root,
                1,
                records1,
                previous_catalog=catalog0,
                chunk_records=3,
            )

            self.assertEqual(self.immutable_facts(epoch0_bundles), old_facts)
            self.assertEqual(
                sorted((catalog_root / "bundles" / "epoch-000001").glob("*.dxnp")),
                [
                    catalog_root
                    / "bundles"
                    / "epoch-000001"
                    / "bundle-000000.dxnp"
                ],
            )
            expected = {**expected0, **expected1}
            with TemplateCatalogReader(catalog1, reader_cache_size=2) as reader:
                self.assertEqual(reader.epoch, 1)
                self.assertEqual(len(reader), 8)
                refs = list(reader.iter_refs())
                self.assertEqual([ref.global_id for ref in refs], list(range(8)))
                self.assertEqual([ref.epoch for ref in refs], [0] * 5 + [1] * 3)
                self.assertEqual(
                    [ref.logical_path for ref in refs], list(expected)
                )
                for reference in refs:
                    value, exact_bytes = expected[reference.logical_path]
                    self.assertEqual(reader.read_raw(reference), exact_bytes)
                    actual = reader.load_dict(reference.global_id)
                    np.testing.assert_array_equal(actual["index"], value["index"])
                    np.testing.assert_array_equal(actual["qpos"], value["qpos"])
                    self.assertEqual(actual["epoch"], value["epoch"])

                forged = TemplateRef(
                    global_id=0,
                    epoch=99,
                    bundle_id=refs[0].bundle_id,
                    bundle_path=refs[0].bundle_path,
                    logical_path=refs[0].logical_path,
                )
                with self.assertRaisesRegex(
                    TemplateCatalogError, "does not belong"
                ):
                    reader.load_dict(forged)

    def test_empty_epoch_zero_and_empty_append_are_valid_and_idempotent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "catalog"
            catalog0 = publish_template_epoch(root, 0, (), chunk_records=4)
            with TemplateCatalogReader(catalog0) as reader:
                self.assertEqual(reader.epoch, 0)
                self.assertEqual(reader.record_count, 0)
                self.assertEqual(list(reader.iter_refs()), [])
                with self.assertRaisesRegex(TemplateCatalogError, "out of range"):
                    reader.get_ref(0)

            catalog1 = publish_template_epoch(
                root, 1, (), previous_catalog=catalog0, chunk_records=4
            )
            before = self.immutable_facts([catalog1])
            repeated = publish_template_epoch(
                root, 1, (), previous_catalog=catalog0, chunk_records=4
            )
            self.assertEqual(repeated, catalog1)
            self.assertEqual(self.immutable_facts([catalog1]), before)
            with TemplateCatalogReader(catalog1) as reader:
                self.assertEqual(reader.epoch, 1)
                self.assertEqual(reader.record_count, 0)

    def test_interrupted_bundle_publication_resumes_without_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            root = work / "catalog"
            records, _expected = self.make_records(work, 0, 4)
            fault = OneShotFault("after_bundle_publish")
            with self.assertRaisesRegex(RuntimeError, "after_bundle_publish"):
                publish_template_epoch(
                    root,
                    0,
                    records,
                    chunk_records=2,
                    fault_injector=fault,
                )
            first_bundle = (
                root / "bundles" / "epoch-000000" / "bundle-000000.dxnp"
            )
            self.assertTrue(first_bundle.is_file())
            self.assertFalse((root / "catalogs" / "epoch-000000.json").exists())
            original = self.immutable_facts([first_bundle])

            catalog = publish_template_epoch(root, 0, records, chunk_records=2)
            self.assertEqual(self.immutable_facts([first_bundle]), original)
            all_paths = [catalog, *sorted(first_bundle.parent.glob("*.dxnp"))]
            committed = self.immutable_facts(all_paths)
            repeated = publish_template_epoch(root, 0, records, chunk_records=2)
            self.assertEqual(repeated, catalog)
            self.assertEqual(self.immutable_facts(all_paths), committed)

            np.save(records[0][1], {"index": np.array([999], dtype=np.int64)})
            with self.assertRaisesRegex(TemplateCatalogError, "conflicts with retry"):
                publish_template_epoch(root, 0, records, chunk_records=2)
            self.assertEqual(catalog.read_bytes(), committed[catalog][3])

    def test_empty_catalog_can_be_followed_by_first_nonempty_delta(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            root = work / "catalog"
            catalog0 = publish_template_epoch(root, 0, ())
            records, _expected = self.make_records(work, 1, 1)
            catalog1 = publish_template_epoch(
                root, 1, records, previous_catalog=catalog0
            )
            with TemplateCatalogReader(catalog1) as reader:
                reference = reader.get_ref(0)
                self.assertEqual(reference.epoch, 1)
                self.assertEqual(reference.logical_path, records[0][0])

    def test_default_bundle_boundary_is_8192_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            source = work / "one.npy"
            np.save(source, {"value": np.array([7], dtype=np.int8)})
            records = [
                (f"epoch-0/record-{index:05d}.npy", source)
                for index in range(8193)
            ]
            catalog = publish_template_epoch(work / "catalog", 0, records)
            node = json.loads(catalog.read_text(encoding="utf-8"))
            self.assertEqual(node["chunk_records"], 8192)
            self.assertEqual(node["bundle_count"], 2)
            self.assertEqual(
                [entry["record_count"] for entry in node["bundles"]],
                [8192, 1],
            )
            with TemplateCatalogReader(catalog) as reader:
                self.assertEqual(reader.record_count, 8193)
                self.assertEqual(reader.get_ref(8192).global_id, 8192)

    def test_unsafe_and_cumulative_duplicate_logical_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            records, _expected = self.make_records(work, 0, 1)
            with self.assertRaisesRegex(TemplateCatalogError, "unsafe logical path"):
                publish_template_epoch(
                    work / "unsafe-catalog",
                    0,
                    [("../escape.npy", records[0][1])],
                )

            root = work / "catalog"
            catalog0 = publish_template_epoch(root, 0, records)
            duplicate = [(records[0][0], records[0][1])]
            with self.assertRaisesRegex(TemplateCatalogError, "duplicate logical path"):
                publish_template_epoch(
                    root, 1, duplicate, previous_catalog=catalog0
                )
            self.assertFalse((root / "catalogs" / "epoch-000001.json").exists())

    def test_reader_independently_rejects_duplicate_path_across_chain(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            root = work / "catalog"
            records, _expected = self.make_records(work, 0, 1)
            catalog0 = publish_template_epoch(root, 0, records)
            node0 = json.loads(catalog0.read_text(encoding="utf-8"))

            source_bundle = root / node0["bundles"][0]["path"]
            destination_bundle = (
                root / "bundles" / "epoch-000001" / "bundle-000000.dxnp"
            )
            destination_bundle.parent.mkdir(parents=True)
            shutil.copyfile(source_bundle, destination_bundle)
            entry = dict(node0["bundles"][0])
            entry.update(
                path="bundles/epoch-000001/bundle-000000.dxnp",
                first_global_id=1,
                last_global_id=1,
            )
            node1 = {
                "schema_version": node0["schema_version"],
                "kind": node0["kind"],
                "epoch": 1,
                "chunk_records": node0["chunk_records"],
                "previous_catalog": "catalogs/epoch-000000.json",
                "previous_catalog_id": node0["catalog_id"],
                "bundle_count": 1,
                "delta_record_count": 1,
                "total_record_count": 2,
                "bundles": [entry],
            }
            node1["catalog_id"] = _catalog_identity(node1)
            catalog1 = root / "catalogs" / "epoch-000001.json"
            catalog1.write_bytes(_canonical_json_bytes(node1))

            with self.assertRaisesRegex(
                TemplateCatalogError, "duplicate logical path in catalog chain"
            ):
                TemplateCatalogReader(catalog1)

    def test_reader_rejects_structural_id_path_and_bundle_identity_tampering(self):
        mutations = {
            "global ID": lambda value: value["bundles"][0].update(
                first_global_id=1, last_global_id=1
            ),
            "unsafe bundle path": lambda value: value["bundles"][0].update(
                path="../escape.dxnp"
            ),
            "bundle ID mismatch": lambda value: value["bundles"][0].update(
                bundle_id="0" * 64
            ),
        }
        for expected_error, mutation in mutations.items():
            with self.subTest(expected_error=expected_error), tempfile.TemporaryDirectory() as temporary:
                work = Path(temporary)
                records, _expected = self.make_records(work, 0, 1)
                catalog = publish_template_epoch(work / "catalog", 0, records)
                self.rewrite_catalog(catalog, mutation)
                with self.assertRaisesRegex(TemplateCatalogError, expected_error):
                    TemplateCatalogReader(catalog)

    def test_record_crc_corruption_is_detected_on_access(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            records, _expected = self.make_records(work, 0, 1)
            root = work / "catalog"
            catalog = publish_template_epoch(root, 0, records)
            bundle = root / "bundles" / "epoch-000000" / "bundle-000000.dxnp"
            with bundle.open("r+b") as stream:
                stream.seek(len(PACK_HEADER))
                original = stream.read(1)
                stream.seek(len(PACK_HEADER))
                stream.write(bytes([original[0] ^ 0xFF]))

            with TemplateCatalogReader(catalog) as reader:
                with self.assertRaisesRegex(TemplateCatalogError, "cannot read template"):
                    reader.read_raw(0)


if __name__ == "__main__":
    unittest.main()
