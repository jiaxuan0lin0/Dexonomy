import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.production.exact_npy_pack import PackError, PackReader, create_bundle


class ExactNpyPackTest(unittest.TestCase):
    def test_round_trip_preserves_bytes_and_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            (source / "template" / "scene").mkdir(parents=True)
            expected = {}
            for index in range(3):
                path = source / "template" / "scene" / f"{index}_grasp.npy"
                value = {
                    "array": np.arange(12, dtype=np.float32).reshape(3, 4) + index,
                    "nested": {"label": f"sample-{index}"},
                }
                np.save(path, value)
                expected[path.relative_to(source).as_posix()] = value

            bundle = root / "records.dxnp"
            summary = create_bundle(source, bundle)
            self.assertEqual(summary["record_count"], 3)
            with PackReader(bundle) as reader:
                self.assertEqual(set(reader.paths()), set(expected))
                report = reader.verify(source_root=source, decode=True)
                self.assertTrue(report["source_byte_equal"])
                for logical_path, value in expected.items():
                    actual = reader.load_dict(logical_path)
                    np.testing.assert_array_equal(actual["array"], value["array"])
                    self.assertEqual(actual["nested"], value["nested"])
            with PackReader(bundle, use_mmap=True) as reader:
                report = reader.verify(source_root=source, decode=True)
                self.assertEqual(report["record_count"], 3)

    def test_refuses_overwrite_and_path_miss(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            np.save(source / "one.npy", {"x": np.array([1], dtype=np.int32)})
            bundle = root / "records.dxnp"
            create_bundle(source, bundle)
            with self.assertRaises(PackError):
                create_bundle(source, bundle)
            with PackReader(bundle) as reader:
                with self.assertRaises(KeyError):
                    reader.read_raw("missing.npy")


if __name__ == "__main__":
    unittest.main()
