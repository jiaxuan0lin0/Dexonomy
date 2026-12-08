import hashlib
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dexonomy.util.grasp_result_bundle import (
    GraspResultBuilder,
    GraspResultBundleReader,
    GraspResultError,
    materialize_successes,
    process_input_bundle,
    serialize_npy_dict,
)
from tools.production.exact_npy_pack import create_bundle_from_records


class OneShotFault:
    def __init__(self, point):
        self.point = point
        self.triggered = False

    def __call__(self, point, _context):
        if not self.triggered and point == self.point:
            self.triggered = True
            raise RuntimeError(f"injected at {point}")


class FatalWorkerError(BaseException):
    pass


class GraspResultBundleTest(unittest.TestCase):
    def make_input(self, root, count=5):
        source = root / "source"
        records = []
        expected = {}
        for index in range(count):
            logical_path = (
                f"template-{index % 2}/scene-{index % 3}/{index:03d}_grasp.npy"
            )
            path = source / logical_path
            path.parent.mkdir(parents=True, exist_ok=True)
            value = {
                "index": np.array([index], dtype=np.int32),
                "qpos": np.arange(8, dtype=np.float32) + index,
            }
            np.save(path, value)
            records.append((logical_path, path))
            expected[logical_path] = value
        bundle = root / "input.dxnp"
        create_bundle_from_records(records, bundle)
        return bundle, expected

    @staticmethod
    def output_value(index):
        return {
            "input_index": np.array([index], dtype=np.int64),
            "grasp": (np.arange(12, dtype=np.float32) + index).reshape(3, 4),
            "meta": {"accepted": True, "name": f"result-{index}"},
        }

    def test_success_no_output_bitmaps_exact_bytes_and_input_binding(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_bundle, expected_inputs = self.make_input(root)
            output_bytes = {}

            def processor(logical_path, input_value):
                index = int(input_value["index"][0])
                self.assertIn(logical_path, expected_inputs)
                if index in (1, 3):
                    return None
                payload = serialize_npy_dict(self.output_value(index))
                output_bytes[logical_path] = payload
                return payload

            result_path = root / "results" / "bundle-000000.dxgr"
            summary = process_input_bundle(input_bundle, result_path, processor)
            self.assertEqual(summary["input_record_count"], 5)
            self.assertEqual(summary["output_count"], 3)
            self.assertEqual(summary["no_output_count"], 2)
            with GraspResultBundleReader(result_path) as reader:
                verified = reader.verify(input_bundle=input_bundle, decode=True)
                self.assertEqual(verified["result_bundle_id"], summary["result_bundle_id"])
                self.assertEqual(reader.index["status_counts"], {
                    "processed": 5,
                    "output": 3,
                    "no_output": 2,
                    "error": 0,
                })
                self.assertEqual(
                    [ref.input_index for ref in reader.refs()], [0, 2, 4]
                )
                self.assertEqual(
                    {ref.logical_path for ref in reader.refs()}, set(output_bytes)
                )
                for ref in reader.refs():
                    self.assertEqual(reader.read_raw(ref), output_bytes[ref.logical_path])
                    actual = reader.load_dict(ref)
                    index = ref.input_index
                    np.testing.assert_array_equal(
                        actual["grasp"], self.output_value(index)["grasp"]
                    )

    def test_missing_duplicate_unknown_and_explicit_error_cannot_commit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_bundle, expected = self.make_input(root, count=3)
            paths = tuple(expected)

            missing_path = root / "missing.dxgr"
            builder = GraspResultBuilder(input_bundle, missing_path)
            builder.add_no_output(paths[0])
            builder.add_no_output(paths[1])
            with self.assertRaisesRegex(GraspResultError, "missing outcomes"):
                builder.commit()
            self.assertFalse(missing_path.exists())

            duplicate_path = root / "duplicate.dxgr"
            builder = GraspResultBuilder(input_bundle, duplicate_path)
            builder.add_no_output(paths[0])
            with self.assertRaisesRegex(GraspResultError, "duplicate outcome"):
                builder.add_success(paths[0], self.output_value(0))
            self.assertFalse(duplicate_path.exists())

            unknown_path = root / "unknown.dxgr"
            builder = GraspResultBuilder(input_bundle, unknown_path)
            with self.assertRaisesRegex(GraspResultError, "not in input bundle"):
                builder.add_no_output("not/in/input.npy")
            self.assertFalse(unknown_path.exists())

            error_path = root / "error.dxgr"
            builder = GraspResultBuilder(input_bundle, error_path)
            with self.assertRaisesRegex(GraspResultError, "strict grasp"):
                builder.add_error(paths[0], RuntimeError("worker failed"))
            for path in paths[1:]:
                builder.add_no_output(path)
            with self.assertRaisesRegex(GraspResultError, "containing errors"):
                builder.commit()
            self.assertFalse(error_path.exists())

    def test_processor_exceptions_and_bad_return_leave_no_commit(self):
        for exception in (RuntimeError("ordinary"), FatalWorkerError("fatal")):
            with self.subTest(exception=type(exception).__name__), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                input_bundle, _ = self.make_input(root, count=3)
                result_path = root / "result.dxgr"
                calls = 0

                def processor(_logical_path, _data):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        raise exception
                    return self.output_value(calls - 1)

                with self.assertRaises(type(exception)):
                    process_input_bundle(input_bundle, result_path, processor)
                self.assertEqual(calls, 2)
                self.assertFalse(result_path.exists())

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_bundle, _ = self.make_input(root, count=1)
            result_path = root / "bad-return.dxgr"
            with self.assertRaisesRegex(GraspResultError, "unsupported outcome"):
                process_input_bundle(input_bundle, result_path, lambda *_: "wrong")
            self.assertFalse(result_path.exists())

    def test_atomic_faults_no_overwrite_and_resume(self):
        for point in (
            "result_after_payload",
            "result_after_footer",
            "result_after_fsync",
            "result_after_publish",
        ):
            with self.subTest(point=point), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                input_bundle, _ = self.make_input(root, count=4)
                result_path = root / "result.dxgr"
                fault = OneShotFault(point)
                with self.assertRaises(RuntimeError):
                    process_input_bundle(
                        input_bundle,
                        result_path,
                        lambda _path, value: self.output_value(int(value["index"][0])),
                        fault_injector=fault,
                    )
                self.assertTrue(fault.triggered)
                if point == "result_after_publish":
                    self.assertTrue(result_path.is_file())
                    calls = 0

                    def must_not_run(*_args):
                        nonlocal calls
                        calls += 1
                        raise AssertionError("resume reran processor")

                    resumed = process_input_bundle(
                        input_bundle, result_path, must_not_run, resume=True
                    )
                    self.assertTrue(resumed["resumed"])
                    self.assertEqual(calls, 0)
                else:
                    self.assertFalse(result_path.exists())
                    committed = process_input_bundle(
                        input_bundle,
                        result_path,
                        lambda _path, value: self.output_value(int(value["index"][0])),
                        resume=True,
                    )
                    self.assertFalse(committed["resumed"])

                original = result_path.read_bytes()
                with self.assertRaisesRegex(GraspResultError, "overwrite"):
                    process_input_bundle(input_bundle, result_path, lambda *_: None)
                self.assertEqual(result_path.read_bytes(), original)

    def test_corruption_and_wrong_input_rejected_without_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_bundle, _ = self.make_input(root / "a", count=3)
            wrong_input, _ = self.make_input(root / "b", count=2)
            result_path = root / "result.dxgr"
            process_input_bundle(
                input_bundle,
                result_path,
                lambda _path, value: self.output_value(int(value["index"][0])),
            )
            with GraspResultBundleReader(result_path) as reader:
                first_ref = reader.refs()[0]
                entry = reader._entry(first_ref)
                corrupt_offset = entry["offset"] + min(32, entry["size"] - 1)
                with self.assertRaisesRegex(GraspResultError, "ID mismatch"):
                    reader.validate_against_input(wrong_input)
            with result_path.open("r+b") as stream:
                stream.seek(corrupt_offset)
                original_byte = stream.read(1)
                stream.seek(corrupt_offset)
                stream.write(bytes([original_byte[0] ^ 1]))
                stream.flush()
                os.fsync(stream.fileno())
            corrupted = result_path.read_bytes()
            with self.assertRaises(GraspResultError):
                process_input_bundle(
                    input_bundle, result_path, lambda *_: None, resume=True
                )
            self.assertEqual(result_path.read_bytes(), corrupted)

    def test_zero_output_bundle_is_valid_and_deterministic(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_bundle, _ = self.make_input(root, count=4)
            first = root / "first.dxgr"
            second = root / "second.dxgr"
            first_summary = process_input_bundle(input_bundle, first, lambda *_: None)
            second_summary = process_input_bundle(input_bundle, second, lambda *_: None)
            self.assertEqual(first_summary["result_bundle_id"], second_summary["result_bundle_id"])
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with GraspResultBundleReader(first) as reader:
                self.assertEqual(reader.refs(), ())
                self.assertEqual(reader.verify(input_bundle)["output_count"], 0)

    def test_materialize_preserves_bytes_and_resume_is_strict(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_bundle, _ = self.make_input(root, count=5)
            expected = {}

            def processor(logical_path, value):
                index = int(value["index"][0])
                if index % 2:
                    return None
                payload = serialize_npy_dict(self.output_value(index))
                expected[logical_path] = payload
                return payload

            result_path = root / "result.dxgr"
            process_input_bundle(input_bundle, result_path, processor)
            destination = root / "materialized"
            first = materialize_successes(result_path, destination)
            self.assertEqual(first["written"], 3)
            self.assertEqual(first["existing"], 0)
            self.assertEqual(
                {path.relative_to(destination).as_posix() for path in destination.rglob("*.npy")},
                set(expected),
            )
            for logical_path, payload in expected.items():
                self.assertEqual((destination / logical_path).read_bytes(), payload)
                self.assertEqual(
                    hashlib.sha256((destination / logical_path).read_bytes()).digest(),
                    hashlib.sha256(payload).digest(),
                )
            resumed = materialize_successes(result_path, destination, resume=True)
            self.assertEqual(resumed["written"], 0)
            self.assertEqual(resumed["existing"], 3)

            changed_path = destination / next(iter(expected))
            changed_path.write_bytes(b"different")
            with self.assertRaisesRegex(GraspResultError, "differs"):
                materialize_successes(result_path, destination, resume=True)


if __name__ == "__main__":
    unittest.main()
