import tempfile
import unittest
from pathlib import Path

import numpy as np

from dexonomy.data.hand_loader import HandTemplateLoader
from tools.accel_lab import processed_template_bank_gate as gate


def sample_arrays(count=3):
    return {
        "grasp_qpos": np.arange(count * 4, dtype=np.float32).reshape(count, 4),
        "rot_c2h": np.arange(count * 9, dtype=np.float32).reshape(count, 3, 3),
        "trans_c2h": np.arange(count * 3, dtype=np.float32).reshape(count, 3),
        "hand_cpn_c": np.arange(count * 12, dtype=np.float32).reshape(count, 2, 6),
        "hand_skt_h": np.arange(count * 18, dtype=np.float32).reshape(count, 3, 6),
        "n_evo": np.arange(count, dtype=np.float32).reshape(count, 1),
    }


def sample_manifest(count=3):
    return {
        "shard_type": "unit_test",
        "semantics_sha256": "1" * 64,
        "template_name": "test",
        "deterministic_seed": 12,
        "global_start": 0,
        "global_stop": count,
        "record_count": count,
        "source_identity": {"test": True},
        "logical_path_sha256": "2" * 64,
        "logical_path_first": "a.npy",
        "logical_path_last": "z.npy",
        "extra_info": {},
        "extra_info_sha256": gate.json_identity({}),
    }


class ProcessedTemplateBankGateTest(unittest.TestCase):
    def test_stable_digest_is_loader_exact(self):
        loader = object.__new__(HandTemplateLoader)
        loader.deterministic_seed = 97
        self.assertEqual(
            gate.stable_digest(97, "sample", "epoch=4/batch=A"),
            loader._stable_digest("sample", "epoch=4/batch=A"),
        )

    def test_atomic_publish_and_raw_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arrays = sample_arrays()
            expected = sample_manifest()
            directory, reused = gate.publish_shard(root, "shard", arrays, expected)
            self.assertFalse(reused)
            loaded, manifest = gate.validate_shard(directory, expected)
            self.assertEqual(manifest["record_count"], 3)
            for field in gate.FIELDS:
                self.assertEqual(
                    arrays[field].tobytes(), loaded[field].tobytes(), field
                )
            repeated, reused = gate.publish_shard(root, "shard", arrays, expected)
            self.assertTrue(reused)
            self.assertEqual(directory, repeated)

    def test_unpublished_staging_is_never_visible(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def crash(point, _context):
                if point == "after_manifest_fsync":
                    raise RuntimeError("crash")

            with self.assertRaisesRegex(RuntimeError, "crash"):
                gate.publish_shard(
                    root,
                    "shard",
                    sample_arrays(),
                    sample_manifest(),
                    fault=crash,
                )
            self.assertFalse((root / "shard").exists())
            self.assertEqual(len(list((root / ".staging").iterdir())), 1)

    def test_mixed_shell_and_python_timestamps(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            epoch1 = root / "epoch_01/orchestrator_logs/init.log"
            epoch0 = root / "epoch_00/orchestrator_logs/init.log"
            epoch1.parent.mkdir(parents=True)
            epoch0.parent.mkdir(parents=True)
            epoch1.write_text(
                "\n".join(
                    [
                        "[2026-08-27 10:00:00,000][INFO] Template name: test",
                        "[2026-08-27 10:00:34,562][INFO] Catalog loaded 109674/109674 evolved",
                        "[2026-08-27 10:00:54,763][INFO] Object number: 34182",
                        "[2026-08-27 10:01:04] shell marker without fractional seconds",
                    ]
                ),
                encoding="utf-8",
            )
            epoch0.write_text(
                "\n".join(
                    [
                        "[2026-08-26 10:00:00,000][INFO] Template name: test",
                        "[2026-08-26 10:00:00,591][INFO] Deterministic snapshot loaded 1 templates",
                    ]
                ),
                encoding="utf-8",
            )
            result = gate.parse_production_timing(epoch1)
            self.assertAlmostEqual(result["loader_seconds"], 34.562)
            self.assertAlmostEqual(result["post_loader_object_scan_seconds"], 20.201)
            self.assertAlmostEqual(
                result["catalog_incremental_segment_seconds"], 33.971
            )
            self.assertAlmostEqual(
                result["observed_incomplete_runtime_after_loader_start_seconds"],
                64.0,
            )


if __name__ == "__main__":
    unittest.main()
