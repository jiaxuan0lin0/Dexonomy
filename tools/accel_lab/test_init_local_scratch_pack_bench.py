"""Local-only unit gates for init_local_scratch_pack_bench."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tools.accel_lab.init_local_scratch_pack_bench import (
    _decode_payloads_exact,
    _get_production_writer,
    _manifest_comparison_key,
    _parse_sequence,
    _run_trial,
    _snapshot_tree,
    _tiny_payloads,
    _write_records,
    run_tiny_recovery_gates,
)


class InitLocalScratchPackBenchTest(unittest.TestCase):
    def test_tiny_scratch_loss_and_pack_crash_resume(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="dexonomy-init-local-scratch-unit-"
        ) as temporary:
            report = run_tiny_recovery_gates(Path(temporary) / "gate")
        self.assertTrue(report["passed"])
        self.assertEqual(report["record_count"], 6)
        self.assertTrue(report["scratch_loss_rerun"]["raw_exact"])
        self.assertEqual(
            set(report["crash_recovery"]),
            {
                "before_bundle_publish",
                "after_bundle_publish",
                "before_manifest_publish",
            },
        )
        for result in report["crash_recovery"].values():
            self.assertTrue(result["recovery"]["raw_exact"])
            self.assertEqual(
                result["recovery"]["dataset_id"], report["clean_dataset_id"]
            )

    def test_fair_sequence_parser(self) -> None:
        self.assertEqual(
            _parse_sequence("baseline,candidate,candidate,baseline"),
            ("baseline", "candidate", "candidate", "baseline"),
        )
        with self.assertRaises(Exception):
            _parse_sequence("baseline,candidate,candidate")
        with self.assertRaises(Exception):
            _parse_sequence("baseline,unknown")

    def test_baseline_candidate_storage_facts_are_exact(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="dexonomy-init-local-scratch-trial-unit-"
        ) as temporary:
            root = Path(temporary)
            fixture = root / "fixture"
            writer = _get_production_writer()
            _write_records(_tiny_payloads(), fixture, writer)
            before, raw_records = _snapshot_tree(fixture)
            decoded = _decode_payloads_exact(raw_records)
            persistent = root / "persistent"
            scratch = root / "scratch"
            persistent.mkdir()
            scratch.mkdir()
            baseline = _run_trial(
                ordinal=0,
                mode="baseline",
                persistent_root=persistent,
                scratch_root=scratch,
                decoded_records=decoded,
                fixture_records=raw_records,
                writer=writer,
                chunk_records=2,
            )
            candidate = _run_trial(
                ordinal=1,
                mode="candidate",
                persistent_root=persistent,
                scratch_root=scratch,
                decoded_records=decoded,
                fixture_records=raw_records,
                writer=writer,
                chunk_records=2,
            )
            after, _ = _snapshot_tree(fixture)
        self.assertEqual(before, after)
        self.assertEqual(
            _manifest_comparison_key(baseline["facts"]),
            _manifest_comparison_key(candidate["facts"]),
        )
        self.assertNotEqual(
            baseline["facts"]["manifest_sha256"],
            candidate["facts"]["manifest_sha256"],
        )
        self.assertTrue(baseline["facts"]["all_raw_bytes_exact"])
        self.assertTrue(candidate["facts"]["all_raw_bytes_exact"])


if __name__ == "__main__":
    unittest.main()
