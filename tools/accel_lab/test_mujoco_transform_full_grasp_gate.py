#!/usr/bin/env python3
"""CPU/static unit tests for the lab-only MuJoCo transform promotion gate."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

import mujoco_transform_full_grasp_gate as gate


class TimingSummaryTest(unittest.TestCase):
    @staticmethod
    def _block(values):
        return {
            "results": {
                f"measure_{index}": {"seconds": float(value)}
                for index, value in enumerate(values)
            }
        }

    def test_stable_positive_requires_gain_beyond_drift(self):
        result = gate._timing_summary(
            self._block([10.0, 10.1, 9.9]),
            self._block([9.0, 9.1, 8.9]),
            self._block([10.1, 10.0, 10.2]),
        )
        self.assertTrue(result["stable_positive"])
        self.assertGreater(result["local_aba_speedup"], 1.1)

    def test_no_gain_is_not_promoted(self):
        result = gate._timing_summary(
            self._block([10.0, 10.1, 9.9]),
            self._block([10.2, 10.1, 10.3]),
            self._block([10.0, 10.1, 9.9]),
        )
        self.assertFalse(result["stable_positive"])


class ManifestAndComparisonTest(unittest.TestCase):
    def test_manifest_contains_only_scientific_trees(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "warm/grasp_data/family").mkdir(parents=True)
            (root / "warm/debug").mkdir(parents=True)
            (root / "warm/log").mkdir(parents=True)
            (root / "warm/grasp_data/family/result.npy").write_bytes(b"science")
            (root / "warm/debug/frame.bin").write_bytes(b"debug")
            (root / "warm/log/timing.json").write_bytes(b"variable")
            manifest = gate._scientific_manifest(root)
            self.assertEqual(
                set(manifest),
                {
                    "warm/debug/frame.bin",
                    "warm/grasp_data/family/result.npy",
                },
            )

    def test_nested_comparison_is_raw(self):
        left = {"x": np.asarray([0.0], dtype=np.float32)}
        right = {"x": np.asarray([-0.0], dtype=np.float32)}
        equal, differences = gate._nested_equal(left, right)
        self.assertFalse(equal)
        self.assertTrue(differences)


class StaticContractTest(unittest.TestCase):
    def test_frozen_inputs_cover_three_scenes_and_nc(self):
        with tempfile.TemporaryDirectory() as directory:
            audit = gate._static_audit(Path(directory))
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["input_count"], 6)
        self.assertEqual(audit["distinct_scenes"], 3)
        self.assertEqual(audit["contact_counts"], [2, 7, 16])
        self.assertEqual(audit["known_scalar_success_count"], 5)
        self.assertEqual(audit["known_scalar_no_output_count"], 1)
        retained = audit["candidate_contract"]["retained_exact_order"]
        self.assertTrue(any("mj_applyFT" in item for item in retained))
        excluded = audit["candidate_contract"]["explicitly_excluded"]
        self.assertTrue(any("nstep" in item for item in excluded))


if __name__ == "__main__":
    unittest.main()
