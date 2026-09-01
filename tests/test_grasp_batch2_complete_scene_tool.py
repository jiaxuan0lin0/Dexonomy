import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.check_grasp_batch2_complete_scene_exact import (
    EXPECTED_PAIRS,
    EXPECTED_SCENE_INPUTS,
    _complete_scene_pairs,
    _timing_summary,
)


class CompleteScenePairingTest(unittest.TestCase):
    def test_exact_330_stable_same_nc_pairing_has_full_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = []
            for template_index in range(33):
                contact_count = (2, 3, 5)[template_index % 3]
                for sample_index in range(10):
                    path = (
                        root
                        / f"template-{template_index:02d}"
                        / "object"
                        / "floating"
                        / "scale001"
                        / f"0_{sample_index:02d}_grasp.npy"
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(
                        path,
                        {"hand_cbody": ["body"] * contact_count},
                    )
                    expected.append(path)

            scene_key, pairs = _complete_scene_pairs(root)
            self.assertEqual(scene_key, ("object", "floating", "scale001"))
            self.assertEqual(len(expected), EXPECTED_SCENE_INPUTS)
            self.assertEqual(len(pairs), EXPECTED_PAIRS)
            flattened = [path for pair in pairs for path in pair["paths"]]
            self.assertEqual(set(flattened), set(expected))
            self.assertEqual(len(flattened), len(set(flattened)))
            for pair in pairs:
                counts = [
                    len(np.load(path, allow_pickle=True).item()["hand_cbody"])
                    for path in pair["paths"]
                ]
                self.assertEqual(counts, [pair["contact_count"]] * 2)
            for contact_count in (2, 3, 5):
                expected_order = [
                    path
                    for path in sorted(expected)
                    if len(
                        np.load(path, allow_pickle=True).item()["hand_cbody"]
                    )
                    == contact_count
                ]
                actual_order = [
                    path
                    for pair in pairs
                    if pair["contact_count"] == contact_count
                    for path in pair["paths"]
                ]
                self.assertEqual(actual_order, expected_order)

    def test_timing_summary_drops_first_pair_for_each_nc(self):
        serial = {
            "seconds": 14.0,
            "pair_timings": [
                {"contact_count": 2, "seconds": 5.0},
                {"contact_count": 2, "seconds": 2.0},
                {"contact_count": 3, "seconds": 6.0},
                {"contact_count": 3, "seconds": 1.0},
            ],
        }
        batch2 = {
            "seconds": 12.0,
            "pair_timings": [
                {"contact_count": 2, "seconds": 4.0},
                {"contact_count": 2, "seconds": 1.0},
                {"contact_count": 3, "seconds": 5.0},
                {"contact_count": 3, "seconds": 2.0},
            ],
        }
        result = _timing_summary(serial, batch2)
        self.assertEqual(
            result["steady_serial_seconds_excluding_first_pair_per_nc"],
            3.0,
        )
        self.assertEqual(
            result["steady_batch2_seconds_excluding_first_pair_per_nc"],
            3.0,
        )
        self.assertEqual(
            result["steady_speedup_excluding_first_pair_per_nc"], 1.0
        )
        self.assertEqual(result["per_contact_count"]["2"]["pair_count"], 2)


if __name__ == "__main__":
    unittest.main()
