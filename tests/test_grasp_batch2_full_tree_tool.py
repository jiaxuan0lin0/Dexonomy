import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.check_grasp_batch2_full_tree_exact import (
    _compare_nested,
    _ordered_pairs,
    _select_pairs,
)


class FullTreeGateSelectionTest(unittest.TestCase):
    def test_selection_requires_all_outcomes_and_never_crosses_scene_or_nc(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "input"
            classification = Path(directory) / "classification"
            paths = []
            for index in range(6):
                path = root / "template" / "scene" / f"{index:02d}.npy"
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(
                    path,
                    {
                        "hand_cbody": ["a", "b"],
                        "obj_cpn_w": np.zeros((2, 6)),
                    },
                )
                paths.append(path)
            # Consecutive pair outcomes: success/success,
            # success/no-output, no-output/no-output.
            for index in (0, 1, 2):
                output = classification / paths[index].relative_to(root)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.touch()

            selected = _select_pairs(
                _ordered_pairs(root, classification), 3
            )

        self.assertEqual(
            [pair["classified_outputs"] for pair in selected],
            [(True, True), (True, False), (False, False)],
        )
        self.assertTrue(all(pair["scene_key"] == ("scene",) for pair in selected))
        self.assertTrue(all(pair["contact_count"] == 2 for pair in selected))

    def test_nested_comparison_is_raw_byte_strict(self):
        reference = {"value": np.asarray([0.0], dtype=np.float64)}
        equal = {"value": np.asarray([0.0], dtype=np.float64)}
        signed_zero = {"value": np.asarray([-0.0], dtype=np.float64)}
        differences = []
        _compare_nested(reference, equal, "root", differences)
        self.assertEqual(differences, [])
        _compare_nested(reference, signed_zero, "root", differences)
        self.assertEqual(differences[0]["reason"], "array_bytes")


if __name__ == "__main__":
    unittest.main()
