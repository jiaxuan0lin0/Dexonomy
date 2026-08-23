import unittest

import numpy as np

from benchmarks.compare_multigpu_outputs import bitwise_equal
from benchmarks.create_balanced_gpu_shards import lpt_assign
from benchmarks.stage_fixed_manifest import balanced_prefix


class H200BenchmarkHelperTest(unittest.TestCase):
    def test_four_way_lpt_keeps_groups_whole(self):
        groups = {
            ("a",): [{"path": f"a/{index}"} for index in range(8)],
            ("b",): [{"path": f"b/{index}"} for index in range(7)],
            ("c",): [{"path": f"c/{index}"} for index in range(6)],
            ("d",): [{"path": f"d/{index}"} for index in range(5)],
            ("e",): [{"path": f"e/{index}"} for index in range(4)],
        }
        shards, costs = lpt_assign(groups, 4, {}, 1.0)
        self.assertEqual(sorted(key for shard in shards for key in shard), sorted(groups))
        self.assertLessEqual(max(costs) - min(costs), 4.0)

    def test_bitwise_comparison_detects_dtype_and_value_changes(self):
        value = {"array": np.asarray([1.0, 2.0], dtype=np.float32)}
        self.assertTrue(bitwise_equal(value, value.copy()))
        self.assertFalse(
            bitwise_equal(value, {"array": value["array"].astype(np.float64)})
        )
        self.assertFalse(
            bitwise_equal(value, {"array": np.asarray([1.0, 3.0], dtype=np.float32)})
        )

    def test_balanced_prefix_round_robins_templates(self):
        entries = [
            {"path": f"template_a/object/{index}.npy"} for index in range(4)
        ] + [{"path": f"template_b/object/{index}.npy"} for index in range(4)]
        selected = balanced_prefix(entries, 5)
        self.assertEqual(
            [entry["path"] for entry in selected],
            [
                "template_a/object/0.npy",
                "template_b/object/0.npy",
                "template_a/object/1.npy",
                "template_b/object/1.npy",
                "template_a/object/2.npy",
            ],
        )


if __name__ == "__main__":
    unittest.main()
