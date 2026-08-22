import unittest

from benchmarks.stage_fixed_manifest import balanced_prefix


class H200BenchmarkHelperTest(unittest.TestCase):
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
