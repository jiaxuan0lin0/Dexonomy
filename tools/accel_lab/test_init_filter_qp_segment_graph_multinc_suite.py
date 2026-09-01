#!/usr/bin/env python3
"""CPU-only contracts for the official multi-NC ReLUQP suite."""

from __future__ import annotations

import unittest
from unittest import mock

from tools.accel_lab import init_filter_qp_segment_graph_multinc_suite as suite


class MultiNCSuiteContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.distribution = suite._distribution()

    def test_all_official_nc_values_are_selected_once(self) -> None:
        self.assertTrue(self.distribution["passed"])
        self.assertEqual(self.distribution["template_count"], 33)
        self.assertEqual(self.distribution["distinct_nc_count"], 12)
        expected = {2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 15, 16}
        selected = {item["contacts"] for item in self.distribution["selected"]}
        self.assertEqual(selected, expected)
        self.assertEqual(len(suite.SELECTED), len(expected))

    def test_min_mode_median_max_contract(self) -> None:
        self.assertEqual(self.distribution["minimum"], 2)
        self.assertEqual(self.distribution["mode"], 4)
        self.assertEqual(self.distribution["median"], 7)
        self.assertEqual(self.distribution["maximum"], 16)
        for key in ("minimum_covered", "mode_covered", "median_covered", "maximum_covered"):
            self.assertTrue(self.distribution["checks"][key])

    def test_child_output_names_are_unique_and_lab_scoped(self) -> None:
        root = (
            suite.ALLOWED_OUTPUT_ROOT
            / "init_filter_qp_segment_graph_multinc_suite_unit_never_create"
        )
        children = [
            suite._child_output(root, contacts, family)
            for contacts, family, _ in suite.SELECTED
        ]
        self.assertEqual(len(children), len(set(children)))
        self.assertTrue(
            all(path.parent == suite.ALLOWED_OUTPUT_ROOT for path in children)
        )

    def test_child_summary_fail_closed_on_process_or_report_status(self) -> None:
        report = {
            "status": "go_exact_positive_gain",
            "gates": {
                name: {"passed": True}
                for name in (
                    "exact",
                    "dynamic_cache_a_b_a_exact",
                    "timing_payload_exact",
                    "shape_and_graph",
                    "memory",
                    "invariants",
                )
            },
            "timings": {
                "filter_median_bracket_speedup": 2.0,
                "filter_blocks": [],
                "qp_only": {"median_bracket_speedup": 2.0, "blocks": []},
            },
        }
        fake_path = mock.Mock()
        fake_report_path = mock.Mock()
        fake_report_path.is_file.return_value = True
        fake_report_path.read_bytes.return_value = __import__("json").dumps(report).encode()
        fake_path.__truediv__ = mock.Mock(return_value=fake_report_path)

        self.assertTrue(suite._summarize_child(fake_path, 0)["default_eligible"])
        self.assertFalse(suite._summarize_child(fake_path, 3)["default_eligible"])
        report["status"] = "error"
        fake_report_path.read_bytes.return_value = __import__("json").dumps(report).encode()
        self.assertFalse(suite._summarize_child(fake_path, 0)["default_eligible"])


if __name__ == "__main__":
    unittest.main()
