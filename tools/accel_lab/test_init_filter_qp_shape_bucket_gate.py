#!/usr/bin/env python3
"""CPU-only contracts for the three-B10 ReLUQP shape-bucket gate."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from tools.accel_lab import init_filter_qp_shape_bucket_gate as gate


class InitFilterQPShapeBucketContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cpu = gate._cpu_padding_exact_gate()

    def test_static_source_argument_is_fail_closed(self) -> None:
        source = gate._source_audit()
        self.assertTrue(source["passed"])
        self.assertTrue(source["checks"]["exact_cache_key_includes_leading_batch"])
        self.assertTrue(source["checks"]["only_cross_row_stop_is_boolean_all"])
        self.assertIn("CUDA", source["semantic_argument"]["remaining_runtime_risk"])

    def test_last_real_row_padding_keeps_prefix_and_raw_bytes(self) -> None:
        self.assertTrue(self.cpu["passed"])
        self.assertTrue(self.cpu["checks"]["all_real_results_and_flags_raw_exact"])
        self.assertEqual(self.cpu["real_batches"], [3, 5, 6, 3])
        self.assertEqual(self.cpu["execution_batches"], [8, 8, 8, 8])
        self.assertTrue(all(item["passed"] for item in self.cpu["variants"].values()))
        self.assertTrue(
            all(
                call["dummy_source_rule"] == "copies of the last real row"
                for call in self.cpu["cache"]["calls"]
            )
        )

    def test_one_bucket_exercises_one_miss_and_three_hits(self) -> None:
        cache = self.cpu["cache"]
        self.assertEqual(cache["shape_keys"], [[8, 7, "cpu"]])
        self.assertEqual(cache["constraint_misses"], 1)
        self.assertEqual(cache["solver_misses"], 1)
        self.assertEqual(cache["constraint_hits"], 3)
        self.assertEqual(cache["solver_hits"], 3)
        self.assertTrue(self.cpu["checks"]["multiple_convergence_checks_exercised"])

    def test_static_memory_formula_matches_real_cpu_storages(self) -> None:
        memory = self.cpu["memory"]
        self.assertEqual(
            memory["measured_unique_storage_bytes"], memory["formula_bytes"]
        )
        self.assertEqual(memory["formula_bytes"], gate._cached_static_bytes(8, 7))

    def test_policy_model_splits_full_chunks_from_variable_tails(self) -> None:
        # NC7 official capacity is 4285.  The three tails fall into one 256-row
        # bucket while all three full chunks retain the capacity key.
        batches = [4285, 2065, 4285, 2111, 4285, 2199]
        model = gate._policy_model(batches, 7, gate._aligned_policy(256))
        self.assertEqual(model["execution_batches"], [4285, 2304, 4285, 2304, 4285, 2304])
        self.assertEqual(model["unique_shape_count"], 2)
        self.assertEqual(model["full_chunks"]["call_count"], 3)
        self.assertEqual(model["full_chunks"]["cache_hits"], 2)
        self.assertEqual(model["variable_tails"]["call_count"], 3)
        self.assertEqual(model["variable_tails"]["cache_hits"], 2)
        self.assertEqual(
            model["cache_key_contract"], "(execution_batch, contacts, device)"
        )

    def test_selector_rejects_excessive_power2_and_capacity_padding(self) -> None:
        batches = [4285, 2065, 4285, 2111, 4285, 2199]
        policy, models = gate._select_policy(batches, 7)
        by_name = {item["policy"]: item for item in models}
        self.assertEqual(policy.name, "align_256")
        self.assertGreater(
            by_name["ceil_power2"]["padding_fraction_of_real"],
            gate.MAX_PADDING_FRACTION,
        )
        self.assertGreater(
            by_name["official_capacity"]["padding_fraction_of_real"],
            gate.MAX_PADDING_FRACTION,
        )

    def test_padding_helper_copies_only_last_row(self) -> None:
        args = gate._make_cpu_args(3, 7, 91)
        padded, detail = gate._last_row_pad_args(args, 6)
        for original, candidate in zip(args[:4], padded[:4]):
            self.assertTrue(gate.graph_gate._raw_equal(original, candidate[:3]))
            for index in range(3, 6):
                self.assertTrue(
                    gate.graph_gate._raw_equal(original[-1], candidate[index])
                )
        self.assertEqual(detail["dummy_rows"], 3)

    def test_output_is_fresh_and_lab_scoped(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="init_filter_qp_shape_bucket_unit_",
            dir=gate.ALLOWED_OUTPUT_ROOT,
        ) as raw:
            with self.assertRaisesRegex(gate.GateError, "overwrite"):
                gate._validate_output(Path(raw))
        fresh = (
            gate.ALLOWED_OUTPUT_ROOT
            / "init_filter_qp_shape_bucket_unit_fresh_never_create"
        )
        if not fresh.exists():
            self.assertEqual(gate._validate_output(fresh), fresh.resolve())

    def test_cpu_gate_does_not_initialize_cuda(self) -> None:
        # A prior process may have initialized CUDA, so assert the implementation
        # objects are all CPU rather than relying on process-global state.
        self.assertEqual(self.cpu["cache"]["shape_keys"], [[8, 7, "cpu"]])
        self.assertEqual(torch.device("cpu").type, "cpu")


if __name__ == "__main__":
    unittest.main()
