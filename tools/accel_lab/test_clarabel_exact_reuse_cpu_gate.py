#!/usr/bin/env python3

from __future__ import annotations

import unittest

import numpy as np
import scipy.sparse

import clarabel_exact_reuse_cpu_gate as gate


class ExactUpperWorkspaceTest(unittest.TestCase):
    def test_full_upper_matches_literal_production_csc(self) -> None:
        n = 12
        dense = np.arange(1, n * n + 1, dtype=np.float64).reshape(n, n)
        dense = dense + dense.T
        workspace = gate.ExactUpperWorkspace.create(n)
        candidate, hit = workspace.fill(dense)
        reference = gate.baseline_upper(dense)
        self.assertTrue(hit)
        self.assertTrue(np.array_equal(candidate.data, reference.data))
        self.assertTrue(np.array_equal(candidate.indices, reference.indices))
        self.assertTrue(np.array_equal(candidate.indptr, reference.indptr))

    def test_exact_zero_fails_closed_to_literal_builder(self) -> None:
        n = 12
        dense = np.ones((n, n), dtype=np.float64)
        dense[0, 5] = 0.0
        workspace = gate.ExactUpperWorkspace.create(n)
        candidate, hit = workspace.fill(dense)
        reference = gate.baseline_upper(dense)
        self.assertFalse(hit)
        self.assertTrue(
            np.array_equal(candidate.toarray(), reference.toarray())
        )
        self.assertEqual(workspace.fallback_count, 1)

    def test_bad_dtype_fails_closed(self) -> None:
        dense = np.ones((12, 12), dtype=np.float32)
        workspace = gate.ExactUpperWorkspace.create(12)
        candidate, hit = workspace.fill(dense)
        self.assertFalse(hit)
        self.assertIsInstance(candidate, scipy.sparse.csc_matrix)


class OutcomeComparisonTest(unittest.TestCase):
    def make_outcome(self, x: np.ndarray) -> gate.Outcome:
        return gate.Outcome(
            status="Solved",
            iterations=8,
            x=x,
            z=np.asarray([2.0], dtype=np.float64),
            s=np.asarray([3.0], dtype=np.float64),
            obj_val=np.asarray(4.0, dtype=np.float64),
            obj_val_dual=np.asarray(5.0, dtype=np.float64),
            r_prim=np.asarray(6.0, dtype=np.float64),
            r_dual=np.asarray(7.0, dtype=np.float64),
            linear_solver="qdldl",
            linear_solver_threads=1,
        )

    def test_raw_equality_is_required(self) -> None:
        first = self.make_outcome(np.asarray([1.0], dtype=np.float64))
        second = self.make_outcome(np.asarray([1.0], dtype=np.float64))
        self.assertTrue(gate.compare_outcomes(first, second)["all_exact"])
        changed = self.make_outcome(
            np.nextafter(np.asarray([1.0]), np.asarray([2.0]))
        )
        comparison = gate.compare_outcomes(first, changed)
        self.assertFalse(comparison["all_exact"])
        self.assertGreater(comparison["max_abs"], 0.0)


if __name__ == "__main__":
    unittest.main()
