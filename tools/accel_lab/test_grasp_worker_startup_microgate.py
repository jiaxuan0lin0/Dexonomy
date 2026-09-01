from __future__ import annotations

import unittest

from tools.accel_lab import grasp_worker_startup_microgate as gate


def _round(seconds: float, digest: str = "result") -> dict:
    return {
        "all_workers_ready_seconds": seconds,
        "canonical_result_sha256": digest,
        "source_set_sha256": "source",
        "config_sha256": "config",
        "forkserver_gate": {"passed": True},
    }


class CandidateSelectionTests(unittest.TestCase):
    def test_selects_candidate_only_after_exact_fast_safe_gate(self) -> None:
        reference = {"passed": True, "rounds": [_round(4.0), _round(3.0)]}
        candidate = {"passed": True, "rounds": [_round(2.0), _round(1.0)]}
        selected = gate._candidate_selection(reference, candidate, 1.05)
        self.assertEqual(selected["selected"], "forkserver_lazy_grasp")
        self.assertTrue(all(selected["checks"].values()))
        self.assertEqual(selected["startup_speedups_by_round"], [2.0, 3.0])

    def test_falls_back_when_server_cuda_attestation_fails(self) -> None:
        reference = {"passed": True, "rounds": [_round(4.0)]}
        unsafe = _round(1.0)
        unsafe["forkserver_gate"] = {"passed": False}
        candidate = {"passed": True, "rounds": [unsafe]}
        selected = gate._candidate_selection(reference, candidate, 1.05)
        self.assertEqual(selected["selected"], "spawn_lazy_grasp")
        self.assertFalse(selected["checks"]["all_candidate_servers_cuda_clean"])

    def test_falls_back_on_result_or_source_mismatch(self) -> None:
        reference = {"passed": True, "rounds": [_round(4.0)]}
        different = _round(1.0, digest="different")
        different["source_set_sha256"] = "different-source"
        candidate = {"passed": True, "rounds": [different]}
        selected = gate._candidate_selection(reference, candidate, 1.05)
        self.assertEqual(selected["selected"], "spawn_lazy_grasp")
        self.assertFalse(selected["checks"]["canonical_results_exact"])
        self.assertFalse(selected["checks"]["source_hashes_exact"])

    def test_falls_back_when_speedup_is_not_repeatable(self) -> None:
        reference = {"passed": True, "rounds": [_round(4.0), _round(4.0)]}
        candidate = {"passed": True, "rounds": [_round(2.0), _round(4.0)]}
        selected = gate._candidate_selection(reference, candidate, 1.05)
        self.assertEqual(selected["selected"], "spawn_lazy_grasp")
        self.assertFalse(selected["checks"]["minimum_startup_speedup"])


class StaticContractTests(unittest.TestCase):
    def test_static_audit_identifies_the_real_import_boundary(self) -> None:
        audit = gate._static_audit()
        self.assertTrue(audit["passed"], audit)
        self.assertTrue(audit["checks"]["production_forces_spawn_for_cuda"])
        self.assertTrue(audit["checks"]["full_entry_imports_all_operations"])
        self.assertTrue(audit["checks"]["warp_initializes_at_module_import"])
        self.assertEqual(
            audit["node_local_candidate"]["status"], "requires_separate_gate"
        )

    def test_mode_matrix_keeps_method_and_entry_changes_separable(self) -> None:
        self.assertEqual(
            gate.MODE_SPECS["spawn_full_entry"], ("spawn", "full_entry")
        )
        self.assertEqual(
            gate.MODE_SPECS["spawn_lazy_grasp"], ("spawn", "lazy_grasp")
        )
        self.assertEqual(
            gate.MODE_SPECS["forkserver_full_entry"],
            ("forkserver", "full_entry"),
        )
        self.assertEqual(
            gate.MODE_SPECS["forkserver_lazy_grasp"],
            ("forkserver", "lazy_grasp"),
        )

    def test_canonical_json_is_order_independent(self) -> None:
        self.assertEqual(
            gate._canonical_json({"b": 2, "a": 1}),
            gate._canonical_json({"a": 1, "b": 2}),
        )


if __name__ == "__main__":
    unittest.main()
