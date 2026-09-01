from __future__ import annotations

import argparse
import unittest

from tools.accel_lab import grasp_worker_startup_40_cpu_aba as gate


def _readiness(pid: int) -> dict:
    return {
        "pid": pid,
        "passed": True,
        "warp_imported_after_worker_import": False,
        "dexonomy_imported_after_worker_import": False,
        "torch_cuda_initialized_after_worker_import": False,
        "torch_cuda_initialized_after_reset": False,
        "worker_safe_dependency_attestation": {
            "preloaded_modules": sorted(gate.EXPECTED_PRELOAD_MODULES)
        },
    }


def _report() -> dict:
    return {
        "passed": True,
        "rounds": [
            {
                "temperature": "cold",
                "ready_pid_count": 2,
                "task_pid_count": 2,
                "tasks": 4,
                "readiness": [_readiness(100), _readiness(101)],
                "exact_checks": {
                    "task_order_exact": True,
                    "task_payload_exact": True,
                },
            }
        ],
    }


class PhaseGateTests(unittest.TestCase):
    def test_accepts_complete_cpu_only_phase(self) -> None:
        result = gate._phase_gate(_report(), workers=2, tasks=4)
        self.assertTrue(result["passed"], result)

    def test_rejects_warp_or_missing_worker_participation(self) -> None:
        report = _report()
        report["rounds"][0]["readiness"][0][
            "warp_imported_after_worker_import"
        ] = True
        report["rounds"][0]["task_pid_count"] = 1
        result = gate._phase_gate(report, workers=2, tasks=4)
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["no_warp_import"])
        self.assertFalse(result["checks"]["every_worker_executed_task"])

    def test_rejects_cuda_initialization(self) -> None:
        report = _report()
        report["rounds"][0]["readiness"][1][
            "torch_cuda_initialized_after_reset"
        ] = True
        result = gate._phase_gate(report, workers=2, tasks=4)
        self.assertFalse(result["checks"]["no_torch_cuda_init"])


class StaticTests(unittest.TestCase):
    def test_static_contract_is_fixed_to_job_and_aba(self) -> None:
        args = argparse.Namespace(
            workers=40, tasks=400, expected_job_id="62495"
        )
        result = gate._static(args)
        self.assertTrue(result["passed"], result)
        self.assertEqual(
            gate.PHASES,
            (
                ("a_spawn_before", "spawn_safe_dependencies"),
                ("b_forkserver", "forkserver_safe_dependencies"),
                ("a_spawn_after", "spawn_safe_dependencies"),
            ),
        )

    def test_original_template_snapshot_is_exactly_33_files(self) -> None:
        snapshot = gate._immutable_snapshot()
        self.assertEqual(snapshot["original_templates"]["file_count"], 33)
        self.assertGreater(snapshot["relevant_sources"]["file_count"], 0)


if __name__ == "__main__":
    unittest.main()
