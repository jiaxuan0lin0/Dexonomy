from __future__ import annotations

import json
import concurrent.futures
from pathlib import Path
import subprocess
import tempfile
import unittest

try:
    import numpy as np
except ImportError:  # Minimal login Python; dexonomy-gpu provides NumPy.
    np = None

try:
    import torch
except ImportError:  # Minimal login Python; dexonomy-gpu provides Torch.
    torch = None

from tools.accel_lab.tests import grasp_event_pipeline_real_gpu_gate as gate
from tools.accel_lab.tests import (
    grasp_event_pipeline_timing_launcher_static_audit as launcher_audit,
)


class RealEventPipelineStaticTests(unittest.TestCase):
    """CPU-only tests.  Import and every test must leave CUDA untouched."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.authority = gate.load_authority()

    def test_frozen_r4_subset_is_four_lanes_and_all_100_steps(self) -> None:
        trace = self.authority.trace
        self.assertEqual(len(trace), gate.LANES * gate.ADMM_STEPS * 4)
        self.assertEqual({row["lane"] for row in trace}, set(range(gate.LANES)))
        self.assertEqual(
            {row["iteration"] for row in trace}, set(range(gate.ADMM_STEPS))
        )
        self.assertEqual({row["phase"] for row in trace}, set(gate.R4_PHASES))

    def test_selected_authority_inputs_are_unique_and_immutable(self) -> None:
        self.assertEqual(len(self.authority.input_paths), gate.LANES)
        self.assertEqual(len(set(self.authority.input_paths)), gate.LANES)
        for path, digest in self.authority.input_sha256.items():
            self.assertEqual(gate._sha256_file(Path(path)), digest)

    def test_rebased_config_preserves_scientific_semantics(self) -> None:
        output = Path("/tmp/dexonomy-event-unit-output")
        config = gate.rebase_config(self.authority, output, 0)
        grasp = config["op"]["grasp"]
        self.assertEqual(config["grasp_dir"], str(output / "grasp_data"))
        self.assertEqual(config["debug_dir"], str(output / "debug"))
        self.assertEqual(config["n_worker"], gate.LANES)
        self.assertEqual(config["hand_name"], "sharpa")
        self.assertEqual(grasp["step"], gate.ADMM_STEPS)
        self.assertEqual(grasp["step_obj"], 1)
        self.assertEqual(grasp["step_hand"], 1)
        self.assertEqual(grasp["substep"], 10)
        self.assertEqual(grasp["qp_backend"], "clarabel_cpu")
        self.assertEqual(grasp["runtime_backend"], "exact_cache")
        self.assertEqual(grasp["mesh_query_backend"], "warp_raw")
        self.assertEqual(grasp["mujoco_model_backend"], "scene_cache")
        self.assertFalse(grasp["fix_hand_local_cp"])

    def test_performance_uses_faster_a_bracket_and_requires_1p08(self) -> None:
        passing = gate.performance_decision(10.9, 10.0, 10.8)
        self.assertAlmostEqual(passing["conservative_speedup"], 1.08)
        self.assertTrue(passing["passed"])

        too_slow = gate.performance_decision(10.9, 10.01, 10.8)
        self.assertFalse(too_slow["passed"])

        unstable = gate.performance_decision(9.0, 7.0, 12.0)
        self.assertGreater(
            unstable["conservative_speedup"], gate.MINIMUM_SPEEDUP
        )
        self.assertFalse(unstable["stable_bracket"])
        self.assertFalse(unstable["passed"])

    def test_static_audit_admits_design_but_not_gpu_execution(self) -> None:
        report = gate.static_audit()
        self.assertTrue(report["passed"])
        self.assertFalse(report["runtime_authorized_by_static_audit"])
        self.assertFalse(report["candidate"]["numerical_batching"])
        self.assertEqual(report["candidate"]["lanes"], gate.LANES)
        self.assertIn("scalar-replay all 100 steps", report["candidate"]["fallback"])

    def test_json_writer_is_fail_closed_on_existing_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            gate._write_json_fresh(path, {"value": 1})
            self.assertEqual(json.loads(path.read_text()), {"value": 1})
            with self.assertRaises(gate.GateError):
                gate._write_json_fresh(path, {"value": 2})

    @unittest.skipUnless(np is not None, "NumPy is unavailable in login Python")
    def test_raw_diagnostic_reports_first_byte_and_element_exactly(self) -> None:
        expected = np.array([1.0, 2.0], dtype=np.float32)
        actual = expected.copy()
        actual.view(np.uint8)[4] ^= np.uint8(1)
        report = gate._raw_array_diagnostic(actual, expected)
        self.assertFalse(report["raw_equal"])
        self.assertEqual(report["first_different_byte"]["offset"], 4)
        self.assertEqual(report["first_different_element"]["flat_index"], 1)
        self.assertNotEqual(
            report["first_different_element"]["actual_element_hex"],
            report["first_different_element"]["expected_element_hex"],
        )

    @unittest.skipUnless(np is not None, "NumPy is unavailable in login Python")
    def test_static_graph_oracle_must_compare_immediate_snapshot(self) -> None:
        live_static_output = np.array([1, 2, 3], dtype=np.int32)
        immediate_snapshot = live_static_output.copy()
        eager_oracle = live_static_output.copy()
        # Model the next CUDA-Graph replay reusing/overwriting its output.
        live_static_output[:] = [7, 8, 9]
        self.assertTrue(
            gate._raw_array_diagnostic(immediate_snapshot, eager_oracle)[
                "raw_equal"
            ]
        )
        self.assertFalse(
            gate._raw_array_diagnostic(live_static_output, eager_oracle)[
                "raw_equal"
            ]
        )

    @unittest.skipUnless(torch is not None, "Torch is unavailable in login Python")
    def test_new_thread_defaults_cpu_and_context_sets_then_restores(self) -> None:
        main_previous = torch.device(torch.get_default_device())
        try:
            # A newly created host thread does not inherit this main-thread
            # override; this is the exact r2 failure mechanism.
            torch.set_default_device("meta")

            def worker():
                before = str(torch.get_default_device())
                with gate._temporary_torch_default_device(torch, "meta") as audit:
                    inside_probe = str(torch.empty((0,)).device)
                return before, inside_probe, dict(audit)

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                before, inside_probe, audit = pool.submit(worker).result()
        finally:
            torch.set_default_device(main_previous)

        self.assertEqual(before, "cpu")
        self.assertEqual(inside_probe, "meta")
        self.assertEqual(audit["during"], "meta")
        self.assertEqual(audit["probe_device"], "meta")
        self.assertEqual(audit["after"], "cpu")
        self.assertEqual(torch.device(torch.get_default_device()), main_previous)

    def test_timing_only_launcher_static_audit_passes(self) -> None:
        report = launcher_audit.audit()
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["missing_launcher_fragments"], [])

    def test_timing_launcher_rejects_existing_root_before_slurm_or_mps(self) -> None:
        completed = subprocess.run(
            [
                "bash",
                str(launcher_audit.LAUNCHER),
                str(launcher_audit.EXACT_ROOT),
            ],
            cwd=str(gate.REPOSITORY),
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 66)
        self.assertIn("refusing existing timing root", completed.stderr)


if __name__ == "__main__":
    unittest.main()
