from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from tools.accel_lab.tests import (
    grasp_event_pipeline_persistent_steady_gate as gate,
)


LAUNCHER = (
    gate.REPOSITORY
    / "tools/accel_lab/tests/"
    "run_grasp_event_pipeline_persistent_steady_job62495.sh"
)


class PersistentSteadyGateStaticTests(unittest.TestCase):
    """CPU/static only: no test initializes CUDA, MPS, or Slurm."""

    def test_pinned_exact_r3_authority_is_complete(self) -> None:
        authority, report = gate._pinned_authority()
        self.assertTrue(report["passed"])
        self.assertEqual(report["decision"], "eligible_for_clean_aba_timing")
        self.assertEqual(len(authority.input_paths), gate.LANES)
        self.assertEqual(len(set(authority.input_paths)), gate.LANES)
        self.assertTrue(
            report["gates"]["normal_all_six_internal_boundaries_present"]
        )
        self.assertTrue(
            all(
                report["gates"][
                    "normal_and_fault_r4_trace_raw_exact"
                ].values()
            )
        )
        self.assertEqual(
            gate._sha256_file(gate.EXACT_GATE_SOURCE),
            gate.EXPECTED_EXACT_GATE_SHA256,
        )
        self.assertEqual(
            gate._sha256_file(gate.EXACT_R3_REPORT),
            gate.EXPECTED_EXACT_R3_REPORT_SHA256,
        )

    def test_batch_plan_is_unique_disjoint_and_lane_rotated(self) -> None:
        paths = [f"record-{index}" for index in range(16)]
        batches = gate._build_batches(paths)
        self.assertEqual(len(batches), gate.MEASURED_BATCHES)
        self.assertTrue(all(len(batch) == gate.LANES for batch in batches))
        self.assertEqual(
            {path for batch in batches for path in batch}, set(paths)
        )
        self.assertEqual(batches[0], tuple(paths[0:4]))
        self.assertEqual(batches[1], tuple(paths[5:8] + paths[4:5]))
        self.assertEqual(batches[2], tuple(paths[10:12] + paths[8:10]))
        self.assertEqual(batches[3], tuple(paths[15:16] + paths[12:15]))
        with self.assertRaises(gate.GateError):
            gate._build_batches(paths[:-1] + [paths[0]])

    def test_frozen_b64_plan_selects_16_unique_diverse_nc16_records(self) -> None:
        authority, _ = gate._pinned_authority()
        batches, hashes, scene_keys = gate._select_fresh_nc16_batches(
            authority
        )
        selected = [path for batch in batches for path in batch]
        self.assertEqual(len(selected), 16)
        self.assertEqual(len(set(selected)), 16)
        self.assertEqual(set(selected), set(hashes))
        self.assertEqual(set(selected), set(scene_keys))
        self.assertEqual(len(set(scene_keys.values())), 16)
        self.assertFalse(set(selected).intersection(authority.input_paths))
        self.assertEqual(
            gate._sha256_file(gate.B64_PLAN_SPEC),
            gate.EXPECTED_B64_PLAN_SPEC_SHA256,
        )

    def test_performance_keeps_1p08_and_10_percent_gates(self) -> None:
        passing = gate.performance_decision(
            [10.9] * 4, [10.0] * 4, [10.8] * 4
        )
        self.assertAlmostEqual(passing["conservative_speedup"], 1.08)
        self.assertTrue(passing["passed"])

        slow = gate.performance_decision(
            [10.9] * 4, [10.01] * 4, [10.8] * 4
        )
        self.assertFalse(slow["passed"])

        unstable = gate.performance_decision(
            [9.0] * 4, [7.0] * 4, [12.0] * 4
        )
        self.assertGreater(
            unstable["conservative_speedup"], gate.MINIMUM_SPEEDUP
        )
        self.assertFalse(unstable["stable_bracket"])
        self.assertFalse(unstable["passed"])

        with self.assertRaises(gate.GateError):
            gate.performance_decision([10.0], [9.0], [10.0])

    def test_graph_gate_allows_hits_but_no_new_capture_or_miss(self) -> None:
        warm = [
            {
                "graph_pairs": 1,
                "contact_counts": [16],
                "cache_hits": 200,
                "cache_misses": 1,
                "evictions": 0,
                "capture_seconds": 0.5 + lane,
            }
            for lane in range(4)
        ]
        later = [dict(item, cache_hits=item["cache_hits"] + 200) for item in warm]
        self.assertTrue(gate._graph_capture_unchanged(warm, [later, later]))
        recaptured = [dict(item) for item in later]
        recaptured[2]["cache_misses"] = 2
        self.assertFalse(gate._graph_capture_unchanged(warm, [recaptured]))
        changed_seconds = [dict(item) for item in later]
        changed_seconds[0]["capture_seconds"] += 0.01
        self.assertFalse(gate._graph_capture_unchanged(warm, [changed_seconds]))

    def test_rebased_modes_preserve_100_step_sharpa_science(self) -> None:
        authority, _ = gate._pinned_authority()
        output = Path("/tmp/dexonomy-persistent-event-unit")
        payloads = gate._baseline_payloads(
            authority,
            authority.input_paths,
            output,
            0,
            gate.EXPECTED_GPU_UUID,
        )
        self.assertEqual(len(payloads), gate.LANES)
        self.assertEqual(
            [payload["lane"] for payload in payloads], list(range(gate.LANES))
        )
        for payload in payloads:
            config = payload["config"]
            grasp = config["op"]["grasp"]
            self.assertEqual(config["hand_name"], "sharpa")
            self.assertEqual(grasp["step"], gate.ADMM_STEPS)
            self.assertEqual(grasp["qp_backend"], "clarabel_cpu")
            self.assertEqual(grasp["runtime_backend"], "exact_cache")
            self.assertEqual(grasp["mesh_query_backend"], "warp_raw")

        request = gate._event_request(
            authority, "run", authority.input_paths, output, 0
        )
        self.assertEqual(request["command"], "run")
        self.assertNotIn("trace_enabled", request)
        self.assertEqual(
            request["config"]["op"]["grasp"]["step"], gate.ADMM_STEPS
        )

    def test_static_audit_passes_but_never_authorizes_runtime(self) -> None:
        report = gate.static_audit()
        self.assertTrue(report["passed"], report)
        self.assertFalse(report["runtime_authorized_by_static_audit"])
        self.assertEqual(report["design"]["measured_unique_records"], 16)
        self.assertFalse(report["design"]["trace_enabled_in_timing"])
        self.assertTrue(
            report["design"]["pid_and_graph_counter_continuity_required"]
        )
        self.assertTrue(
            report["design"][
                "each_diverse_scene_batch_is_prewarmed_in_both_topologies"
            ]
        )

    def test_fresh_writer_refuses_existing_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            gate._write_json_fresh(path, {"value": 1})
            self.assertEqual(json.loads(path.read_text()), {"value": 1})
            with self.assertRaises(gate.GateError):
                gate._write_json_fresh(path, {"value": 2})


class PersistentSteadyLauncherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = LAUNCHER.read_text(encoding="utf-8")

    def test_bash_syntax_and_executable(self) -> None:
        subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)
        self.assertTrue(LAUNCHER.stat().st_mode & 0o111)

    def test_allocation_and_uuid_are_fail_closed(self) -> None:
        self.assertIn("expected_job_id=62495", self.source)
        self.assertIn("hostname -s) == crane5", self.source)
        self.assertIn("SLURM_CPUS_PER_TASK >= 8", self.source)
        self.assertIn('scontrol show step -o "$step_ref"', self.source)
        self.assertIn("State=RUNNING", self.source)
        self.assertIn("TRES=[^[:space:]]*gres/gpu=1", self.source)
        self.assertIn(gate.EXPECTED_GPU_UUID, self.source)
        self.assertNotIn("sbatch", self.source)
        self.assertNotIn("srun", self.source)

    def test_private_mps_cleanup_remains_owned_by_shell(self) -> None:
        self.assertIn("mktemp -d", self.source)
        self.assertIn("/tmp/dexonomy-mps-event-steady-", self.source)
        self.assertIn("trap cleanup EXIT", self.source)
        self.assertIn('nvidia-cuda-mps-control <<<"quit"', self.source)
        self.assertIn('rm -rf -- "$mps_root"', self.source)
        self.assertIn('"$python_bin" "$gate" timing "$artifact_root"', self.source)
        self.assertNotIn('exec "$python_bin"', self.source)

    def test_static_and_exact_hash_checks_precede_mps(self) -> None:
        static = '"$python_bin" "$gate" static-audit'
        mps = "nvidia-cuda-mps-control -d"
        timing = '"$python_bin" "$gate" timing "$artifact_root"'
        self.assertLess(self.source.index(static), self.source.index(mps))
        self.assertLess(self.source.index(mps), self.source.index(timing))
        self.assertIn("expected_exact_report_sha=", self.source)
        self.assertIn("expected_exact_gate_sha=", self.source)

    def test_existing_output_rejected_before_slurm_and_mps(self) -> None:
        completed = subprocess.run(
            ["bash", str(LAUNCHER), str(gate.EXACT_R3_ROOT)],
            cwd=str(gate.REPOSITORY),
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 65)
        self.assertIn("artifact must be a fresh child", completed.stderr)

    def test_launcher_has_no_repository_or_template_mutation(self) -> None:
        for forbidden in ("git ", "sed -i", "cp ", "mv ", "scancel"):
            self.assertNotIn(forbidden, self.source)
        self.assertNotIn("assets/hand/sharpa/init_tmpl", self.source)


if __name__ == "__main__":
    unittest.main()
