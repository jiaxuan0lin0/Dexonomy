import os
from pathlib import Path
import subprocess
import unittest


REPO = Path(__file__).resolve().parents[1]
CRANE2_GUARD = REPO / "tools/run_sharpa_template_supervisor_crane2_oom_guard_v1.sh"
CRANE6_GUARD = REPO / "tools/run_sharpa_template_supervisor_crane6_oom_guard_v1.sh"
CRANE7_SUPERVISOR = REPO / "tools/run_sharpa_template_supervisor_crane7_v1.sh"


class MpsMemoryGuardTest(unittest.TestCase):
    def test_crane2_guard_leaves_five_gib_per_card(self):
        environment = os.environ.copy()
        environment.pop("CUDA_MPS_PINNED_DEVICE_MEM_LIMIT", None)
        environment["DEXONOMY_CRANE2_OOM_GUARD_DRY_RUN"] = "1"
        result = subprocess.run(
            [str(CRANE2_GUARD)],
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("per-client device memory limit=0=2560M", result.stdout)
        self.assertIn("per-card headroom=5120MiB", result.stdout)

    def test_crane6_guard_leaves_about_five_gib_per_card(self):
        environment = os.environ.copy()
        environment.pop("CUDA_MPS_PINNED_DEVICE_MEM_LIMIT", None)
        environment["DEXONOMY_CRANE6_OOM_GUARD_DRY_RUN"] = "1"
        result = subprocess.run(
            [str(CRANE6_GUARD)],
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("per-client device memory limit=0=6272M", result.stdout)

    def test_crane6_guard_rejects_inherited_limit_change(self):
        environment = os.environ.copy()
        environment["CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"] = "0=7000M"
        environment["DEXONOMY_CRANE6_OOM_GUARD_DRY_RUN"] = "1"
        result = subprocess.run(
            [str(CRANE6_GUARD)],
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 64)
        self.assertIn("refusing unexpected", result.stderr)

    def test_crane7_keeps_twelve_workers_and_caps_each_mps_client(self):
        source = CRANE7_SUPERVISOR.read_text(encoding="utf-8")
        self.assertIn("--templates 18,20,26-30,32", source)
        self.assertIn("--slots 4", source)
        self.assertIn("--processes-per-grasp-gpu 12", source)
        self.assertIn("expected_mps_limit=0=11520M", source)
        self.assertNotIn("gpu_processes_outside_job", source)
        self.assertNotIn("run_queue_guarded", source)


if __name__ == "__main__":
    unittest.main()
