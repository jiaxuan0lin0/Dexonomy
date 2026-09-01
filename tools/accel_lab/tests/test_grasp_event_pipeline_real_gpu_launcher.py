from __future__ import annotations

from pathlib import Path
import subprocess
import unittest


REPOSITORY = Path(__file__).resolve().parents[3]
LAUNCHER = (
    REPOSITORY
    / "tools/accel_lab/tests/run_grasp_event_pipeline_real_gpu_gate.sh"
)


class RealEventPipelineLauncherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = LAUNCHER.read_text(encoding="utf-8")

    def test_bash_syntax(self) -> None:
        subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)

    def test_fixed_child_allocation_contract(self) -> None:
        self.assertIn("expected_job_id=62495", self.source)
        self.assertIn("hostname -s) == crane5", self.source)
        self.assertIn("SLURM_CPUS_PER_TASK >= 4", self.source)
        self.assertIn('scontrol show step -o "$step_ref"', self.source)
        self.assertIn("State=RUNNING", self.source)
        self.assertIn("TRES=[^[:space:]]*gres/gpu=1", self.source)
        self.assertIn("step_tres_cpus >= 4", self.source)
        self.assertNotIn("sbatch", self.source)
        self.assertNotIn("srun", self.source)

    def test_physical_uuid_server_then_logical_zero_client(self) -> None:
        expected = "GPU-72c40760-0a8c-35d5-450a-de42413b0031"
        self.assertIn(f"expected_gpu_uuid={expected}", self.source)
        server = 'CUDA_VISIBLE_DEVICES="$expected_gpu_uuid"'
        client = "export CUDA_VISIBLE_DEVICES=0"
        self.assertLess(self.source.index(server), self.source.index(client))
        self.assertIn("nvidia-cuda-mps-control -d", self.source)
        self.assertIn("GPU_DEVICE_ORDINAL=0", self.source)
        self.assertIn("torch.cuda.device_count() == 1", self.source)

    def test_private_mps_namespace_has_exit_cleanup(self) -> None:
        self.assertIn("mktemp -d", self.source)
        self.assertIn("/tmp/dexonomy-mps-event-lab-${expected_job_id}.", self.source)
        self.assertIn("trap cleanup EXIT", self.source)
        self.assertIn('nvidia-cuda-mps-control <<<"quit"', self.source)
        self.assertIn('rm -rf -- "$mps_root"', self.source)

    def test_exact_must_finish_before_timing_and_outputs_are_fresh(self) -> None:
        exact = '"$python_bin" "$gate" exact "$exact_root"'
        timing = '"$python_bin" "$gate" timing "$exact_root" "$timing_root"'
        self.assertLess(self.source.index(exact), self.source.index(timing))
        self.assertNotIn('exec "$python_bin" "$gate" timing', self.source)
        self.assertIn('[[ ! -e "$output_root" && ! -L "$output_root" ]]', self.source)
        self.assertIn("exact and timing outputs must not contain one another", self.source)
        self.assertIn(
            "output/optimization/crane5_accel_lab/grasp_event_pipeline",
            self.source,
        )

    def test_launcher_has_no_production_or_template_mutation_commands(self) -> None:
        for forbidden in ("git ", "sed -i", "cp ", "mv ", "scancel"):
            self.assertNotIn(forbidden, self.source)
        self.assertNotIn("assets/hand/sharpa/init_tmpl", self.source)


if __name__ == "__main__":
    unittest.main()
