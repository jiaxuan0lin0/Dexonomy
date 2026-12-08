import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest


REPO = Path(__file__).resolve().parents[1]
WRAPPER = REPO / "tools" / "run_with_cuda_mps_v4.sh"


class CudaMpsV4CleanupTest(unittest.TestCase):
    def test_failed_command_cannot_leave_a_process_group_behind(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            control = fake_bin / "nvidia-cuda-mps-control"
            control.write_text("#!/usr/bin/env bash\ncat >/dev/null || true\nexit 0\n")
            control.chmod(0o755)
            child_pid_path = root / "child.pid"
            command = root / "failing-command"
            command.write_text(
                "#!/usr/bin/env bash\n"
                "sleep 300 &\n"
                f"echo $! > {child_pid_path}\n"
                "exit 17\n"
            )
            command.chmod(0o755)
            environment = os.environ.copy()
            environment.update(
                {
                    "PATH": f"{fake_bin}:{environment['PATH']}",
                    "SLURM_JOB_ID": "cleanup-test",
                    "CUDA_VISIBLE_DEVICES": "0",
                }
            )

            result = subprocess.run(
                [str(WRAPPER), str(command)],
                env=environment,
                text=True,
                capture_output=True,
                timeout=30,
                check=False,
            )

            self.assertEqual(result.returncode, 17, result.stderr)
            child_pid = int(child_pid_path.read_text().strip())
            deadline = time.monotonic() + 2
            while Path(f"/proc/{child_pid}").exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(Path(f"/proc/{child_pid}").exists())


if __name__ == "__main__":
    unittest.main()
