import argparse
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tools import run_template_parallel_queue as queue


class _CompletedProcess:
    next_pid = 9000

    def __init__(self):
        type(self).next_pid += 1
        self.pid = type(self).next_pid

    def poll(self):
        return 0


class TemplateParallelQueuePreflightTest(unittest.TestCase):
    def _args(self, repo: Path, templates=(0, 1)):
        return argparse.Namespace(
            templates=templates,
            slots=1,
            cpus_per_template=1,
            mem_per_template_mb=1,
            campaign_root="/campaign",
            bootstrap_campaign_root="/bootstrap",
            repo=str(repo),
            python="/python",
            dispatcher="/dispatcher",
            dexrun="/dexrun",
            init_workers=1,
            eval_workers=1,
            processes_per_grasp_gpu=1,
            retry_seconds=0.0,
            launch_preflight_auditor="/auditor",
            launch_preflight_auditor_sha256="a" * 64,
            launch_preflight_profile="crane6",
            launch_preflight_snapshot_root="/snapshot",
            dry_run=False,
        )

    def test_launch_preflight_rechecks_auditor_bytes_and_arguments(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            auditor = root / "audit.py"
            auditor.write_text("print('ok')\n", encoding="utf-8")
            args = self._args(root)
            args.python = "/real/python"
            args.launch_preflight_auditor = str(auditor)
            args.launch_preflight_auditor_sha256 = hashlib.sha256(
                auditor.read_bytes()
            ).hexdigest()
            with mock.patch.object(queue.subprocess, "run") as run:
                run.return_value.returncode = 0
                queue._run_launch_preflight(args, root)
            run.assert_called_once()
            command = run.call_args.args[0]
            self.assertEqual(
                command,
                [
                    "/real/python",
                    str(auditor),
                    "--profile",
                    "crane6",
                    "--snapshot-root",
                    "/snapshot",
                ],
            )
            self.assertEqual(run.call_args.kwargs["cwd"], root)

    def test_launch_preflight_rejects_late_auditor_drift_before_exec(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            auditor = root / "audit.py"
            auditor.write_text("print('changed')\n", encoding="utf-8")
            args = self._args(root)
            args.launch_preflight_auditor = str(auditor)
            with mock.patch.object(queue.subprocess, "run") as run:
                with self.assertRaisesRegex(RuntimeError, "auditor SHA changed"):
                    queue._run_launch_preflight(args, root)
            run.assert_not_called()

    def test_queue_reaudits_each_later_launch_wave(self):
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            args = self._args(repo)
            with mock.patch.object(
                queue, "allocation_lanes", return_value=(("0", (0,)),)
            ), mock.patch.object(
                queue, "_run_launch_preflight"
            ) as preflight, mock.patch.object(
                queue.subprocess,
                "Popen",
                side_effect=lambda *_args, **_kwargs: _CompletedProcess(),
            ) as popen:
                self.assertEqual(queue.run_queue(args), 0)
            self.assertEqual(preflight.call_count, 2)
            self.assertEqual(popen.call_count, 2)

    def test_failed_reaudit_starts_no_new_lane(self):
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            args = self._args(repo, templates=(0,))
            with mock.patch.object(
                queue, "allocation_lanes", return_value=(("0", (0,)),)
            ), mock.patch.object(
                queue,
                "_run_launch_preflight",
                side_effect=RuntimeError("synthetic preflight failure"),
            ), mock.patch.object(queue.subprocess, "Popen") as popen:
                with self.assertRaisesRegex(RuntimeError, "synthetic"):
                    queue.run_queue(args)
            popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
