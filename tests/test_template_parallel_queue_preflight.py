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
            epoch_limit=5,
            retry_seconds=0.0,
            max_attempts=1,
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
                queue, "wait_for_gpu_lane_idle"
            ), mock.patch.object(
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

    def test_nonzero_child_fails_closed_without_automatic_relaunch(self):
        class FailedProcess(_CompletedProcess):
            def poll(self):
                return 17

        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            args = self._args(repo, templates=(0,))
            with mock.patch.object(
                queue, "allocation_lanes", return_value=(("0", (0,)),)
            ), mock.patch.object(
                queue, "_run_launch_preflight"
            ), mock.patch.object(
                queue, "wait_for_gpu_lane_idle"
            ), mock.patch.object(
                queue.subprocess, "Popen", return_value=FailedProcess()
            ) as popen:
                self.assertEqual(queue.run_queue(args), 1)
            popen.assert_called_once()

    def test_completed_lane_is_cleaned_before_its_slot_is_reused(self):
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            args = self._args(repo)
            events = []

            def launch(*_args, **_kwargs):
                process = _CompletedProcess()
                events.append(("launch", process.pid))
                return process

            def clean(item):
                events.append(("clean", item.process.pid))

            with mock.patch.object(
                queue, "allocation_lanes", return_value=(("0", (0,)),)
            ), mock.patch.object(
                queue, "_run_launch_preflight"
            ), mock.patch.object(
                queue, "wait_for_gpu_lane_idle"
            ), mock.patch.object(
                queue.subprocess, "Popen", side_effect=launch
            ), mock.patch.object(
                queue, "clean_template_process_group", side_effect=clean
            ):
                self.assertEqual(queue.run_queue(args), 0)

            self.assertEqual(
                [event[0] for event in events],
                ["launch", "clean", "launch", "clean"],
            )

    def test_uncleanable_lane_is_never_reused(self):
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            args = self._args(repo)
            with mock.patch.object(
                queue, "allocation_lanes", return_value=(("0", (0,)),)
            ), mock.patch.object(
                queue, "_run_launch_preflight"
            ), mock.patch.object(
                queue, "wait_for_gpu_lane_idle"
            ), mock.patch.object(
                queue.subprocess, "Popen", return_value=_CompletedProcess()
            ) as popen, mock.patch.object(
                queue,
                "clean_template_process_group",
                side_effect=RuntimeError("survived SIGKILL"),
            ):
                with self.assertRaisesRegex(RuntimeError, "survived SIGKILL"):
                    queue.run_queue(args)
            popen.assert_called_once()

    def test_busy_gpu_lane_is_rejected_before_launch(self):
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            args = self._args(repo, templates=(0,))
            with mock.patch.object(
                queue, "allocation_lanes", return_value=(("0", (0,)),)
            ), mock.patch.object(
                queue, "_run_launch_preflight"
            ), mock.patch.object(
                queue,
                "wait_for_gpu_lane_idle",
                side_effect=RuntimeError("still has compute processes"),
            ), mock.patch.object(queue.subprocess, "Popen") as popen:
                with self.assertRaisesRegex(RuntimeError, "compute processes"):
                    queue.run_queue(args)
            popen.assert_not_called()

    def test_template_command_forwards_epoch_limit(self):
        with tempfile.TemporaryDirectory() as raw:
            args = self._args(Path(raw), templates=(7,))
            command = queue.template_command(args, 7)
        position = command.index("--epoch-limit")
        self.assertEqual(command[position + 1], "5")

    def test_cleanup_reaps_zombie_group_leader_before_waiting(self):
        leader = mock.Mock(pid=12345)
        item = queue.RunningTemplate(template_id=7, slot=0, process=leader)
        with mock.patch.object(
            queue, "_process_group_exists", side_effect=(True, False)
        ), mock.patch.object(queue.os, "killpg") as killpg:
            queue.clean_template_process_group(item)
        self.assertGreaterEqual(leader.poll.call_count, 2)
        killpg.assert_called_once_with(12345, queue.signal.SIGTERM)


if __name__ == "__main__":
    unittest.main()
