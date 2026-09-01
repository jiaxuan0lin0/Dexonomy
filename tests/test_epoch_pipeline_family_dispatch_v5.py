from pathlib import Path
import hashlib
import os
import subprocess
import tempfile
import unittest
from unittest import mock

from tools import run_epoch_pipeline
from tools import run_epoch_pipeline_family_dispatch_v5 as dispatcher_v5
from tools import run_epoch_pipeline_family_shard_v5 as shard_v5


class EpochPipelineFamilyDispatchV5Test(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.campaign = Path(self.temp_dir.name) / "campaign"
        self.repo = Path(run_epoch_pipeline.__file__).resolve().parents[1]
        self.runner_argv = [
            "--n-cfg",
            "0",
            "--gpus",
            "0",
            "--repo",
            str(self.repo),
            "--template-dir",
            "assets/hand/sharpa/init_tmpl",
            "--dexrun",
            "/bin/true",
        ]
        self.real_launch_preflight = dispatcher_v5._launch_preflight
        self.preflight_patcher = mock.patch.object(
            dispatcher_v5, "_launch_preflight"
        )
        self.launch_preflight = self.preflight_patcher.start()

    def tearDown(self):
        self.preflight_patcher.stop()
        self.temp_dir.cleanup()

    def test_new_family_command_uses_only_v5_wrapper_path(self):
        calls = []

        def success(command, **kwargs):
            calls.append((command, kwargs))
            return subprocess.CompletedProcess(command, 0)

        with mock.patch.object(dispatcher_v5.subprocess, "run", side_effect=success):
            result = dispatcher_v5.dispatch(
                selected_ids=(0, 2),
                campaign_root_raw=str(self.campaign),
                runner_argv=self.runner_argv,
            )
        self.assertEqual(result, 0)
        self.assertEqual(len(calls), 2)
        for command, kwargs in calls:
            self.assertEqual(Path(command[1]).resolve(), Path(shard_v5.__file__).resolve())
            self.assertEqual(Path(command[1]).name, "run_epoch_pipeline_family_shard_v5.py")
            self.assertNotIn("run_epoch_pipeline_family_shard_v4.py", command)
            self.assertEqual(kwargs["cwd"], self.repo)

    def test_existing_family_uses_v5_strict_prepare_and_resume(self):
        run_root = self.campaign / "families" / "01_2_Small_Diameter"
        run_root.mkdir(parents=True)
        with (
            mock.patch.object(dispatcher_v5, "_strictly_prepare_existing") as prepare,
            mock.patch.object(dispatcher_v5, "_completed_family_is_valid", return_value=False),
            mock.patch.object(
                dispatcher_v5.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0),
            ) as run,
        ):
            result = dispatcher_v5.dispatch(
                selected_ids=(1,),
                campaign_root_raw=str(self.campaign),
                runner_argv=self.runner_argv,
            )
        self.assertEqual(result, 0)
        prepare.assert_called_once()
        self.assertIn("--resume", run.call_args.args[0])
        self.assertEqual(
            Path(run.call_args.args[0][1]).name,
            "run_epoch_pipeline_family_shard_v5.py",
        )

    def test_completed_existing_family_is_prepared_then_skipped(self):
        run_root = self.campaign / "families" / "01_2_Small_Diameter"
        run_root.mkdir(parents=True)
        with (
            mock.patch.object(dispatcher_v5, "_strictly_prepare_existing") as prepare,
            mock.patch.object(dispatcher_v5, "_completed_family_is_valid", return_value=True),
            mock.patch.object(dispatcher_v5.subprocess, "run") as run,
        ):
            result = dispatcher_v5.dispatch(
                selected_ids=(1,),
                campaign_root_raw=str(self.campaign),
                runner_argv=self.runner_argv,
            )
        self.assertEqual(result, 0)
        prepare.assert_called_once()
        run.assert_not_called()

    def test_dispatcher_rejects_any_imported_non_v5_wrapper_path(self):
        with mock.patch.object(shard_v5, "__file__", "/tmp/not-the-v5-wrapper.py"):
            with self.assertRaisesRegex(
                dispatcher_v5.FamilyDispatchError,
                "imported v5 family wrapper does not belong",
            ):
                dispatcher_v5.dispatch(
                    selected_ids=(0,),
                    campaign_root_raw=str(self.campaign),
                    runner_argv=self.runner_argv,
                )

    def test_child_failure_is_returned_and_later_family_is_not_started(self):
        codes = iter((0, 17))
        calls = []

        def result(command, **_kwargs):
            calls.append(command)
            return subprocess.CompletedProcess(command, next(codes))

        with mock.patch.object(dispatcher_v5.subprocess, "run", side_effect=result):
            status = dispatcher_v5.dispatch(
                selected_ids=(0, 1, 2),
                campaign_root_raw=str(self.campaign),
                runner_argv=self.runner_argv,
            )
        self.assertEqual(status, 17)
        self.assertEqual(len(calls), 2)

    def test_strict_prepare_calls_v5_shard_not_v4_shard(self):
        run_root = self.campaign / "families" / "00_1_Large_Diameter"
        with mock.patch.object(shard_v5, "prepare_family_shard") as prepare:
            args = dispatcher_v5._strictly_prepare_existing(
                runner_argv=self.runner_argv,
                run_root=run_root,
                campaign_root=self.campaign,
                ordinal=0,
            )
        self.assertTrue(args.resume)
        prepare.assert_called_once()
        self.assertEqual(prepare.call_args.kwargs["selected_ids"], (0,))

    def test_child_launch_preflight_hashes_auditor_before_execution(self):
        auditor = Path(self.temp_dir.name) / "auditor.py"
        auditor.write_text("print('audit')\n", encoding="utf-8")
        digest = hashlib.sha256(auditor.read_bytes()).hexdigest()
        environment = {
            "DEXONOMY_V5_AUDITOR_PATH": str(auditor),
            "DEXONOMY_V5_AUDITOR_SHA256": digest,
            "DEXONOMY_V5_PROFILE": "crane6",
            "DEXONOMY_V5_SNAPSHOT_ROOT": "/snapshot",
        }
        with mock.patch.dict(os.environ, environment, clear=False), mock.patch.object(
            dispatcher_v5.subprocess, "run"
        ) as run:
            run.return_value.returncode = 0
            self.real_launch_preflight(self.repo)
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0][2:], ["--profile", "crane6", "--snapshot-root", "/snapshot"])

        auditor.write_text("print('drift')\n", encoding="utf-8")
        with mock.patch.dict(os.environ, environment, clear=False), mock.patch.object(
            dispatcher_v5.subprocess, "run"
        ) as run:
            with self.assertRaisesRegex(
                dispatcher_v5.FamilyDispatchError,
                "auditor SHA changed",
            ):
                self.real_launch_preflight(self.repo)
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
