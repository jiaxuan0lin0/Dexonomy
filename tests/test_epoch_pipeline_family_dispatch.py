from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from tools import run_epoch_pipeline
from tools import run_epoch_pipeline_family_dispatch as dispatcher


class EpochPipelineFamilyDispatchTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.campaign = Path(self.temp_dir.name) / "campaign"
        self.repo = Path(run_epoch_pipeline.__file__).resolve().parents[1]
        self.runner_argv = [
            "--n-cfg",
            "0",
            "--gpus",
            "0,1",
            "--repo",
            str(self.repo),
            "--template-dir",
            "assets/hand/sharpa/init_tmpl",
            "--dexrun",
            "/bin/true",
        ]

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_each_requested_id_gets_one_stable_single_family_root(self):
        commands = []

        def success(command, **kwargs):
            commands.append((command, kwargs))
            return subprocess.CompletedProcess(command, 0)

        with mock.patch.object(dispatcher.subprocess, "run", side_effect=success):
            result = dispatcher.dispatch(
                selected_ids=(0, 2, 5),
                campaign_root_raw=str(self.campaign),
                runner_argv=self.runner_argv,
            )
        self.assertEqual(result, 0)
        self.assertEqual(len(commands), 3)
        expected = [
            (0, "00_1_Large_Diameter"),
            (2, "02_3_Medium_Wrap"),
            (5, "05_6_Prismatic_4_Finger"),
        ]
        for (ordinal, directory), (command, kwargs) in zip(expected, commands):
            family_position = command.index("--families")
            root_position = command.index("--run-root")
            campaign_position = command.index("--campaign-root")
            self.assertEqual(command[family_position + 1], str(ordinal))
            self.assertEqual(
                Path(command[root_position + 1]), self.campaign / "families" / directory
            )
            self.assertEqual(Path(command[campaign_position + 1]), self.campaign)
            self.assertNotIn("--resume", command)
            self.assertEqual(kwargs["cwd"], self.repo)

    def test_failure_stops_later_families_and_preserves_child_code(self):
        codes = iter((0, 17))
        calls = []

        def result(command, **_kwargs):
            calls.append(command)
            return subprocess.CompletedProcess(command, next(codes))

        with mock.patch.object(dispatcher.subprocess, "run", side_effect=result):
            return_code = dispatcher.dispatch(
                selected_ids=(0, 1, 2),
                campaign_root_raw=str(self.campaign),
                runner_argv=self.runner_argv,
            )
        self.assertEqual(return_code, 17)
        self.assertEqual(len(calls), 2)

    def test_existing_family_resumes_and_valid_completed_family_skips(self):
        run_root = self.campaign / "families" / "01_2_Small_Diameter"
        run_root.mkdir(parents=True)
        completed = mock.Mock(return_value=False)
        with (
            mock.patch.object(dispatcher, "_strictly_prepare_existing"),
            mock.patch.object(dispatcher, "_completed_family_is_valid", completed),
            mock.patch.object(
                dispatcher.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0),
            ) as run,
        ):
            self.assertEqual(
                dispatcher.dispatch(
                    selected_ids=(1,),
                    campaign_root_raw=str(self.campaign),
                    runner_argv=self.runner_argv,
                ),
                0,
            )
        self.assertIn("--resume", run.call_args.args[0])

        with (
            mock.patch.object(dispatcher, "_strictly_prepare_existing"),
            mock.patch.object(
                dispatcher, "_completed_family_is_valid", return_value=True
            ),
            mock.patch.object(dispatcher.subprocess, "run") as run,
        ):
            self.assertEqual(
                dispatcher.dispatch(
                    selected_ids=(1,),
                    campaign_root_raw=str(self.campaign),
                    runner_argv=self.runner_argv,
                ),
                0,
            )
        run.assert_not_called()

    def test_per_family_lock_rejects_concurrent_dispatch(self):
        base_args = run_epoch_pipeline.parse_args(
            ["--run-root", str(self.campaign / "placeholder"), *self.runner_argv]
        )
        record = dispatcher._selected_records(base_args, (4,))[0]
        self.campaign.mkdir(parents=True)
        with dispatcher._family_lock(self.campaign, record):
            with self.assertRaisesRegex(dispatcher.FamilyDispatchError, "already running"):
                dispatcher.dispatch(
                    selected_ids=(4,),
                    campaign_root_raw=str(self.campaign),
                    runner_argv=self.runner_argv,
                )


if __name__ == "__main__":
    unittest.main()
