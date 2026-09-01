import json
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import run_epoch_pipeline
from tools import run_epoch_pipeline_family_dispatch as dispatcher


class EpochPipelineFamilyDispatchBootstrapTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base = Path(self.temp_dir.name)
        self.campaign = self.base / "new-campaign"
        self.bootstrap_campaign = self.base / "old-campaign"
        self.bootstrap_campaign.mkdir()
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

    def _source(self, ordinal: int, name: str) -> Path:
        source = self.bootstrap_campaign / "families" / f"{ordinal:02d}_{name}"
        source.mkdir(parents=True)
        return source

    @staticmethod
    def _option_value(argv, option):
        position = argv.index(option)
        return argv[position + 1]

    @staticmethod
    def _tree_state(root: Path):
        state = []
        for path in [root, *sorted(root.rglob("*"))]:
            metadata = path.lstat()
            relative = "." if path == root else str(path.relative_to(root))
            if stat.S_ISREG(metadata.st_mode):
                payload = path.read_bytes()
            elif stat.S_ISLNK(metadata.st_mode):
                payload = os.readlink(path).encode()
            else:
                payload = b""
            state.append(
                (
                    relative,
                    stat.S_IFMT(metadata.st_mode),
                    stat.S_IMODE(metadata.st_mode),
                    payload,
                )
            )
        return state

    def test_argument_is_extracted_instead_of_forwarded(self):
        args, runner_argv = dispatcher._parse_args(
            [
                "--families",
                "0",
                "--campaign-root",
                str(self.campaign),
                "--bootstrap-campaign-root",
                str(self.bootstrap_campaign),
                *self.runner_argv,
            ]
        )
        self.assertEqual(args.bootstrap_campaign_root, str(self.bootstrap_campaign))
        self.assertNotIn("--bootstrap-campaign-root", runner_argv)

    def test_dispatcher_rejects_conflicting_per_family_bootstrap_option(self):
        with self.assertRaisesRegex(
            dispatcher.FamilyDispatchError, "owned by --bootstrap-campaign-root"
        ):
            dispatcher.dispatch(
                selected_ids=(0,),
                campaign_root_raw=str(self.campaign),
                bootstrap_campaign_root_raw=str(self.bootstrap_campaign),
                runner_argv=[
                    *self.runner_argv,
                    "--bootstrap-epoch0-family-root",
                    str(self.base / "arbitrary-family"),
                ],
            )
        self.assertFalse(self.campaign.exists())

    def test_each_family_gets_bootstrap_only_when_matching_source_exists(self):
        source = self._source(0, "1_Large_Diameter")
        commands = []

        def success(command, **_kwargs):
            commands.append(command)
            return subprocess.CompletedProcess(command, 0)

        with mock.patch.object(dispatcher.subprocess, "run", side_effect=success):
            result = dispatcher.dispatch(
                selected_ids=(0, 1),
                campaign_root_raw=str(self.campaign),
                bootstrap_campaign_root_raw=str(self.bootstrap_campaign),
                runner_argv=self.runner_argv,
            )

        self.assertEqual(result, 0)
        self.assertEqual(len(commands), 2)
        self.assertEqual(
            Path(
                self._option_value(commands[0], "--bootstrap-epoch0-family-root")
            ),
            source.resolve(),
        )
        self.assertNotIn("--bootstrap-epoch0-family-root", commands[1])

    def test_resume_uses_identical_bootstrap_for_validation_and_child(self):
        source = self._source(1, "2_Small_Diameter")
        run_root = self.campaign / "families" / "01_2_Small_Diameter"
        run_root.mkdir(parents=True)
        prepared_argv = []

        def prepare(**kwargs):
            prepared_argv.append(kwargs["runner_argv"])
            return mock.Mock()

        with (
            mock.patch.object(
                dispatcher, "_strictly_prepare_existing", side_effect=prepare
            ),
            mock.patch.object(
                dispatcher, "_completed_family_is_valid", return_value=False
            ),
            mock.patch.object(
                dispatcher.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0),
            ) as run,
        ):
            result = dispatcher.dispatch(
                selected_ids=(1,),
                campaign_root_raw=str(self.campaign),
                bootstrap_campaign_root_raw=str(self.bootstrap_campaign),
                runner_argv=self.runner_argv,
            )

        self.assertEqual(result, 0)
        self.assertEqual(len(prepared_argv), 1)
        child_argv = run.call_args.args[0]
        expected = str(source.resolve())
        self.assertEqual(
            self._option_value(prepared_argv[0], "--bootstrap-epoch0-family-root"),
            expected,
        )
        self.assertEqual(
            self._option_value(child_argv, "--bootstrap-epoch0-family-root"),
            expected,
        )
        self.assertIn("--resume", child_argv)

    def test_rejects_equal_nested_and_symlinked_campaign_paths(self):
        cases = []
        cases.append((self.bootstrap_campaign, self.bootstrap_campaign, "different"))

        nested_new = self.bootstrap_campaign / "nested-new"
        cases.append((nested_new, self.bootstrap_campaign, "nested"))

        outer_new = self.base / "outer-new"
        nested_old = outer_new / "nested-old"
        nested_old.mkdir(parents=True)
        cases.append((outer_new, nested_old, "nested"))

        old_link = self.base / "old-link"
        old_link.symlink_to(self.bootstrap_campaign, target_is_directory=True)
        cases.append((self.campaign, old_link, "symlink"))

        new_target = self.base / "new-target"
        new_target.mkdir()
        new_link = self.base / "new-link"
        new_link.symlink_to(new_target, target_is_directory=True)
        cases.append((new_link, self.bootstrap_campaign, "symlink"))

        for campaign, bootstrap, message in cases:
            with self.subTest(campaign=campaign, bootstrap=bootstrap):
                with self.assertRaisesRegex(dispatcher.FamilyDispatchError, message):
                    dispatcher.dispatch(
                        selected_ids=(0,),
                        campaign_root_raw=str(campaign),
                        bootstrap_campaign_root_raw=str(bootstrap),
                        runner_argv=self.runner_argv,
                    )

        self.assertFalse(nested_new.exists())

    def test_bootstrap_campaign_is_completely_read_only(self):
        source = self._source(0, "1_Large_Diameter")
        sentinel = source / "sentinel.bin"
        sentinel.write_bytes(b"old campaign must stay byte-for-byte unchanged")
        protected = [source, source.parent, self.bootstrap_campaign]
        sentinel.chmod(0o444)
        for path in protected:
            path.chmod(0o555)
        before = self._tree_state(self.bootstrap_campaign)
        try:
            with mock.patch.object(
                dispatcher.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0),
            ):
                result = dispatcher.dispatch(
                    selected_ids=(0,),
                    campaign_root_raw=str(self.campaign),
                    bootstrap_campaign_root_raw=str(self.bootstrap_campaign),
                    runner_argv=self.runner_argv,
                )
            self.assertEqual(result, 0)
            self.assertEqual(self._tree_state(self.bootstrap_campaign), before)
        finally:
            for path in reversed(protected):
                path.chmod(0o755)
            sentinel.chmod(0o644)

    def test_completed_family_is_validated_against_final_catalog(self):
        run_root = self.campaign / "families" / "00_1_Large_Diameter"
        for epoch_id in range(run_epoch_pipeline.TOTAL_EPOCHS):
            checkpoint_path = (
                run_root / "epochs" / f"epoch_{epoch_id:02d}" / "checkpoint.json"
            )
            checkpoint_path.parent.mkdir(parents=True)
            checkpoint_path.write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "epoch": epoch_id,
                        "published_catalog_id": f"catalog-{epoch_id}",
                        "published_catalog_sha256": f"sha256-{epoch_id}",
                    }
                ),
                encoding="utf-8",
            )
        final_epoch = run_epoch_pipeline.TOTAL_EPOCHS - 1
        final_catalog_path = run_epoch_pipeline._catalog_path(run_root, final_epoch)
        (run_root / "checkpoint.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "epochs": run_epoch_pipeline.TOTAL_EPOCHS,
                    "published_catalog": str(final_catalog_path.relative_to(run_root)),
                    "published_catalog_id": f"catalog-{final_epoch}",
                    "published_catalog_sha256": f"sha256-{final_epoch}",
                }
            ),
            encoding="utf-8",
        )

        def validate(catalog_path, *, expected_epoch):
            self.assertEqual(
                catalog_path,
                run_epoch_pipeline._catalog_path(run_root, expected_epoch),
            )
            return {
                "catalog_id": f"catalog-{expected_epoch}",
                "sha256": f"sha256-{expected_epoch}",
            }

        with (
            mock.patch.object(
                run_epoch_pipeline, "_validate_catalog", side_effect=validate
            ) as validate_catalog,
            mock.patch.object(
                run_epoch_pipeline,
                "_active_snapshot",
                side_effect=AssertionError("snapshot state must not be consulted"),
            ),
        ):
            self.assertTrue(dispatcher._completed_family_is_valid(run_root))
        self.assertEqual(
            validate_catalog.call_count, run_epoch_pipeline.TOTAL_EPOCHS
        )


if __name__ == "__main__":
    unittest.main()
