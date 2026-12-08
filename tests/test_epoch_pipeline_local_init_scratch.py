import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from tools.production import run_epoch_pipeline


class EpochPipelineLocalInitScratchTest(unittest.TestCase):
    def setUp(self):
        self.mount_patch = mock.patch.object(
            run_epoch_pipeline,
            "_mount_filesystem_type",
            return_value=("xfs", Path("/tmp")),
        )
        self.mount_patch.start()
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.scratch_base = self.root / "local"
        self.scratch_base.mkdir(mode=0o700)
        self.run_root = self.root / "persistent" / "run"
        self.epoch_root = self.run_root / "epochs" / "epoch_03"
        self.epoch_root.mkdir(parents=True)
        self.environment = {
            "SLURM_JOB_ID": "12345_7",
            "SLURM_TMPDIR": str(self.scratch_base),
        }

    def tearDown(self):
        try:
            self.temporary.cleanup()
        finally:
            self.mount_patch.stop()

    def test_owned_path_is_job_run_epoch_scoped_and_cleanup_is_exact(self):
        scratch_root, owner = run_epoch_pipeline._prepare_init_scratch(
            environment=self.environment,
            run_root=self.run_root,
            epoch_root=self.epoch_root,
            epoch_id=3,
        )
        self.assertEqual(owner["slurm_job_id"], "12345_7")
        self.assertEqual(owner["run_root"], str(self.run_root.resolve()))
        self.assertEqual(owner["persistent_epoch_root"], str(self.epoch_root.resolve()))
        self.assertEqual(owner["scratch_root"], str(scratch_root))
        self.assertEqual(
            json.loads((scratch_root / run_epoch_pipeline.INIT_SCRATCH_OWNER).read_text()),
            owner,
        )
        sibling = scratch_root.parent / "epoch-04"
        sibling.mkdir(mode=0o700)
        (scratch_root / "init_data" / "template" / "scene").mkdir(parents=True)
        (scratch_root / "init_data" / "template" / "scene" / "x.npy").write_bytes(
            b"payload"
        )
        run_epoch_pipeline._cleanup_init_scratch(scratch_root, owner)
        self.assertFalse(scratch_root.exists())
        self.assertTrue(sibling.is_dir())

    def test_cleanup_rejects_owner_mismatch_without_removing_anything(self):
        scratch_root, owner = run_epoch_pipeline._prepare_init_scratch(
            environment=self.environment,
            run_root=self.run_root,
            epoch_root=self.epoch_root,
            epoch_id=3,
        )
        (scratch_root / "sentinel").write_bytes(b"keep")
        wrong = dict(owner, epoch=4)
        with self.assertRaisesRegex(run_epoch_pipeline.PipelineError, "unowned"):
            run_epoch_pipeline._cleanup_init_scratch(scratch_root, wrong)
        self.assertEqual((scratch_root / "sentinel").read_bytes(), b"keep")

    def test_rejects_missing_job_id_network_fs_and_symlink_base(self):
        with self.subTest("missing-job"):
            with self.assertRaisesRegex(run_epoch_pipeline.PipelineError, "SLURM_JOB_ID"):
                run_epoch_pipeline._prepare_init_scratch(
                    environment={"SLURM_TMPDIR": str(self.scratch_base)},
                    run_root=self.run_root,
                    epoch_root=self.epoch_root,
                    epoch_id=3,
                )

        with self.subTest("network-filesystem"), mock.patch.object(
            run_epoch_pipeline,
            "_mount_filesystem_type",
            return_value=("nfs4", Path("/network")),
        ):
            with self.assertRaisesRegex(
                run_epoch_pipeline.PipelineError, "node-local block filesystem"
            ):
                run_epoch_pipeline._prepare_init_scratch(
                    environment=self.environment,
                    run_root=self.run_root,
                    epoch_root=self.epoch_root,
                    epoch_id=3,
                )

        # An overlay mount does not prove that its backing upperdir is local;
        # production therefore rejects it even though unit-test containers
        # commonly expose /tmp through overlayfs.
        with self.subTest("overlay-filesystem"), mock.patch.object(
            run_epoch_pipeline,
            "_mount_filesystem_type",
            return_value=("overlay", Path("/")),
        ):
            with self.assertRaisesRegex(
                run_epoch_pipeline.PipelineError, "node-local block filesystem"
            ):
                run_epoch_pipeline._prepare_init_scratch(
                    environment=self.environment,
                    run_root=self.run_root,
                    epoch_root=self.epoch_root,
                    epoch_id=3,
                )

        with self.subTest("symlink-base"):
            linked = self.root / "linked-local"
            linked.symlink_to(self.scratch_base, target_is_directory=True)
            with self.assertRaisesRegex(run_epoch_pipeline.PipelineError, "symlink"):
                run_epoch_pipeline._prepare_init_scratch(
                    environment={
                        "SLURM_JOB_ID": "12345",
                        "SLURM_TMPDIR": str(linked),
                    },
                    run_root=self.run_root,
                    epoch_root=self.epoch_root,
                    epoch_id=3,
                )

    def test_existing_owner_conflict_is_fail_closed(self):
        scratch_root, _owner = run_epoch_pipeline._prepare_init_scratch(
            environment=self.environment,
            run_root=self.run_root,
            epoch_root=self.epoch_root,
            epoch_id=3,
        )
        owner_path = scratch_root / run_epoch_pipeline.INIT_SCRATCH_OWNER
        payload = json.loads(owner_path.read_text())
        payload["persistent_epoch_root"] = str(self.root / "different")
        owner_path.write_text(json.dumps(payload) + "\n")
        with self.assertRaisesRegex(run_epoch_pipeline.PipelineError, "differs"):
            run_epoch_pipeline._prepare_init_scratch(
                environment=self.environment,
                run_root=self.run_root,
                epoch_root=self.epoch_root,
                epoch_id=3,
            )
        self.assertTrue(scratch_root.is_dir())

    def test_owned_reopen_cleans_only_strict_stage_temporaries(self):
        scratch_root, owner = run_epoch_pipeline._prepare_init_scratch(
            environment=self.environment,
            run_root=self.run_root,
            epoch_root=self.epoch_root,
            epoch_id=3,
        )
        init_tmp = (
            scratch_root
            / "init_data"
            / "template"
            / "scene"
            / ".record.npy.killed123.tmp"
        )
        marker_tmp = (
            scratch_root
            / "stage_markers"
            / "init"
            / ".template_00.json.killed123.tmp"
        )
        init_tmp.parent.mkdir(parents=True)
        marker_tmp.parent.mkdir(parents=True)
        init_tmp.write_bytes(b"partial-init")
        marker_tmp.write_bytes(b"partial-marker")
        reopened_root, reopened_owner = run_epoch_pipeline._prepare_init_scratch(
            environment=self.environment,
            run_root=self.run_root,
            epoch_root=self.epoch_root,
            epoch_id=3,
        )
        self.assertEqual((reopened_root, reopened_owner), (scratch_root, owner))
        self.assertFalse(init_tmp.exists())
        self.assertFalse(marker_tmp.exists())

    def test_probe_never_follows_an_intermediate_scratch_symlink(self):
        scratch_root, _owner = run_epoch_pipeline._prepare_init_scratch(
            environment=self.environment,
            run_root=self.run_root,
            epoch_root=self.epoch_root,
            epoch_id=3,
        )
        run_directory = scratch_root.parent
        relocated = run_directory.with_name(f"{run_directory.name}-relocated")
        run_directory.rename(relocated)
        run_directory.symlink_to(relocated, target_is_directory=True)
        sentinel = relocated / "epoch-03" / "sentinel"
        sentinel.write_bytes(b"keep")
        self.assertIsNone(
            run_epoch_pipeline._probe_owned_init_scratch(
                environment=self.environment,
                run_root=self.run_root,
                epoch_root=self.epoch_root,
                epoch_id=3,
            )
        )
        self.assertEqual(sentinel.read_bytes(), b"keep")

    def test_capacity_guard_rejects_low_bytes_or_inodes(self):
        enough = SimpleNamespace(
            f_bavail=run_epoch_pipeline.LOCAL_SCRATCH_MIN_FREE_BYTES // 4096,
            f_frsize=4096,
            f_favail=run_epoch_pipeline.LOCAL_SCRATCH_MIN_FREE_INODES,
        )
        with mock.patch.object(os, "statvfs", return_value=enough):
            run_epoch_pipeline._assert_local_scratch_headroom(
                self.scratch_base, stage="test"
            )

        low_bytes = SimpleNamespace(
            f_bavail=enough.f_bavail - 1,
            f_frsize=4096,
            f_favail=enough.f_favail,
        )
        with mock.patch.object(os, "statvfs", return_value=low_bytes):
            with self.assertRaisesRegex(run_epoch_pipeline.PipelineError, "GiB free"):
                run_epoch_pipeline._assert_local_scratch_headroom(
                    self.scratch_base, stage="grasp"
                )

        low_inodes = SimpleNamespace(
            f_bavail=enough.f_bavail,
            f_frsize=4096,
            f_favail=enough.f_favail - 1,
        )
        with mock.patch.object(os, "statvfs", return_value=low_inodes):
            with self.assertRaisesRegex(run_epoch_pipeline.PipelineError, "free inodes"):
                run_epoch_pipeline._assert_local_scratch_headroom(
                    self.scratch_base, stage="eval"
                )

    def test_epoch_and_admm_contract_is_unchanged(self):
        self.assertEqual(run_epoch_pipeline.TOTAL_EPOCHS, 10)
        args = run_epoch_pipeline.parse_args(
            [
                "--run-root",
                str(self.run_root),
                "--n-cfg",
                "1",
                "--gpus",
                "0",
            ]
        )
        command = run_epoch_pipeline._grasp_command(
            "/bin/true",
            epoch_root=self.epoch_root,
            wave_grasp_dir=self.epoch_root / "grasp_data" / "wave_000000",
            wave_debug_dir=self.epoch_root / "debug" / "wave_000000",
            args=args,
            packed_input_manifest=self.epoch_root
            / "packed_init_data"
            / "manifest.json",
        )
        self.assertIn("op.grasp.step=100", command)


if __name__ == "__main__":
    unittest.main()
