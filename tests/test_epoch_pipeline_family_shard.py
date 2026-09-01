import argparse
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from tools import run_epoch_pipeline
from tools import run_epoch_pipeline_family_shard as family_shard


class EpochPipelineFamilyShardTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.repo = Path(run_epoch_pipeline.__file__).resolve().parents[1]
        self.templates = self.root / "templates"
        self.templates.mkdir()
        self.original_bytes = {}
        for prefix in range(1, 34):
            name = {
                1: "1_Large_Diameter",
                2: "2_Small_Diameter",
                3: "3_Medium_Wrap",
                4: "4_Adducted_Thumb",
                5: "5_Light_Tool",
                6: "6_Prismatic_4_Finger",
                33: "33_Inferior_Pincer",
            }.get(prefix, f"{prefix}_Family_{prefix:02d}")
            path = self.templates / f"{name}.npy"
            payload = f"immutable-{prefix}".encode("ascii")
            path.write_bytes(payload)
            self.original_bytes[path.name] = payload

    def tearDown(self):
        self.temp_dir.cleanup()

    def _args(self, run_name="shard", *, resume=False):
        argv = [
            "--run-root",
            str(self.root / run_name),
            "--n-cfg",
            "0",
            "--gpus",
            "2,4",
            "--stage-mode",
            "barrier_all_gpus",
            "--repo",
            str(self.repo),
            "--template-dir",
            str(self.templates),
            "--dexrun",
            "/bin/true",
        ]
        if resume:
            argv.append("--resume")
        return run_epoch_pipeline.parse_args(argv)

    def test_parser_accepts_incremental_ranges_and_rejects_overlap(self):
        self.assertEqual(
            family_shard.parse_family_ids("0-3,8,12-16"),
            (0, 1, 2, 3, 8, 12, 13, 14, 15, 16),
        )
        self.assertEqual(family_shard.parse_family_ids("0-10"), tuple(range(11)))
        with self.assertRaisesRegex(argparse.ArgumentTypeError, "duplicate"):
            family_shard.parse_family_ids("1-3,3")
        with self.assertRaisesRegex(argparse.ArgumentTypeError, "outside"):
            family_shard.parse_family_ids("33")

    def test_numeric_ids_keep_frozen_internal_indices_and_skip_only_unselected(self):
        args = self._args()
        run_root, records = family_shard.prepare_family_shard(
            args,
            selected_ids=(1, 2, 3, 4, 5),
            campaign_root_raw=None,
        )
        manifest = json.loads((run_root / family_shard.SHARD_MANIFEST).read_text())
        self.assertEqual(manifest["selection"], "1-5")
        self.assertEqual(manifest["families"][0]["name"], "1_Large_Diameter")
        self.assertEqual(manifest["families"][0]["internal_index"], 10)
        self.assertEqual(manifest["families"][1]["name"], "2_Small_Diameter")
        self.assertEqual(manifest["families"][1]["internal_index"], 21)
        self.assertEqual(manifest["families"][32]["name"], "33_Inferior_Pincer")
        self.assertEqual(manifest["families"][32]["internal_index"], 25)
        self.assertEqual(
            manifest["frozen_runner"]["sha256"],
            run_epoch_pipeline._sha256(Path(run_epoch_pipeline.__file__).resolve()),
        )

        selected_internal = {
            int(record["internal_index"])
            for record in records
            if bool(record["selected"])
        }
        self.assertEqual(selected_internal, {21, 26, 27, 28, 29})
        for epoch in range(10):
            marker_dir = (
                run_root / "epochs" / f"epoch_{epoch:02d}" / "stage_markers" / "init"
            )
            self.assertEqual(len(list(marker_dir.glob("*.json"))), 28)
            for internal_index in selected_internal:
                self.assertFalse(
                    (marker_dir / f"template_{internal_index:02d}.json").exists()
                )
        excluded = json.loads(
            (
                run_root
                / "epochs/epoch_00/stage_markers/init/template_10.json"
            ).read_text()
        )
        self.assertEqual(excluded["kind"], family_shard.SYNTHETIC_MARKER_KIND)
        self.assertEqual(excluded["family_ordinal"], 0)
        self.assertEqual(excluded["gpu"], 2)

        names = [Path(name).stem for name in sorted(run_epoch_pipeline._template_hashes(self.templates))]
        calls = []

        def capture(command, **_kwargs):
            calls.append(
                (
                    next(item.split("=", 1)[1] for item in command if item.startswith("tmpl_name=")),
                    next(item.split("=", 1)[1] for item in command if item.startswith("init_gpu=")),
                )
            )

        with mock.patch.object(run_epoch_pipeline, "_run_stage", side_effect=capture):
            run_epoch_pipeline._run_init_epoch(
                args=args,
                dexrun="/bin/true",
                repo=self.repo,
                epoch_root=run_root / "epochs/epoch_00",
                new_tmpl_dir=run_root / "published_new_tmpl",
                template_names=names,
                epoch_id=0,
                environment={},
                stop_event=threading.Event(),
                stage_gpus=args.gpus,
            )
        self.assertEqual(
            {name for name, _ in calls},
            {
                "2_Small_Diameter",
                "3_Medium_Wrap",
                "4_Adducted_Thumb",
                "5_Light_Tool",
                "6_Prismatic_4_Finger",
            },
        )
        expected_gpus = {
            names[index]: f"[{args.gpus[index % len(args.gpus)]}]"
            for index in selected_internal
        }
        self.assertEqual(dict(calls), expected_gpus)
        family_shard.prepare_family_shard(
            self._args(resume=True),
            selected_ids=(1, 2, 3, 4, 5),
            campaign_root_raw=None,
        )
        self.assertEqual(
            {path.name: path.read_bytes() for path in self.templates.glob("*.npy")},
            self.original_bytes,
        )

    def test_resume_rejects_selection_change_and_selected_synthetic_marker(self):
        run_root, records = family_shard.prepare_family_shard(
            self._args(), selected_ids=(1, 2), campaign_root_raw=None
        )
        with self.assertRaisesRegex(family_shard.FamilyShardError, "do not match"):
            family_shard.prepare_family_shard(
                self._args(resume=True), selected_ids=(1, 2, 3), campaign_root_raw=None
            )

        selected = next(record for record in records if record["ordinal"] == 1)
        internal_index = int(selected["internal_index"])
        marker = run_root / f"epochs/epoch_00/stage_markers/init/template_{internal_index:02d}.json"
        run_epoch_pipeline._atomic_json(
            marker,
            family_shard._synthetic_payload(
                epoch_id=0,
                record=selected,
                gpu=self._args(resume=True).init_gpus[
                    internal_index % len(self._args(resume=True).init_gpus)
                ],
                manifest_sha256=run_epoch_pipeline._sha256(
                    run_root / family_shard.SHARD_MANIFEST
                ),
            ),
        )
        with self.assertRaisesRegex(
            family_shard.FamilyShardError, "selected family has a synthetic"
        ):
            family_shard.prepare_family_shard(
                self._args(resume=True), selected_ids=(1, 2), campaign_root_raw=None
            )

    def test_imported_epoch0_never_suppresses_a_different_selected_family(self):
        hashes = run_epoch_pipeline._template_hashes(self.templates)
        records = family_shard._family_records(hashes, (0, 1))
        run_root = self.root / "import-guard"
        run_epoch_pipeline._atomic_json(
            run_root / "epochs/epoch_00/checkpoint.json",
            {
                "status": "completed",
                "epoch": 0,
                "migration": {
                    "kind": "dexonomy_snapshot_epoch0_bootstrap_v1",
                    "source_family": "1_Large_Diameter",
                },
            },
        )
        with self.assertRaisesRegex(
            family_shard.FamilyShardError,
            "does not match selected family",
        ):
            family_shard._install_and_validate_synthetic_markers(
                run_root=run_root,
                family_records=records,
                init_gpus=(0, 1),
                manifest_sha256="0" * 64,
            )

    def test_completed_scratch_only_epoch_uses_durable_pack_not_real_marker(self):
        hashes = run_epoch_pipeline._template_hashes(self.templates)
        records = family_shard._family_records(hashes, (0,))
        selected = next(record for record in records if record["selected"])
        run_root = self.root / "durable-complete"
        epoch_root = run_root / "epochs" / "epoch_00"
        init_record = (
            epoch_root
            / "init_data"
            / str(selected["name"])
            / "scene"
            / "record.npy"
        )
        init_record.parent.mkdir(parents=True)
        init_record.write_bytes(b"exact-init-record")
        run_epoch_pipeline._atomic_json(
            run_root / ".epoch-pipeline.json",
            {
                "version": run_epoch_pipeline.MARKER_VERSION,
                "template_dir": str(self.templates.resolve()),
            },
        )
        packed_manifest = run_epoch_pipeline._build_epoch_packed_init_dataset(
            epoch_root=epoch_root,
            run_root=run_root,
            template_dir=self.templates,
        )
        dataset = run_epoch_pipeline.ExactNpyDataset(packed_manifest)
        summary_path = run_epoch_pipeline._storage_summary_path(epoch_root)
        run_epoch_pipeline._atomic_json(
            summary_path,
            {
                "packed_init": {
                    "path": packed_manifest.relative_to(epoch_root).as_posix(),
                    "sha256": run_epoch_pipeline._sha256(packed_manifest),
                    "dataset_id": dataset.dataset["dataset_id"],
                    "bundle_count": dataset.dataset["bundle_count"],
                    "record_count": dataset.record_count,
                },
                "counts": {"init": dataset.record_count},
            },
        )
        run_epoch_pipeline._atomic_json(
            epoch_root / "checkpoint.json",
            {
                "status": "completed",
                "epoch": 0,
                "admm_steps": 100,
                "stage_mode": "barrier_all_gpus",
                "counts": {"init": dataset.record_count},
                "epoch_storage_summary": summary_path.relative_to(run_root).as_posix(),
                "epoch_storage_summary_sha256": run_epoch_pipeline._sha256(
                    summary_path
                ),
            },
        )
        family_shard._install_and_validate_synthetic_markers(
            run_root=run_root,
            family_records=records,
            init_gpus=(0, 1),
            manifest_sha256="1" * 64,
        )
        selected_index = int(selected["internal_index"])
        self.assertFalse(
            (
                epoch_root
                / "stage_markers"
                / "init"
                / f"template_{selected_index:02d}.json"
            ).exists()
        )
        self.assertEqual(
            len(list((epoch_root / "stage_markers" / "init").glob("*.json"))),
            32,
        )

        checkpoint = json.loads((epoch_root / "checkpoint.json").read_text())
        checkpoint["epoch_storage_summary_sha256"] = "0" * 64
        run_epoch_pipeline._atomic_json(epoch_root / "checkpoint.json", checkpoint)
        with self.assertRaisesRegex(
            family_shard.FamilyShardError, "summary SHA"
        ):
            family_shard._install_and_validate_synthetic_markers(
                run_root=run_root,
                family_records=records,
                init_gpus=(0, 1),
                manifest_sha256="1" * 64,
            )


if __name__ == "__main__":
    unittest.main()
