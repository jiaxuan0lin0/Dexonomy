import hashlib
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dexonomy.util.template_catalog import TemplateCatalogReader
from tools.production import run_epoch_pipeline


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


class EpochPipelineCatalogBootstrapTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.repo = Path(self.temporary.name) / "repo"
        (self.repo / "dexonomy").mkdir(parents=True)
        (self.repo / "dexonomy" / "main.py").write_text(
            "# CPU-only bootstrap fixture\n", encoding="utf-8"
        )

        tools = self.repo / "tools" / "production"
        tools.mkdir(parents=True)
        self.mps_wrapper = tools / "run_with_cuda_mps.sh"
        self.mps_wrapper.write_text("#!/bin/sh\nexec \"$@\"\n", encoding="utf-8")
        self.mps_wrapper.chmod(0o755)

        binaries = self.repo / "bin"
        binaries.mkdir()
        self.dexrun = binaries / "dexrun"
        self.dexrun.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        self.dexrun.chmod(0o755)

        self.templates = self.repo / "templates"
        self.templates.mkdir()
        for index in range(run_epoch_pipeline.EXPECTED_TEMPLATE_COUNT):
            np.save(
                self.templates / f"template_{index:02d}.npy",
                {"original": np.asarray([index], dtype=np.int16)},
            )

        self.source = self.repo / "old-family"
        self.run_root = self.repo / "new-family"
        bootstrap_args = self._args(self.run_root)
        self.expected_records = self._make_completed_source(
            self.source, bootstrap_args
        )

    def tearDown(self):
        self.temporary.cleanup()

    def _args(
        self,
        run_root: Path,
        *,
        source: Path | None = None,
        resume: bool = False,
    ):
        values = [
            "--run-root",
            str(run_root),
            "--n-cfg",
            "0",
            "--gpus",
            "0,1",
            "--stage-mode",
            "barrier_all_gpus",
            "--repo",
            str(self.repo),
            "--template-dir",
            "templates",
            "--dexrun",
            str(self.dexrun),
            "--bootstrap-epoch0-family-root",
            str(self.source if source is None else source),
        ]
        if resume:
            values.append("--resume")
        return run_epoch_pipeline.parse_args(values)

    def _make_completed_source(self, root: Path, args) -> dict[str, bytes]:
        original_hashes = run_epoch_pipeline._template_hashes(self.templates)
        _write_json(root / "original-template-sha256.json", original_hashes)
        _write_json(
            root / ".epoch-pipeline.json",
            {
                "version": 4,
                "epochs": run_epoch_pipeline.TOTAL_EPOCHS,
                "n_cfg": args.n_cfg,
                "admm_steps": 100,
                "template_update_mode": "hybrid",
                "template_feedback": "deterministic_epoch_snapshot_v1",
                "execution": {
                    "stage_mode": "barrier_all_gpus",
                    "grasp_profile": run_epoch_pipeline.PRODUCTION_GRASP_PROFILE,
                    "grasp_worker_pool_mode": "isolated_per_gpu",
                    "grasp_mps": True,
                },
                "grasp_overrides": run_epoch_pipeline._base_grasp_overrides(args),
            },
        )

        records: dict[str, bytes] = {}
        record_values = (
            ("1_Large_Diameter/scene-a/grasp-000.npy", 7),
            ("1_Large_Diameter/scene-a/grasp-001.npy", 11),
            ("1_Large_Diameter/scene-b/deep/grasp-002.npy", 19),
        )
        entries = {}
        snapshot = root / "template_snapshots" / "epoch_00"
        for relative, token in record_values:
            payload = root / "template_payload" / relative
            payload.parent.mkdir(parents=True, exist_ok=True)
            np.save(
                payload,
                {
                    "token": np.asarray([token], dtype=np.int64),
                    "grasp_qpos": np.arange(8, dtype=np.float32) + token,
                },
            )
            records[relative] = payload.read_bytes()
            entries[relative] = {"sha256": _sha256(payload), "payload": relative}

            link = snapshot / relative
            link.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(os.path.relpath(payload, link.parent), link)

        manifest_path = snapshot / "manifest.json"
        _write_json(
            manifest_path,
            {
                "version": run_epoch_pipeline.SNAPSHOT_VERSION,
                "through_epoch": 0,
                "previous": "baseline",
                "entries": entries,
            },
        )
        _write_json(
            root / "epochs" / "epoch_00" / "checkpoint.json",
            {
                "status": "completed",
                "epoch": 0,
                "completed_at": 1234.5,
                "counts": {
                    "published_templates_delta": len(records),
                    "published_templates_total": len(records),
                },
                "admm_steps": 100,
                "stage_mode": "barrier_all_gpus",
                "template_update_mode": "hybrid",
                "template_feedback": "deterministic_epoch_snapshot_v1",
                "published_manifest_sha256": _sha256(manifest_path),
            },
        )

        # This represents work from the interrupted next epoch.  It is a valid
        # NPY record on purpose: bootstrap correctness must come from the
        # completed Epoch-0 snapshot boundary, not from filtering bad files.
        partial = (
            root
            / "epochs"
            / "epoch_01"
            / "staged_new_tmpl"
            / "waves"
            / "wave_000000"
            / "1_Large_Diameter"
            / "PARTIAL_EPOCH1_ONLY.npy"
        )
        partial.parent.mkdir(parents=True, exist_ok=True)
        np.save(partial, {"partial_epoch": np.asarray([1], dtype=np.int8)})
        self.partial_raw = partial.read_bytes()
        _write_json(
            root / "epochs" / "epoch_01" / "checkpoint.json",
            {"status": "running", "epoch": 1},
        )
        return records

    @staticmethod
    def _tree_state(root: Path):
        state = []
        for path in (root, *sorted(root.rglob("*"))):
            metadata = path.lstat()
            if stat.S_ISREG(metadata.st_mode):
                payload = path.read_bytes()
            elif stat.S_ISLNK(metadata.st_mode):
                payload = os.readlink(path).encode("utf-8")
            else:
                payload = b""
            state.append(
                (
                    "." if path == root else path.relative_to(root).as_posix(),
                    stat.S_IFMT(metadata.st_mode),
                    stat.S_IMODE(metadata.st_mode),
                    metadata.st_ino,
                    metadata.st_size,
                    metadata.st_mtime_ns,
                    payload,
                )
            )
        return state

    @staticmethod
    def _immutable_file_state(paths):
        return {
            path.relative_to(path.parents[3]).as_posix(): (
                path.stat().st_ino,
                path.stat().st_size,
                path.stat().st_mtime_ns,
                path.read_bytes(),
            )
            for path in paths
        }

    def test_completed_epoch0_is_exactly_imported_and_resume_is_idempotent(self):
        source_before = self._tree_state(self.source)
        prepared = run_epoch_pipeline._prepare_run(self._args(self.run_root))
        self.assertEqual(prepared[1], self.run_root.resolve())
        self.assertEqual(self._tree_state(self.source), source_before)

        catalog_path = run_epoch_pipeline._catalog_path(self.run_root, 0)
        with TemplateCatalogReader(catalog_path) as reader:
            self.assertEqual(reader.epoch, 0)
            self.assertEqual(reader.record_count, len(self.expected_records))
            references = list(reader.iter_refs())
            self.assertEqual(
                [reference.logical_path for reference in references],
                sorted(self.expected_records),
            )
            for reference in references:
                self.assertEqual(
                    reader.read_raw(reference),
                    self.expected_records[reference.logical_path],
                )
            self.assertNotIn(
                "1_Large_Diameter/PARTIAL_EPOCH1_ONLY.npy",
                set(reader.iter_logical_paths()),
            )
            self.assertNotIn(
                self.partial_raw,
                [reader.read_raw(reference) for reference in references],
            )

        catalog_node = run_epoch_pipeline._read_json(catalog_path)
        self.assertEqual(catalog_node["delta_record_count"], len(self.expected_records))
        self.assertEqual(catalog_node["total_record_count"], len(self.expected_records))
        checkpoint = run_epoch_pipeline._read_json(
            self.run_root / "epochs" / "epoch_00" / "checkpoint.json"
        )
        self.assertEqual(checkpoint["status"], "completed")
        self.assertEqual(checkpoint["template_feedback"], "append_only_exact_catalog_v1")
        self.assertEqual(checkpoint["published_catalog_id"], catalog_node["catalog_id"])
        self.assertEqual(checkpoint["published_catalog_sha256"], _sha256(catalog_path))
        self.assertEqual(checkpoint["published_templates_delta"], len(self.expected_records))
        self.assertEqual(checkpoint["published_templates_total"], len(self.expected_records))
        self.assertEqual(
            checkpoint["migration"]["kind"],
            "dexonomy_snapshot_epoch0_bootstrap_v1",
        )
        self.assertEqual(
            checkpoint["migration"]["source_template_count"],
            len(self.expected_records),
        )

        # Importing a completed epoch creates only its catalog checkpoint.  It
        # must not forge per-template init markers for the selected family.
        self.assertEqual(
            list(
                (self.run_root / "epochs" / "epoch_00").glob(
                    "stage_markers/init/*.json"
                )
            ),
            [],
        )

        bundles = sorted(
            (self.run_root / "template_catalog" / "bundles").rglob("*.dxnp")
        )
        self.assertTrue(bundles)
        bundles_before_resume = self._immutable_file_state(bundles)
        destination_checkpoint_before = (
            self.run_root / "epochs" / "epoch_00" / "checkpoint.json"
        ).read_bytes()

        resumed = run_epoch_pipeline._prepare_run(
            self._args(self.run_root, resume=True)
        )
        self.assertEqual(resumed[1], self.run_root.resolve())
        self.assertEqual(self._tree_state(self.source), source_before)
        self.assertEqual(self._immutable_file_state(bundles), bundles_before_resume)
        self.assertEqual(
            (self.run_root / "epochs" / "epoch_00" / "checkpoint.json").read_bytes(),
            destination_checkpoint_before,
        )

    def test_unfinished_bootstrap_source_is_rejected_before_destination_creation(self):
        incomplete_source = self.repo / "unfinished-family"
        incomplete_run = self.repo / "rejected-destination"
        args = self._args(incomplete_run, source=incomplete_source)
        self._make_completed_source(incomplete_source, args)
        checkpoint_path = incomplete_source / "epochs" / "epoch_00" / "checkpoint.json"
        checkpoint = run_epoch_pipeline._read_json(checkpoint_path)
        checkpoint["status"] = "running"
        _write_json(checkpoint_path, checkpoint)

        source_before = self._tree_state(incomplete_source)
        with self.assertRaisesRegex(
            run_epoch_pipeline.PipelineError,
            "not a completed trusted checkpoint",
        ):
            run_epoch_pipeline._prepare_run(args)
        self.assertEqual(self._tree_state(incomplete_source), source_before)
        self.assertFalse(incomplete_run.exists())


if __name__ == "__main__":
    unittest.main()
