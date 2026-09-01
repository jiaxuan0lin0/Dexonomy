import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tools import run_epoch_pipeline
from tools import run_epoch_pipeline_family_shard as legacy_shard
from tools import run_epoch_pipeline_family_shard_v4 as shard_v4


class EpochPipelineFamilyV4Test(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base = Path(self.temp_dir.name)
        self.repo = Path(run_epoch_pipeline.__file__).resolve().parents[1]
        self.templates = self.base / "templates"
        self.templates.mkdir()
        for prefix in range(1, 34):
            (self.templates / f"{prefix}_Family_{prefix:02d}.npy").write_bytes(
                f"immutable-{prefix}".encode("ascii")
            )
        self.hashes = run_epoch_pipeline._template_hashes(self.templates)
        self.run_root = self.base / "campaign" / "families" / "00_1_Family_01"
        self.campaign = self.base / "campaign"
        self.run_root.mkdir(parents=True)
        self.bootstrap = {
            "kind": "dexonomy_snapshot_epoch0_bootstrap_v1",
            "source_family_root": str(self.base / "old" / "00_1_Family_01"),
            "source_family": "1_Family_01",
            "source_pipeline_marker_sha256": "1" * 64,
            "source_epoch_checkpoint_sha256": "2" * 64,
            "source_snapshot_manifest_sha256": "3" * 64,
            "source_template_count": 7,
        }
        self.runner_marker = {
            "version": 5,
            "pipeline_signature": (
                "dexonomy_epoch_pipeline_v5:barrier_all_gpus:catalog_v1:"
                "sharpa_exact_scene_local_mps_v1"
            ),
            "epochs": 10,
            "admm_steps": 100,
            "template_update_mode": "hybrid",
            "template_feedback": "append_only_exact_catalog_v1",
            "bootstrap_epoch0": self.bootstrap,
            "execution": {
                "grasp_mps": True,
                "stage_mode": "barrier_all_gpus",
                "grasp_profile": "sharpa_exact_scene_local_mps_v1",
            },
            "initialization": {
                "deterministic_catalog": True,
                "deterministic_seed": 12,
            },
        }
        run_epoch_pipeline._atomic_json(
            self.run_root / ".epoch-pipeline.json", self.runner_marker
        )
        run_epoch_pipeline._atomic_json(
            self.run_root / "original-template-sha256.json", self.hashes
        )
        run_epoch_pipeline._atomic_json(
            self.run_root / "bootstrap/source-epoch0-content-verified.json",
            {
                "kind": "dexonomy_snapshot_epoch0_content_verification_v1",
                "source": self.bootstrap,
            },
        )
        self.checkpoint = {
            "status": "completed",
            "epoch": 0,
            "admm_steps": 100,
            "stage_mode": "barrier_all_gpus",
            "template_update_mode": "hybrid",
            "template_feedback": "append_only_exact_catalog_v1",
            "published_catalog": "template_catalog/catalogs/epoch-000000.json",
            "published_catalog_id": "catalog-id",
            "published_catalog_sha256": "catalog-sha",
            "published_templates_delta": 7,
            "published_templates_total": 7,
            "counts": {"published_templates_total": 7},
            "migration": self.bootstrap,
        }
        run_epoch_pipeline._atomic_json(
            self.run_root / "epochs/epoch_00/checkpoint.json", self.checkpoint
        )
        run_epoch_pipeline._atomic_json(
            self.run_root / "template_catalog/catalogs/epoch-000000.json", {}
        )
        (self.run_root / "template_catalog/bundles/epoch-000000").mkdir(
            parents=True
        )
        self.args = SimpleNamespace(
            repo=str(self.repo), resume=True, init_gpus=(0,)
        )
        self.catalog_summary = {
            "catalog_id": "catalog-id",
            "sha256": "catalog-sha",
            "delta_record_count": 7,
            "total_record_count": 7,
        }

    def tearDown(self):
        self.temp_dir.cleanup()

    def _prepare(self):
        with (
            mock.patch.object(
                shard_v4.epoch_runner,
                "_prepare_run",
                return_value=(
                    self.repo,
                    self.run_root,
                    self.templates,
                    self.hashes,
                    [Path(name).stem for name in sorted(self.hashes)],
                ),
            ),
            mock.patch.object(
                shard_v4.epoch_runner,
                "_validate_catalog",
                return_value=self.catalog_summary,
            ),
        ):
            return shard_v4.prepare_family_shard(
                self.args,
                selected_ids=(0,),
                campaign_root_raw=str(self.campaign),
            )

    def test_missing_manifest_recovery_is_create_only_and_idempotent(self):
        checkpoint_before = (
            self.run_root / "epochs/epoch_00/checkpoint.json"
        ).read_bytes()
        catalog_before = (
            self.run_root / "template_catalog/catalogs/epoch-000000.json"
        ).read_bytes()

        run_root, records = self._prepare()
        manifest = run_root / legacy_shard.SHARD_MANIFEST
        claim = self.campaign / ".whole-family-claims/family_00.json"
        self.assertTrue(manifest.is_file())
        self.assertTrue(claim.is_file())
        manifest_before = manifest.read_bytes()
        claim_before = claim.read_bytes()
        selected_index = int(
            next(record for record in records if record["selected"])["internal_index"]
        )
        for epoch_id in range(run_epoch_pipeline.TOTAL_EPOCHS):
            marker_dir = (
                run_root
                / "epochs"
                / f"epoch_{epoch_id:02d}"
                / "stage_markers/init"
            )
            self.assertEqual(len(list(marker_dir.glob("*.json"))), 32)
            self.assertFalse(
                (marker_dir / f"template_{selected_index:02d}.json").exists()
            )

        self._prepare()
        self.assertEqual(manifest.read_bytes(), manifest_before)
        self.assertEqual(claim.read_bytes(), claim_before)
        self.assertEqual(
            (self.run_root / "epochs/epoch_00/checkpoint.json").read_bytes(),
            checkpoint_before,
        )
        self.assertEqual(
            (
                self.run_root
                / "template_catalog/catalogs/epoch-000000.json"
            ).read_bytes(),
            catalog_before,
        )

    def test_known_old_runner_storage_upgrade_is_strict_and_manifest_is_immutable(self):
        records = legacy_shard._family_records(self.hashes, (0,))
        requested = legacy_shard._manifest_payload(
            run_root=self.run_root,
            template_dir=self.templates,
            selected_ids=(0,),
            family_records=records,
            runner_marker=self.runner_marker,
            campaign_root=self.campaign,
            runner_path=Path(run_epoch_pipeline.__file__).resolve(),
        )
        existing = copy.deepcopy(requested)
        existing["frozen_runner"]["sha256"] = next(
            iter(shard_v4.PACKED_STORAGE_PREDECESSOR_RUNNER_SHA256)
        )
        manifest = self.run_root / legacy_shard.SHARD_MANIFEST
        run_epoch_pipeline._atomic_json_create_equal(manifest, existing)
        before = (manifest.stat().st_ino, manifest.read_bytes())
        self._prepare()
        self.assertEqual(before, (manifest.stat().st_ino, manifest.read_bytes()))

        self.assertTrue(
            shard_v4._storage_upgrade_manifest_compatible(existing, requested)
        )
        structural_mutations = {
            "unknown-sha": lambda value: value["frozen_runner"].__setitem__(
                "sha256", "f" * 64
            ),
            "other-field": lambda value: value.__setitem__(
                "selection", "0-1"
            ),
        }
        for label, mutate in structural_mutations.items():
            with self.subTest(label=label):
                changed = copy.deepcopy(existing)
                mutate(changed)
                self.assertFalse(
                    shard_v4._storage_upgrade_manifest_compatible(
                        changed, requested
                    )
                )

        semantic_mutations = {
            "signature": lambda value: value["runner_parameters"].__setitem__(
                "pipeline_signature", "different"
            ),
            "epochs": lambda value: value["runner_parameters"].__setitem__(
                "epochs", 9
            ),
            "admm-iterations": lambda value: value[
                "runner_parameters"
            ].__setitem__("admm_steps", 99),
            "profile": lambda value: value["runner_parameters"][
                "execution"
            ].__setitem__("grasp_profile", "different"),
        }
        for label, mutate in semantic_mutations.items():
            with self.subTest(label=label):
                changed_existing = copy.deepcopy(existing)
                changed_requested = copy.deepcopy(requested)
                mutate(changed_existing)
                mutate(changed_requested)
                self.assertFalse(
                    shard_v4._storage_upgrade_manifest_compatible(
                        changed_existing, changed_requested
                    )
                )

    def test_recovery_rejects_later_epoch_evidence_before_publishing(self):
        run_epoch_pipeline._atomic_json(
            self.run_root / "epochs/epoch_01/checkpoint.json",
            {"status": "running"},
        )
        with self.assertRaisesRegex(
            legacy_shard.FamilyShardError, "evidence of Epoch 1"
        ):
            self._prepare()
        self.assertFalse((self.run_root / legacy_shard.SHARD_MANIFEST).exists())
        self.assertFalse(
            (self.campaign / ".whole-family-claims/family_00.json").exists()
        )

    def test_recovery_rejects_catalog_identity_mismatch_before_publishing(self):
        self.catalog_summary["sha256"] = "different"
        with self.assertRaisesRegex(
            legacy_shard.FamilyShardError, "checkpoint/catalog identity differs"
        ):
            self._prepare()
        self.assertFalse((self.run_root / legacy_shard.SHARD_MANIFEST).exists())

    def test_grasp_command_replaces_only_the_mps_wrapper(self):
        args = run_epoch_pipeline.parse_args(
            [
                "--run-root",
                str(self.base / "unused"),
                "--n-cfg",
                "0",
                "--gpus",
                "0",
                "--stage-mode",
                "barrier_all_gpus",
                "--repo",
                str(self.repo),
                "--template-dir",
                str(self.templates),
                "--dexrun",
                "/bin/true",
            ]
        )
        command = shard_v4._grasp_command_v4(
            "/bin/true",
            epoch_root=self.base / "epoch",
            wave_grasp_dir=self.base / "grasp",
            wave_debug_dir=self.base / "debug",
            args=args,
            stage_gpus=(0,),
        )
        self.assertEqual(
            Path(command[0]), self.repo / "tools/run_with_cuda_mps_v4.sh"
        )
        frozen = shard_v4._FROZEN_GRASP_COMMAND(
            "/bin/true",
            epoch_root=self.base / "epoch",
            wave_grasp_dir=self.base / "grasp",
            wave_debug_dir=self.base / "debug",
            args=args,
            stage_gpus=(0,),
        )
        self.assertEqual(command[1:], frozen[1:])

    def test_mps_wrapper_starts_on_physical_id_then_runs_client_on_zero(self):
        fake_bin = self.base / "fake-bin"
        fake_bin.mkdir()
        fake_log = self.base / "mps-control.log"
        fake_control = fake_bin / "nvidia-cuda-mps-control"
        fake_control.write_text(
            "#!/bin/sh\n"
            "printf '%s|%s|%s\\n' \"$*\" \"${CUDA_VISIBLE_DEVICES:-}\" "
            "\"${GPU_DEVICE_ORDINAL:-}\" >> \"$MPS_FAKE_LOG\"\n",
            encoding="utf-8",
        )
        fake_control.chmod(0o755)
        environment = os.environ.copy()
        environment.update(
            {
                "SLURM_JOB_ID": "v4-unit",
                "CUDA_VISIBLE_DEVICES": "7",
                "GPU_DEVICE_ORDINAL": "7",
                "MPS_FAKE_LOG": str(fake_log),
                "PATH": f"{fake_bin}:{environment['PATH']}",
            }
        )
        wrapper = self.repo / "tools/run_with_cuda_mps_v4.sh"
        result = subprocess.run(
            [
                str(wrapper),
                sys.executable,
                "-c",
                (
                    "import os; print(os.environ['CUDA_VISIBLE_DEVICES'] + '|' + "
                    "os.environ['GPU_DEVICE_ORDINAL'])"
                ),
            ],
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "0|0")
        control_calls = fake_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(control_calls[0], "-d|7|7")
        self.assertEqual(control_calls[-1], "|7|7")
        prefix = "CUDA MPS v4 logs: "
        log_line = next(
            line for line in result.stderr.splitlines() if line.startswith(prefix)
        )
        shutil.rmtree(Path(log_line.removeprefix(prefix)).parent)


if __name__ == "__main__":
    unittest.main()
