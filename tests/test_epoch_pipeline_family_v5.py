import copy
import hashlib
import json
from pathlib import Path
import unittest
from unittest import mock

from tools import run_epoch_pipeline
from tools import run_epoch_pipeline_family_shard_v4 as shard_v4
from tools import run_epoch_pipeline_family_shard_v5 as shard_v5


class EpochPipelineFamilyV5Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo = Path(run_epoch_pipeline.__file__).resolve().parents[1]
        cls.campaign = (
            cls.repo
            / "output/production/sharpa_dgn_full_e10_catalog_v3_onegpu"
        )

    def test_exact_old_to_current_runner_sha_edge_is_fixed(self):
        self.assertEqual(
            shard_v5.PACKED_STORAGE_PREDECESSOR_RUNNER_SHA256,
            {
                "be7ac8c0fe2835bbac6c990baaa8e409d2825317bd02e958f95c23ac048299d6",
                "84717825669a2d1e78d64a333bf173d770dc3c15db43c028275b9e767353a7d7",
            },
        )
        self.assertEqual(
            shard_v5.PACKED_STORAGE_REQUESTED_RUNNER_SHA256,
            {"40d63552c75b80cb44208a225eea357c4c3101851fced9bb61e0d3adff7cdf10"},
        )
        actual = hashlib.sha256(Path(run_epoch_pipeline.__file__).read_bytes()).hexdigest()
        self.assertEqual(actual, shard_v5.CURRENT_PACKED_RUNNER_SHA256)

    def test_every_existing_v4_manifest_accepts_only_current_runner(self):
        manifests = sorted((self.campaign / "families").glob("*/.whole-family-shard.json"))
        self.assertEqual(len(manifests), 33)
        for path in manifests:
            with self.subTest(path=path):
                before = (path.stat().st_ino, path.read_bytes())
                existing = json.loads(before[1])
                requested = copy.deepcopy(existing)
                requested["frozen_runner"]["sha256"] = (
                    shard_v5.CURRENT_PACKED_RUNNER_SHA256
                )
                self.assertTrue(
                    shard_v5._storage_upgrade_manifest_compatible(
                        existing, requested
                    )
                )
                self.assertEqual(before, (path.stat().st_ino, path.read_bytes()))

    def test_compatibility_rejects_every_other_sha_direction(self):
        path = next(
            iter(
                sorted(
                    (self.campaign / "families").glob(
                        "*/.whole-family-shard.json"
                    )
                )
            )
        )
        existing = json.loads(path.read_text(encoding="utf-8"))
        requested = copy.deepcopy(existing)
        requested["frozen_runner"]["sha256"] = (
            shard_v5.CURRENT_PACKED_RUNNER_SHA256
        )
        mutations = {
            "unknown-old": lambda left, _right: left["frozen_runner"].__setitem__(
                "sha256", "f" * 64
            ),
            "current-to-current": lambda left, _right: left[
                "frozen_runner"
            ].__setitem__("sha256", shard_v5.CURRENT_PACKED_RUNNER_SHA256),
            "old-to-unknown": lambda _left, right: right[
                "frozen_runner"
            ].__setitem__("sha256", "e" * 64),
            "old-to-old": lambda _left, right: right[
                "frozen_runner"
            ].__setitem__("sha256", shard_v5.PRE_PACKED_RUNNER_SHA256),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label):
                left = copy.deepcopy(existing)
                right = copy.deepcopy(requested)
                mutate(left, right)
                self.assertFalse(
                    shard_v5._storage_upgrade_manifest_compatible(left, right)
                )

    def test_v4_structural_and_scientific_equality_gates_remain_required(self):
        path = next(
            iter(
                sorted(
                    (self.campaign / "families").glob(
                        "*/.whole-family-shard.json"
                    )
                )
            )
        )
        existing = json.loads(path.read_text(encoding="utf-8"))
        requested = copy.deepcopy(existing)
        requested["frozen_runner"]["sha256"] = (
            shard_v5.CURRENT_PACKED_RUNNER_SHA256
        )
        mutations = {
            "selection": lambda value: value.__setitem__("selection", "0-1"),
            "epochs": lambda value: value["runner_parameters"].__setitem__(
                "epochs", 9
            ),
            "admm": lambda value: value["runner_parameters"].__setitem__(
                "admm_steps", 99
            ),
            "profile": lambda value: value["runner_parameters"][
                "execution"
            ].__setitem__("grasp_profile", "different"),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label):
                changed = copy.deepcopy(requested)
                mutate(changed)
                self.assertFalse(
                    shard_v5._storage_upgrade_manifest_compatible(
                        existing, changed
                    )
                )

    def test_prepare_installs_strict_predicate_only_for_v4_call(self):
        sentinel = (Path("/tmp/run"), [])

        def observe(*_args, **_kwargs):
            self.assertIs(
                shard_v4._storage_upgrade_manifest_compatible,
                shard_v5._storage_upgrade_manifest_compatible,
            )
            return sentinel

        original = shard_v4._storage_upgrade_manifest_compatible
        with mock.patch.object(shard_v4, "prepare_family_shard", side_effect=observe):
            result = shard_v5.prepare_family_shard(
                object(), selected_ids=(0,), campaign_root_raw="/tmp/campaign"
            )
        self.assertEqual(result, sentinel)
        self.assertIs(shard_v4._storage_upgrade_manifest_compatible, original)

    def test_prepare_restores_v4_predicate_after_failure(self):
        original = shard_v4._storage_upgrade_manifest_compatible
        with mock.patch.object(
            shard_v4, "prepare_family_shard", side_effect=RuntimeError("synthetic")
        ):
            with self.assertRaisesRegex(RuntimeError, "synthetic"):
                shard_v5.prepare_family_shard(
                    object(), selected_ids=(0,), campaign_root_raw=None
                )
        self.assertIs(shard_v4._storage_upgrade_manifest_compatible, original)

    def test_v5_grasp_command_retains_exact_v4_science_command(self):
        wrapper = self.repo / "tools/run_with_cuda_mps_v4.sh"
        expected = [str(wrapper), "dexrun"]
        with mock.patch.object(
            shard_v4,
            "_grasp_command_v4",
            return_value=expected,
        ) as command:
            self.assertEqual(
                shard_v5._grasp_command_v5("dexrun", marker="value"),
                expected,
            )
        command.assert_called_once_with("dexrun", marker="value")
        self.assertEqual(
            hashlib.sha256(wrapper.read_bytes()).hexdigest(),
            shard_v5.EXPECTED_MPS_WRAPPER_SHA256,
        )

    def test_v5_grasp_command_rejects_late_mps_wrapper_drift(self):
        wrapper = self.repo / "tools/run_with_cuda_mps_v4.sh"
        with mock.patch.object(
            shard_v4,
            "_grasp_command_v4",
            return_value=[str(wrapper), "dexrun"],
        ), mock.patch.object(
            shard_v5,
            "EXPECTED_MPS_WRAPPER_SHA256",
            "0" * 64,
        ):
            with self.assertRaisesRegex(
                shard_v5.FamilyShardError,
                "MPS wrapper SHA changed",
            ):
                shard_v5._grasp_command_v5("dexrun")

    def test_v5_stage_rechecks_exact_dexrun_before_every_exec(self):
        dexrun = str(shard_v5.EXPECTED_DEXRUN_PATH)
        commands = (
            [dexrun, "op=init"],
            [
                str(self.repo / "tools/run_with_cuda_mps_v4.sh"),
                dexrun,
                "op=grasp_admm",
            ],
            [dexrun, "op=eval"],
        )
        for command in commands:
            with self.subTest(command=command), mock.patch.object(
                shard_v5,
                "_FROZEN_RUN_STAGE",
                return_value={"ok": True},
            ) as run:
                self.assertEqual(
                    shard_v5._run_stage_v5(command, label="stage"),
                    {"ok": True},
                )
                run.assert_called_once_with(command, label="stage")

    def test_v5_stage_rejects_late_dexrun_drift(self):
        command = [str(shard_v5.EXPECTED_DEXRUN_PATH), "op=eval"]
        with mock.patch.object(
            shard_v5,
            "EXPECTED_DEXRUN_SHA256",
            "0" * 64,
        ), mock.patch.object(shard_v5, "_FROZEN_RUN_STAGE") as run:
            with self.assertRaisesRegex(
                shard_v5.FamilyShardError,
                "dexrun SHA changed",
            ):
                shard_v5._run_stage_v5(command)
        run.assert_not_called()

    def test_v5_module_path_and_user_facing_name_are_v5(self):
        self.assertEqual(
            Path(shard_v5.__file__).name,
            "run_epoch_pipeline_family_shard_v5.py",
        )
        source = Path(shard_v5.__file__).read_text(encoding="utf-8")
        self.assertIn("Prepared v5 whole-family shard", source)
        self.assertNotIn("Prepared v4 whole-family shard", source)


if __name__ == "__main__":
    unittest.main()
