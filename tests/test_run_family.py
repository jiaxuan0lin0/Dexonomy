import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

from tools.production import run_epoch_pipeline as ep
from tools.production import run_family


TEMPLATE_NAMES = [
    "1_Large_Diameter", "2_Small_Diameter", "3_Medium_Wrap", "4_Adducted_Thumb",
    "5_Light_Tool", "6_Prismatic_4_Finger", "7_Prismatic_3_Finger", "8_Prismatic_2_Finger",
    "9_Palmar_Pinch", "10_Power_Disk", "11_Power_Sphere", "12_Precision_Disk",
    "13_Precision_Sphere", "14_Tripod", "15_Fixed_Hook", "16_Lateral",
    "17_Index_Finger_Extension", "18_Extensior_Type", "19_Distal", "20_Writing_Tripod",
    "21_Tripod_Variation", "22_Parallel_Extension", "23_Adduction_Grip", "24_Tip_Pinch",
    "25_Lateral_Tripod", "26_Sphere_4_Finger", "27_Quadpod", "28_Sphere_3_Finger",
    "29_Stick", "30_Palmar", "31_Ring", "32_Ventral", "33_Inferior_Pincer",
]
HASHES = {f"{name}.npy": f"{index:064x}" for index, name in enumerate(TEMPLATE_NAMES)}


def _args(**overrides):
    values = dict(
        gpus="all",
        cpus=None,
        init_procs_per_gpu=2,
        init_loader_workers=None,
        grasp_procs_per_gpu=None,
        eval_workers=None,
        scene_window=4096,
        grasp_gpu_mem_mb=None,
        no_mps=False,
    )
    values.update(overrides)
    return Namespace(**values)


class FamilyRecordTest(unittest.TestCase):
    def test_family_ids_follow_numeric_prefix(self):
        record = run_family.family_record(HASHES, 32)
        self.assertEqual(record["name"], "33_Inferior_Pincer")
        # Lexicographic file order puts 33_ at index 25 (10_..19_, 1_, 20_..29_, 2_, 30_..).
        self.assertEqual(record["internal_index"], 25)
        self.assertEqual(run_family.family_record(HASHES, 0)["name"], "1_Large_Diameter")


class IdentityTest(unittest.TestCase):
    def marker(self, **changes):
        marker = run_family.build_marker(
            n_cfg=0,
            repo=Path("/repo"),
            dexrun="/env/bin/dexrun",
            template_dir=Path("/repo/assets/hand/sharpa/init_tmpl"),
            plan=None,
        )
        marker.update(changes)
        return marker

    def test_legacy_one_gpu_marker_matches(self):
        legacy = self.marker(
            execution={"all_gpus": [0], "processes_per_grasp_gpu": 24, "init_workers": 28},
        )
        legacy["initialization"] = dict(
            legacy["initialization"],
            gpu_assignment="round_robin_template_index_v1",
        )
        self.assertEqual(
            run_family.identity_view(legacy), run_family.identity_view(self.marker())
        )

    def test_scientific_changes_are_rejected(self):
        base = run_family.identity_view(self.marker())
        self.assertNotEqual(run_family.identity_view(self.marker(n_cfg=100)), base)
        overrides = dict(self.marker()["grasp_overrides"], **{"op.grasp.substep": "5"})
        self.assertNotEqual(run_family.identity_view(self.marker(grasp_overrides=overrides)), base)
        seeded = self.marker()
        seeded["initialization"] = dict(seeded["initialization"], deterministic_seed=13)
        self.assertNotEqual(run_family.identity_view(seeded), base)

    def test_marker_keeps_the_production_grasp_profile(self):
        overrides = self.marker()["grasp_overrides"]
        self.assertEqual(overrides, {**ep.FIXED_GRASP_OVERRIDES, "op.grasp.mesh_cache_size": "32"})

    def test_default_hand_and_objects_leave_the_marker_unchanged(self):
        marker = self.marker()
        self.assertNotIn("hand", marker)
        self.assertNotIn("object_set", marker)
        self.assertEqual(ep.EVAL_CONFIG_ID, ep.eval_config_id("sharpa"))
        self.assertEqual(
            ep.eval_config_id("sharpa"),
            "".join(__import__("hashlib").sha256(
                b"DEXONOMY-EPOCH-EVAL-V1\0hand=sharpa\0skip_traj=true\0"
                b"tmpl_upd_mode=hybrid\0tmpl_max_evo=2\0").hexdigest()),
        )

    def test_hand_object_set_and_overrides_are_identity(self):
        rl = run_family.build_marker(
            n_cfg=0, repo=Path("/repo"), dexrun="/env/bin/dexrun",
            template_dir=Path("/repo/assets/hand/sharpa_rl/init_tmpl"), plan=None,
            hand="sharpa_rl", object_set="objaverse_5k",
            extra_grasp_overrides={"op.grasp.cdist": "0"},
        )
        self.assertEqual(rl["hand"], "sharpa_rl")
        self.assertEqual(rl["object_set"], "objaverse_5k")
        self.assertEqual(rl["grasp_overrides"]["op.grasp.cdist"], "0")
        base = run_family.identity_view(self.marker())
        for key in ("hand", "object_set"):
            changed = self.marker(**{key: rl[key]})
            self.assertNotEqual(run_family.identity_view(changed), base)

    def test_stage_commands_name_the_run_hand_and_objects(self):
        marker = run_family.build_marker(
            n_cfg=0, repo=Path("/repo"), dexrun="dexrun", template_dir=Path("/t"), plan=None,
            hand="sharpa_rl", object_set="objaverse_5k",
        )
        run = run_family.Run(
            repo=Path("/repo"), run_root=Path("/r"), template_dir=Path("/t"), template_hashes={},
            template_names=[], family={}, marker=marker, dexrun="dexrun", campaign_root=None,
        )
        init = run.stage_command(["dexrun", "op=init", "hand=sharpa", "op.object.n_cfg=0"])
        self.assertIn("hand=sharpa_rl", init)
        self.assertIn("op.object.cfg_path=/repo/assets/object/objaverse_5k/scene_cfg/**/floating/*.npy", init)
        evaluation = run.stage_command(["dexrun", "op=eval", "hand=sharpa"])
        self.assertEqual(evaluation, ["dexrun", "op=eval", "hand=sharpa_rl"])


class PlanTest(unittest.TestCase):
    def plan(self, visible, cpus=128, **overrides):
        with mock.patch.object(run_family, "_visible_gpus", return_value=visible), mock.patch.object(
            run_family, "_gpu_memory_mb", return_value=143771
        ):
            return run_family.make_plan(_args(cpus=cpus, **overrides))

    def test_four_gpus_128_cpus(self):
        plan = self.plan(["0", "1", "2", "3"])
        self.assertEqual(plan.logical_gpus, (0, 1, 2, 3))
        self.assertEqual(plan.grasp_procs_per_gpu, 30)
        self.assertEqual(plan.eval_workers, 42)
        self.assertEqual(plan.init_shards, 8)
        self.assertEqual(plan.init_loader_workers, 8)
        self.assertLess(plan.grasp_gpu_mem_mb * plan.grasp_procs_per_gpu, 143771)

    def test_gpu_subset_maps_to_visible_devices(self):
        plan = self.plan(["2", "3", "5", "7"], gpus="1,3", cpus=64)
        self.assertEqual(plan.physical_gpus, ("3", "7"))
        self.assertEqual(plan.logical_gpus, (0, 1))
        self.assertEqual(plan.grasp_procs_per_gpu, 28)

    def test_rejects_unknown_gpu(self):
        with self.assertRaises(ep.PipelineError):
            self.plan(["0", "1"], gpus="2")
        with self.assertRaises(ep.PipelineError):
            self.plan([])


class SelectionTest(unittest.TestCase):
    def test_legacy_shard_manifest_must_select_the_family(self):
        family = run_family.family_record(HASHES, 32)
        records = [
            {"ordinal": index, "name": name, "sha256": HASHES[f"{name}.npy"]}
            for index, name in enumerate(TEMPLATE_NAMES)
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = {"selected_ordinals": [32], "families": records, "campaign_root": "/c"}
            (root / ".whole-family-shard.json").write_text(json.dumps(manifest))
            self.assertEqual(run_family._check_family_selection(root, family), Path("/c"))
            manifest["selected_ordinals"] = [31]
            (root / ".whole-family-shard.json").write_text(json.dumps(manifest))
            with self.assertRaises(ep.PipelineError):
                run_family._check_family_selection(root, family)


class InitProgressTest(unittest.TestCase):
    def test_counts_only_lines_after_offset(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "init.log"
            path.write_text("[t][root][INFO] - Get 100 valid\n")
            offset = path.stat().st_size
            with path.open("a") as stream:
                stream.write("[t][root][INFO] - Get 100 valid\n[t][root][INFO] - Get 20 valid\n")
            self.assertEqual(run_family._init_records_logged({path: offset}), 120)
            self.assertEqual(run_family._init_records_logged({path: 0}), 220)


if __name__ == "__main__":
    unittest.main()
