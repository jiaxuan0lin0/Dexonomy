#!/usr/bin/env python3
"""CPU/static microgates for the lab-only H100 geometry reuse gate."""

from __future__ import annotations

import os
import unittest

import numpy as np

from dexonomy.op import gen_grasp_admm as grasp_module
from dexonomy.sim import HandCfg, MuJoCo_OptCfg, MuJoCo_OptEnv
from dexonomy.util.file_util import load_scene_cfg
from tools.accel_lab import grasp_geometry_reuse_cpu_gate as cpu_oracle
from tools.accel_lab import grasp_geometry_reuse_gpu_gate as gate
from tools.exact_npy_pack import PackReader


class GraspGeometryReuseGpuGateTest(unittest.TestCase):
    def test_frozen_scope_and_prepared_bundle(self) -> None:
        audit = gate._static_audit()
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["pair_count"], 2)
        self.assertEqual(audit["unique_input_count"], 4)
        self.assertEqual(audit["distinct_scenes"], 1)
        self.assertEqual(audit["contact_counts"], [2, 16])
        self.assertEqual(
            audit["bundle"]["bundle_id"], gate.EXPECTED_PREPARED_BUNDLE_ID
        )
        with PackReader(gate.PREPARED_BUNDLE) as reader:
            paths = reader.paths()
        self.assertEqual(len(paths), 140)
        self.assertIn(gate.OBJECT_RECORD, paths)
        self.assertFalse(any("init_tmpl" in path for path in paths))

    def test_candidate_pack_slots_reset_and_plan_are_cpu_exact(self) -> None:
        path = gate._frozen_paths()[0][0]
        record = np.load(path, allow_pickle=True).item()
        scene = load_scene_cfg(record["scene_path"])
        sim_cfg = MuJoCo_OptCfg(obj_margin=0.045)
        reference = MuJoCo_OptEnv(
            HandCfg(str(gate.HAND_XML), freejoint=True), scene, sim_cfg
        )
        original_object_loader = grasp_module.load_obj_trimesh
        patch = gate._LabPatch(
            grasp_module,
            True,
            gate.PREPARED_BUNDLE,
            gate.ALLOWED_OUTPUT_PARENT,
        )
        patch.install()
        try:
            patch.begin_pair("cpu_smoke", 0)
            arguments = (
                "scene_cache",
                1,
                HandCfg(str(gate.HAND_XML), freejoint=True),
                scene,
                MuJoCo_OptCfg(obj_margin=0.045),
                False,
                False,
            )
            first, _, _ = grasp_module._acquire_mujoco_env(*arguments)
            second, _, _ = grasp_module._acquire_mujoco_env(*arguments)
            self.assertIsNot(first._model, second._model)
            self.assertIsNot(first._data, second._data)

            reference.set_obj_margin(0.045)
            reference.reset_qpos(record["grasp_qpos"][0])
            reference.set_obj_margin(0.001)
            first.set_obj_margin(0.045)
            first.reset_qpos(record["grasp_qpos"][0])
            first.set_obj_margin(0.001)
            self.assertTrue(
                cpu_oracle._compare_mjdata(reference._data, first._data)["equal"]
            )

            direct = original_object_loader(record, False)
            packed = grasp_module.load_obj_trimesh(record, False)
            for direct_value, packed_value in zip(direct[1:], packed[1:]):
                self.assertTrue(
                    cpu_oracle._array_equal(
                        direct_value.detach().cpu().numpy(),
                        packed_value.detach().cpu().numpy(),
                    )
                )

            plan_first = grasp_module.create_sharpa_projection_plan(
                first, record["hand_cbody"]
            )
            plan_second = grasp_module.create_sharpa_projection_plan(
                second, record["hand_cbody"]
            )
            self.assertIs(plan_first, plan_second)
            self.assertEqual(patch.plan_misses, 1)
            self.assertEqual(patch.plan_hits, 1)
        finally:
            patch.restore()

    def test_launcher_is_hard_pinned(self) -> None:
        launcher = (
            gate.REPOSITORY
            / "tools/accel_lab/run_grasp_geometry_reuse_gpu_gate.sh"
        ).read_text()
        self.assertIn("expected_job_id=62495", launcher)
        self.assertIn(gate.EXPECTED_GPU_UUID, launcher)
        self.assertIn("SLURM_STEP_GPUS", launcher)
        self.assertIn("SLURM_CPUS_PER_TASK <= 15", launcher)
        self.assertIn("nvidia-smi --query-gpu=uuid", launcher)
        self.assertNotIn("sbatch", launcher)


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    unittest.main()
