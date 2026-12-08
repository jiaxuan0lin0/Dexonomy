"""The sharpa_rl hand: RL joint limits, MIT gains, coupled side limits, and an unchanged sharpa hand.

The RL cross-check needs the functional_grasping checkout; set DEXONOMY_RL_REPO or keep it at
output/downloads/rl_repo/functional_grasping (the test is skipped otherwise).
"""

import json
import math
import os
import sys
import unittest
from pathlib import Path

import mujoco
import numpy as np

from dexonomy.sim.basic import HandCfg
from dexonomy.sim.mujoco_env import MuJoCo_EvalEnv, MuJoCo_OptCfg, MuJoCo_OptEnv

REPO = Path(__file__).resolve().parents[1]
BASE_XML = REPO / "assets/hand/sharpa/right.xml"
RL_XML = REPO / "assets/hand/sharpa_rl/right.xml"
SIDECAR = json.loads((REPO / "assets/hand/sharpa_rl/right_dexonomy.json").read_text())
RL_REPO = Path(os.environ.get("DEXONOMY_RL_REPO", REPO / "output/downloads/rl_repo/functional_grasping"))
# Fields the generator is meant to change; every other compiled array must be identical.
CHANGED = {"jnt_range", "actuator_ctrlrange", "actuator_gainprm", "actuator_biasprm", "dof_armature",
           "dof_invweight0", "body_invweight0", "tendon_invweight0", "actuator_acc0", "actuator_length0",
           "dof_M0", "cam_mat0", "light_dir0", "names", "text_data"}


def opt_env(xml: Path) -> MuJoCo_OptEnv:
    return MuJoCo_OptEnv(hand_cfg=HandCfg(xml_path=str(xml), freejoint=True), sim_cfg=MuJoCo_OptCfg())


class SharpaRLModelTest(unittest.TestCase):
    def test_only_limits_gains_and_armature_differ(self):
        base, new = mujoco.MjModel.from_xml_path(str(BASE_XML)), mujoco.MjModel.from_xml_path(str(RL_XML))
        for name in dir(base):
            value = getattr(base, name)
            if name.startswith("_") or name in CHANGED or not isinstance(value, np.ndarray):
                continue
            np.testing.assert_array_equal(value, getattr(new, name), err_msg=name)

    def test_values_follow_the_rl_sources(self):
        model = mujoco.MjModel.from_xml_path(str(RL_XML))
        for name, expected in SIDECAR["values"].items():
            joint = model.joint(name)
            actuator = model.actuator(name)
            np.testing.assert_allclose(joint.range, expected["soft_range_rad"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(actuator.ctrlrange, expected["soft_range_rad"], rtol=0, atol=1e-12)
            self.assertAlmostEqual(actuator.gainprm[0], expected["kp"], places=12)
            self.assertAlmostEqual(-actuator.biasprm[1], expected["kp"], places=12)
            # A negative biasprm[2] must survive compilation as the absolute kv (a positive one is a damping ratio).
            self.assertAlmostEqual(-actuator.biasprm[2], expected["kd"], places=12)
            self.assertAlmostEqual(model.dof_armature[joint.dofadr[0]], expected["armature"], places=15)

    def test_soft_profile_degrees(self):
        # The firmware table is float32 (84 deg reads back as 84.000002).
        deg = {n: tuple(round(math.degrees(v), 3) for v in e["soft_range_rad"]) for n, e in SIDECAR["values"].items()}
        self.assertEqual(deg["right_pinky_CMC"], (0.0, 15.0))
        self.assertEqual(deg["right_index_MCP_FE"], (-10.0, 84.0))
        self.assertEqual(deg["right_thumb_CMC_FE"], (-5.0, 105.0))
        self.assertEqual(deg["right_middle_DIP"], (0.0, 75.0))


class SharpaRLEnvTest(unittest.TestCase):
    def test_margins_and_coupling_only_for_sharpa_rl(self):
        base, new = opt_env(BASE_XML), opt_env(RL_XML)
        hand = [j for j in range(base._model.njnt) if base._model.joint(j).name.startswith("hand-right_")]
        geoms = [g for g in range(base._model.ngeom) if base._model.body(base._model.geom_bodyid[g]).name.startswith("hand-")]
        np.testing.assert_allclose(base._model.jnt_margin[hand], 0.1)
        np.testing.assert_allclose(base._model.geom_margin[geoms], MuJoCo_OptCfg().hand_margin)
        self.assertIsNone(base._coupled)
        np.testing.assert_allclose(new._model.jnt_margin[hand], 0.01)
        # The contact gap stays the sim config's (1 mm in optimisation, as for DGN).
        np.testing.assert_allclose(new._model.geom_margin[geoms], MuJoCo_OptCfg().hand_margin)
        self.assertEqual(len(new._coupled["side_act"]), 6)

    def test_side_target_is_clamped_and_settles_inside(self):
        env = opt_env(RL_XML)
        qpos = env.get_hand_qpos().copy()
        fe = env._model.jnt_qposadr[env._model.joint("hand-right_thumb_CMC_FE").id]
        aa = env._model.jnt_qposadr[env._model.joint("hand-right_thumb_CMC_AA").id]
        qpos[fe], qpos[aa] = math.radians(-5.0), math.radians(15.0)
        env.reset_qpos(qpos)
        lower, upper = env._coupled_side_bounds(env._data.qpos[env._coupled["partner_qadr"]])
        self.assertLess(math.degrees(upper[0]), 5.0)  # the firmware allows only a few degrees here
        self.assertFalse(env.check_qpos_limit(0.0))
        act = env._model.actuator("hand-right_thumb_CMC_AA").id
        self.assertAlmostEqual(env._data.ctrl[act], upper[0], places=12)
        for _ in range(100):
            env.keep_hand_stable()
            env.step_sim(10)
        lower, upper = env._coupled_side_bounds(env._data.qpos[env._coupled["partner_qadr"]])
        # Joint friction stops the PD pull within frictionloss / kp of the clamped target.
        friction = env._model.dof_frictionloss[env._model.jnt_dofadr[env._model.joint("hand-right_thumb_CMC_AA").id]]
        kp = env._model.actuator_gainprm[act, 0]
        self.assertLess(env._data.qpos[aa], upper[0] + friction / kp)
        self.assertTrue(env.check_qpos_limit(0.0))
        for side_act, side_qadr in zip(env._coupled["side_act"], env._coupled["side_qadr"]):
            dof = env._model.jnt_dofadr[env._model.actuator_trnid[side_act, 0]]
            deadband = env._model.dof_frictionloss[dof] / env._model.actuator_gainprm[side_act, 0]
            self.assertLess(math.degrees(deadband), SIDECAR["coupled_side_limits"]["check_tolerance_deg"])

    def test_eval_env_uses_the_same_clamp(self):
        env = MuJoCo_EvalEnv(hand_cfg=HandCfg(xml_path=str(RL_XML), freejoint=True), debug_view=False)
        self.assertIsNotNone(env._coupled)


@unittest.skipUnless((RL_REPO / "manipulation/sharpa_coupled_limits.py").exists(), "RL repository not available")
class SharpaRLCrossCheckTest(unittest.TestCase):
    def test_coupled_bounds_match_the_rl_implementation(self):
        import torch

        sys.path.insert(0, str(RL_REPO))
        from manipulation.sharpa_coupled_limits import CoupledSoftLimits
        from manipulation.sharpa_hand import SHARPA_JOINT_NAMES
        from manipulation.sharpa_joint_limits import sharpa_joint_limits_rad

        soft = torch.tensor(sharpa_joint_limits_rad(SHARPA_JOINT_NAMES, kind="soft"), dtype=torch.float64)
        rl = CoupledSoftLimits(SHARPA_JOINT_NAMES, soft)
        env = opt_env(RL_XML)
        names = ["hand-" + n for n in SHARPA_JOINT_NAMES]
        qadr = np.array([env._model.jnt_qposadr[env._model.joint(n).id] for n in names])
        rng = np.random.default_rng(0)
        for _ in range(2000):
            q = rng.uniform(soft[:, 0].numpy() - 0.3, soft[:, 1].numpy() + 0.3)
            env._data.qpos[qadr] = q
            ours = env._coupled_side_bounds(env._data.qpos[env._coupled["partner_qadr"]])
            theirs = rl.side_bounds(torch.from_numpy(q)[None])
            np.testing.assert_allclose(ours[0], theirs[0][0].numpy(), rtol=0, atol=1e-12)
            np.testing.assert_allclose(ours[1], theirs[1][0].numpy(), rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
