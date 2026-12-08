#!/usr/bin/env python3
"""Exact construction tests for the MuJoCo optimization arena capacity."""

from __future__ import annotations

import unittest

import mujoco

from dexonomy.sim.basic import HandCfg, SimCfg
from dexonomy.sim.mujoco_env import MuJoCo_BaseEnv, MuJoCo_OptCfg


class _ConstructionProbeEnv(MuJoCo_BaseEnv):
    """Minimal model that records the root spec before child attachment."""

    memory_seen_by_add_hand: int | None = None

    def _add_hand(self, *_args, **_kwargs) -> None:
        self.memory_seen_by_add_hand = int(self._spec.memory)
        self.n_hand_body = 0

    def _set_friction(self, _miu_coef) -> None:
        return


class MuJoCoArenaCapacityTest(unittest.TestCase):
    def test_base_default_preserves_mujoco_automatic_memory(self) -> None:
        automatic = int(mujoco.MjSpec().memory)
        cfg = SimCfg()
        self.assertIsNone(cfg.arena_memory_bytes)

        env = _ConstructionProbeEnv(HandCfg(xml_path="unused"), sim_cfg=cfg)

        self.assertEqual(env.memory_seen_by_add_hand, automatic)
        self.assertEqual(int(env._spec.memory), automatic)

    def test_optimization_default_is_exactly_32_mib(self) -> None:
        expected = 32 * 1024 * 1024
        cfg = MuJoCo_OptCfg()
        self.assertEqual(cfg.arena_memory_bytes, expected)

        env = _ConstructionProbeEnv(HandCfg(xml_path="unused"), sim_cfg=cfg)

        self.assertEqual(env.memory_seen_by_add_hand, expected)
        self.assertEqual(int(env._spec.memory), expected)
        self.assertEqual(int(env._model.narena), expected)

    def test_evaluation_default_is_exactly_1_gib(self) -> None:
        from dexonomy.sim.mujoco_env import MuJoCo_EvalCfg

        self.assertEqual(MuJoCo_EvalCfg().arena_memory_bytes, 1024 * 1024 * 1024)

    def test_custom_value_is_visible_before_add_hand_and_compile(self) -> None:
        expected = 24 * 1024 * 1024
        env = _ConstructionProbeEnv(
            HandCfg(xml_path="unused"),
            sim_cfg=SimCfg(arena_memory_bytes=expected),
        )

        self.assertEqual(env.memory_seen_by_add_hand, expected)
        self.assertEqual(int(env._model.narena), expected)

    def test_invalid_capacity_fails_before_add_hand(self) -> None:
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "positive integer or None"):
                    _ConstructionProbeEnv(
                        HandCfg(xml_path="unused"),
                        sim_cfg=SimCfg(arena_memory_bytes=value),  # type: ignore[arg-type]
                    )


if __name__ == "__main__":
    unittest.main()
