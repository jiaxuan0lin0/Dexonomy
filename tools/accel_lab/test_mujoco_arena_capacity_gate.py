#!/usr/bin/env python3
"""Static tests for the lab-only MuJoCo arena gate."""

from __future__ import annotations

import unittest

import mujoco
import numpy as np

from tools.accel_lab.mujoco_arena_capacity_gate import (
    _arena_capacity,
    _array_bytes,
)


class ArenaCapacityGateTest(unittest.TestCase):
    def test_capacity_context_restores_mjspec(self) -> None:
        original = mujoco.MjSpec
        with _arena_capacity(32):
            spec = mujoco.MjSpec()
            self.assertEqual(spec.memory, 32 * 1024 * 1024)
            child = mujoco.MjSpec.from_string("<mujoco/>")
            self.assertIsInstance(child, original)
        self.assertIs(mujoco.MjSpec, original)

    def test_raw_array_encoding_is_shape_and_dtype_sensitive(self) -> None:
        base = np.arange(6, dtype=np.float32).reshape(2, 3)
        self.assertEqual(_array_bytes(base), _array_bytes(base.copy()))
        self.assertNotEqual(_array_bytes(base), _array_bytes(base.astype(np.float64)))
        self.assertNotEqual(_array_bytes(base), _array_bytes(base.reshape(3, 2)))


if __name__ == "__main__":
    unittest.main()
