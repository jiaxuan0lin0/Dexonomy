from pathlib import Path
import unittest

import mujoco
import numpy as np

from dexonomy.pose_editor import (
    ActuatorController,
    format_pose,
    format_qpos_yaml,
)


MODEL_PATH = (
    Path(__file__).resolve().parents[1] / "assets/hand/sharpa/right.xml"
)


class ActuatorControllerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.sync_count = 0

        def record_sync() -> None:
            self.sync_count += 1

        self.controller = ActuatorController(
            self.model, self.data, sync_callback=record_sync
        )

    def test_sharpa_metadata_comes_from_model(self) -> None:
        self.assertEqual(len(self.controller.actuators), self.model.nu)
        self.assertEqual(self.model.nu, 22)
        first = self.controller.actuators[0]
        self.assertEqual(first.name, "right_thumb_CMC_FE")
        self.assertTrue(first.limited)
        self.assertEqual(first.minimum, float(self.model.actuator_ctrlrange[0, 0]))
        self.assertEqual(first.maximum, float(self.model.actuator_ctrlrange[0, 1]))

    def test_numeric_input_updates_data_ctrl_exactly(self) -> None:
        update = self.controller.set_control_from_text(1, "-0.0908")
        self.assertFalse(update.clamped)
        self.assertEqual(update.applied, -0.0908)
        self.assertEqual(float(self.data.ctrl[1]), -0.0908)
        self.assertEqual(self.sync_count, 1)

    def test_out_of_range_input_is_clamped(self) -> None:
        actuator = self.controller.actuators[0]
        update = self.controller.set_control(0, 100.0)
        self.assertTrue(update.clamped)
        self.assertEqual(update.applied, actuator.maximum)
        self.assertEqual(float(self.data.ctrl[0]), actuator.maximum)

    def test_external_control_change_is_visible_in_snapshot(self) -> None:
        # Represents a value written by MuJoCo's native Control panel.
        self.data.ctrl[3] = 0.25
        ctrl, _ = self.controller.snapshot()
        self.assertEqual(float(ctrl[3]), 0.25)

    def test_multiple_controls_advance_without_invalid_state(self) -> None:
        values = [0.4, -0.0908, 0.73, 0.2]
        for index, value in enumerate(values):
            self.controller.set_control(index, value)
        self.controller.advance(250)
        ctrl, qpos = self.controller.snapshot()
        np.testing.assert_allclose(ctrl[: len(values)], values)
        self.assertTrue(np.isfinite(qpos).all())
        self.assertFalse(np.allclose(qpos, np.zeros_like(qpos)))

    def test_pose_output_distinguishes_ctrl_and_qpos(self) -> None:
        self.controller.set_control(0, 0.4)
        ctrl, qpos = self.controller.snapshot()
        output = format_pose(ctrl, qpos)
        self.assertIn("Current ctrl:", output)
        self.assertIn("Current qpos:", output)
        self.assertTrue(format_qpos_yaml(qpos).startswith("qpos: ["))

    def test_invalid_numeric_input_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid floating-point"):
            self.controller.set_control_from_text(0, "not-a-number")
        with self.assertRaisesRegex(ValueError, "finite"):
            self.controller.set_control_from_text(0, "nan")


if __name__ == "__main__":
    unittest.main()
