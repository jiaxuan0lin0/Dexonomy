#!/usr/bin/env python3
"""CPU/static contracts for the Sharpa NC16 GPU-island width gate."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from tools.accel_lab import grasp_nc16_gpu_island_width_gate as gate


class Nc16GpuIslandWidthGateTest(unittest.TestCase):
    def test_diverse_coordinates_are_nested_unique_and_cover_60_scenes(self) -> None:
        plans = [gate.lane_coordinates("diverse", width) for width in gate.WIDTHS]
        for width, plan in zip(gate.WIDTHS, plans):
            self.assertEqual(len(plan), width)
            self.assertEqual(len(set(plan)), width)
        for left, right in zip(plans, plans[1:]):
            self.assertEqual(right[: len(left)], left)
        self.assertEqual(len({scene for scene, _ in plans[-1]}), 60)
        self.assertEqual(sum(record == 1 for _, record in plans[-1]), 4)

    def test_scene_local_coordinates_are_unique_real_scene_groups(self) -> None:
        expected_scenes = {8: 1, 16: 2, 32: 4, 64: 7}
        for width in gate.WIDTHS:
            plan = gate.lane_coordinates("scene_local", width)
            self.assertEqual(len(plan), width)
            self.assertEqual(len(set(plan)), width)
            self.assertEqual(len({scene for scene, _ in plan}), expected_scenes[width])
            counts = {}
            for scene, _ in plan:
                counts[scene] = counts.get(scene, 0) + 1
            self.assertLessEqual(max(counts.values()), 10)

    def test_real_inventory_and_every_width_plan_have_no_repeated_lane(self) -> None:
        inventory = gate.inventory_gate.load_homogeneous_inventory()
        self.assertEqual(len(inventory.scenes), 60)
        self.assertEqual(len(inventory.relative_paths), 600)
        for layout in gate.LAYOUTS:
            for width in gate.WIDTHS:
                plan = gate.width_plan(inventory, layout, width)
                self.assertEqual(plan["unique_lane_count"], width)
                self.assertFalse(plan["has_duplicate_lane"])
                groups = gate.geometry_group_lanes(plan)
                self.assertEqual(
                    sorted(lane for group in groups for lane in group),
                    list(range(width)),
                )

    def test_static_audit_freezes_exact_reduction_and_negative_geometry_control(self) -> None:
        audit = gate.static_audit()
        self.assertTrue(audit["passed"], audit["checks"])
        self.assertTrue(all(audit["checks"].values()))
        self.assertFalse(
            audit["frozen_evidence"]["geometry_gate_negative_control"]["passed"]
        )
        self.assertFalse(audit["scope"]["repeated_lanes_allowed"])
        self.assertFalse(audit["scope"]["fixed_cached_pq_allowed"])
        self.assertIn("capture-time", audit["scientific_contract"]["reduction_order"])

    def test_output_boundary_refuses_parent_existing_and_escape(self) -> None:
        with self.assertRaises(gate.GateError):
            gate.fresh_artifact_root(gate.ALLOWED_OUTPUT_PARENT)
        with tempfile.TemporaryDirectory(prefix="nc16_width_escape_") as raw:
            with self.assertRaises(gate.GateError):
                gate.fresh_artifact_root(Path(raw) / "run")

    def test_launcher_is_one_gpu_job62495_60cpu_and_never_sbatch(self) -> None:
        source = gate.LAUNCHER.read_text(encoding="utf-8")
        self.assertIn("expected_job_id=62495", source)
        self.assertIn(gate.EXPECTED_GPU_UUID, source)
        self.assertIn('gres/gpu=1', source)
        self.assertIn('SLURM_CPUS_PER_TASK:-0}\" -eq 60', source)
        self.assertIn("--width 64", source)
        self.assertNotIn("sbatch", source)
        self.assertNotIn("scancel", source)


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    unittest.main()
