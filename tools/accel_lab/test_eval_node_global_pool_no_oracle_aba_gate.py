from pathlib import Path
import inspect
import unittest
import uuid

import numpy as np

from tools.accel_lab import eval_node_global_pool_no_oracle_aba_gate as gate


def _records() -> list[dict]:
    records = []
    # 20 scenes x 6 records = 120, plus eight cold scenes = 128.  Family and
    # lexical identity deliberately interleave to exercise cross-family groups.
    for scene_index in range(20):
        for record_index in range(6):
            family = f"family_{record_index % 4}"
            records.append(
                {
                    "input_relative": (
                        f"{family}/scene-{scene_index:02d}/record-{record_index}.npy"
                    ),
                    "family_id": family,
                    "scene_path": f"/immutable/scene-{scene_index:02d}.json",
                }
            )
    for scene_index in range(20, 28):
        family = f"family_{scene_index % 4}"
        records.append(
            {
                "input_relative": f"{family}/scene-{scene_index:02d}/record-0.npy",
                "family_id": family,
                "scene_path": f"/immutable/scene-{scene_index:02d}.json",
            }
        )
    assert len(records) == 128
    return list(reversed(records))


def _result(identity: str, *, negative_zero: bool = False) -> dict:
    qvel_zero = -0.0 if negative_zero else 0.0
    return {
        "input_relative": identity,
        "family_id": identity.split("/", 1)[0],
        "scene_path": "/immutable/scene.json",
        "success": True,
        "state_qpos": np.array([[0.0, 1.0]], dtype=np.float64),
        "control_qpos": np.array([[2.0, 3.0]], dtype=np.float64),
        "trace_event_kind": ("reset_qpos", "step_sim"),
        "trace_state_qpos": np.array([[0.0], [1.0]], dtype=np.float64),
        "trace_state_qvel": np.array([[qvel_zero], [1.0]], dtype=np.float64),
        "trace_control": np.array([[2.0], [3.0]], dtype=np.float64),
        "error": None,
        "timings": {"total_seconds": 9999.0},
    }


def _clone(result: dict) -> dict:
    clone = dict(result)
    for field in gate.base.ARRAY_FIELDS:
        clone[field] = result[field].copy()
    clone["trace_event_kind"] = tuple(result["trace_event_kind"])
    clone["timings"] = dict(result["timings"])
    return clone


class EvalNodeGlobalPoolNoOracleAbaGateTest(unittest.TestCase):
    def test_static_plan_covers_128_once_and_is_scene_local_width_first(self) -> None:
        tasks, document = gate.build_static_scene_first_plan(_records())
        flattened = [
            record["input_relative"] for chunk, _ in tasks for record in chunk
        ]
        self.assertEqual(len(flattened), 128)
        self.assertEqual(len(set(flattened)), 128)
        self.assertTrue(all(len(chunk) <= 5 for chunk, _ in tasks))
        self.assertTrue(
            all(len({record["scene_path"] for record in chunk}) == 1 for chunk, _ in tasks)
        )
        self.assertEqual(
            [len(chunk) for chunk, _ in tasks],
            sorted((len(chunk) for chunk, _ in tasks), reverse=True),
        )
        self.assertTrue(document["audit"]["deterministic_width_first"])
        self.assertFalse(document["uses_same_run_measurements"])
        self.assertFalse(document["uses_future_oracle"])
        self.assertEqual(document["information_cutoff"], "frozen-selection-before-a1")

    def test_static_plan_ignores_all_timing_like_record_fields(self) -> None:
        records = _records()
        tasks_before, document_before = gate.build_static_scene_first_plan(records)
        for index, record in enumerate(records):
            record["timings"] = {"total_seconds": float(100000 - index)}
            record["oracle_cost"] = float(index * 37)
            record["prior_runtime"] = float(index) / 3.0
        tasks_after, document_after = gate.build_static_scene_first_plan(records)
        signature = lambda tasks: [
            (
                tuple(record["input_relative"] for record in chunk),
                estimated,
            )
            for chunk, estimated in tasks
        ]
        self.assertEqual(signature(tasks_before), signature(tasks_after))
        self.assertEqual(document_before["tasks"], document_after["tasks"])

    def test_static_plan_rejects_non_unit_estimate_and_order_mutation(self) -> None:
        records = _records()
        tasks, _ = gate.build_static_scene_first_plan(records)
        mutated = [(list(chunk), estimate) for chunk, estimate in tasks]
        mutated[0] = (mutated[0][0], mutated[0][1] + 0.25)
        with self.assertRaisesRegex(gate.GateError, "estimate"):
            gate.validate_static_scene_first_plan(mutated, records)
        with self.assertRaisesRegex(gate.GateError, "deterministic|longest"):
            gate.validate_static_scene_first_plan(
                [tasks[-1], *tasks[1:-1], tasks[0]], records
            )

    def test_planner_source_has_no_result_or_timing_argument(self) -> None:
        signature = inspect.signature(gate.build_static_scene_first_plan)
        self.assertEqual(list(signature.parameters), ["records"])
        source = inspect.getsource(gate.build_static_scene_first_plan)
        self.assertNotIn("timings", source)
        self.assertNotIn("wall_seconds", source)
        self.assertNotIn("oracle_cost", source)
        self.assertIn("float(len(chunk))", source)

    def test_aba_requires_all_three_raw_exact_128_record_comparisons(self) -> None:
        a1 = [_result(f"family_0/item-{index:03d}.npy") for index in range(128)]
        b = [_clone(result) for result in a1]
        a2 = [_clone(result) for result in a1]
        audit = gate.compare_aba_raw_exact(a1, b, a2)
        self.assertTrue(audit["all_exact"])
        self.assertTrue(audit["all_comparisons_cover_128"])
        self.assertEqual(set(audit["comparisons"]), {"a1_vs_b", "a2_vs_b", "a1_vs_a2"})

        # Numeric equality cannot hide a +0/-0 trajectory change.
        b[17]["trace_state_qvel"][0, 0] = -0.0
        audit = gate.compare_aba_raw_exact(a1, b, a2)
        self.assertFalse(audit["all_exact"])
        self.assertTrue(
            any(
                mismatch.get("field") == "trace_state_qvel"
                for mismatch in audit["comparisons"]["a1_vs_b"]["mismatches"]
            )
        )

    def test_performance_uses_faster_a_and_rejects_bracket_drift(self) -> None:
        audit = gate.performance_audit(
            100.0,
            20.0,
            90.0,
            minimum_speedup=4.0,
            maximum_a_drift=0.20,
        )
        self.assertAlmostEqual(audit["conservative_a_over_b_speedup"], 4.5)
        self.assertTrue(audit["passed"])
        drifted = gate.performance_audit(
            130.0,
            20.0,
            90.0,
            minimum_speedup=4.0,
            maximum_a_drift=0.20,
        )
        self.assertFalse(drifted["drift_passed"])
        self.assertFalse(drifted["passed"])

    def test_output_guard_is_fresh_lab_only(self) -> None:
        with self.assertRaisesRegex(gate.GateError, "must be fresh under"):
            gate.validate_fresh_run_root(
                gate.REPO_ROOT / "output/production/do-not-touch"
            )
        with self.assertRaisesRegex(gate.GateError, "must be a child"):
            gate.validate_fresh_run_root(gate.SAFE_OUTPUT_ROOT)
        fresh = gate.SAFE_OUTPUT_ROOT / f"unit-test-{uuid.uuid4().hex}"
        self.assertEqual(gate.validate_fresh_run_root(fresh), fresh.resolve())
        self.assertFalse(fresh.exists())

    def test_gate_has_no_slurm_submission_git_or_production_write(self) -> None:
        source = Path(gate.__file__).read_text(encoding="utf-8")
        self.assertNotIn("sbatch", source)
        self.assertNotIn("srun", source)
        self.assertNotIn("git ", source)
        self.assertNotIn("output/production/do-not-touch", source)
        self.assertIn('os.environ["CUDA_VISIBLE_DEVICES"] = ""', source)
        self.assertIn("plan_frozen_before_a1", source)


if __name__ == "__main__":
    unittest.main()
