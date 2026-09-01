from pathlib import Path
import unittest
from unittest import mock
import uuid

import numpy as np

from tools.accel_lab import eval_node_global_pool_gate as gate


def _result(identity: str = "family_a/wave/record.npy") -> dict:
    return {
        "input_relative": identity,
        "family_id": identity.split("/", 1)[0],
        "scene_path": "/immutable/scene.json",
        "success": True,
        "state_qpos": np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float64),
        "control_qpos": np.array([[4.0, 5.0]], dtype=np.float64),
        "trace_event_kind": ("reset_qpos", "step_sim"),
        "trace_state_qpos": np.array([[0.0, 1.0], [0.5, 1.5]], dtype=np.float64),
        "trace_state_qvel": np.array([[0.0, -0.0], [0.25, -0.25]], dtype=np.float64),
        "trace_control": np.array([[0.0], [0.5]], dtype=np.float64),
        "error": None,
        "timings": {"total_seconds": 1.0},
    }


def _clone_result(result: dict) -> dict:
    clone = dict(result)
    for field in gate.ARRAY_FIELDS:
        value = result[field]
        clone[field] = None if value is None else value.copy()
    clone["trace_event_kind"] = tuple(result["trace_event_kind"])
    clone["timings"] = dict(result["timings"])
    return clone


class EvalNodeGlobalPoolGateTest(unittest.TestCase):
    def test_selection_shapes_preserve_prior_hot_cold_distribution(self) -> None:
        self.assertEqual(gate.selection_shape(32), (4, 6, 8))
        self.assertEqual(gate.selection_shape(64), (8, 6, 16))
        with self.assertRaisesRegex(gate.GateError, "exactly 32 or 64"):
            gate.selection_shape(16)

    def test_default_topologies_encode_real_oversubscription_and_cpu_cap(self) -> None:
        contract = gate.make_topology_contract()
        self.assertEqual(contract.family_count, 4)
        self.assertEqual(contract.per_family_n_worker, 14)
        self.assertEqual(contract.independent_pool_workers, 168)
        self.assertEqual(contract.node_cpu_budget, 60)
        self.assertEqual(contract.global_pool_workers, 8)
        self.assertAlmostEqual(contract.independent_oversubscription, 2.8)
        with self.assertRaisesRegex(gate.GateError, "no larger than"):
            gate.make_topology_contract(global_pool_workers=61)
        with self.assertRaisesRegex(gate.GateError, "exactly four"):
            gate.make_topology_contract(family_count=3)
        with self.assertRaisesRegex(gate.GateError, "chunk size at five"):
            gate.make_topology_contract(cache_chunk_size=4)

    def test_family_parser_requires_safe_explicit_identity(self) -> None:
        parsed = gate.parse_family_input("family_02=/tmp/grasp")
        self.assertEqual(parsed.family_id, "family_02")
        self.assertEqual(parsed.input_root, Path("/tmp/grasp"))
        with self.assertRaisesRegex(Exception, "FAMILY_ID=GRASP_ROOT"):
            gate.parse_family_input("missing-separator")
        with self.assertRaisesRegex(Exception, "unsafe family id"):
            gate.parse_family_input("../family=/tmp/grasp")

    def test_raw_exact_accepts_independent_copies(self) -> None:
        oracle = _result()
        candidate = _clone_result(oracle)
        comparison = gate.compare_results_raw_exact([oracle], [candidate])
        self.assertTrue(comparison["exact"])
        self.assertEqual(comparison["mismatch_count"], 0)
        self.assertIn("trace_state_qvel/raw", comparison["compared_fields"])

    def test_trace_observer_calls_original_boundaries_then_restores_methods(self) -> None:
        class Data:
            qpos = np.array([0.0, 0.0], dtype=np.float64)
            qvel = np.array([0.0, 0.0], dtype=np.float64)
            ctrl = np.array([0.0], dtype=np.float64)

        class Sim:
            def __init__(self) -> None:
                self._data = Data()

            def reset_qpos(self, value) -> None:
                self._data.qpos[:] = value
                self._data.qvel[:] = (0.0, -0.0)
                self._data.ctrl[:] = 1.0

            def step_sim(self, substep) -> None:
                self._data.qpos[:] += substep
                self._data.qvel[:] = (2.0, -2.0)
                self._data.ctrl[:] = 3.0

        class FakeEvalLab:
            @staticmethod
            def _evaluate_loaded(sim, grasp_data, scene_cfg, cfg):
                sim.reset_qpos((4.0, 5.0))
                sim.step_sim(2)
                return True, sim._data.qpos.copy(), sim._data.ctrl.copy()

        sim = Sim()
        reset_function = sim.reset_qpos.__func__
        step_function = sim.step_sim.__func__
        with mock.patch.object(gate, "_eval_lab", return_value=FakeEvalLab):
            success, state, control, trace = gate._evaluate_loaded_with_trace(
                sim, {}, {}, {}
            )
        self.assertTrue(success)
        np.testing.assert_array_equal(state, np.array([6.0, 7.0]))
        np.testing.assert_array_equal(control, np.array([3.0]))
        self.assertEqual(trace["trace_event_kind"], ("reset_qpos", "step_sim"))
        np.testing.assert_array_equal(
            trace["trace_state_qpos"], np.array([[4.0, 5.0], [6.0, 7.0]])
        )
        np.testing.assert_array_equal(
            trace["trace_state_qvel"], np.array([[0.0, -0.0], [2.0, -2.0]])
        )
        self.assertIs(sim.reset_qpos.__func__, reset_function)
        self.assertIs(sim.step_sim.__func__, step_function)

    def test_raw_exact_rejects_one_qvel_bit_and_reports_hashes(self) -> None:
        oracle = _result()
        candidate = _clone_result(oracle)
        # +0.0 and -0.0 are numerically equal but not raw-byte equal.
        candidate["trace_state_qvel"][0, 0] = -0.0
        comparison = gate.compare_results_raw_exact([oracle], [candidate])
        self.assertFalse(comparison["exact"])
        mismatch = comparison["mismatches"][0]
        self.assertEqual(mismatch["kind"], "raw-array")
        self.assertEqual(mismatch["field"], "trace_state_qvel")
        self.assertNotEqual(
            mismatch["oracle"]["sha256"], mismatch["candidate"]["sha256"]
        )

    def test_raw_exact_rejects_state_control_success_and_event_changes(self) -> None:
        for field, mutation in (
            ("success", False),
            ("trace_event_kind", ("reset_qpos",)),
        ):
            with self.subTest(field=field):
                oracle = _result()
                candidate = _clone_result(oracle)
                candidate[field] = mutation
                comparison = gate.compare_results_raw_exact([oracle], [candidate])
                self.assertFalse(comparison["exact"])
                self.assertTrue(
                    any(
                        mismatch.get("field") == field
                        for mismatch in comparison["mismatches"]
                    )
                )
        for field in ("state_qpos", "control_qpos", "trace_state_qpos", "trace_control"):
            with self.subTest(field=field):
                oracle = _result()
                candidate = _clone_result(oracle)
                candidate[field].reshape(-1)[0] += 1.0
                comparison = gate.compare_results_raw_exact([oracle], [candidate])
                self.assertFalse(comparison["exact"])
                self.assertTrue(
                    any(
                        mismatch.get("field") == field
                        for mismatch in comparison["mismatches"]
                    )
                )

    def test_raw_exact_rejects_path_loss_and_duplicates(self) -> None:
        first = _result("family_a/a.npy")
        second = _result("family_a/b.npy")
        comparison = gate.compare_results_raw_exact(
            [first, second], [_clone_result(first)]
        )
        self.assertFalse(comparison["exact"])
        self.assertEqual(comparison["mismatches"][0]["kind"], "path-set")

        comparison = gate.compare_results_raw_exact(
            [first, _clone_result(first)], [_clone_result(first)]
        )
        self.assertFalse(comparison["exact"])
        self.assertTrue(
            any(
                mismatch["kind"] == "duplicate-path"
                for mismatch in comparison["mismatches"]
            )
        )

    def test_descendant_closure_counts_nested_family_pool_workers(self) -> None:
        parent_by_pid = {
            2: 1,
            3: 1,
            20: 2,
            21: 2,
            30: 3,
            31: 3,
            300: 30,
            999: 998,
        }
        self.assertEqual(
            gate._descendant_set(parent_by_pid, 1),
            {2, 3, 20, 21, 30, 31, 300},
        )

    def test_global_task_plan_is_cross_family_scene_local_chunk5_and_lpt(self) -> None:
        records = []
        for index in range(6):
            records.append(
                {
                    "input_relative": f"family_a/a-{index}.npy",
                    "family_id": "family_a",
                    "scene_path": "/scene/shared.json",
                }
            )
        for index in range(4):
            records.append(
                {
                    "input_relative": f"family_b/b-{index}.npy",
                    "family_id": "family_b",
                    "scene_path": "/scene/shared.json",
                }
            )
        records.append(
            {
                "input_relative": "family_c/c-0.npy",
                "family_id": "family_c",
                "scene_path": "/scene/cold.json",
            }
        )
        costs = {record["input_relative"]: 1.0 for record in records}
        # The shared scene crosses family boundaries but every chunk remains
        # scene-local.  LPT requires the two width-5 tasks before width-1.
        tasks = [
            (records[0:5], 5.0),
            (records[5:10], 5.0),
            (records[10:11], 1.0),
        ]
        audit = gate.validate_global_cache_task_plan(tasks, records, costs)
        self.assertEqual(audit["task_count"], 3)
        self.assertEqual(audit["max_chunk_width"], 5)
        self.assertEqual(audit["cross_family_scene_count"], 1)
        self.assertEqual(audit["max_families_per_scene"], 2)
        self.assertTrue(audit["all_records_once"])
        self.assertTrue(audit["scene_local_chunks"])
        self.assertTrue(audit["lpt_nonincreasing"])

        with self.assertRaisesRegex(gate.GateError, "not in longest"):
            gate.validate_global_cache_task_plan(
                [tasks[-1], tasks[0], tasks[1]], records, costs
            )
        with self.assertRaisesRegex(gate.GateError, "crosses scenes"):
            gate.validate_global_cache_task_plan(
                [(records[0:4] + records[10:11], 5.0), (records[4:9], 5.0), (records[9:10], 1.0)],
                records,
                costs,
            )

    def test_result_signature_carries_every_raw_audit_field(self) -> None:
        signature = gate.result_signature(_result())
        for field in gate.ARRAY_FIELDS:
            self.assertEqual(signature[field]["kind"], "array")
            self.assertIn("dtype", signature[field])
            self.assertIn("shape", signature[field])
            self.assertIn("sha256", signature[field])

    def test_output_guard_never_accepts_production_or_existing_paths(self) -> None:
        with self.assertRaisesRegex(gate.GateError, "must be fresh under"):
            gate.validate_fresh_run_root(
                gate.REPO_ROOT / "output/production/do-not-touch"
            )
        with self.assertRaisesRegex(gate.GateError, "must be a child"):
            gate.validate_fresh_run_root(gate.SAFE_OUTPUT_ROOT)
        fresh = gate.SAFE_OUTPUT_ROOT / f"unit-test-{uuid.uuid4().hex}"
        self.assertEqual(gate.validate_fresh_run_root(fresh), fresh.resolve())
        self.assertFalse(fresh.exists())

    def test_gate_has_no_slurm_submission_or_production_eval_import(self) -> None:
        source = Path(gate.__file__).read_text(encoding="utf-8")
        self.assertNotIn("sbatch", source)
        self.assertNotIn("srun", source)
        self.assertNotIn("from dexonomy.op.eval_data", source)
        self.assertIn("from tools.accel_lab import eval_fastpath_bench", source)
        self.assertIn('os.environ["CUDA_VISIBLE_DEVICES"] = ""', source)


if __name__ == "__main__":
    unittest.main()
