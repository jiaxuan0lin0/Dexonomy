import json
import gc
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from tools.check_b2_forced_graph_fallback_exact import (
    SCENARIOS,
    Scenario,
    _PatchStack,
    _PreprocessSyncFailureProxy,
    _compare_outputs,
    _install_common_probes,
    _new_telemetry,
    _prepare_fresh_artifact_root,
    _runtime_metric_checks,
    _write_json_atomic,
    parse_args,
)


class _Owner:
    value = "before"


def _result(mode, paths, counts, telemetry, histograms=None):
    return {
        "mode": mode,
        "returned": [list(paths)],
        "seconds": 1.0,
        "runtime": {
            "counts": counts,
            "timings_seconds": {},
            "histograms": histograms or {},
        },
        "telemetry": telemetry,
    }


def _telemetry(mode, injection):
    return {
        "mode": mode,
        "injection": injection,
        "injection_trigger_count": 0,
        "batch_pair_attempt_count": 0,
        "batch_pair_return_count": 0,
        "real_scalar_solve_calls": 0,
        "real_scalar_graph_preprocess_calls": 0,
        "real_scalar_graph_residual_calls": 0,
        "scalar_fallback_paths": [],
        "scalar_object_update_paths": [],
        "fallback_retry_count": 0,
        "retry_begin_paths": [],
        "retry_restored_previous_cp_o": [],
        "retry_cleared_old_cp_grad": [],
        "retry_old_context_fields_released": [],
        "retry_tape_weakrefs_released": [],
        "rollback_stages": [],
        "partial_backward_completed": False,
        "partial_grad_observed_before_retry": False,
        "preprocess_sync_detach_calls": 0,
        "batch_outcomes": [],
        "cuda_visible_device_count": 1,
        "cuda_current_device": 0,
        "cuda_device_name": "NVIDIA H100 PCIe",
        "production_entry_point": (
            "_single_grasp" if mode == "serial" else "_batch2_grasp"
        ),
    }


class ForcedFallbackToolTest(unittest.TestCase):
    def test_scenario_matrix_covers_every_required_boundary(self):
        self.assertEqual(
            [scenario.injection for scenario in SCENARIOS],
            [
                "factory",
                "capture",
                "preprocess",
                "preprocess_sync",
                "residual",
                "backward_partial_grad",
                "qp_none",
                "qp_none_sample1",
                "qp_exception",
            ],
        )
        self.assertEqual(len({scenario.name for scenario in SCENARIOS}), 9)

    def test_parse_args_has_strict_default_gpu_zero(self):
        args = parse_args(["input", "classification", "profile", "artifact"])
        self.assertEqual(args.gpu, 0)
        self.assertEqual(args.artifact_root, Path("artifact"))

    def test_patch_stack_restores_in_reverse(self):
        owner = _Owner()
        patches = _PatchStack()
        patches.replace(owner, "value", "middle")
        patches.replace(owner, "value", "after")
        self.assertEqual(owner.value, "after")
        patches.close()
        self.assertEqual(owner.value, "before")

    def test_preprocess_sync_proxy_fails_at_cpu_not_detach(self):
        telemetry = {"preprocess_sync_detach_calls": 0, "injection_trigger_count": 0}
        token = object()
        proxy = _PreprocessSyncFailureProxy(token, telemetry)
        self.assertIs(proxy.detach(), proxy)
        with self.assertRaisesRegex(RuntimeError, "D2H"):
            proxy.cpu()
        self.assertEqual(telemetry["preprocess_sync_detach_calls"], 1)
        self.assertEqual(telemetry["injection_trigger_count"], 1)

    def test_fresh_root_refuses_any_existing_target(self):
        with tempfile.TemporaryDirectory() as directory:
            fresh = Path(directory) / "fresh"
            _prepare_fresh_artifact_root(fresh)
            self.assertTrue(fresh.is_dir())
            with self.assertRaisesRegex(RuntimeError, "Refusing to overwrite"):
                _prepare_fresh_artifact_root(fresh)

    def test_atomic_report_has_no_temporary_leftover(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            _write_json_atomic(path, {"all_passed": True})
            self.assertEqual(json.loads(path.read_text()), {"all_passed": True})
            self.assertEqual(list(path.parent.glob(".report.json.*.tmp")), [])

    def test_retry_probe_survives_released_old_context_lifecycle(self):
        class _Token:
            pass

        class _Cp:
            def __init__(self, grad):
                self.grad = grad

        class _Transaction:
            def rollback(self, stage):
                return stage

        class _Glue:
            def solve_pair(self):
                return ()

        grasp_module = types.SimpleNamespace()

        def finish(context):
            return context.state.input_path

        grasp_module._finish_batch2_object_step = finish

        def solve_serially(context):
            grasp_module._finish_batch2_object_step(context)
            return context.state.input_path

        grasp_module._solve_batch2_context_serially = solve_serially

        def begin(state):
            return types.SimpleNamespace(state=state)

        grasp_module._begin_batch2_object_step = begin

        def restore_and_release(contexts):
            states = []
            for context in contexts:
                context.state.cp_o = context.previous_cp_o
                context.cp.grad = None
                context.projected = None
                context.normal = None
                context.cp = None
                context.tri_vert = None
                context.tri_norm = None
                context.previous_cp_o = None
                states.append(context.state)
            return states

        grasp_module._restore_and_release_batch2_contexts = restore_and_release

        def retry_states(states):
            return [
                grasp_module._solve_batch2_context_serially(
                    grasp_module._begin_batch2_object_step(state)
                )
                for state in states
            ]

        grasp_module._retry_batch2_states_serially = retry_states
        batch2_module = types.SimpleNamespace(
            Batch2QPTransaction=_Transaction,
            ExactBatch2QPGlue=_Glue,
        )

        paths = ("/inputs/zero.npy", "/inputs/one.npy")
        states = [
            types.SimpleNamespace(input_path=path, cp_o=_Token())
            for path in paths
        ]
        contexts = [
            types.SimpleNamespace(
                state=state,
                previous_cp_o=_Token(),
                cp=_Cp(_Token() if index == 0 else None),
                projected=_Token(),
                normal=_Token(),
                tri_vert=_Token(),
                tri_norm=_Token(),
            )
            for index, state in enumerate(states)
        ]
        saved_cp = [context.cp for context in contexts]
        saved_previous_cp_o = [context.previous_cp_o for context in contexts]

        scenario = next(item for item in SCENARIOS if item.partial_gradient)
        telemetry = _new_telemetry("batch2", scenario)
        patches = _PatchStack()
        try:
            _install_common_probes(
                patches,
                telemetry,
                grasp_module,
                batch2_module,
            )
            restored_states = grasp_module._restore_and_release_batch2_contexts(
                contexts
            )
            gc.collect()
            results = grasp_module._retry_batch2_states_serially(restored_states)
        finally:
            patches.close()

        self.assertEqual(results, list(paths))
        self.assertEqual(telemetry["fallback_retry_count"], 1)
        self.assertEqual(telemetry["retry_begin_paths"], list(paths))
        self.assertEqual(telemetry["scalar_fallback_paths"], list(paths))
        self.assertEqual(telemetry["scalar_object_update_paths"], list(paths))
        self.assertEqual(
            telemetry["retry_restored_previous_cp_o"], [True, True]
        )
        self.assertEqual(telemetry["retry_cleared_old_cp_grad"], [True, True])
        self.assertEqual(
            telemetry["retry_old_context_fields_released"], [True, True]
        )
        self.assertEqual(
            telemetry["retry_tape_weakrefs_released"], [True, True]
        )
        self.assertTrue(telemetry["partial_grad_observed_before_retry"])
        self.assertTrue(all(cp.grad is None for cp in saved_cp))
        self.assertEqual(
            [state.cp_o for state in states], saved_previous_cp_o
        )

    def test_output_comparison_requires_raw_bytes_and_nested_exact(self):
        paths = ("/inputs/a.npy", "/inputs/b.npy")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode in ("serial", "batch2"):
                grasp = root / mode / "grasp_data"
                debug = root / mode / "debug"
                grasp.mkdir(parents=True)
                debug.mkdir(parents=True)
                np.save(grasp / "a.npy", {"value": np.asarray([0.0])})
                (debug / "a.txt").write_bytes(b"same")
            serial = {"returned": [list(paths)], "seconds": 2.0}
            batch = {"returned": [list(paths)], "seconds": 1.0}
            exact = _compare_outputs(root, paths, serial, batch)
            self.assertTrue(exact["exact"])

            # Signed zero is numerically allclose at zero tolerance but not
            # raw-byte exact; the release gate deliberately rejects it.
            np.save(
                root / "batch2" / "grasp_data" / "a.npy",
                {"value": np.asarray([-0.0])},
            )
            changed = _compare_outputs(root, paths, serial, batch)
            self.assertFalse(changed["exact"])
            self.assertFalse(changed["checks"]["raw_npy_bytes_equal"])
            self.assertFalse(changed["checks"]["nested_values_atol0_rtol0"])

    def test_graph_metric_gate_requires_real_scalar_order_and_stage_count(self):
        scenario = Scenario("forced_preprocess", "preprocess", "preprocess")
        paths = ("/inputs/zero.npy", "/inputs/one.npy")
        serial_telemetry = _telemetry("serial", scenario.injection)
        batch_telemetry = _telemetry("batch2", scenario.injection)
        batch_telemetry.update(
            {
                "injection_trigger_count": 1,
                "real_scalar_solve_calls": 2,
                "real_scalar_graph_preprocess_calls": 2,
                "real_scalar_graph_residual_calls": 2,
                "scalar_fallback_paths": list(paths),
                "scalar_object_update_paths": list(paths),
                "fallback_retry_count": 1,
                "retry_begin_paths": list(paths),
                "retry_restored_previous_cp_o": [True, True],
                "retry_cleared_old_cp_grad": [True, True],
                "retry_old_context_fields_released": [True, True],
                "retry_tape_weakrefs_released": [True, True],
            }
        )
        serial_counts = {
            "qp_call_count": 200,
            "qp_cuda_graph_cache_miss_count": 1,
            "qp_cuda_graph_cache_hit_count": 399,
        }
        batch_counts = {
            "qp_call_count": 200,
            "qp_batch2_logical_input_count": 2,
            "qp_batch2_graph_fallback_count": 1,
            "qp_batch2_preprocess_fallback_count": 1,
            "qp_batch2_pair_count": 100,
            "qp_batch2_graph_preprocess_replay_count": 99,
            "qp_batch2_residual_pair_count": 99,
            "qp_cuda_graph_cache_miss_count": 2,
            "qp_cuda_graph_cache_hit_count": 398,
        }
        serial_histograms = {"qp_cuda_graph_cache_entries": {"1": 400}}
        batch_histograms = {"qp_cuda_graph_cache_entries": {"1": 400}}
        result = _runtime_metric_checks(
            scenario,
            paths,
            _result(
                "serial", paths, serial_counts, serial_telemetry, serial_histograms
            ),
            _result(
                "batch2", paths, batch_counts, batch_telemetry, batch_histograms
            ),
        )
        self.assertTrue(result["passed"])

        batch_telemetry["scalar_fallback_paths"] = list(reversed(paths))
        wrong_order = _runtime_metric_checks(
            scenario,
            paths,
            _result(
                "serial", paths, serial_counts, serial_telemetry, serial_histograms
            ),
            _result(
                "batch2", paths, batch_counts, batch_telemetry, batch_histograms
            ),
        )
        self.assertFalse(wrong_order["passed"])
        self.assertFalse(
            wrong_order["checks"]["scalar_fallback_order_is_sample0_then_sample1"]
        )

    def test_partial_backward_gate_requires_observed_grad_and_rollback_stage(self):
        scenario = next(item for item in SCENARIOS if item.partial_gradient)
        paths = ("/inputs/zero.npy", "/inputs/one.npy")
        serial_telemetry = _telemetry("serial", scenario.injection)
        batch_telemetry = _telemetry("batch2", scenario.injection)
        batch_telemetry.update(
            {
                "injection_trigger_count": 1,
                "real_scalar_solve_calls": 2,
                "real_scalar_graph_preprocess_calls": 2,
                "real_scalar_graph_residual_calls": 2,
                "scalar_fallback_paths": list(paths),
                "scalar_object_update_paths": list(paths),
                "fallback_retry_count": 1,
                "retry_begin_paths": list(paths),
                "retry_restored_previous_cp_o": [True, True],
                "retry_cleared_old_cp_grad": [True, True],
                "retry_old_context_fields_released": [True, True],
                "retry_tape_weakrefs_released": [True, True],
                "rollback_stages": ["backward"],
                "partial_backward_completed": True,
                "partial_grad_observed_before_retry": True,
            }
        )
        serial_counts = {
            "qp_call_count": 200,
            "qp_cuda_graph_cache_miss_count": 1,
            "qp_cuda_graph_cache_hit_count": 399,
        }
        batch_counts = {
            "qp_call_count": 200,
            "qp_batch2_logical_input_count": 2,
            "qp_batch2_graph_fallback_count": 1,
            "qp_batch2_backward_fallback_count": 1,
            "qp_batch2_pair_count": 100,
            "qp_batch2_graph_preprocess_replay_count": 99,
            "qp_batch2_residual_pair_count": 99,
            "qp_cuda_graph_cache_miss_count": 2,
            "qp_cuda_graph_cache_hit_count": 398,
        }
        result = _runtime_metric_checks(
            scenario,
            paths,
            _result(
                "serial",
                paths,
                serial_counts,
                serial_telemetry,
                {"qp_cuda_graph_cache_entries": {"1": 400}},
            ),
            _result(
                "batch2",
                paths,
                batch_counts,
                batch_telemetry,
                {"qp_cuda_graph_cache_entries": {"1": 400}},
            ),
        )
        self.assertTrue(result["passed"])

    def test_sample1_none_gate_covers_valid_index_zero(self):
        scenario = next(
            item for item in SCENARIOS if item.injection == "qp_none_sample1"
        )
        paths = ("/inputs/zero.npy", "/inputs/one.npy")
        serial_telemetry = _telemetry("serial", scenario.injection)
        batch_telemetry = _telemetry("batch2", scenario.injection)
        serial_telemetry["injection_trigger_count"] = 1
        batch_telemetry.update(
            {
                "injection_trigger_count": 1,
                "batch_outcomes": [["value", "none"]],
                "real_scalar_solve_calls": 99,
                "real_scalar_graph_preprocess_calls": 99,
                "real_scalar_graph_residual_calls": 99,
            }
        )
        serial_counts = {
            "qp_call_count": 101,
            "qp_failure_count": 1,
            "qp_solution_none_count": 1,
            "qp_cuda_graph_cache_miss_count": 1,
            "qp_cuda_graph_cache_hit_count": 200,
        }
        batch_counts = {
            "qp_call_count": 101,
            "qp_failure_count": 1,
            "qp_solution_none_count": 1,
            "qp_batch2_logical_input_count": 2,
            "qp_batch2_pair_count": 1,
            "qp_batch2_graph_preprocess_replay_count": 1,
            "qp_batch2_residual_single_count": 1,
            "qp_cuda_graph_cache_miss_count": 1,
            "qp_cuda_graph_cache_hit_count": 200,
        }
        histograms = {"qp_cuda_graph_cache_entries": {"1": 201}}
        result = _runtime_metric_checks(
            scenario,
            paths,
            _result(
                "serial", paths, serial_counts, serial_telemetry, histograms
            ),
            _result(
                "batch2", paths, batch_counts, batch_telemetry, histograms
            ),
        )
        self.assertTrue(result["passed"])


if __name__ == "__main__":
    unittest.main()
