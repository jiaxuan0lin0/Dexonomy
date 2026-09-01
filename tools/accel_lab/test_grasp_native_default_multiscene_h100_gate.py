"""CPU-only contracts for the native-default H100 gate."""

from __future__ import annotations

import inspect
from pathlib import Path
import unittest

from tools.accel_lab import grasp_native_default_multiscene_h100_gate as gate


def _state(runtime_id: int, state_id: int, *, depth: int = 0, runtime=None):
    return {
        "runtime_id": runtime_id,
        "state_id": state_id,
        "depth": depth,
        "requested": False,
        "requested_metrics_dir": "<UNSET>",
        "state_runtime_id": runtime,
    }


class NativeDefaultGateContract(unittest.TestCase):
    def test_static_hash_and_real_inventory_gate(self):
        report = gate.static_report()
        self.assertTrue(report["passed"], report["checks"])
        self.assertEqual(report["input"]["scene_count"], 3)
        self.assertEqual(report["input"]["records"], 18)

    def test_first_scene_lazy_reset_reducer(self):
        before = _state(10, 20)
        reset_before = _state(10, 20, depth=1, runtime=10)
        reset_after = _state(11, 20, depth=1, runtime=11)
        after = _state(11, 20)
        row = {
            "state_before": before,
            "state_after": after,
            "isolated_gpu_before": None,
            "isolated_gpu_after": 0,
            "logical_flush_events": [{}, {}, {}],
            "physical_flush_events": [
                {"runtime_id": 11, "ended": 4.0}
            ],
            "reset_events": [{"before": reset_before, "after": reset_after}],
            "returned": 5.0,
            "metrics": {"passed": True},
        }
        result = gate.audit_scene_transition(row, True)
        self.assertTrue(result["passed"], result["checks"])

    def test_later_scene_has_no_reset(self):
        state = _state(11, 20)
        row = {
            "state_before": state,
            "state_after": state,
            "isolated_gpu_before": 0,
            "isolated_gpu_after": 0,
            "logical_flush_events": [{}, {}, {}],
            "physical_flush_events": [{"runtime_id": 11, "ended": 4.0}],
            "reset_events": [],
            "returned": 5.0,
            "metrics": {"passed": True},
        }
        result = gate.audit_scene_transition(row, False)
        self.assertTrue(result["passed"], result["checks"])

    def test_metric_semantics_exclude_only_declared_volatile_fields(self):
        payload = {name: name for name in gate.METRIC_SEMANTIC_FIELDS}
        payload.update({name: 1 for name in gate.VOLATILE_METRIC_FIELDS})
        semantics = gate._metric_semantics(payload)
        self.assertEqual(set(semantics), set(gate.METRIC_SEMANTIC_FIELDS))
        self.assertTrue(set(gate.VOLATILE_METRIC_FIELDS).isdisjoint(semantics))

    def test_driver_calls_native_worker_directly_and_launcher_never_submits(self):
        worker_source = inspect.getsource(gate._worker)
        self.assertIn("grasp._isolated_scene_chunk_worker(chunk)", worker_source)
        launcher = Path(gate.LAUNCHER).read_text(encoding="utf-8")
        self.assertIn("run_with_cuda_mps_v4.sh", launcher)
        self.assertNotIn("sbatch ", launcher)
        self.assertNotIn("srun ", launcher)


if __name__ == "__main__":
    unittest.main()
