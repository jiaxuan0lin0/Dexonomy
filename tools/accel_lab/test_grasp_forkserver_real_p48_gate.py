from __future__ import annotations

import collections
import dataclasses
import unittest

from tools.accel_lab import grasp_forkserver_real_p48_gate as gate


@dataclasses.dataclass(frozen=True)
class Ref:
    logical_path: str


@dataclasses.dataclass(frozen=True)
class Scene:
    scene_key: tuple
    input_sources: tuple


@dataclasses.dataclass(frozen=True)
class Chunk:
    scene_key: tuple
    chunk_ordinal: int
    params: tuple


def production_assignment(scene_units, *, cfg_dict, gpu_ids, process_per_gpu,
                          gpu_loads, test_target_tasks_per_worker=0):
    sources = scene_units[0].input_sources
    target = len(gpu_ids) * process_per_gpu * test_target_tasks_per_worker
    split_size = max(1, (len(sources) + target - 1) // target)
    chunks = []
    for ordinal, offset in enumerate(range(0, len(sources), split_size)):
        selected = sources[offset:offset + split_size]
        chunks.append(Chunk(scene_units[0].scene_key, ordinal,
                            tuple((x, cfg_dict, gpu_ids[0]) for x in selected)))
    gpu_loads[0] += len(sources)
    return [chunks]


class FakeGrasp:
    SceneInputUnit = Scene
    _assign_scene_units_to_gpus = staticmethod(production_assignment)


class FakeBaseline:
    @staticmethod
    def _read_selected_raw(refs):
        return ({x.logical_path: x.logical_path for x in refs}, {2: len(refs)})

    @staticmethod
    def _order_sha256(paths):
        return "|".join(paths)


class P48Tests(unittest.TestCase):
    def test_static_gate(self):
        self.assertTrue(gate._static_gate()["passed"])

    def test_production_chunker_is_exact_48_and_canonical(self):
        refs = tuple(Ref(f"p/{i:03d}.npy") for i in range(330))
        inventory = type("Inventory", (), {
            "scene_key": ("scene",), "refs": refs,
            "relative_paths": tuple(x.logical_path for x in refs),
            "raw_sha256": {x.logical_path: x.logical_path for x in refs},
            "nc_mix": {2: 330},
        })()
        old = gate._PRODUCTION_ASSIGNMENT
        try:
            gate._PRODUCTION_ASSIGNMENT = production_assignment
            audit = gate._assignment_audit(
                inventory, {"x": 1}, FakeGrasp, FakeBaseline
            )
        finally:
            gate._PRODUCTION_ASSIGNMENT = old
        self.assertTrue(audit["passed"], audit["checks"])
        self.assertEqual(collections.Counter(audit["chunk_sizes"]), {7: 47, 1: 1})

    def test_historical_reference_is_audited_as_p40_and_scope_is_restored(self):
        old_gate = gate._BASE_REFERENCE_GATE
        old_workers = gate.base.WORKERS
        observed = []

        def fake_reference(_root, _baseline):
            observed.append(gate.base.WORKERS)
            return {"passed": True}

        try:
            gate._BASE_REFERENCE_GATE = fake_reference
            gate.base.WORKERS = gate.WORKERS
            result = gate._locked_p40_reference_gate(None, None)
            self.assertTrue(result["passed"])
            self.assertEqual(observed, [gate.REFERENCE_WORKERS])
            self.assertEqual(gate.base.WORKERS, gate.WORKERS)
        finally:
            gate._BASE_REFERENCE_GATE = old_gate
            gate.base.WORKERS = old_workers


if __name__ == "__main__":
    unittest.main()
