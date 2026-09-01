from __future__ import annotations

import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

from tools.accel_lab import grasp_forkserver_real_p40_gate as gate
from tools.accel_lab import grasp_worker_saturation_aba as baseline


def _ready_record(pid: int, server_pid: int) -> dict:
    return {
        "pid": pid,
        "passed": True,
        "ready_seconds": 1.0,
        "namespace_exact": True,
        "gpu_uuid": "GPU-expected",
        "device_count": 1,
        "logical_device": 0,
        "source_hashes": {"source": "hash"},
        "forkserver_attestation": {
            "server_pid": server_pid,
            "torch_cuda_initialized": False,
            "warp_imported": False,
            "dexonomy_imported": False,
        },
    }


class _FakeQueue:
    def __init__(self, records):
        self.records = list(records)

    def get(self, timeout):
        del timeout
        return self.records.pop(0)

    def close(self):
        pass

    def join_thread(self):
        pass


class _FakeEvent:
    def __init__(self):
        self.was_set = False

    def set(self):
        self.was_set = True


class _FakePool:
    def __init__(self):
        self.terminated = False
        self.joined = False

    def terminate(self):
        self.terminated = True

    def join(self):
        self.joined = True


class _FakeContext:
    def __init__(self, records):
        self.queue = _FakeQueue(records)
        self.event = _FakeEvent()
        self.pool = _FakePool()

    def Queue(self):
        return self.queue

    def Event(self):
        return self.event

    def Pool(self, **kwargs):
        self.pool.kwargs = kwargs
        return self.pool


@dataclass(frozen=True)
class _FakeSource:
    logical_path: str
    nc: int


@dataclass(frozen=True)
class _FakeScene:
    scene_key: tuple[str, ...]
    input_sources: tuple[_FakeSource, ...]


@dataclass(frozen=True)
class _FakeChunk:
    scene_key: tuple[str, ...]
    chunk_ordinal: int
    params: tuple


class StaticAndReferenceTests(unittest.TestCase):
    def test_static_gate_fixes_full_real_scope(self) -> None:
        result = gate._static_gate()
        self.assertTrue(result["passed"], result)
        self.assertEqual(gate.EXPECTED_QP_CALLS, 33000)

    def test_completed_spawn_p40_is_a_valid_scientific_reference(self) -> None:
        result = gate._reference_gate(gate.DEFAULT_REFERENCE_ROOT, baseline)
        self.assertTrue(result["passed"], result["checks"])
        self.assertEqual(result["worker_pid_count_that_claimed_chunks"], 37)
        self.assertAlmostEqual(
            result["startup_and_noncritical_residual_seconds"],
            result["endpoint_wall_seconds"]
            - result["maximum_real_chunk_seconds"],
        )
        self.assertGreater(result["startup_and_noncritical_residual_seconds"], 300)

    def test_r2_is_scientifically_exact_under_the_37_chunk_contract(self) -> None:
        assignment = {
            "checks": {
                "r2_ceil_contract_is_37_chunks": True,
                "r2_size_histogram_is_36x9_plus_1x6": True,
            }
        }
        result = gate._r2_scientific_rejudgment(
            gate.DEFAULT_R2_ROOT, assignment
        )
        self.assertTrue(result["passed"], result)
        self.assertEqual(
            result["corrected_scientific_decision"],
            "pass_exact_deterministic_37_chunks",
        )
        self.assertGreater(result["real_endpoint_speedup_vs_spawn_p40"], 5.0)


class ExactQuotientRemainderChunkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.previous = gate._LAB_SCENE_TASK_CHUNK_TYPE
        gate._LAB_SCENE_TASK_CHUNK_TYPE = _FakeChunk

    def tearDown(self) -> None:
        gate._LAB_SCENE_TASK_CHUNK_TYPE = self.previous

    def test_exact40_preserves_union_order_paths_and_nc(self) -> None:
        nc_values = (2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 15, 16)
        sources = tuple(
            _FakeSource(f"template/scene/{index:03d}.npy", nc_values[index % len(nc_values)])
            for index in range(gate.INPUTS)
        )
        scene = _FakeScene(("object", "floating", "scale"), sources)
        loads = [0]
        assignments = gate._exact_quotient_remainder_scene_chunks(
            (scene,),
            cfg_dict={"config": "sentinel"},
            gpu_ids=(0,),
            process_per_gpu=40,
            gpu_loads=loads,
            test_target_tasks_per_worker=1,
        )
        chunks = assignments[0]
        flattened = tuple(param[0] for chunk in chunks for param in chunk.params)
        self.assertEqual(len(chunks), 40)
        self.assertEqual(
            tuple(len(chunk.params) for chunk in chunks), (9,) * 10 + (8,) * 30
        )
        self.assertTrue(all(chunk.params for chunk in chunks))
        self.assertEqual(flattened, sources)
        self.assertEqual(
            tuple(source.logical_path for source in flattened),
            tuple(source.logical_path for source in sources),
        )
        self.assertEqual(
            tuple(source.nc for source in flattened),
            tuple(source.nc for source in sources),
        )
        self.assertEqual(set(flattened), set(sources))
        self.assertEqual(loads, [330])
        self.assertEqual(
            tuple(chunk.chunk_ordinal for chunk in chunks), tuple(range(40))
        )

    def test_rejects_any_scope_other_than_bounded_p40(self) -> None:
        sources = tuple(_FakeSource(str(index), 2) for index in range(330))
        scene = _FakeScene(("scene",), sources)
        with self.assertRaisesRegex(ValueError, "requires p40"):
            gate._exact_quotient_remainder_scene_chunks(
                (scene,),
                cfg_dict={},
                gpu_ids=(0,),
                process_per_gpu=39,
                gpu_loads=[0],
                test_target_tasks_per_worker=1,
            )


class ReadyPoolFactoryTests(unittest.TestCase):
    def test_factory_waits_for_and_audits_all_40_workers(self) -> None:
        records = [
            _ready_record(1000 + index, 900) for index in range(gate.WORKERS)
        ]
        context = _FakeContext(records)
        with tempfile.TemporaryDirectory() as temporary:
            factory = gate._ReadyForkserverPoolFactory(
                context=context,
                expected_uuid="GPU-expected",
                expected_namespace={},
                startup_root=Path(temporary) / "startup",
                timeout_seconds=5,
            )
            pool = factory(processes=gate.WORKERS)
            self.assertIs(pool, context.pool)
            self.assertTrue(context.event.was_set)
            self.assertEqual(factory.call_count, 1)
            self.assertTrue(factory.report["passed"], factory.report)
            self.assertEqual(factory.report["worker_pid_count"], gate.WORKERS)
            self.assertEqual(
                len(list((Path(temporary) / "startup").glob("worker-*.json"))),
                gate.WORKERS,
            )

    def test_factory_rejects_wrong_width_before_creating_pool(self) -> None:
        context = _FakeContext([])
        with tempfile.TemporaryDirectory() as temporary:
            factory = gate._ReadyForkserverPoolFactory(
                context=context,
                expected_uuid="GPU-expected",
                expected_namespace={},
                startup_root=Path(temporary) / "startup",
                timeout_seconds=5,
            )
            with self.assertRaisesRegex(RuntimeError, "requires 40 workers"):
                factory(processes=39)


if __name__ == "__main__":
    unittest.main()
