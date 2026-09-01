from collections import Counter
from pathlib import Path
import tempfile
import unittest

from tools.accel_lab import grasp_dual_h100_node_gate as gate


def _ready_record(pid: int, gpu_id: int, uuid: str, cpus: tuple[int, ...]) -> dict:
    return {
        "pid": pid,
        "passed": True,
        "ready_seconds": 1.0,
        "namespace_exact": True,
        "gpu_uuid": uuid,
        "device_count": 2,
        "logical_device": gpu_id,
        "isolated_worker_gpu_id": gpu_id,
        "cpu_affinity": list(cpus),
        "source_hashes": {"source": "one-hash"},
        "forkserver_attestation": {
            "server_pid": 900,
            "torch_cuda_initialized": False,
            "warp_imported": False,
            "dexonomy_imported": False,
        },
    }


class _FakeQueue:
    def __init__(self, records: list[dict]) -> None:
        self.records = list(records)

    def get(self, timeout: float) -> dict:
        del timeout
        return self.records.pop(0)

    def close(self) -> None:
        pass

    def join_thread(self) -> None:
        pass


class _FakeEvent:
    def __init__(self) -> None:
        self.was_set = False

    def set(self) -> None:
        self.was_set = True


class _FakePool:
    def __init__(self, kwargs: dict) -> None:
        self.kwargs = kwargs
        self.terminated = False
        self.joined = False

    def terminate(self) -> None:
        self.terminated = True

    def join(self) -> None:
        self.joined = True


class _FakeContext:
    def __init__(self, lane_records: list[list[dict]]) -> None:
        self.queues = [_FakeQueue(records) for records in lane_records]
        self.queue_index = 0
        self.events: list[_FakeEvent] = []
        self.pools: list[_FakePool] = []

    def Queue(self) -> _FakeQueue:
        value = self.queues[self.queue_index]
        self.queue_index += 1
        return value

    def Event(self) -> _FakeEvent:
        value = _FakeEvent()
        self.events.append(value)
        return value

    def Pool(self, **kwargs) -> _FakePool:
        value = _FakePool(kwargs)
        self.pools.append(value)
        return value


class GraspDualH100NodeGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inventory = gate.load_real_inventory()

    def test_real_packed_scene_is_the_frozen_official_330(self) -> None:
        inventory = self.inventory
        self.assertEqual(len(inventory.refs), 330)
        self.assertEqual(len(inventory.relative_paths), 330)
        self.assertEqual(len(inventory.template_names), 33)
        self.assertEqual(
            Counter(inventory.nc_by_path.values()),
            Counter(gate.OFFICIAL_NC_MIX),
        )
        self.assertEqual(len(inventory.raw_sha256), 330)
        self.assertTrue(all(len(value) == 64 for value in inventory.raw_sha256.values()))

    def test_canonical_mod_two_is_a_disjoint_equal_cover(self) -> None:
        original = self.inventory.relative_paths
        shards = gate.canonical_stride_shards(original)
        self.assertEqual([len(shard) for shard in shards], [165, 165])
        self.assertFalse(set(shards[0]).intersection(shards[1]))
        self.assertEqual(set(shards[0]) | set(shards[1]), set(original))
        self.assertEqual(shards[0], original[0::2])
        self.assertEqual(shards[1], original[1::2])

    def test_each_gpu_gets_five_records_per_template_and_half_nc_mix(self) -> None:
        report = gate.real_shard_report(self.inventory)
        self.assertTrue(report["passed"])
        self.assertTrue(report["canonical_reinterleave_is_exact"])
        for lane in report["lanes"]:
            self.assertEqual(lane["records_per_template_histogram"], {5: 33})
            self.assertEqual(lane["record_count"], 165)
            self.assertEqual(
                {int(key): value for key, value in lane["nc_mix"].items()},
                {key: value // 2 for key, value in gate.OFFICIAL_NC_MIX.items()},
            )

    def test_p15_chunks_are_exact_and_nonempty_for_both_topologies(self) -> None:
        baseline = gate.balanced_chunks(tuple(range(330)), 15)
        self.assertEqual(len(baseline), 15)
        self.assertEqual(Counter(map(len, baseline)), Counter({22: 15}))
        self.assertEqual(
            tuple(value for chunk in baseline for value in chunk), tuple(range(330))
        )
        for shard in gate.canonical_stride_shards(tuple(range(330))):
            chunks = gate.balanced_chunks(shard, 15)
            self.assertEqual(Counter(map(len, chunks)), Counter({11: 15}))
            self.assertEqual(tuple(value for chunk in chunks for value in chunk), shard)

    def test_cpu_partition_keeps_smt_siblings_together(self) -> None:
        cpus = tuple(range(60))
        topology = {cpu: (0, cpu % 30) for cpu in cpus}
        lanes = gate.partition_cpu_sibling_groups(cpus, topology)
        self.assertEqual([len(lane) for lane in lanes], [30, 30])
        self.assertFalse(set(lanes[0]).intersection(lanes[1]))
        self.assertEqual(set(lanes[0]) | set(lanes[1]), set(cpus))
        for core in range(30):
            siblings = {core, core + 30}
            self.assertTrue(any(siblings.issubset(set(lane)) for lane in lanes))

    def test_cpu_admission_is_p15_workers_in_each_30_cpu_lane(self) -> None:
        report = gate.cpu_admission_fixture()
        self.assertTrue(report["passed"])
        self.assertEqual(report["workers_per_gpu"], 15)
        self.assertEqual(report["cpus_per_gpu_lane"], 30)
        self.assertEqual(report["single"]["outer_workers"], 15)
        self.assertEqual(report["single"]["admitted_lane_cpus"], 30)
        self.assertEqual(report["dual"]["outer_workers"], 30)
        self.assertEqual(report["dual"]["admitted_lane_cpus"], 60)
        self.assertTrue(report["dual"]["sets_disjoint"])
        self.assertTrue(report["dual"]["whole_sibling_groups"])

    def test_cpu_raw_output_union_matches_single_mode(self) -> None:
        report = gate.cpu_output_fixture(self.inventory)
        self.assertTrue(report["passed"])
        self.assertTrue(report["path_set_exact"])
        self.assertTrue(report["raw_map_exact"])
        self.assertEqual(report["admm_steps_per_record"], 100)

    def test_static_report_passes_without_authorizing_runtime(self) -> None:
        report = gate.static_report()
        self.assertTrue(report["passed"])
        self.assertFalse(report["runtime_contract"]["authorized_now"])
        self.assertEqual(
            report["runtime_contract"]["allocation"],
            {"job_id": "62495", "gpus": 2, "cpus": 60},
        )
        self.assertEqual(
            [mode["workers_per_gpu"] for mode in report["runtime_contract"]["modes"]],
            [15, 15, 15],
        )

    def test_historical_p15_and_exact_p40_authorities_are_frozen(self) -> None:
        report = gate.historical_reference_audit()
        self.assertTrue(report["passed"], report["checks"])
        self.assertAlmostEqual(report["p15"]["wall_seconds"], 38.60574621334672)
        self.assertAlmostEqual(report["p40"]["wall_seconds"], 76.86692205630243)
        self.assertEqual(
            len(tuple(gate.STRICT_REFERENCE_ROOT.rglob("*.npy"))), 101
        )

    def test_source_audit_tracks_scheduler_packed_and_single_h100_authority(self) -> None:
        report = gate.source_audit()
        self.assertTrue(report["passed"])
        self.assertEqual(
            set(report["entries"]),
            {
                "scene_scheduler",
                "packed_reader",
                "single_h100_authority",
                "safe_forkserver_preload",
            },
        )

    def test_fresh_output_gate_refuses_existing_and_non_lab_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(gate.GateError, "fresh child"):
                gate.validate_fresh_lab_root(Path(temporary) / "candidate")
        existing = gate.SAFE_OUTPUT_PARENT / "unit-test-existing"
        existing.mkdir(parents=True, exist_ok=False)
        try:
            with self.assertRaisesRegex(gate.GateError, "refusing to reuse"):
                gate.validate_fresh_lab_root(existing)
        finally:
            existing.rmdir()

    def test_cpu_launcher_hides_gpu_and_runtime_launcher_never_submits(self) -> None:
        cpu = gate.CPU_LAUNCHER.read_text(encoding="utf-8")
        runtime = gate.RUNTIME_LAUNCHER.read_text(encoding="utf-8")
        self.assertIn('export CUDA_VISIBLE_DEVICES=""', cpu)
        self.assertNotIn("nvidia-cuda-mps-control", cpu)
        for text in (cpu, runtime):
            self.assertNotIn("sbatch", text)
            self.assertNotIn("srun", text)
        self.assertIn("SLURM_CPUS_PER_TASK:-0} == 60", runtime)
        self.assertIn("requires exactly two cgroup-visible GPUs", runtime)
        self.assertIn("readonly expected_job_id=62495", runtime)
        self.assertIn("nvidia-cuda-mps-control -d", runtime)
        self.assertIn('CUDA_VISIBLE_DEVICES="$expected_uuids"', runtime)
        self.assertIn("--startup-timeout 180", runtime)
        gate_source = Path(gate.__file__).read_text(encoding="utf-8")
        self.assertIn('mp.get_context("forkserver")', gate_source)
        self.assertNotIn('set_start_method("spawn"', gate_source)

    def test_runtime_gate_is_hard_locked_to_job_62495(self) -> None:
        with self.assertRaisesRegex(gate.GateError, "locked to Slurm job 62495"):
            gate._runtime_environment_gate("62496", ("GPU-a", "GPU-b"))

    def test_runtime_plan_requires_all_requested_metrics(self) -> None:
        measurement = gate.runtime_contract()["measurement"]
        self.assertTrue(measurement["aggregate_records_per_second"])
        self.assertTrue(measurement["per_gpu_utilization_power_memory"])
        self.assertTrue(measurement["aggregate_power_and_memory"])
        self.assertTrue(measurement["total_and_per_gpu_cpu_utilization"])
        self.assertIn("dual throughput", measurement["dual_scaling_efficiency"])
        self.assertIn("0.80", measurement["per_gpu_feed_check"])
        self.assertEqual(
            gate.runtime_contract()["process_start"],
            "CUDA-clean forkserver for every A/B/A pool",
        )

    def test_dual_factory_builds_both_p15_lanes_before_release(self) -> None:
        cpu_sets = (tuple(range(30)), tuple(range(30, 60)))
        records = [
            [
                _ready_record(1000 + lane * 100 + index, lane, f"GPU-{lane}", cpu_sets[lane])
                for index in range(gate.WORKERS_PER_GPU)
            ]
            for lane in range(2)
        ]
        context = _FakeContext(records)
        with tempfile.TemporaryDirectory() as temporary:
            factory = gate._ReadyForkserverLanePoolFactory(
                context=context,
                gpu_ids=(0, 1),
                expected_uuids=("GPU-0", "GPU-1"),
                cpu_sets=cpu_sets,
                expected_namespace={},
                startup_root=Path(temporary) / "startup",
                timeout_seconds=5,
            )
            first = factory(processes=15)
            second = factory(processes=15)
            self.assertIs(first, context.pools[0])
            self.assertIs(second, context.pools[1])
            self.assertEqual(len(context.pools), 2)
            self.assertTrue(all(event.was_set for event in context.events))
            self.assertTrue(factory.report["passed"], factory.report)
            self.assertEqual(factory.report["total_workers"], 30)
            self.assertEqual(factory.report["forkserver_pids"], [900])
            self.assertEqual(factory.call_count, 2)


if __name__ == "__main__":
    unittest.main()
