from collections import Counter
import inspect
import json
from pathlib import PurePosixPath
import tempfile
from pathlib import Path
import unittest

from tools.accel_lab import grasp_dual_h100_homogeneous_nc16_aba_gate as gate


class HomogeneousNc16AbaStaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inventory = gate.load_homogeneous_inventory()

    def test_canonical_first60_fixed_hook_is_600_nc16_records(self) -> None:
        self.assertEqual(len(self.inventory.scenes), 60)
        self.assertEqual(
            [scene.canonical_index for scene in self.inventory.scenes], list(range(60))
        )
        self.assertEqual(Counter(map(lambda scene: len(scene.refs), self.inventory.scenes)), {10: 60})
        self.assertEqual(len(self.inventory.relative_paths), 600)
        self.assertEqual(len(set(self.inventory.relative_paths)), 600)
        self.assertTrue(
            all(
                PurePosixPath(path).parts[0] == gate.TEMPLATE_NAME
                for path in self.inventory.relative_paths
            )
        )
        self.assertTrue(self.inventory.raw_input_tree_sha256)

    def test_a_is_15_sticky_groups_of_four_complete_scenes(self) -> None:
        plan = gate.build_scene_group_plan(1)
        self.assertEqual(len(plan), 1)
        self.assertEqual(len(plan[0]), 15)
        self.assertTrue(all(len(group) == 4 for group in plan[0]))
        self.assertEqual(
            sorted(index for group in plan[0] for index in group), list(range(60))
        )

    def test_b_is_two_disjoint_p15_lanes_with_two_scenes_per_worker(self) -> None:
        plan = gate.build_scene_group_plan(2)
        self.assertEqual([len(lane) for lane in plan], [15, 15])
        self.assertTrue(all(len(group) == 2 for lane in plan for group in lane))
        lane_sets = [set(index for group in lane for index in group) for lane in plan]
        self.assertTrue(lane_sets[0].isdisjoint(lane_sets[1]))
        self.assertEqual(lane_sets[0] | lane_sets[1], set(range(60)))

    def test_b_groups_are_exact_matched_subsets_of_a_worker_groups(self) -> None:
        a = gate.build_scene_group_plan(1)[0]
        b = gate.build_scene_group_plan(2)
        for worker in range(15):
            self.assertEqual(set(b[0][worker]) | set(b[1][worker]), set(a[worker]))
            self.assertTrue(set(b[0][worker]).isdisjoint(b[1][worker]))

    def test_wrapper_calls_original_worker_at_individual_scene_boundary(self) -> None:
        source = inspect.getsource(gate._sticky_scene_group_worker)
        self.assertIn("for local_ordinal, scene_chunk in enumerate(group.scene_chunks)", source)
        self.assertIn("_isolated_scene_chunk_worker(scene_chunk)", source)
        self.assertNotIn("_isolated_scene_chunk_worker(group)", source)

    def test_scene_delta_aggregator_proves_cold_then_warm_cache(self) -> None:
        for gpu_count in (1, 2):
            gpu_ids = (0,) if gpu_count == 1 else (0, 1)
            plan = gate.build_scene_group_plan(gpu_count)
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                pid = 1000
                for lane, groups in enumerate(plan):
                    for ordinal, indices in enumerate(groups):
                        scenes = []
                        for local, index in enumerate(indices):
                            cold = local == 0
                            scenes.append(
                                {
                                    "canonical_scene_index": index,
                                    "scene_key": list(self.inventory.scenes[index].scene_key),
                                    "local_scene_ordinal": local,
                                    "temperature": "cold" if cold else "warm",
                                    "cold_first_scene": cold,
                                    "input_count": 10,
                                    "returned_count": 10,
                                    "wall_seconds": 1.0,
                                    "runtime_delta": {
                                        "counts": {
                                            "qp_call_count": 1000,
                                            "qp_batch2_logical_input_count": 10,
                                            "grasp_batch2_physical_pair_count": 5,
                                            "qp_batch2_graph_cache_miss_count": 1 if cold else 0,
                                        },
                                        "timings_seconds": {},
                                    },
                                    "error": None,
                                }
                            )
                        payload = {
                            "schema_version": 1,
                            "pid": pid,
                            "gpu_id": gpu_ids[lane],
                            "group_ordinal": ordinal,
                            "scene_count": len(indices),
                            "input_count": len(indices) * 10,
                            "returned_count": len(indices) * 10,
                            "group_wall_seconds": float(len(indices)),
                            "error": None,
                            "scenes": scenes,
                        }
                        (root / f"worker-{pid}.json").write_text(
                            json.dumps(payload), encoding="utf-8"
                        )
                        pid += 1
                report = gate._aggregate_scene_sidecars(root, gpu_ids)
                self.assertTrue(report["passed"], report["errors"])
                self.assertTrue(
                    report["shape_graph_cache_evidence"]["all_scenes_passed"]
                )
                self.assertEqual(
                    report["shape_graph_cache_evidence"]["warm_miss_count"], 0
                )

    def test_static_gate_and_runtime_contract(self) -> None:
        report = gate.static_report()
        self.assertTrue(report["passed"])
        self.assertEqual(report["packed_input"]["nc_mix"], {"16": 600})
        self.assertEqual(
            report["runtime_contract"]["scientific_contract"]["success_output_count"],
            "runtime-discovered; never hard-coded",
        )

    def test_launcher_is_job_locked_private_mps_and_never_submits(self) -> None:
        text = gate.RUNTIME_LAUNCHER.read_text(encoding="utf-8")
        self.assertIn("readonly expected_job_id=62495", text)
        self.assertIn('dexonomy-mps-dual-lab-${expected_job_id}.XXXXXX', text)
        self.assertIn("nvidia-cuda-mps-control -d", text)
        self.assertIn("grasp_dual_h100_homogeneous_nc16_aba_gate.py run", text)
        self.assertNotIn("sbatch", text)
        self.assertNotIn("srun", text)


if __name__ == "__main__":
    unittest.main()
