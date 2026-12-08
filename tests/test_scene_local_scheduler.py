import tempfile
import unittest
from pathlib import Path
from unittest import mock

from omegaconf import OmegaConf

import dexonomy.op.gen_grasp_admm as grasp_module
from dexonomy.op.gen_grasp_admm import (
    SceneInputUnit,
    SceneTaskChunk,
    _assign_scene_units_to_gpus,
    _iter_normal_scene_units,
    _iter_scene_gpu_windows,
    _run_scene_local_gpu_pools,
)
from dexonomy.util.packed_dataset import (
    PackedDatasetManifest,
    PackedInputError,
    PackedRecordRef,
    logical_input_path,
)
from tools.production.exact_npy_dataset import build_dataset, create_bundle_shards


class _ImmediateIterator:
    def __init__(self, values):
        self.values = list(values)
        self.index = 0

    def next(self, timeout=None):
        if self.index >= len(self.values):
            raise StopIteration
        value = self.values[self.index]
        self.index += 1
        return value


class _DynamicFakePool:
    created = []

    def __init__(self, *, processes):
        self.processes = processes
        self.gpu_ids = set()
        self.scene_keys = []
        self.closed = False
        self.joined = False
        self.terminated = False
        self.created.append(self)

    def imap_unordered(self, worker, chunks, chunksize=1):
        values = []
        for chunk in reversed(tuple(chunks)):
            self.gpu_ids.update(param[2] for param in chunk.params)
            self.scene_keys.append(chunk.scene_key)
            values.append(worker(chunk))
        return _ImmediateIterator(values)

    def close(self):
        self.closed = True

    def join(self):
        self.joined = True

    def terminate(self):
        self.terminated = True


class SceneLocalSchedulerTest(unittest.TestCase):
    def setUp(self):
        _DynamicFakePool.created = []

    def create_tree(self, root, templates=3):
        paths = []
        scene_counts = (("scene-0", 7), ("scene-1/nested", 5), ("scene-2", 2))
        for template_index in range(templates):
            template = f"tmpl-{template_index:02d}"
            for scene, count in scene_counts:
                for index in range(count):
                    path = root / template / scene / f"{index:03d}.npy"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"scheduler must never decode this")
                    paths.append(str(path))
        return paths, scene_counts

    @staticmethod
    def scene_cfg(init_root, log_path, *, manifest=None):
        return OmegaConf.create(
            {
                "n_worker": 4,
                "strict_worker_errors": True,
                "skip_done": True,
                "debug_view": False,
                "debug_name": "",
                "init_dir": str(init_root),
                "log_path": str(log_path),
                "op": {
                    "grasp": {
                        "device": "cuda",
                        "gpus": [2, 5],
                        "process_per_gpu": 2,
                        "worker_pool_mode": "isolated_per_gpu",
                        "mesh_task_schedule": "scene_local",
                        "scene_schedule_window_scenes": 2,
                        "scene_schedule_max_templates": 8,
                        "scene_schedule_max_records_per_scene": 64,
                        "scene_test_target_tasks_per_worker": 0,
                        "packed_input_manifest": (
                            None if manifest is None else str(manifest)
                        ),
                        "packed_reader_cache_size": 2,
                        "worker_stall_timeout_seconds": 30,
                    }
                },
            }
        )

    def test_lazy_template_merge_is_scene_major_complete_and_never_loads_npy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths, scene_counts = self.create_tree(root, templates=3)
            with mock.patch.object(
                grasp_module.np, "load", side_effect=AssertionError("must not decode NPY")
            ):
                units = list(
                    _iter_normal_scene_units(
                        str(root), max_templates=3, max_records_per_scene=32
                    )
                )

            self.assertEqual(
                [unit.scene_key for unit in units],
                [("scene-0",), ("scene-1", "nested"), ("scene-2",)],
            )
            self.assertEqual(
                [len(unit.input_sources) for unit in units],
                [count * 3 for _, count in scene_counts],
            )
            seen = [source for unit in units for source in unit.input_sources]
            self.assertCountEqual(seen, paths)
            self.assertEqual(len(seen), len(set(seen)))
            for unit in units:
                template_names = {
                    Path(path).relative_to(root).parts[0]
                    for path in unit.input_sources
                }
                self.assertEqual(
                    template_names, {"tmpl-00", "tmpl-01", "tmpl-02"}
                )

    def test_scene_and_template_memory_guards_fail_instead_of_implicit_split(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.create_tree(root, templates=3)
            with self.assertRaisesRegex(ValueError, "template roots"):
                list(_iter_normal_scene_units(str(root), max_templates=2))
            with self.assertRaisesRegex(ValueError, "refusing to split"):
                list(
                    _iter_normal_scene_units(
                        str(root), max_templates=3, max_records_per_scene=20
                    )
                )

    def test_production_gpu_lpt_never_splits_a_scene(self):
        scenes = [
            SceneInputUnit(
                (f"scene-{index:02d}",),
                tuple(f"p-{index}-{j}" for j in range(size)),
            )
            for index, size in enumerate((9, 8, 7, 6, 5, 4, 3))
        ]
        loads = [0, 0]
        assignments = _assign_scene_units_to_gpus(
            scenes,
            cfg_dict={"init_dir": "/init"},
            gpu_ids=(2, 5),
            process_per_gpu=2,
            gpu_loads=loads,
            test_target_tasks_per_worker=0,
        )
        observed = {}
        for gpu_index, tasks in enumerate(assignments):
            for task in tasks:
                self.assertEqual(task.chunk_ordinal, 0)
                self.assertNotIn(task.scene_key, observed)
                observed[task.scene_key] = (gpu_index, len(task.params))
                self.assertEqual(
                    {param[2] for param in task.params}, {(2, 5)[gpu_index]}
                )
        self.assertEqual(len(observed), len(scenes))
        self.assertLessEqual(abs(loads[0] - loads[1]), 9)

    def test_explicit_benchmark_mode_splits_adaptively_but_not_across_gpus(self):
        scenes = [
            SceneInputUnit(
                ("scene-a",), tuple(f"a-{index}" for index in range(1650))
            ),
            SceneInputUnit(
                ("scene-b",), tuple(f"b-{index}" for index in range(1650))
            ),
        ]
        assignments = _assign_scene_units_to_gpus(
            scenes,
            cfg_dict={"init_dir": "/init"},
            gpu_ids=(2, 5),
            process_per_gpu=32,
            gpu_loads=[0, 0],
            test_target_tasks_per_worker=4,
        )
        scene_gpus = {}
        all_tasks = [task for gpu_tasks in assignments for task in gpu_tasks]
        self.assertGreaterEqual(len(all_tasks), 250)
        for gpu_index, tasks in enumerate(assignments):
            for task in tasks:
                scene_gpus.setdefault(task.scene_key, set()).add(
                    (2, 5)[gpu_index]
                )
                self.assertLessEqual(len(task.params), 13)
        self.assertEqual(
            scene_gpus, {("scene-a",): {2}, ("scene-b",): {5}}
        )

    def test_per_gpu_dynamic_pools_are_sticky_and_results_exact(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths, _ = self.create_tree(root, templates=3)
            cfg_dict = {"init_dir": str(root), "strict_worker_errors": True}
            windows = _iter_scene_gpu_windows(
                _iter_normal_scene_units(str(root)),
                cfg_dict=cfg_dict,
                gpu_ids=(2, 5),
                process_per_gpu=2,
                window_scenes=2,
            )
            observed = []
            count = _run_scene_local_gpu_pools(
                windows,
                (2, 5),
                2,
                worker_fn=lambda task: [
                    param[0] for param in reversed(task.params)
                ],
                pool_factory=_DynamicFakePool,
                result_sink=observed.append,
            )
            self.assertEqual(count, len(paths))
            self.assertCountEqual(observed, paths)
            self.assertEqual(len(observed), len(set(observed)))
            self.assertEqual(len(_DynamicFakePool.created), 2)
            for gpu_index, pool in enumerate(_DynamicFakePool.created):
                self.assertEqual(pool.processes, 2)
                self.assertEqual(pool.gpu_ids, {(2, 5)[gpu_index]})
                self.assertTrue(pool.closed)
                self.assertTrue(pool.joined)
                self.assertFalse(pool.terminated)

    def test_pool_rejects_missing_duplicate_and_unknown_result_paths(self):
        cfg_dict = {"init_dir": "/init", "strict_worker_errors": True}
        task = SceneTaskChunk(
            ("scene",), 0, (("/init/tmpl/scene/000.npy", cfg_dict, 2),)
        )

        cases = (
            (lambda _task: [], "did not return every"),
            (
                lambda _task: [
                    "/init/tmpl/scene/000.npy",
                    "/init/tmpl/scene/000.npy",
                ],
                "duplicate path",
            ),
            (lambda _task: ["/init/tmpl/scene/unknown.npy"], "unknown path"),
        )
        for worker, pattern in cases:
            with self.subTest(pattern=pattern):
                _DynamicFakePool.created = []
                with self.assertRaisesRegex(RuntimeError, pattern):
                    _run_scene_local_gpu_pools(
                        iter([((task,),)]),
                        (2,),
                        1,
                        worker_fn=worker,
                        pool_factory=_DynamicFakePool,
                    )
                self.assertTrue(_DynamicFakePool.created[0].terminated)

    def test_out_of_order_results_commit_complete_resume_log(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            init_root = root / "init"
            paths, _ = self.create_tree(init_root, templates=3)
            log_path = root / "log" / "path_log.txt"
            log_path.parent.mkdir(parents=True)
            log_path.write_text(paths[0] + "\n")
            cfg = OmegaConf.create(
                {
                    "n_worker": 4,
                    "strict_worker_errors": True,
                    "skip_done": True,
                    "debug_view": False,
                    "debug_name": "",
                    "init_dir": str(init_root),
                    "log_path": str(log_path),
                    "op": {
                        "grasp": {
                            "device": "cuda",
                            "gpus": [2, 5],
                            "process_per_gpu": 2,
                            "worker_pool_mode": "isolated_per_gpu",
                            "mesh_task_schedule": "scene_local",
                            "scene_schedule_window_scenes": 2,
                            "scene_schedule_max_templates": 8,
                            "scene_schedule_max_records_per_scene": 64,
                            "scene_test_target_tasks_per_worker": 0,
                            "packed_input_manifest": None,
                            "worker_stall_timeout_seconds": 30,
                        }
                    },
                }
            )

            def fake_run(windows, gpu_ids, process_per_gpu, **kwargs):
                self.assertEqual(tuple(gpu_ids), (2, 5))
                self.assertEqual(process_per_gpu, 2)
                sink = kwargs["result_sink"]
                pending = []
                for window in windows:
                    self.assertEqual(len(window), 2)
                    for tasks in window:
                        for task in tasks:
                            pending.extend(param[0] for param in task.params)
                for path in reversed(pending):
                    sink(path)
                return len(pending)

            with mock.patch.object(
                grasp_module, "_run_scene_local_gpu_pools", side_effect=fake_run
            ):
                result_count = grasp_module._operate_scene_local_grasp(
                    cfg,
                    OmegaConf.to_container(cfg, resolve=True),
                    process_per_gpu=2,
                )
            self.assertEqual(result_count, len(paths) - 1)
            logged = log_path.read_text().splitlines()
            self.assertCountEqual(logged, paths)
            self.assertEqual(len(logged), len(set(logged)))
            self.assertFalse(list(log_path.parent.glob("*.sqlite3")))
            self.assertFalse(list(log_path.parent.glob("*.pending-*.txt")))

    def test_packed_and_normal_have_identical_scene_assignment_and_result_log(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            init_root = root / "init"
            paths, _ = self.create_tree(init_root, templates=3)
            dataset_root = root / "dataset"
            build_dataset(init_root, dataset_root, chunk_records=5)
            manifest_path = dataset_root / "manifest.json"

            captures = {}

            def execute(label):
                def fake_run(windows, gpu_ids, process_per_gpu, **kwargs):
                    self.assertEqual(tuple(gpu_ids), (2, 5))
                    self.assertEqual(process_per_gpu, 2)
                    sink = kwargs["result_sink"]
                    assignments = []
                    sources = []
                    worker_cfgs = []
                    result_count = 0
                    for window_ordinal, window in enumerate(windows):
                        for gpu_index, tasks in enumerate(window):
                            for task in tasks:
                                logical_sources = []
                                for source, worker_cfg, gpu_id in task.params:
                                    self.assertEqual(gpu_id, (2, 5)[gpu_index])
                                    worker_cfgs.append(worker_cfg)
                                    sources.append(source)
                                    logical_sources.append(
                                        source.logical_path
                                        if isinstance(source, PackedRecordRef)
                                        else Path(source).relative_to(init_root).as_posix()
                                    )
                                assignments.append(
                                    (
                                        window_ordinal,
                                        gpu_index,
                                        task.scene_key,
                                        task.chunk_ordinal,
                                        tuple(logical_sources),
                                    )
                                )
                                for source, worker_cfg, _gpu_id in reversed(task.params):
                                    sink(
                                        logical_input_path(worker_cfg["init_dir"], source)
                                        if isinstance(source, PackedRecordRef)
                                        else source
                                    )
                                    result_count += 1
                    captures[label] = (assignments, sources, worker_cfgs)
                    return result_count

                return fake_run

            normal_log = root / "normal-log" / "path_log.txt"
            normal_log.parent.mkdir(parents=True)
            normal_cfg = self.scene_cfg(init_root, normal_log)
            normal_cfg_dict = OmegaConf.to_container(normal_cfg, resolve=True)
            with mock.patch.object(
                grasp_module,
                "_run_scene_local_gpu_pools",
                side_effect=execute("normal"),
            ):
                normal_count = grasp_module._operate_scene_local_grasp(
                    normal_cfg, normal_cfg_dict, process_per_gpu=2
                )

            packed_log = root / "packed-log" / "path_log.txt"
            packed_log.parent.mkdir(parents=True)
            packed_cfg = self.scene_cfg(
                init_root, packed_log, manifest=manifest_path
            )
            packed_cfg_dict = OmegaConf.to_container(packed_cfg, resolve=True)
            with mock.patch.object(
                grasp_module,
                "_run_scene_local_gpu_pools",
                side_effect=execute("packed"),
            ):
                packed_count = grasp_module._operate_scene_local_grasp(
                    packed_cfg, packed_cfg_dict, process_per_gpu=2
                )

            self.assertEqual(normal_count, len(paths))
            self.assertEqual(packed_count, normal_count)
            self.assertEqual(captures["packed"][0], captures["normal"][0])
            self.assertEqual(packed_log.read_bytes(), normal_log.read_bytes())

            packed_sources = captures["packed"][1]
            self.assertTrue(
                all(isinstance(source, PackedRecordRef) for source in packed_sources)
            )
            self.assertEqual(
                set(packed_sources),
                set(PackedDatasetManifest(manifest_path).iter_record_refs()),
            )
            self.assertEqual(packed_cfg_dict["op"]["grasp"]["packed_reader_cache_size"], 2)
            self.assertEqual(packed_cfg.op.grasp.packed_reader_cache_size, 2)
            for worker_cfg in captures["packed"][2]:
                self.assertIsNot(worker_cfg, packed_cfg_dict)
                self.assertGreaterEqual(
                    worker_cfg["op"]["grasp"]["packed_reader_cache_size"], 64
                )

    def test_packed_scene_resume_and_debug_filter_use_logical_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            init_root = root / "init"
            self.create_tree(init_root, templates=3)
            dataset_root = root / "dataset"
            build_dataset(init_root, dataset_root, chunk_records=5)
            manifest_path = dataset_root / "manifest.json"
            records = list(PackedDatasetManifest(manifest_path).iter_record_refs())
            expected_paths = {
                logical_input_path(str(init_root), record) for record in records
            }

            log_path = root / "resume-log" / "path_log.txt"
            log_path.parent.mkdir(parents=True)
            already_done = sorted(expected_paths)[:5]
            log_path.write_text("\n".join(already_done) + "\n")
            cfg = self.scene_cfg(init_root, log_path, manifest=manifest_path)

            observed = []

            def drain(windows, _gpu_ids, _process_per_gpu, **kwargs):
                sink = kwargs["result_sink"]
                pending = []
                for window in windows:
                    for tasks in window:
                        for task in tasks:
                            pending.extend(
                                logical_input_path(param[1]["init_dir"], param[0])
                                for param in task.params
                            )
                for path in reversed(pending):
                    observed.append(path)
                    sink(path)
                return len(pending)

            with mock.patch.object(
                grasp_module, "_run_scene_local_gpu_pools", side_effect=drain
            ):
                count = grasp_module._operate_scene_local_grasp(
                    cfg,
                    OmegaConf.to_container(cfg, resolve=True),
                    process_per_gpu=2,
                )
            self.assertEqual(count, len(expected_paths) - len(already_done))
            self.assertTrue(set(already_done).isdisjoint(observed))
            resumed = log_path.read_text().splitlines()
            self.assertEqual(set(resumed), expected_paths)
            self.assertEqual(len(resumed), len(set(resumed)))

            before = log_path.read_bytes()
            observed.clear()
            with mock.patch.object(
                grasp_module, "_run_scene_local_gpu_pools", side_effect=drain
            ):
                count = grasp_module._operate_scene_local_grasp(
                    cfg,
                    OmegaConf.to_container(cfg, resolve=True),
                    process_per_gpu=2,
                )
            self.assertEqual(count, 0)
            self.assertEqual(observed, [])
            self.assertEqual(log_path.read_bytes(), before)

            debug_log = root / "debug-log" / "path_log.txt"
            debug_log.parent.mkdir(parents=True)
            debug_cfg = self.scene_cfg(
                init_root, debug_log, manifest=manifest_path
            )
            debug_cfg.debug_name = "scene-1/nested"
            observed.clear()
            with mock.patch.object(
                grasp_module, "_run_scene_local_gpu_pools", side_effect=drain
            ):
                count = grasp_module._operate_scene_local_grasp(
                    debug_cfg,
                    OmegaConf.to_container(debug_cfg, resolve=True),
                    process_per_gpu=2,
                )
            expected_debug = {
                path for path in expected_paths if "scene-1/nested" in path
            }
            self.assertEqual(count, len(expected_debug))
            self.assertEqual(set(observed), expected_debug)
            self.assertEqual(set(debug_log.read_text().splitlines()), expected_debug)

    def test_packed_scene_rejects_shards_and_preserves_log_on_bundle_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            init_root = root / "init"
            self.create_tree(init_root, templates=3)
            dataset_root = root / "dataset"
            build_dataset(init_root, dataset_root, chunk_records=5)
            manifest_path = dataset_root / "manifest.json"
            shard_root = root / "shards"
            create_bundle_shards(manifest_path, shard_root, shard_count=2)

            log_path = root / "log" / "path_log.txt"
            log_path.parent.mkdir(parents=True)
            sentinel = str(init_root / "already" / "done.npy") + "\n"
            log_path.write_text(sentinel)
            shard_cfg = self.scene_cfg(
                init_root, log_path, manifest=shard_root / "shard-000.json"
            )
            with mock.patch.object(grasp_module, "_run_scene_local_gpu_pools") as run:
                with self.assertRaisesRegex(PackedInputError, "complete dataset"):
                    grasp_module._operate_scene_local_grasp(
                        shard_cfg,
                        OmegaConf.to_container(shard_cfg, resolve=True),
                        process_per_gpu=2,
                    )
                run.assert_not_called()
            self.assertEqual(log_path.read_text(), sentinel)
            self.assertFalse(list(log_path.parent.glob("*.sqlite3")))

            dataset = PackedDatasetManifest(manifest_path)
            missing_bundle = Path(next(dataset.iter_record_refs()).bundle_path)
            missing_bundle.unlink()
            packed_cfg = self.scene_cfg(
                init_root, log_path, manifest=manifest_path
            )

            def consume(windows, _gpu_ids, _process_per_gpu, **_kwargs):
                for window in windows:
                    for tasks in window:
                        tuple(tasks)
                return 0

            with mock.patch.object(
                grasp_module, "_run_scene_local_gpu_pools", side_effect=consume
            ):
                with self.assertRaisesRegex(PackedInputError, "bundle is missing"):
                    grasp_module._operate_scene_local_grasp(
                        packed_cfg,
                        OmegaConf.to_container(packed_cfg, resolve=True),
                        process_per_gpu=2,
                    )
            self.assertEqual(log_path.read_text(), sentinel)
            self.assertFalse(list(log_path.parent.glob("*.pending-*.txt")))


if __name__ == "__main__":
    unittest.main()
