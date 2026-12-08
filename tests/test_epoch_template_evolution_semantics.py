import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

import dexonomy.op.gen_grasp_admm as grasp_module
from dexonomy.op.gen_grasp_admm import SceneTaskChunk
from dexonomy.util.template_catalog import TemplateCatalogReader
from tools.production import run_epoch_pipeline


def _override(command, prefix):
    return next(
        value.split("=", 1)[1]
        for value in command
        if value.startswith(prefix)
    )


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _batch2_config(init_dir):
    return {
        "init_dir": str(init_dir),
        "strict_worker_errors": True,
        "hand_name": "sharpa",
        "legacy_api": False,
        "tmpl_upd_mode": "hybrid",
        "op": {
            "grasp": {
                "device": "cuda",
                "packed_reader_cache_size": 2,
                "mesh_query_backend": "warp_raw",
                "mujoco_model_backend": "scene_cache",
                "step": 100,
                "step_obj": 1,
                "step_hand": 1,
                "substep": 10,
                "rho_admm": 1e3,
                "lr_obj": 2e-4,
                "square_res": True,
                "fix_hand_local_cp": False,
                "qp_backend": "clarabel_cpu",
                "runtime_backend": "exact_cache",
                "opt_miu_coef": [0.1, 0.0],
            }
        },
    }


def _grasp_record(nc, token):
    return {
        "hand_cbody": [f"body-{token}-{index}" for index in range(nc)],
        "hand_cpn_w": np.full((nc, 6), token, dtype=np.float64),
        "obj_cpn_w": np.full((nc, 6), token + 0.5, dtype=np.float64),
        "grasp_qpos": np.asarray([[token]], dtype=np.float32),
        "ext_wrench": np.zeros(6, dtype=np.float64),
        "ext_center": np.zeros(3, dtype=np.float64),
    }


class EpochEvolutionFixture(unittest.TestCase):
    def setUp(self):
        self.mount_patch = mock.patch.object(
            run_epoch_pipeline,
            "_mount_filesystem_type",
            return_value=("xfs", Path("/tmp")),
        )
        self.mount_patch.start()
        self.temporary = tempfile.TemporaryDirectory()
        self.repo = Path(self.temporary.name) / "repo"
        (self.repo / "dexonomy").mkdir(parents=True)
        (self.repo / "dexonomy" / "main.py").write_text("# fixture\n")
        tools = self.repo / "tools" / "production"
        tools.mkdir(parents=True)
        wrapper = tools / "run_with_cuda_mps.sh"
        wrapper.write_text("#!/bin/sh\nexec \"$@\"\n")
        wrapper.chmod(0o755)
        self.templates = self.repo / "templates"
        self.templates.mkdir()
        for index in range(run_epoch_pipeline.EXPECTED_TEMPLATE_COUNT):
            (self.templates / f"template_{index:02d}.npy").write_bytes(
                f"immutable-{index}".encode("ascii")
            )
        self.original_hashes = run_epoch_pipeline._template_hashes(
            self.templates
        )
        self.scratch_base = Path(self.temporary.name) / "job-local-scratch"
        self.scratch_base.mkdir(mode=0o700)
        self.environment_patch = mock.patch.dict(
            os.environ,
            {
                "SLURM_JOB_ID": "evolution-unit-9001",
                "SLURM_TMPDIR": str(self.scratch_base),
            },
        )
        self.environment_patch.start()

    def tearDown(self):
        try:
            self.environment_patch.stop()
            self.temporary.cleanup()
        finally:
            self.mount_patch.stop()

    def argv(self, run_name, *, resume=False):
        values = [
            "--run-root",
            f"output/{run_name}",
            "--n-cfg",
            "2",
            "--gpus",
            "0,1",
            "--stage-mode",
            "barrier_all_gpus",
            "--repo",
            str(self.repo),
            "--template-dir",
            "templates",
            "--dexrun",
            "/bin/true",
        ]
        if resume:
            values.append("--resume")
        return values

    @staticmethod
    def generated_templates(epoch_id):
        # Counts and contact dimensions deliberately differ between epochs.
        if epoch_id == 0:
            return (
                ("template_00/epoch-00-scene/000.npy", 2),
                ("template_01/epoch-00-scene/000.npy", 5),
                ("template_02/epoch-00-scene/000.npy", 11),
            )
        if epoch_id == 1:
            return (
                ("template_00/epoch-01-scene/000.npy", 3),
                ("template_01/epoch-01-scene/000.npy", 8),
            )
        raise AssertionError(f"unexpected fixture epoch {epoch_id}")

    def stage_fake(self, run_root, events, init_visibility):
        lock = threading.Lock()

        def fake(command, **_kwargs):
            operation = next(value for value in command if value.startswith("op="))
            stage_root = Path(_override(command, "save_dir="))
            if operation == "op=init":
                epoch_id = int(_override(command, "op.epoch_offset="))
                epoch_root = run_root / "epochs" / f"epoch_{epoch_id:02d}"
            else:
                epoch_id = int(stage_root.name.rsplit("-", 1)[1])
                epoch_root = run_root / "epochs" / f"epoch_{epoch_id:02d}"

            if operation == "op=init":
                catalog_args = [
                    value.split("=", 1)[1]
                    for value in command
                    if value.startswith("+tmpl_catalog_path=")
                ]
                if catalog_args:
                    with TemplateCatalogReader(Path(catalog_args[0])) as reader:
                        through_epoch = reader.epoch
                        visible_entries = tuple(
                            sorted(ref.logical_path for ref in reader.iter_refs())
                        )
                else:
                    through_epoch = -1
                    visible_entries = ()
                template_name = _override(command, "tmpl_name=")
                with lock:
                    init_visibility.setdefault(epoch_id, []).append(
                        {
                            "template": template_name,
                            "through_epoch": through_epoch,
                            "entries": visible_entries,
                        }
                    )
                    events.append(("init", epoch_id, template_name))

                # Per-original-template candidate counts are 1, 2, or 3, not
                # a baked-in ten.  Each command writes disjoint logical paths.
                template_index = int(template_name.rsplit("_", 1)[1])
                record_count = 1 + template_index % 3
                for record_index in range(record_count):
                    path = (
                        stage_root
                        / "init_data"
                        / template_name
                        / f"epoch-{epoch_id:02d}-scene"
                        / f"{record_index:03d}.npy"
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(
                        path,
                        _grasp_record(
                            2 + (template_index + record_index) % 7,
                            template_index + record_index / 10,
                        ),
                    )
                return

            if operation == "op=grasp_admm":
                packed_manifest = Path(
                    _override(command, "op.grasp.packed_input_manifest=")
                )
                inputs = [
                    (stage_root / "init_data" / logical_path).resolve()
                    for logical_path, _payload in run_epoch_pipeline.ExactNpyDataset(
                        packed_manifest
                    ).iter_raw()
                ]
                path_log = (
                    stage_root / "log" / "grasp_admm_0" / "path_log.txt"
                )
                path_log.parent.mkdir(parents=True, exist_ok=True)
                path_log.write_text(
                    "".join(f"{path.resolve()}\n" for path in inputs)
                )
                wave = Path(_override(command, "grasp_dir="))
                for ordinal, (relative, nc) in enumerate(
                    self.generated_templates(epoch_id)
                ):
                    output = wave / relative
                    output.parent.mkdir(parents=True, exist_ok=True)
                    np.save(output, _grasp_record(nc, epoch_id * 100 + ordinal))
                with lock:
                    events.append(("grasp", epoch_id, len(inputs)))
                return

            if operation == "op=eval":
                wave = Path(_override(command, "grasp_dir="))
                outputs = sorted(wave.rglob("*.npy"))
                path_log = stage_root / "log" / "eval_0" / "path_log.txt"
                path_log.parent.mkdir(parents=True, exist_ok=True)
                path_log.write_text(
                    "".join(f"{path.resolve()}\n" for path in outputs)
                )
                staged = Path(_override(command, "new_tmpl_dir="))
                success = Path(_override(command, "succ_grasp_dir="))
                for output in outputs:
                    relative = output.relative_to(wave)
                    link = staged / relative
                    success_link = success / relative
                    link.parent.mkdir(parents=True, exist_ok=True)
                    success_link.parent.mkdir(parents=True, exist_ok=True)
                    os.symlink(os.path.relpath(output, link.parent), link)
                    os.symlink(
                        os.path.relpath(output, success_link.parent), success_link
                    )

                # Even after eval has produced all staged links, only the
                # preceding epoch's immutable catalog can be visible.
                visible_path = run_epoch_pipeline._catalog_for_init(run_root, epoch_id)
                if visible_path is None:
                    visible_epoch, visible_entries = -1, ()
                else:
                    with TemplateCatalogReader(visible_path) as reader:
                        visible_epoch = reader.epoch
                        visible_entries = tuple(
                            sorted(ref.logical_path for ref in reader.iter_refs())
                        )
                with lock:
                    events.append(
                        (
                            "eval",
                            epoch_id,
                            visible_epoch,
                            visible_entries,
                        )
                    )
                return

            self.fail(f"unexpected operation: {operation}")

        return fake

    def test_new_templates_become_visible_only_after_eval_publish_boundary(self):
        run_root = self.repo / "output" / "evolution"
        events = []
        init_visibility = {}
        original_publish = run_epoch_pipeline._publish_epoch_catalog

        def publish(root, epoch_id, *, eligible_manifest=None):
            eval_marker = (
                root
                / "epochs"
                / f"epoch_{epoch_id:02d}"
                / "grasp_data"
                / "wave_000000"
                / ".eval-complete.json"
            )
            self.assertTrue(eval_marker.is_file())
            events.append(("publish-start", epoch_id))
            catalog = original_publish(
                root, epoch_id, eligible_manifest=eligible_manifest
            )
            events.append(
                ("publish-end", epoch_id, catalog["total_record_count"])
            )
            return catalog

        with (
            mock.patch.object(run_epoch_pipeline, "TOTAL_EPOCHS", 2),
            mock.patch.object(
                run_epoch_pipeline,
                "_run_stage",
                side_effect=self.stage_fake(run_root, events, init_visibility),
            ),
            mock.patch.object(
                run_epoch_pipeline,
                "_publish_epoch_catalog",
                side_effect=publish,
            ),
        ):
            self.assertEqual(
                run_epoch_pipeline.main(self.argv("evolution")), 0
            )

        self.assertEqual(set(init_visibility), {0, 1})
        self.assertEqual(len(init_visibility[0]), 33)
        self.assertEqual(len(init_visibility[1]), 33)
        self.assertTrue(
            all(item["through_epoch"] == -1 for item in init_visibility[0])
        )
        self.assertTrue(all(item["entries"] == () for item in init_visibility[0]))

        epoch0_names = tuple(
            sorted(relative for relative, _nc in self.generated_templates(0))
        )
        self.assertTrue(
            all(item["through_epoch"] == 0 for item in init_visibility[1])
        )
        self.assertTrue(
            all(item["entries"] == epoch0_names for item in init_visibility[1])
        )

        eval0 = next(event for event in events if event[:2] == ("eval", 0))
        eval1 = next(event for event in events if event[:2] == ("eval", 1))
        self.assertEqual(eval0[2:], (-1, ()))
        self.assertEqual(eval1[2:], (0, epoch0_names))
        eval0_index = events.index(eval0)
        publish0_start = events.index(("publish-start", 0))
        publish0_end = next(
            index
            for index, event in enumerate(events)
            if event[:2] == ("publish-end", 0)
        )
        epoch1_first_init = next(
            index
            for index, event in enumerate(events)
            if event[:2] == ("init", 1)
        )
        self.assertLess(eval0_index, publish0_start)
        self.assertLess(publish0_start, publish0_end)
        self.assertLess(publish0_end, epoch1_first_init)

        catalog0 = run_epoch_pipeline._validate_catalog(
            run_epoch_pipeline._catalog_path(run_root, 0), expected_epoch=0
        )
        catalog1 = run_epoch_pipeline._validate_catalog(
            run_epoch_pipeline._catalog_path(run_root, 1), expected_epoch=1
        )
        self.assertEqual(catalog0["total_record_count"], 3)
        self.assertEqual(catalog1["total_record_count"], 5)
        for epoch_id in (0, 1):
            epoch_root = run_root / "epochs" / f"epoch_{epoch_id:02d}"
            checkpoint = json.loads((epoch_root / "checkpoint.json").read_text())
            storage_summary_path = epoch_root / run_epoch_pipeline.STORAGE_SUMMARY_NAME
            storage_summary = json.loads(storage_summary_path.read_text())
            self.assertEqual(
                checkpoint["epoch_storage_summary_sha256"],
                run_epoch_pipeline._sha256(storage_summary_path),
            )
            self.assertEqual(
                checkpoint["eligible_manifest_id"],
                storage_summary["eligible"]["eligible_manifest_id"],
            )
            for key in ("init", "grasp", "success", "staged_templates"):
                self.assertEqual(
                    checkpoint["counts"][key], storage_summary["counts"][key]
                )
        expected_nc = {
            **dict(self.generated_templates(0)),
            **dict(self.generated_templates(1)),
        }
        observed_nc = {}
        with TemplateCatalogReader(
            run_epoch_pipeline._catalog_path(run_root, 1)
        ) as reader:
            for ref in reader.iter_refs():
                record = reader.load_dict(ref)
                observed_nc[ref.logical_path] = len(record["hand_cbody"])
        self.assertEqual(observed_nc, expected_nc)
        self.assertEqual(
            run_epoch_pipeline._template_hashes(self.templates),
            self.original_hashes,
        )

    def test_resume_after_publish_rebuilds_same_snapshot_without_reconsuming(self):
        run_root = self.repo / "output" / "resume-evolution"
        first_events = []
        first_visibility = {}
        original_atomic_json = run_epoch_pipeline._atomic_json
        crashed = False

        def crash_after_publish(path, payload):
            nonlocal crashed
            if (
                not crashed
                and path == run_root / "epochs" / "epoch_00" / "checkpoint.json"
                and isinstance(payload, dict)
                and payload.get("status") == "completed"
            ):
                crashed = True
                raise run_epoch_pipeline.PipelineError(
                    "simulated crash after snapshot publication"
                )
            return original_atomic_json(path, payload)

        with (
            mock.patch.object(run_epoch_pipeline, "TOTAL_EPOCHS", 1),
            mock.patch.object(
                run_epoch_pipeline,
                "_run_stage",
                side_effect=self.stage_fake(
                    run_root, first_events, first_visibility
                ),
            ),
            mock.patch.object(
                run_epoch_pipeline,
                "_atomic_json",
                side_effect=crash_after_publish,
            ),
        ):
            self.assertEqual(
                run_epoch_pipeline.main(self.argv("resume-evolution")), 1
            )
        self.assertTrue(crashed)
        catalog_path = run_epoch_pipeline._catalog_path(run_root, 0)
        catalog_bytes = catalog_path.read_bytes()
        catalog_hash = _sha256(catalog_path)
        epoch_root = run_root / "epochs" / "epoch_00"
        self.assertFalse((epoch_root / "log/grasp_admm_0/path_log.txt").exists())
        self.assertFalse((epoch_root / "log/eval_0/path_log.txt").exists())
        commit_paths = sorted(
            path
            for path in epoch_root.rglob("*")
            if path.is_file()
            and (
                "storage_commits" in path.parts
                or path.name
                in {
                    run_epoch_pipeline.ELIGIBLE_MANIFEST_NAME,
                    run_epoch_pipeline.STORAGE_SUMMARY_NAME,
                }
            )
        )
        commit_bytes = {path: path.read_bytes() for path in commit_paths}

        resumed_stage_calls = []
        with (
            mock.patch.object(run_epoch_pipeline, "TOTAL_EPOCHS", 1),
            mock.patch.object(
                run_epoch_pipeline,
                "_run_stage",
                side_effect=lambda *args, **kwargs: resumed_stage_calls.append(
                    (args, kwargs)
                ),
            ),
        ):
            self.assertEqual(
                run_epoch_pipeline.main(
                    self.argv("resume-evolution", resume=True)
                ),
                0,
            )

        self.assertEqual(resumed_stage_calls, [])
        self.assertEqual(catalog_path.read_bytes(), catalog_bytes)
        self.assertEqual(_sha256(catalog_path), catalog_hash)
        self.assertEqual(
            {path: path.read_bytes() for path in commit_paths}, commit_bytes
        )
        checkpoint = run_epoch_pipeline._read_json(
            run_root / "epochs" / "epoch_00" / "checkpoint.json"
        )
        self.assertEqual(checkpoint["status"], "completed")
        self.assertEqual(checkpoint["published_catalog_sha256"], catalog_hash)
        self.assertEqual(
            run_epoch_pipeline._template_hashes(self.templates),
            self.original_hashes,
        )

    def test_completed_checkpoint_is_not_overwritten_when_catalog_validation_fails(self):
        run_root = self.repo / "output" / "completed-validation"
        with (
            mock.patch.object(run_epoch_pipeline, "TOTAL_EPOCHS", 1),
            mock.patch.object(
                run_epoch_pipeline,
                "_run_stage",
                side_effect=self.stage_fake(run_root, [], {}),
            ),
        ):
            self.assertEqual(
                run_epoch_pipeline.main(self.argv("completed-validation")), 0
            )

        checkpoint_path = run_root / "epochs/epoch_00/checkpoint.json"
        checkpoint_bytes = checkpoint_path.read_bytes()
        catalog_path = run_epoch_pipeline._catalog_path(run_root, 0)
        catalog = json.loads(catalog_path.read_text())
        catalog["catalog_id"] = "0" * 64
        catalog_path.write_text(json.dumps(catalog, sort_keys=True) + "\n")

        with mock.patch.object(run_epoch_pipeline, "TOTAL_EPOCHS", 1):
            self.assertEqual(
                run_epoch_pipeline.main(
                    self.argv("completed-validation", resume=True)
                ),
                1,
            )
        self.assertEqual(checkpoint_path.read_bytes(), checkpoint_bytes)
        self.assertEqual(
            run_epoch_pipeline._read_json(checkpoint_path)["status"], "completed"
        )


class DynamicWorkerEvolutionTest(unittest.TestCase):
    def test_variable_template_records_and_nc_have_no_33_by_10_dependency(self):
        with tempfile.TemporaryDirectory() as temporary:
            init_root = Path(temporary) / "init_data"
            per_template_counts = (1, 3, 2, 4, 1)
            contact_counts = (2, 3, 2, 5, 3, 7, 5, 7, 7, 9, 9)
            cursor = 0
            path_to_nc = {}
            for template_index, record_count in enumerate(per_template_counts):
                for record_index in range(record_count):
                    nc = contact_counts[cursor]
                    cursor += 1
                    path = (
                        init_root
                        / f"template-{template_index:02d}"
                        / "shared"
                        / "pose"
                        / f"{record_index:03d}.npy"
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(path, _grasp_record(nc, cursor))
                    path_to_nc[str(path)] = nc

            units = list(
                grasp_module._iter_normal_scene_units(
                    str(init_root),
                    max_templates=128,
                    max_records_per_scene=4096,
                )
            )
            self.assertEqual(len(units), 1)
            self.assertEqual(units[0].scene_key, ("shared", "pose"))
            self.assertEqual(len(units[0].input_sources), 11)
            self.assertNotEqual(len(per_template_counts), 33)
            self.assertNotIn(10, per_template_counts)

            cfg = _batch2_config(init_root)
            chunk = SceneTaskChunk(
                units[0].scene_key,
                0,
                tuple((path, cfg, 0) for path in units[0].input_sources),
            )
            pair_calls = []
            scalar_calls = []
            load_calls = []
            real_load = np.load

            def tracked_load(path, allow_pickle):
                load_calls.append(str(path))
                return real_load(path, allow_pickle=allow_pickle)

            def consume(param):
                path, data, _seconds = grasp_module._consume_grasp_record(
                    param, param[1], param[1]["op"]["grasp"]
                )
                return path, len(data["hand_cbody"])

            def pair(params):
                values = tuple(consume(param) for param in params)
                pair_calls.append(values)
                return [path for path, _nc in values]

            def scalar(param):
                value = consume(param)
                scalar_calls.append(value)
                return value[0]

            with (
                mock.patch.object(
                    grasp_module.np, "load", side_effect=tracked_load
                ),
                mock.patch.object(
                    grasp_module, "_batch2_grasp", side_effect=pair
                ),
                mock.patch.object(
                    grasp_module, "_scene_scalar_grasp", side_effect=scalar
                ),
                mock.patch.object(grasp_module, "_ensure_isolated_grasp_worker"),
            ):
                results = grasp_module._isolated_scene_chunk_worker(chunk)

            canonical = list(units[0].input_sources)
            self.assertEqual(results, canonical)
            self.assertEqual(load_calls, canonical)
            self.assertEqual(len(pair_calls), 5)
            self.assertEqual(len(scalar_calls), 1)
            self.assertTrue(
                all(first[1] == second[1] for first, second in pair_calls)
            )
            self.assertEqual(scalar_calls[0][1], 7)
            observed = {
                path: nc
                for pair_values in pair_calls
                for path, nc in pair_values
            }
            observed.update(dict(scalar_calls))
            self.assertEqual(observed, path_to_nc)


if __name__ == "__main__":
    unittest.main()
