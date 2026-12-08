import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from tools.production import run_epoch_pipeline


class EpochPipelineBarrierAllGpusTest(unittest.TestCase):
    def setUp(self):
        self.mount_patch = mock.patch.object(
            run_epoch_pipeline,
            "_mount_filesystem_type",
            return_value=("xfs", Path("/tmp")),
        )
        self.mount_patch.start()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.repo = Path(self.temp_dir.name) / "repo"
        (self.repo / "dexonomy").mkdir(parents=True)
        (self.repo / "dexonomy" / "main.py").write_text("# fixture\n")
        tools_dir = self.repo / "tools" / "production"
        tools_dir.mkdir(parents=True)
        mps_wrapper = tools_dir / "run_with_cuda_mps.sh"
        mps_wrapper.write_text("#!/bin/sh\nexec \"$@\"\n")
        mps_wrapper.chmod(0o755)
        self.templates = self.repo / "templates"
        self.templates.mkdir()
        for index in range(run_epoch_pipeline.EXPECTED_TEMPLATE_COUNT):
            (self.templates / f"template_{index:02d}.npy").write_bytes(
                f"immutable-template-{index}".encode("ascii")
            )
        self.scratch_base = Path(self.temp_dir.name) / "job-local-scratch"
        self.scratch_base.mkdir(mode=0o700)
        self.environment = {
            "SLURM_JOB_ID": "900001",
            "SLURM_TMPDIR": str(self.scratch_base),
        }

    def tearDown(self):
        try:
            self.temp_dir.cleanup()
        finally:
            self.mount_patch.stop()

    def _args(self, gpu_csv="0,1,2,3,4,5", run_name="barrier"):
        return run_epoch_pipeline.parse_args(
            [
                "--run-root",
                f"output/{run_name}",
                "--n-cfg",
                "2",
                "--gpus",
                gpu_csv,
                "--stage-mode",
                "barrier_all_gpus",
                "--repo",
                str(self.repo),
                "--template-dir",
                "templates",
                "--dexrun",
                "/bin/true",
            ]
        )

    @staticmethod
    def _override(command, prefix):
        return next(value.split("=", 1)[1] for value in command if value.startswith(prefix))

    def _successful_stage_fake(
        self, epoch_root, events, *, allow_persistent_init=False
    ):
        lock = threading.Lock()

        def fake(command, **kwargs):
            operation = next(value for value in command if value.startswith("op="))
            if operation == "op=init":
                template = self._override(command, "tmpl_name=")
                gpu = self._override(command, "init_gpu=")
                stage_root = Path(self._override(command, "save_dir="))
                with lock:
                    events.append(("init", template, gpu, str(stage_root)))
                self.assertNotEqual(stage_root, epoch_root)
                stage_root.resolve().relative_to(self.scratch_base.resolve())
                init_root = stage_root / "init_data"
                output = init_root / template / "scene_000" / "sample.npy"
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(template.encode("ascii"))
                return

            if operation == "op=grasp_admm":
                stage_root = Path(self._override(command, "save_dir="))
                self.assertNotEqual(stage_root, epoch_root)
                stage_root.resolve().relative_to(self.scratch_base.resolve())
                gpus = self._override(command, "op.grasp.gpus=")
                packed_manifest = Path(
                    self._override(command, "op.grasp.packed_input_manifest=")
                )
                self.assertEqual(
                    packed_manifest,
                    (epoch_root / "packed_init_data" / "manifest.json").resolve(),
                )
                self.assertTrue(packed_manifest.is_file())
                if not allow_persistent_init:
                    self.assertFalse((epoch_root / "init_data").exists())
                with lock:
                    events.append(("grasp", gpus))
                path_log = stage_root / "log" / "grasp_admm_0" / "path_log.txt"
                path_log.parent.mkdir(parents=True, exist_ok=True)
                logical_paths = [
                    logical_path
                    for logical_path, _ in run_epoch_pipeline.ExactNpyDataset(
                        packed_manifest
                    ).iter_raw()
                ]
                logical_root = stage_root / "init_data"
                path_log.write_text(
                    "".join(
                        f"{(logical_root / logical_path).resolve()}\n"
                        for logical_path in logical_paths
                    )
                )
                wave = Path(self._override(command, "grasp_dir="))
                wave.resolve().relative_to(self.scratch_base.resolve())
                relative = Path(logical_paths[0])
                output = wave / relative
                output.parent.mkdir(parents=True, exist_ok=True)
                payload = io.BytesIO()
                np.save(payload, {"n_evo": 0, "fixture": "grasp-result"})
                output.write_bytes(payload.getvalue())
                return

            if operation == "op=eval":
                stage_root = Path(self._override(command, "save_dir="))
                stage_root.resolve().relative_to(self.scratch_base.resolve())
                wave = Path(self._override(command, "grasp_dir="))
                self.assertTrue(
                    (
                        epoch_root
                        / "grasp_data"
                        / "wave_000000"
                        / ".grasp-complete.json"
                    ).is_file()
                )
                with lock:
                    events.append(("eval",))
                path_log = stage_root / "log" / "eval_0" / "path_log.txt"
                path_log.parent.mkdir(parents=True, exist_ok=True)
                grasp_paths = sorted(wave.rglob("*.npy"))
                path_log.write_text("".join(f"{path.resolve()}\n" for path in grasp_paths))
                staged = Path(self._override(command, "new_tmpl_dir="))
                success = Path(self._override(command, "succ_grasp_dir="))
                relative = grasp_paths[0].relative_to(wave)
                staged_output = staged / relative
                success_output = success / relative
                staged_output.parent.mkdir(parents=True, exist_ok=True)
                success_output.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(
                    os.path.relpath(grasp_paths[0], staged_output.parent),
                    staged_output,
                )
                os.symlink(
                    os.path.relpath(grasp_paths[0], success_output.parent),
                    success_output,
                )
                return

            self.fail(f"unexpected operation: {operation}")

        return fake

    def test_barrier_uses_all_six_gpus_in_each_gpu_stage_and_publishes_after_eval(self):
        args = self._args()
        self.assertEqual(args.init_gpus, args.gpus)
        self.assertEqual(args.grasp_gpus, args.gpus)
        repo, run_root, template_dir, hashes, names = run_epoch_pipeline._prepare_run(args)
        epoch_root = run_root / "epochs" / "epoch_00"
        events = []

        with mock.patch.object(
            run_epoch_pipeline,
            "_run_stage",
            side_effect=self._successful_stage_fake(epoch_root, events),
        ):
            storage = run_epoch_pipeline._run_barrier_epoch(
                args=args,
                dexrun="/bin/true",
                repo=repo,
                run_root=run_root,
                epoch_id=0,
                template_names=names,
                environment=self.environment,
                template_dir=template_dir,
                expected_template_hashes=hashes,
            )

        init_events = [event for event in events if event[0] == "init"]
        self.assertEqual(len(init_events), 33)
        assignments = {template: gpu for _, template, gpu, _ in init_events}
        for index, template in enumerate(names):
            self.assertEqual(assignments[template], f"[{args.gpus[index % 6]}]")
        grasp_index = next(index for index, event in enumerate(events) if event[0] == "grasp")
        eval_index = next(index for index, event in enumerate(events) if event[0] == "eval")
        self.assertEqual(grasp_index, 33)
        self.assertEqual(eval_index, 34)
        self.assertEqual(events[grasp_index][1], "[0,1,2,3,4,5]")
        self.assertEqual(list(self.scratch_base.rglob("epoch-*")), [])
        self.assertEqual(storage["counts"]["grasp"], 1)
        self.assertEqual(storage["counts"]["success"], 1)
        self.assertEqual(
            list((epoch_root / "grasp_data").rglob("*.npy")), []
        )
        self.assertEqual(list((epoch_root / "succ_grasp").rglob("*.npy")), [])
        self.assertEqual(
            list((epoch_root / "staged_new_tmpl").rglob("*.npy")), []
        )

        # Catalog publication consumes the compact eligible manifest rather
        # than a persistent staged symlink forest.
        catalog = run_epoch_pipeline._publish_epoch_catalog(
            run_root,
            0,
            eligible_manifest=epoch_root
            / run_epoch_pipeline.ELIGIBLE_MANIFEST_NAME,
        )
        self.assertEqual(catalog["delta_record_count"], 1)
        self.assertEqual(
            run_epoch_pipeline._template_hashes(template_dir),
            hashes,
        )

    def test_crash_at_grasp_resumes_without_relaunching_completed_init(self):
        args = self._args(gpu_csv="0,1", run_name="resume")
        repo, run_root, template_dir, hashes, names = run_epoch_pipeline._prepare_run(args)
        epoch_root = run_root / "epochs" / "epoch_00"
        first_events = []
        successful = self._successful_stage_fake(epoch_root, first_events)

        def fail_first_grasp(command, **kwargs):
            if "op=grasp_admm" in command:
                first_events.append(("grasp_crash",))
                raise run_epoch_pipeline.PipelineError("simulated grasp crash")
            return successful(command, **kwargs)

        with mock.patch.object(run_epoch_pipeline, "_run_stage", side_effect=fail_first_grasp):
            with self.assertRaisesRegex(run_epoch_pipeline.PipelineError, "simulated"):
                run_epoch_pipeline._run_barrier_epoch(
                    args=args,
                    dexrun="/bin/true",
                    repo=repo,
                    run_root=run_root,
                    epoch_id=0,
                    template_names=names,
                    environment=self.environment,
                    template_dir=template_dir,
                    expected_template_hashes=hashes,
                )
        self.assertEqual(sum(event[0] == "init" for event in first_events), 33)

        resumed_events = []
        with mock.patch.object(
            run_epoch_pipeline,
            "_run_stage",
            side_effect=self._successful_stage_fake(epoch_root, resumed_events),
        ):
            run_epoch_pipeline._run_barrier_epoch(
                args=args,
                dexrun="/bin/true",
                repo=repo,
                run_root=run_root,
                epoch_id=0,
                template_names=names,
                environment=self.environment,
                template_dir=template_dir,
                expected_template_hashes=hashes,
            )
        self.assertEqual(sum(event[0] == "init" for event in resumed_events), 0)
        self.assertEqual([event[0] for event in resumed_events], ["grasp", "eval"])

    def test_scratch_loss_after_partial_pack_reruns_init_and_reuses_bundle(self):
        args = self._args(gpu_csv="0,1", run_name="scratch_loss")
        repo, run_root, template_dir, hashes, names = run_epoch_pipeline._prepare_run(args)
        epoch_root = run_root / "epochs" / "epoch_00"
        first_events = []
        real_builder = run_epoch_pipeline.build_exact_npy_dataset
        injected = False

        def fault(point, context):
            nonlocal injected
            if point == "dataset_after_bundle_commit" and not injected:
                injected = True
                raise run_epoch_pipeline.PipelineError(
                    f"simulated partial pack {context['bundle_ordinal']}"
                )

        def faulted_builder(*builder_args, **builder_kwargs):
            builder_kwargs["fault_injector"] = fault
            return real_builder(*builder_args, **builder_kwargs)

        with mock.patch.object(
            run_epoch_pipeline,
            "_run_stage",
            side_effect=self._successful_stage_fake(epoch_root, first_events),
        ), mock.patch.object(
            run_epoch_pipeline,
            "build_exact_npy_dataset",
            side_effect=faulted_builder,
        ):
            with self.assertRaisesRegex(
                run_epoch_pipeline.PipelineError, "partial pack"
            ):
                run_epoch_pipeline._run_barrier_epoch(
                    args=args,
                    dexrun="/bin/true",
                    repo=repo,
                    run_root=run_root,
                    epoch_id=0,
                    template_names=names,
                    environment=self.environment,
                    template_dir=template_dir,
                    expected_template_hashes=hashes,
                )
        self.assertEqual(sum(event[0] == "init" for event in first_events), 33)
        self.assertFalse((epoch_root / "init_data").exists())
        self.assertFalse((epoch_root / "stage_markers" / "init").exists())
        first_bundle = next(
            (epoch_root / "packed_init_data" / "bundles").glob("*.dxnp")
        )
        committed_bundle = (first_bundle.stat().st_ino, first_bundle.read_bytes())
        scratch_epochs = list(self.scratch_base.rglob("epoch-*"))
        self.assertEqual(len(scratch_epochs), 1)
        shutil.rmtree(scratch_epochs[0])  # simulate node-local scratch loss

        resumed_events = []
        resumed_environment = dict(self.environment, SLURM_JOB_ID="900002")
        with mock.patch.object(
            run_epoch_pipeline,
            "_run_stage",
            side_effect=self._successful_stage_fake(epoch_root, resumed_events),
        ):
            run_epoch_pipeline._run_barrier_epoch(
                args=args,
                dexrun="/bin/true",
                repo=repo,
                run_root=run_root,
                epoch_id=0,
                template_names=names,
                environment=resumed_environment,
                template_dir=template_dir,
                expected_template_hashes=hashes,
            )
        self.assertEqual(sum(event[0] == "init" for event in resumed_events), 33)
        self.assertEqual(
            committed_bundle,
            (first_bundle.stat().st_ino, first_bundle.read_bytes()),
        )
        self.assertFalse((epoch_root / "stage_markers" / "init").exists())

    def test_dataset_commit_without_source_bridge_resumes_without_scratch(self):
        args = self._args(gpu_csv="0,1", run_name="manifest_crash")
        repo, run_root, template_dir, hashes, names = run_epoch_pipeline._prepare_run(args)
        epoch_root = run_root / "epochs" / "epoch_00"
        first_events = []
        original_create = run_epoch_pipeline._atomic_json_create_equal
        injected = False

        def crash_before_source_bridge(path, payload):
            nonlocal injected
            if (
                path.name == run_epoch_pipeline.PACKED_INIT_SOURCE_MANIFEST
                and not injected
            ):
                injected = True
                raise run_epoch_pipeline.PipelineError(
                    "simulated crash before source bridge"
                )
            return original_create(path, payload)

        with mock.patch.object(
            run_epoch_pipeline,
            "_run_stage",
            side_effect=self._successful_stage_fake(epoch_root, first_events),
        ), mock.patch.object(
            run_epoch_pipeline,
            "_atomic_json_create_equal",
            side_effect=crash_before_source_bridge,
        ):
            with self.assertRaisesRegex(
                run_epoch_pipeline.PipelineError, "source bridge"
            ):
                run_epoch_pipeline._run_barrier_epoch(
                    args=args,
                    dexrun="/bin/true",
                    repo=repo,
                    run_root=run_root,
                    epoch_id=0,
                    template_names=names,
                    environment=self.environment,
                    template_dir=template_dir,
                    expected_template_hashes=hashes,
                )
        manifest_path = epoch_root / "packed_init_data" / "manifest.json"
        source_bridge = (
            epoch_root
            / "packed_init_data"
            / run_epoch_pipeline.PACKED_INIT_SOURCE_MANIFEST
        )
        self.assertTrue(manifest_path.is_file())
        self.assertFalse(source_bridge.exists())
        for scratch_epoch in self.scratch_base.rglob("epoch-*"):
            shutil.rmtree(scratch_epoch)

        resumed_events = []
        with mock.patch.object(
            run_epoch_pipeline,
            "_run_stage",
            side_effect=self._successful_stage_fake(epoch_root, resumed_events),
        ):
            run_epoch_pipeline._run_barrier_epoch(
                args=args,
                dexrun="/bin/true",
                repo=repo,
                run_root=run_root,
                epoch_id=0,
                template_names=names,
                # The durable init commit survives scratch loss; the next
                # active grasp/eval stage receives a fresh allocation-local
                # tree.
                environment=dict(self.environment, SLURM_JOB_ID="900003"),
                template_dir=template_dir,
                expected_template_hashes=hashes,
            )
        self.assertEqual([event[0] for event in resumed_events], ["grasp", "eval"])
        self.assertTrue(source_bridge.is_file())

    def test_resume_cleans_same_job_owned_scratch_after_pack_cleanup_crash(self):
        args = self._args(gpu_csv="0,1", run_name="cleanup_crash")
        repo, run_root, template_dir, hashes, names = run_epoch_pipeline._prepare_run(args)
        epoch_root = run_root / "epochs" / "epoch_00"
        events = []
        real_cleanup = run_epoch_pipeline._cleanup_init_scratch
        injected = False

        def crash_before_cleanup(scratch_root, owner):
            nonlocal injected
            if not injected:
                injected = True
                raise run_epoch_pipeline.PipelineError("simulated cleanup crash")
            return real_cleanup(scratch_root, owner)

        with mock.patch.object(
            run_epoch_pipeline,
            "_run_stage",
            side_effect=self._successful_stage_fake(epoch_root, events),
        ), mock.patch.object(
            run_epoch_pipeline,
            "_cleanup_init_scratch",
            side_effect=crash_before_cleanup,
        ):
            with self.assertRaisesRegex(
                run_epoch_pipeline.PipelineError, "cleanup crash"
            ):
                run_epoch_pipeline._run_barrier_epoch(
                    args=args,
                    dexrun="/bin/true",
                    repo=repo,
                    run_root=run_root,
                    epoch_id=0,
                    template_names=names,
                    environment=self.environment,
                    template_dir=template_dir,
                    expected_template_hashes=hashes,
                )
        self.assertTrue((epoch_root / "packed_init_data" / "manifest.json").is_file())
        self.assertEqual(len(list(self.scratch_base.rglob("epoch-*"))), 1)

        resumed_events = []
        with mock.patch.object(
            run_epoch_pipeline,
            "_run_stage",
            side_effect=self._successful_stage_fake(epoch_root, resumed_events),
        ):
            run_epoch_pipeline._run_barrier_epoch(
                args=args,
                dexrun="/bin/true",
                repo=repo,
                run_root=run_root,
                epoch_id=0,
                template_names=names,
                environment=self.environment,
                template_dir=template_dir,
                expected_template_hashes=hashes,
            )
        self.assertEqual([event[0] for event in resumed_events], [])
        self.assertEqual(list(self.scratch_base.rglob("epoch-*")), [])

    def test_complete_legacy_tree_is_packed_read_only_without_scratch(self):
        args = self._args(gpu_csv="0,1", run_name="legacy_complete")
        repo, run_root, template_dir, hashes, names = run_epoch_pipeline._prepare_run(args)
        epoch_root = run_root / "epochs" / "epoch_00"
        legacy_output = epoch_root / "init_data" / names[0] / "scene_000" / "sample.npy"
        legacy_output.parent.mkdir(parents=True)
        legacy_output.write_bytes(b"legacy-exact-byte-payload")
        for index, name in enumerate(names):
            run_epoch_pipeline._atomic_json(
                epoch_root / "stage_markers" / "init" / f"template_{index:02d}.json",
                {
                    "version": 1,
                    "epoch": 0,
                    "template_index": index,
                    "template": name,
                    "gpu": args.gpus[index % len(args.gpus)],
                    "completed_at": 1.0 + index,
                },
            )
        protected = [
            legacy_output,
            *sorted((epoch_root / "stage_markers" / "init").glob("*.json")),
        ]
        before = {
            path: (path.stat().st_ino, path.read_bytes()) for path in protected
        }
        events = []
        with mock.patch.object(
            run_epoch_pipeline,
            "_run_stage",
            side_effect=self._successful_stage_fake(
                epoch_root, events, allow_persistent_init=True
            ),
        ):
            run_epoch_pipeline._run_barrier_epoch(
                args=args,
                dexrun="/bin/true",
                repo=repo,
                run_root=run_root,
                epoch_id=0,
                template_names=names,
                environment=self.environment,
                template_dir=template_dir,
                expected_template_hashes=hashes,
            )
        self.assertEqual([event[0] for event in events], ["grasp", "eval"])
        self.assertEqual(
            before,
            {path: (path.stat().st_ino, path.read_bytes()) for path in protected},
        )
        self.assertEqual(
            run_epoch_pipeline.ExactNpyDataset(
                epoch_root / "packed_init_data" / "manifest.json"
            ).record_count,
            1,
        )

    def test_incomplete_legacy_tree_seeds_scratch_and_remains_unchanged(self):
        args = self._args(gpu_csv="0,1", run_name="legacy_incomplete")
        repo, run_root, template_dir, hashes, names = run_epoch_pipeline._prepare_run(args)
        epoch_root = run_root / "epochs" / "epoch_00"
        legacy_output = epoch_root / "init_data" / names[0] / "scene_000" / "sample.npy"
        legacy_output.parent.mkdir(parents=True)
        legacy_output.write_bytes(names[0].encode("ascii"))
        legacy_markers = []
        # template 0 has durable payload and may be seeded.  Template 1 has a
        # real old marker but no surviving payload and must be replayed along
        # with the 31 unmarked templates.
        for index, name in enumerate(names[:2]):
            marker = (
                epoch_root
                / "stage_markers"
                / "init"
                / f"template_{index:02d}.json"
            )
            run_epoch_pipeline._atomic_json(
                marker,
                {
                    "version": 1,
                    "epoch": 0,
                    "template_index": index,
                    "template": name,
                    "gpu": args.gpus[index % len(args.gpus)],
                    "completed_at": 1.0 + index,
                },
            )
            legacy_markers.append(marker)
        before = {
            path: (path.stat().st_ino, path.read_bytes())
            for path in [legacy_output, *legacy_markers]
        }
        events = []
        with mock.patch.object(
            run_epoch_pipeline,
            "_run_stage",
            side_effect=self._successful_stage_fake(
                epoch_root, events, allow_persistent_init=True
            ),
        ):
            run_epoch_pipeline._run_barrier_epoch(
                args=args,
                dexrun="/bin/true",
                repo=repo,
                run_root=run_root,
                epoch_id=0,
                template_names=names,
                environment=self.environment,
                template_dir=template_dir,
                expected_template_hashes=hashes,
            )
        self.assertEqual(sum(event[0] == "init" for event in events), 32)
        self.assertEqual(
            before,
            {
                path: (path.stat().st_ino, path.read_bytes()) for path in before
            },
        )
        self.assertEqual(
            len(list((epoch_root / "stage_markers" / "init").glob("*.json"))),
            2,
        )
        self.assertEqual(
            run_epoch_pipeline.ExactNpyDataset(
                epoch_root / "packed_init_data" / "manifest.json"
            ).record_count,
            33,
        )
        self.assertEqual(list(self.scratch_base.rglob("epoch-*")), [])

    def test_committed_storage_resume_is_immutable_and_does_not_tree_count(self):
        args = self._args(gpu_csv="0,1", run_name="storage_resume")
        repo, run_root, template_dir, hashes, names = run_epoch_pipeline._prepare_run(args)
        epoch_root = run_root / "epochs" / "epoch_00"
        events = []
        with mock.patch.object(
            run_epoch_pipeline,
            "_run_stage",
            side_effect=self._successful_stage_fake(epoch_root, events),
        ):
            first = run_epoch_pipeline._run_barrier_epoch(
                args=args,
                dexrun="/bin/true",
                repo=repo,
                run_root=run_root,
                epoch_id=0,
                template_names=names,
                environment=self.environment,
                template_dir=template_dir,
                expected_template_hashes=hashes,
            )

        committed = sorted(
            path
            for path in epoch_root.rglob("*")
            if path.is_file()
            and (
                "packed_init_data" in path.parts
                or "storage_commits" in path.parts
                or path.name
                in {
                    run_epoch_pipeline.ELIGIBLE_MANIFEST_NAME,
                    run_epoch_pipeline.STORAGE_SUMMARY_NAME,
                }
            )
        )
        before = {
            path: (path.stat().st_ino, run_epoch_pipeline._sha256(path))
            for path in committed
        }

        def no_stage(*_args, **_kwargs):
            self.fail("committed resume relaunched a compute stage")

        with mock.patch.object(run_epoch_pipeline, "_run_stage", side_effect=no_stage), mock.patch.object(
            run_epoch_pipeline,
            "_count_npy",
            side_effect=AssertionError("barrier resume used a recursive tree count"),
        ):
            second = run_epoch_pipeline._run_barrier_epoch(
                args=args,
                dexrun="/bin/true",
                repo=repo,
                run_root=run_root,
                epoch_id=0,
                template_names=names,
                environment=self.environment,
                template_dir=template_dir,
                expected_template_hashes=hashes,
            )
        self.assertEqual(second, first)
        self.assertEqual(
            {
                path: (path.stat().st_ino, run_epoch_pipeline._sha256(path))
                for path in committed
            },
            before,
        )

    def test_crash_after_result_commit_recovers_from_commit_without_grasp_rerun(self):
        args = self._args(gpu_csv="0,1", run_name="result_commit_crash")
        repo, run_root, template_dir, hashes, names = run_epoch_pipeline._prepare_run(args)
        epoch_root = run_root / "epochs" / "epoch_00"
        events = []
        stage_fake = self._successful_stage_fake(epoch_root, events)
        original_atomic_json = run_epoch_pipeline._atomic_json
        injected = False

        def crash_before_grasp_marker(path, payload):
            nonlocal injected
            if path.name == ".grasp-complete.json" and not injected:
                injected = True
                raise run_epoch_pipeline.PipelineError(
                    "simulated crash after result commit"
                )
            return original_atomic_json(path, payload)

        with mock.patch.object(run_epoch_pipeline, "_run_stage", side_effect=stage_fake), mock.patch.object(
            run_epoch_pipeline, "_atomic_json", side_effect=crash_before_grasp_marker
        ):
            with self.assertRaisesRegex(
                run_epoch_pipeline.PipelineError, "after result commit"
            ):
                run_epoch_pipeline._run_barrier_epoch(
                    args=args,
                    dexrun="/bin/true",
                    repo=repo,
                    run_root=run_root,
                    epoch_id=0,
                    template_names=names,
                    environment=self.environment,
                    template_dir=template_dir,
                    expected_template_hashes=hashes,
                )
        self.assertTrue(
            (epoch_root / "storage_commits" / "grasp" / "result-000000.dxgr").is_file()
        )
        self.assertFalse(
            (epoch_root / "grasp_data" / "wave_000000" / ".grasp-complete.json").exists()
        )
        scratch_epochs = list(self.scratch_base.rglob("epoch-*"))
        self.assertEqual(len(scratch_epochs), 1)
        shutil.rmtree(scratch_epochs[0])

        resumed_events = []
        with mock.patch.object(
            run_epoch_pipeline,
            "_run_stage",
            side_effect=self._successful_stage_fake(epoch_root, resumed_events),
        ):
            run_epoch_pipeline._run_barrier_epoch(
                args=args,
                dexrun="/bin/true",
                repo=repo,
                run_root=run_root,
                epoch_id=0,
                template_names=names,
                environment=dict(self.environment, SLURM_JOB_ID="900004"),
                template_dir=template_dir,
                expected_template_hashes=hashes,
            )
        self.assertEqual([event[0] for event in resumed_events], ["eval"])
        marker = json.loads(
            (
                epoch_root
                / "grasp_data"
                / "wave_000000"
                / ".grasp-complete.json"
            ).read_text()
        )
        self.assertTrue(marker["recovered_from_commits"])
        self.assertFalse(marker["recovered_from_path_log"])

    def test_marker_locks_barrier_signature_and_all_gpu_topology(self):
        args = self._args(gpu_csv="3,5", run_name="marker")
        run_epoch_pipeline._prepare_run(args)
        marker_path = self.repo / "output" / "marker" / ".epoch-pipeline.json"
        marker = json.loads(marker_path.read_text())
        self.assertEqual(marker["version"], 5)
        self.assertEqual(
            marker["pipeline_signature"],
            "dexonomy_epoch_pipeline_v5:barrier_all_gpus:catalog_v1:"
            "sharpa_exact_scene_local_mps_v1",
        )
        self.assertEqual(marker["execution"]["stage_mode"], "barrier_all_gpus")
        self.assertEqual(
            marker["execution"]["stage_protocol"],
            "strict_init_grasp_eval_barrier_v1",
        )
        self.assertEqual(marker["execution"]["all_gpus"], [3, 5])
        self.assertEqual(marker["execution"]["init_gpus"], [3, 5])
        self.assertEqual(marker["execution"]["grasp_gpus"], [3, 5])

        resume = self._args(gpu_csv="3,5", run_name="marker")
        resume.resume = True
        run_epoch_pipeline._prepare_run(resume)
        resume.gpus = (3, 5, 7)
        resume.init_gpus = resume.gpus
        resume.grasp_gpus = resume.gpus
        with self.assertRaisesRegex(
            run_epoch_pipeline.PipelineError,
            "resume configuration does not match",
        ):
            run_epoch_pipeline._prepare_run(resume)

    def test_template_hash_guard_stops_before_grasp(self):
        args = self._args(gpu_csv="0,1", run_name="hash_guard")
        repo, run_root, template_dir, hashes, names = run_epoch_pipeline._prepare_run(args)
        epoch_root = run_root / "epochs" / "epoch_00"
        events = []
        successful = self._successful_stage_fake(epoch_root, events)
        mutation_lock = threading.Lock()
        mutated = False

        def mutate_during_init(command, **kwargs):
            nonlocal mutated
            result = successful(command, **kwargs)
            if "op=init" in command:
                with mutation_lock:
                    if not mutated:
                        (template_dir / "template_00.npy").write_bytes(b"changed")
                        mutated = True
            return result

        with mock.patch.object(
            run_epoch_pipeline, "_run_stage", side_effect=mutate_during_init
        ):
            with self.assertRaisesRegex(
                run_epoch_pipeline.PipelineError,
                "original template SHA256 guard failed",
            ):
                run_epoch_pipeline._run_barrier_epoch(
                    args=args,
                    dexrun="/bin/true",
                    repo=repo,
                    run_root=run_root,
                    epoch_id=0,
                    template_names=names,
                    environment=self.environment,
                    template_dir=template_dir,
                    expected_template_hashes=hashes,
                )
        self.assertFalse(any(event[0] == "grasp" for event in events))

    def test_barrier_rejects_disjoint_role_flags(self):
        production_default = run_epoch_pipeline.parse_args(
            [
                "--run-root",
                "output/default",
                "--n-cfg",
                "1",
                "--gpus",
                "0,1",
            ]
        )
        self.assertEqual(production_default.stage_mode, "barrier_all_gpus")
        self.assertEqual(production_default.init_gpus, (0, 1))
        self.assertEqual(production_default.grasp_gpus, (0, 1))

        with self.assertRaises(SystemExit):
            run_epoch_pipeline.parse_args(
                [
                    "--run-root",
                    "output/reject",
                    "--n-cfg",
                    "1",
                    "--gpus",
                    "0,1",
                    "--stage-mode",
                    "barrier_all_gpus",
                    "--init-gpus",
                    "0",
                ]
            )

    def test_validated_grasp_profile_is_direct_and_not_switchable(self):
        args = self._args(gpu_csv="0,1", run_name="profile")
        command = run_epoch_pipeline._grasp_command(
            "/bin/true",
            epoch_root=self.repo / "epoch",
            wave_grasp_dir=self.repo / "epoch" / "grasp",
            wave_debug_dir=self.repo / "epoch" / "debug",
            args=args,
        )
        self.assertEqual(
            command[0],
            str((self.repo / "tools" / "production" / "run_with_cuda_mps.sh").resolve()),
        )
        self.assertEqual(command[1], "/bin/true")
        overrides = {
            item.split("=", 1)[0]: item.split("=", 1)[1]
            for item in command
            if item.startswith("op.grasp.")
        }
        self.assertEqual(overrides["op.grasp.worker_pool_mode"], "isolated_per_gpu")
        self.assertEqual(overrides["op.grasp.mesh_query_backend"], "warp_raw")
        self.assertEqual(overrides["op.grasp.mesh_task_schedule"], "scene_local")
        self.assertEqual(
            overrides["op.grasp.scene_test_target_tasks_per_worker"], "0"
        )
        self.assertEqual(overrides["op.grasp.mujoco_model_backend"], "scene_cache")
        self.assertEqual(overrides["op.grasp.mujoco_model_cache_size"], "1")
        self.assertEqual(overrides["op.grasp.qp_backend"], "clarabel_cpu")
        self.assertEqual(overrides["op.grasp.runtime_backend"], "exact_cache")
        self.assertEqual(overrides["op.grasp.step"], "100")

        common = [
            "--run-root",
            "output/reject-profile-switch",
            "--n-cfg",
            "1",
            "--gpus",
            "0,1",
        ]
        with self.assertRaises(SystemExit):
            run_epoch_pipeline.parse_args(
                [*common, "--grasp-worker-pool-mode", "reference"]
            )
        with self.assertRaises(SystemExit):
            run_epoch_pipeline.parse_args([*common, "--grasp-mps"])
        for key, value in (
            ("op.grasp.mesh_task_schedule", "unordered"),
            ("+op.grasp.qp_backend", "clarabel_direct"),
            ("++op.grasp.mujoco_model_backend", "fresh_compile"),
            ("op.grasp.scene_test_target_tasks_per_worker", "8"),
        ):
            with self.subTest(key=key), self.assertRaises(SystemExit):
                run_epoch_pipeline.parse_args(
                    [*common, "--grasp-override", f"{key}={value}"]
                )


if __name__ == "__main__":
    unittest.main()
