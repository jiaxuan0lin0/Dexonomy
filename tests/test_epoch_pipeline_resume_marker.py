import copy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from tools.production import run_epoch_pipeline


class EpochPipelineResumeMarkerTest(unittest.TestCase):
    def setUp(self):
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
                f"template-{index}".encode("ascii")
            )
        self.argv = [
            "--run-root",
            "output/run",
            "--n-cfg",
            "20",
            "--gpus",
            "0,1,2",
            "--stage-mode",
            "streaming_disjoint",
            "--init-gpus",
            "0",
            "--grasp-gpus",
            "1,2",
            "--repo",
            str(self.repo),
            "--template-dir",
            "templates",
            "--dexrun",
            "/bin/true",
            "--init-workers",
            "4",
            "--eval-workers",
            "5",
            "--processes-per-grasp-gpu",
            "6",
            "--mesh-cache-size",
            "32",
            "--poll-seconds",
            "0.25",
        ]

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_marker_records_execution_topology_and_rejects_any_change(self):
        initial = run_epoch_pipeline.parse_args(self.argv)
        run_epoch_pipeline._prepare_run(initial)
        marker_path = self.repo / "output" / "run" / ".epoch-pipeline.json"
        marker = json.loads(marker_path.read_text())
        self.assertEqual(marker["version"], 5)
        self.assertEqual(
            marker["pipeline_signature"],
            "dexonomy_epoch_pipeline_v5:streaming_disjoint:catalog_v1:"
            "sharpa_exact_scene_local_mps_v1",
        )
        self.assertEqual(
            marker["execution"],
            {
                "stage_mode": "streaming_disjoint",
                "stage_protocol": "streaming_disjoint_v1",
                "all_gpus": [0, 1, 2],
                "init_gpus": [0],
                "grasp_gpus": [1, 2],
                "init_workers": 4,
                "eval_workers": 5,
                "processes_per_grasp_gpu": 6,
                "grasp_profile": "sharpa_exact_scene_local_mps_v1",
                "grasp_worker_pool_mode": "isolated_per_gpu",
                "grasp_mps": True,
                "grasp_mps_scope": "job_private",
                "scene_task_unit": "whole_scene",
                "mesh_cache_size": 32,
                "poll_seconds": 0.25,
            },
        )
        self.assertEqual(marker["initialization"]["deterministic_seed"], 12)
        self.assertTrue(marker["initialization"]["deterministic_catalog"])
        self.assertFalse(marker["initialization"]["legacy_buffer_limit_applies"])
        self.assertEqual(
            marker["initialization"]["resume_protocol"],
            "whole_template_exact_recompute_v1",
        )
        self.assertEqual(
            marker["initialization"]["gpu_assignment"],
            "round_robin_template_index_v1",
        )

        identical = run_epoch_pipeline.parse_args([*self.argv, "--resume"])
        run_epoch_pipeline._prepare_run(identical)

        def change_gpu_partition(args):
            args.init_gpus = (0, 1)
            args.grasp_gpus = (2,)

        def change_all_gpus(args):
            args.gpus = (0, 1, 3)
            args.init_gpus = (0,)
            args.grasp_gpus = (1, 3)

        mutations = {
            "stage_mode": lambda args: setattr(
                args, "stage_mode", "barrier_all_gpus"
            ),
            "init_workers": lambda args: setattr(args, "init_workers", 7),
            "eval_workers": lambda args: setattr(args, "eval_workers", 8),
            "gpu_partition": change_gpu_partition,
            "all_gpus": change_all_gpus,
            "grasp_pool": lambda args: setattr(
                args, "processes_per_grasp_gpu", 9
            ),
            "mesh_cache": lambda args: setattr(args, "mesh_cache_size", 64),
            "poll_schedule": lambda args: setattr(args, "poll_seconds", 0.5),
            "n_cfg": lambda args: setattr(args, "n_cfg", 21),
            "grasp_override": lambda args: setattr(
                args,
                "grasp_override",
                [("op.grasp.runtime_metrics_dir", "/tmp/changed")],
            ),
            "dexrun": lambda args: setattr(args, "dexrun", "/bin/false"),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label):
                changed = copy.deepcopy(identical)
                mutate(changed)
                with self.assertRaisesRegex(
                    run_epoch_pipeline.PipelineError,
                    "resume configuration does not match",
                ):
                    run_epoch_pipeline._prepare_run(changed)

    def test_init_template_gpu_assignment_is_stable_across_resume(self):
        args = run_epoch_pipeline.parse_args(self.argv)
        args.init_gpus = (0, 1)
        args.grasp_gpus = (2,)
        epoch_root = self.repo / "epoch"
        calls = []

        def capture_stage(command, **kwargs):
            template = next(
                value.split("=", 1)[1]
                for value in command
                if value.startswith("tmpl_name=")
            )
            gpu = next(
                value.split("=", 1)[1]
                for value in command
                if value.startswith("init_gpu=")
            )
            calls.append((template, gpu))

        names = [f"template_{index}" for index in range(7)]
        with mock.patch.object(
            run_epoch_pipeline, "_run_stage", side_effect=capture_stage
        ):
            run_epoch_pipeline._run_init_epoch(
                args=args,
                dexrun="/bin/true",
                repo=self.repo,
                epoch_root=epoch_root,
                new_tmpl_dir=self.repo / "published",
                template_names=names,
                epoch_id=3,
                environment={},
                stop_event=threading.Event(),
            )
        expected = {
            name: f"[{args.init_gpus[index % len(args.init_gpus)]}]"
            for index, name in enumerate(names)
        }
        self.assertEqual(dict(calls), expected)

        # A resume sees validated completion markers and launches no init stage.
        calls.clear()
        with mock.patch.object(
            run_epoch_pipeline, "_run_stage", side_effect=capture_stage
        ):
            run_epoch_pipeline._run_init_epoch(
                args=args,
                dexrun="/bin/true",
                repo=self.repo,
                epoch_root=epoch_root,
                new_tmpl_dir=self.repo / "published",
                template_names=names,
                epoch_id=3,
                environment={},
                stop_event=threading.Event(),
            )
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
