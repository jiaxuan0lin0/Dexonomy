from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools import run_epoch_pipeline as runner
from tools.accel_lab import real_local_nvme_epoch_gate as gate


class RealLocalNvmeEpochGateTests(unittest.TestCase):
    def _stage_entries(self, fixture: Path, n_cfg: int = 1) -> list[dict]:
        result: list[dict] = []
        template_name = Path(gate.DEFAULT_TEMPLATE).stem
        for epoch in range(gate.PRODUCTION_EPOCHS):
            common = ["/real/dexrun", "hand=sharpa", f"init_tmpl_dir={fixture}"]
            commands = [
                [
                    *common,
                    "op=init",
                    f"tmpl_name={template_name}",
                    f"op.object.n_cfg={n_cfg}",
                    "op.epoch=1",
                    f"op.epoch_offset={epoch}",
                ],
                [
                    *common,
                    "op=grasp_admm",
                    "op.grasp.step=100",
                    "op.grasp.qp_backend=clarabel_cpu",
                    "tmpl_upd_mode=hybrid",
                    "op.grasp.packed_input_manifest=/packed/manifest.json",
                ],
                [
                    *common,
                    "op=eval",
                    "skip_traj=true",
                    f"tmpl_max_evo={runner.EVAL_TMPL_MAX_EVO}",
                ],
            ]
            for command in commands:
                result.append(
                    {
                        "argv": command,
                        "template_name": gate.DEFAULT_TEMPLATE,
                        "template_dir": str(fixture),
                    }
                )
        return result

    def test_exact_ten_epoch_stage_contract(self) -> None:
        fixture = Path("/output/lab/fixture")
        report = gate.audit_stage_commands(
            self._stage_entries(fixture),
            fixture_dir=fixture,
            template_name=Path(gate.DEFAULT_TEMPLATE).stem,
            n_cfg=1,
        )
        self.assertTrue(report["sequence_exact"])
        self.assertEqual(report["invocation_count"], 30)
        broken = self._stage_entries(fixture)
        broken[1]["argv"] = [
            "op.grasp.step=99" if item == "op.grasp.step=100" else item
            for item in broken[1]["argv"]
        ]
        with self.assertRaises(gate.GateError):
            gate.audit_stage_commands(
                broken,
                fixture_dir=fixture,
                template_name=Path(gate.DEFAULT_TEMPLATE).stem,
                n_cfg=1,
            )

    def test_forwarded_runner_args_keep_ten_epochs_and_metric_interpolation(self) -> None:
        args = argparse.Namespace(
            n_cfg=1,
            init_workers=24,
            eval_workers=24,
            processes_per_grasp_gpu=24,
            mesh_cache_size=32,
        )
        artifact = gate.DEFAULT_ARTIFACT
        parsed = runner.parse_args(gate.runner_argv(args, artifact, resume=False))
        self.assertEqual(parsed.n_cfg, 1)
        self.assertEqual(parsed.gpus, (0,))
        self.assertEqual(runner.TOTAL_EPOCHS, 10)
        self.assertEqual(
            dict(parsed.grasp_override)["op.grasp.runtime_metrics_dir"],
            "${save_dir}/runtime_metrics",
        )

    def test_fixture_shim_injects_and_audits(self) -> None:
        test_parent = gate.REPOSITORY / "output/optimization/crane5_accel_lab/real_local_nvme_epoch_gate"
        test_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="shim-unit-", dir=test_parent) as temporary:
            artifact = Path(temporary).resolve()
            fixture = artifact / "fixture"
            fixture.mkdir()
            source = gate.DEFAULT_ORIGINAL_TEMPLATE_DIR / gate.DEFAULT_TEMPLATE
            shutil.copyfile(source, fixture / source.name)
            audit = artifact / "shim.jsonl"
            environment = os.environ.copy()
            environment.update(
                {
                    "DEXONOMY_LAB_ARTIFACT_ROOT": str(artifact),
                    "DEXONOMY_LAB_TEMPLATE_DIR": str(fixture),
                    "DEXONOMY_REAL_DEXRUN": str(Path("/usr/bin/true").resolve()),
                    "DEXONOMY_LAB_SHIM_AUDIT_LOG": str(audit),
                }
            )
            completed = subprocess.run(
                [str(gate.SHIM), "op=init", "hand=sharpa"],
                env=environment,
                check=False,
            )
            self.assertEqual(completed.returncode, 0)
            payload = json.loads(audit.read_text(encoding="utf-8"))
            self.assertEqual(payload["template_dir"], str(fixture))
            self.assertEqual(payload["argv"][-1], f"init_tmpl_dir={fixture}")
            self.assertEqual(payload["template_sha256"], gate.sha256(source))


if __name__ == "__main__":
    unittest.main()
