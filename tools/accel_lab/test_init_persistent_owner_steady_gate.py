#!/usr/bin/env python3
"""CPU-only contracts for the balanced persistent-owner steady gate."""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools.accel_lab import init_persistent_owner_gate as base
from tools.accel_lab import init_persistent_owner_steady_gate as gate


class PersistentOwnerSteadyGateTest(unittest.TestCase):
    def test_catalog_covers_every_official_nc_once_and_returns_anchor(self) -> None:
        catalog = gate._validate_catalog()
        self.assertTrue(catalog["passed"], catalog["checks"])
        self.assertEqual(len(gate.UNIQUE_FAMILIES), 12)
        self.assertEqual(len(set(gate.UNIQUE_FAMILIES)), 12)
        self.assertEqual(gate.CATALOG_SEQUENCE[0], gate.CATALOG_SEQUENCE[-1])
        self.assertEqual(sum(catalog["official_nc_counts"].values()), 33)

    def test_r2_audit_exposes_order_bias_and_33_template_bounds(self) -> None:
        report = json.loads(gate.R2_REPORT.read_bytes())
        audit = gate._audit_r2(report)
        self.assertTrue(audit["passed"])
        causal = audit["causal_order_audit"]
        self.assertTrue(causal["persistent_ran_first"])
        self.assertGreater(
            causal["persistent_first_endpoint_seconds"],
            10 * causal["persistent_later_endpoint_mean_seconds"],
        )
        bounds = audit["r2_derived_33_template_bounds"]
        conservative = bounds["conservative_carry_all_observed_candidate_cold"]
        warm = bounds["warm_node_two_nc_model"]
        self.assertEqual(conservative["break_even_templates"], 9)
        self.assertTrue(math.isclose(conservative["speedup_33"], 2.2617786848))
        self.assertGreater(warm["speedup_33"], conservative["speedup_33"])

    def test_raw_record_signature_checks_order_length_and_exact_bytes(self) -> None:
        records = [("00_a.npy", b"alpha"), ("01_b.npy", b"beta")]
        same = base._raw_record_signature(records)
        other = base._raw_record_signature(records)
        changed = base._raw_record_signature(
            [("00_a.npy", b"alpha"), ("01_b.npy", b"BETA")]
        )
        reordered = base._raw_record_signature(list(reversed(records)))
        self.assertTrue(base._signature_raw_compare(same, other, 2)["passed"])
        self.assertFalse(base._signature_raw_compare(same, changed, 2)["passed"])
        self.assertFalse(base._signature_raw_compare(same, reordered, 2)["passed"])

    def test_catalog_worker_command_uses_digest_only_contract(self) -> None:
        parser = gate._parser()
        args = parser.parse_args(
            [
                "driver",
                "--output-root",
                "/tmp/init_persistent_owner_steady_test",
                "--object-bundle",
                "/tmp/object.dxnp",
            ]
        )
        args.artifact_mode = "digests"
        args.sequence_contract = "catalog"
        command = gate._worker_command(
            mode="persistent",
            root=args.output_root / "persistent",
            families=gate.CATALOG_SEQUENCE,
            args=args,
        )
        self.assertEqual(command[command.index("--artifact-mode") + 1], "digests")
        self.assertEqual(command[command.index("--sequence-contract") + 1], "catalog")
        family_index = command.index("--families")
        self.assertEqual(tuple(command[family_index + 1 :]), gate.CATALOG_SEQUENCE)

    def test_launcher_is_fail_closed_to_crane5_job62495_h100(self) -> None:
        audit = gate._launcher_audit()
        self.assertTrue(audit["passed"], audit["checks"])
        self.assertTrue(all(audit["checks"].values()))

    def test_launcher_dynamically_rejects_wrong_job_before_any_output(self) -> None:
        launcher = (
            base.REPOSITORY
            / "tools"
            / "accel_lab"
            / "run_init_persistent_owner_steady_gate.sh"
        )
        output = base.ALLOWED_OUTPUT_ROOT / "init_persistent_owner_steady_never_create"
        bundle = (
            base.ALLOWED_OUTPUT_ROOT
            / "init_object_shared_pack_job62495_gpu_r1"
            / "object-epoch000.dxnp"
        )
        completed = subprocess.run(
            ["bash", str(launcher), str(output), str(bundle)],
            cwd=base.REPOSITORY,
            env={
                **os.environ,
                "SLURM_JOB_ID": "99999",
                "SLURM_STEP_ID": "991",
                "SLURM_STEP_GPUS": "1",
                "CUDA_VISIBLE_DEVICES": "0",
                "SLURM_CPUS_PER_TASK": "8",
            },
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 65)
        self.assertIn("pinned", completed.stderr)
        self.assertFalse(output.exists())

    def test_launcher_dynamically_rejects_bad_step_tres(self) -> None:
        launcher = (
            base.REPOSITORY
            / "tools"
            / "accel_lab"
            / "run_init_persistent_owner_steady_gate.sh"
        )
        output = base.ALLOWED_OUTPUT_ROOT / "init_persistent_owner_steady_never_create"
        bundle = (
            base.ALLOWED_OUTPUT_ROOT
            / "init_object_shared_pack_job62495_gpu_r1"
            / "object-epoch000.dxnp"
        )
        environment = {
            **os.environ,
            "SLURM_JOB_ID": "62495",
            "SLURM_STEP_ID": "991",
            "SLURM_STEP_GPUS": "1",
            "CUDA_VISIBLE_DEVICES": "0",
            "SLURM_CPUS_PER_TASK": "8",
        }
        with tempfile.TemporaryDirectory(prefix="persistent_steady_launcher_") as raw:
            fake_bin = Path(raw)
            scontrol = fake_bin / "scontrol"
            nvidia_smi = fake_bin / "nvidia-smi"
            scontrol.write_text(
                "#!/usr/bin/env bash\n"
                "echo 'StepId=62495.991 State=RUNNING NodeList=crane5 "
                "TRES=cpu=8,gres/gpu=2,mem=96G,node=1'\n",
                encoding="utf-8",
            )
            nvidia_smi.write_text(
                "#!/usr/bin/env bash\necho GPU-72c40760-0a8c-35d5-450a-de42413b0031\n",
                encoding="utf-8",
            )
            scontrol.chmod(0o755)
            nvidia_smi.chmod(0o755)
            completed = subprocess.run(
                ["bash", str(launcher), str(output), str(bundle)],
                cwd=base.REPOSITORY,
                env={**environment, "PATH": f"{fake_bin}:{environment['PATH']}"},
                text=True,
                capture_output=True,
                check=False,
            )
        self.assertEqual(completed.returncode, 74)
        self.assertIn("StepTRES", completed.stderr)
        self.assertFalse(output.exists())

    def test_official_projection_weights_all_33_templates(self) -> None:
        def singleton(family: str) -> dict:
            return {
                "module_import_seconds": 1.0,
                "timings_s": {
                    "cuda_context_first_touch": 1.0,
                    "object_pack_mmap_read_decode": 1.0,
                    "production_lazy_import": 1.0,
                    "owner_gpu_collision_matcher_setup": 1.0,
                    "family_endpoint_sum": 6.0,
                },
                "runs": [{"family": family, "timings_s": {"family_endpoint": 6.0}}],
            }

        left = {family: singleton(family) for family in gate.UNIQUE_FAMILIES}
        right = {family: singleton(family) for family in gate.UNIQUE_FAMILIES}
        runs = []
        for index, family in enumerate(gate.CATALOG_SEQUENCE):
            endpoint = 4.0 if index == 0 else 2.0
            runs.append({"family": family, "timings_s": {"family_endpoint": endpoint}})
        persistent = {
            "module_import_seconds": 1.0,
            "timings_s": {
                "cuda_context_first_touch": 1.0,
                "object_pack_mmap_read_decode": 1.0,
                "production_lazy_import": 1.0,
                "owner_gpu_collision_matcher_setup": 1.0,
                "family_endpoint_sum": sum(
                    run["timings_s"]["family_endpoint"] for run in runs
                ),
            },
            "runs": runs,
        }
        projection = gate._project_33(
            persistent=persistent,
            left=left,
            right=right,
            warmup_seconds=20.0,
        )
        self.assertEqual(projection["official_templates"], 33)
        self.assertTrue(math.isclose(projection["steady"]["fresh_33_seconds"], 363.0))
        self.assertTrue(math.isclose(projection["steady"]["persistent_33_seconds"], 73.0))
        self.assertGreater(projection["steady"]["speedup_33"], 4.9)

    def test_break_even_formula_is_strict(self) -> None:
        self.assertEqual(
            gate._first_strict_break_even(
                fixed_seconds=10.0,
                fresh_per_template=4.0,
                owner_per_template=2.0,
            ),
            6,
        )
        self.assertIsNone(
            gate._first_strict_break_even(
                fixed_seconds=1.0,
                fresh_per_template=2.0,
                owner_per_template=2.0,
            )
        )


if __name__ == "__main__":
    unittest.main()
