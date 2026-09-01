#!/usr/bin/env python3
"""CPU-only contracts for the persistent cross-template init owner gate."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from tools.accel_lab import init_persistent_owner_gate as gate
from tools.exact_npy_pack import create_bundle_from_raw_records


class PersistentInitOwnerGateTest(unittest.TestCase):
    def test_current_runner_restarts_init_child_per_template_epoch(self) -> None:
        audit = gate._source_audit()
        self.assertTrue(audit["passed"])
        self.assertTrue(all(audit["checks"].values()))
        self.assertTrue(audit["evidence_lines"]["run_stage_subprocess_run"])
        self.assertTrue(audit["evidence_lines"]["init_epoch_init_command"])
        self.assertTrue(audit["evidence_lines"]["main_total_epoch_range"])

    def test_launcher_is_pinned_to_dedicated_job62495_single_gpu_step(self) -> None:
        audit = gate._launcher_source_audit()
        self.assertTrue(audit["passed"], audit["checks"])
        self.assertTrue(all(audit["checks"].values()))

    def test_launcher_dynamically_rejects_wrong_job_and_batch_step(self) -> None:
        launcher = (
            gate.REPOSITORY
            / "tools"
            / "accel_lab"
            / "run_init_persistent_owner_gate.sh"
        )
        output = (
            gate.ALLOWED_OUTPUT_ROOT
            / "init_persistent_owner_unit_never_create"
        )
        bundle = (
            gate.ALLOWED_OUTPUT_ROOT
            / "init_object_shared_pack_job62495_gpu_r1"
            / "object-epoch000.dxnp"
        )
        base = {
            **os.environ,
            "SLURM_STEP_ID": "991",
            "SLURM_STEP_GPUS": "1",
            "CUDA_VISIBLE_DEVICES": "0",
            "SLURM_CPUS_PER_TASK": "8",
        }
        wrong_job = subprocess.run(
            ["bash", str(launcher), str(output), str(bundle)],
            cwd=gate.REPOSITORY,
            env={**base, "SLURM_JOB_ID": "99999"},
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(wrong_job.returncode, 65)
        self.assertIn("pinned", wrong_job.stderr)
        batch = subprocess.run(
            ["bash", str(launcher), str(output), str(bundle)],
            cwd=gate.REPOSITORY,
            env={**base, "SLURM_JOB_ID": "62495", "SLURM_STEP_ID": "batch"},
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(batch.returncode, 66)
        self.assertIn("dedicated", batch.stderr)
        self.assertFalse(output.exists())

    def test_launcher_dynamically_rejects_bad_tres_and_uuid(self) -> None:
        launcher = (
            gate.REPOSITORY
            / "tools"
            / "accel_lab"
            / "run_init_persistent_owner_gate.sh"
        )
        output = gate.ALLOWED_OUTPUT_ROOT / "init_persistent_owner_unit_never_create"
        bundle = (
            gate.ALLOWED_OUTPUT_ROOT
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
        with tempfile.TemporaryDirectory(prefix="persistent_owner_launcher_") as raw:
            fake_bin = Path(raw)
            scontrol = fake_bin / "scontrol"
            nvidia_smi = fake_bin / "nvidia-smi"
            scontrol.write_text(
                "#!/usr/bin/env bash\n"
                "echo 'StepId=62495.991 State=RUNNING NodeList=crane5 "
                "TRES=cpu=8,gres/gpu=2,mem=96G,node=1'\n",
                encoding="utf-8",
            )
            scontrol.chmod(0o755)
            nvidia_smi.write_text("#!/usr/bin/env bash\necho GPU-wrong\n", encoding="utf-8")
            nvidia_smi.chmod(0o755)
            local_env = {**environment, "PATH": f"{fake_bin}:{environment['PATH']}"}
            bad_tres = subprocess.run(
                ["bash", str(launcher), str(output), str(bundle)],
                cwd=gate.REPOSITORY,
                env=local_env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(bad_tres.returncode, 74)
            self.assertIn("StepTRES", bad_tres.stderr)

            scontrol.write_text(
                "#!/usr/bin/env bash\n"
                "echo 'StepId=62495.991 State=RUNNING NodeList=crane5 "
                "TRES=cpu=8,gres/gpu=1,mem=96G,node=1'\n",
                encoding="utf-8",
            )
            bad_uuid = subprocess.run(
                ["bash", str(launcher), str(output), str(bundle)],
                cwd=gate.REPOSITORY,
                env=local_env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(bad_uuid.returncode, 75)
            self.assertIn("GPU-72c40760", bad_uuid.stderr)
        self.assertFalse(output.exists())

    def test_real_default_sequence_is_a_b_a(self) -> None:
        sequence = gate._validate_sequence(gate.DEFAULT_SEQUENCE)
        self.assertEqual(sequence[0], sequence[2])
        self.assertNotEqual(sequence[0], sequence[1])
        plan = gate._artifact_plan(sequence)
        self.assertEqual(len(plan["fresh_oracle_processes"]), 3)
        self.assertEqual(plan["persistent_candidate"]["process_count"], 1)
        self.assertEqual(plan["sequence_contact_counts"], [2, 16, 2])
        self.assertEqual(
            plan["raw_artifacts_per_position"],
            {
                "matcher_tensor_fields": 14,
                "filtered_tensor_fields": 14,
                "complete_payload_records": 100,
            },
        )

    def test_projection_separates_legacy_shared_and_persistent(self) -> None:
        evidence = {
            "status": "go_exact_shared_object_pack",
            "object_preparation": {
                "bundle": {"record_count": 2},
                "direct_stages": {
                    "object_cache_loader_construct": {"total_s": 80.0},
                    "object_cache_materialize": {"total_s": 2.0},
                    "object_cache_fingerprint": {"total_s": 0.2},
                },
                "encode_seconds": 0.2,
                "atomic_publish_seconds": 0.2,
                "packed_seconds_per_block": 0.1,
            },
            "gpu_full_output": {
                "passed": True,
                "direct": {
                    "matcher_s": 25.0,
                    "filter": {
                        "filter_elapsed_s": 2.0,
                        "stages": {"complete_payload": {"total_s": 0.1}},
                    },
                },
                "packed": {
                    "matcher_s": 1.0,
                    "filter": {
                        "filter_elapsed_s": 1.0,
                        "stages": {"complete_payload": {"total_s": 0.1}},
                    },
                },
            },
        }
        projection = gate._evidence_projection(evidence)
        row = projection["rows"]["33"]
        self.assertTrue(projection["passed"])
        self.assertGreater(row["full_init_speedup_vs_legacy"], 10.0)
        self.assertGreater(row["incremental_owner_speedup_after_shared_pack"], 1.0)
        self.assertIn("first-use gap", projection["caveat"])

    def test_bundle_compare_checks_order_count_and_raw_bytes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="persistent_owner_bundle_") as raw:
            root = Path(raw)
            left = root / "left.dxnp"
            same = root / "same.dxnp"
            changed = root / "changed.dxnp"
            records = [("00_a.npy", b"alpha"), ("01_b.npy", b"beta")]
            create_bundle_from_raw_records(records, left)
            create_bundle_from_raw_records(records, same)
            create_bundle_from_raw_records(
                [("00_a.npy", b"alpha"), ("01_b.npy", b"BETA")], changed
            )
            self.assertTrue(gate._bundle_raw_compare(left, same, 2)["passed"])
            mismatch = gate._bundle_raw_compare(left, changed, 2)
            self.assertFalse(mismatch["passed"])
            self.assertEqual(mismatch["raw_mismatch_count"], 1)

    def test_worker_command_keeps_family_order_and_byte_caps(self) -> None:
        args = SimpleNamespace(
            object_bundle=Path("/tmp/object.dxnp"),
            object_logical_path=gate.DEFAULT_OBJECT_LOGICAL_PATH,
            workers=8,
            seed=12,
            epoch=0,
            expected_gpu_uuid=gate.DEFAULT_GPU_UUID,
            max_owner_cache_bytes=12 * gate.GIB,
            max_return_growth_bytes=gate.GIB,
            max_peak_reserved_bytes=64 * gate.GIB,
            max_qp_shapes=2,
        )
        command = gate._worker_command(
            mode="persistent",
            output_root=Path("/tmp/out"),
            families=gate.DEFAULT_SEQUENCE,
            args=args,
        )
        family_index = command.index("--families")
        self.assertEqual(tuple(command[family_index + 1 :]), gate.DEFAULT_SEQUENCE)
        self.assertIn(str(12 * gate.GIB), command)

    def test_family_object_clone_cannot_mutate_owner_base(self) -> None:
        base = {
            "trans_o2c_init": torch.zeros((1, 2, 3), dtype=torch.float32),
            "scene_path": ["scene-a"],
        }
        local = gate._clone_object_for_family(base)
        local["trans_o2c_init"].add_(7)
        self.assertTrue(torch.equal(base["trans_o2c_init"], torch.zeros((1, 2, 3))))
        self.assertIs(local["scene_path"], base["scene_path"])


if __name__ == "__main__":
    unittest.main()
