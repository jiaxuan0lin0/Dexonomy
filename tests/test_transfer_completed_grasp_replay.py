import json
import os
from pathlib import Path
import shutil
import tempfile
import uuid

import numpy as np

from tools import run_epoch_pipeline as pipeline
from tools.transfer_completed_grasp_replay import transfer


def test_completed_returns_transfer_without_promoting_partial_outputs():
    token = uuid.uuid4().hex
    source_job = f"test-source-{token}"
    destination_job = f"test-destination-{token}"
    namespace = Path(f"/tmp/dexonomy-init-v1-uid-{os.getuid()}")
    try:
        with tempfile.TemporaryDirectory() as directory:
            run_root = Path(directory) / "family"
            epoch_root = run_root / "epochs/epoch_00"
            epoch_root.mkdir(parents=True)
            source, _ = pipeline._prepare_init_scratch(
                environment=dict(os.environ, SLURM_JOB_ID=source_job),
                run_root=run_root, epoch_root=epoch_root, epoch_id=0,
            )
            wave = source / "grasp_data/wave_000000/template/object"
            wave.mkdir(parents=True)
            np.save(wave / "valid.npy", {"n_evo": 1, "qpos": np.ones(3)})
            valid_bytes = (wave / "valid.npy").read_bytes()
            (wave / "corrupt.npy").write_bytes(b"truncated")
            log = source / "log/grasp_admm_0/.path_log.txt.pending-test.txt"
            log.parent.mkdir(parents=True)
            input_root = source / "init_data/template/object"
            log.write_text("".join(str(input_root / name) + "\n" for name in (
                "valid.npy", "rejected_grasp.npy", "corrupt.npy"
            )) + str(input_root / "incomplete.npy"))
            records = transfer(source_job, destination_job)
            assert records[0]["returned_inputs"] == 2
            assert records[0]["copied_outputs"] == 1
            assert records[0]["rejected_outputs"] == ["template/object/corrupt.npy"]
            probe = pipeline._probe_owned_init_scratch(
                environment=dict(os.environ, SLURM_JOB_ID=destination_job),
                run_root=run_root, epoch_root=epoch_root, epoch_id=0,
            )
            assert probe is not None
            destination, owner = probe
            assert owner["slurm_job_id"] == destination_job
            assert (destination / "grasp_data/wave_000000/template/object/valid.npy").read_bytes() == valid_bytes
            lines = (destination / "log/grasp_admm_0/path_log.txt").read_text().splitlines()
            assert lines == [str(destination / "init_data/template/object" / name) for name in (
                "valid.npy", "rejected_grasp.npy"
            )]
            assert json.loads((source / pipeline.INIT_SCRATCH_OWNER).read_text())["slurm_job_id"] == source_job
            assert (wave / "valid.npy").read_bytes() == valid_bytes
    finally:
        for job in (source_job, destination_job):
            shutil.rmtree(namespace / f"job-{job}", ignore_errors=True)
