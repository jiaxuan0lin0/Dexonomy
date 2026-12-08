#!/usr/bin/env python3
"""Copy completed grasp returns from paused jobs into a new job's local replay."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tools import run_epoch_pipeline as pipeline


def transfer(source_job: str, destination_job: str) -> list[dict]:
    source_environment = dict(os.environ, SLURM_JOB_ID=source_job)
    destination_environment = dict(os.environ, SLURM_JOB_ID=destination_job)
    source_job_root = Path(f"/tmp/dexonomy-init-v1-uid-{os.getuid()}/job-{source_job}")
    reports = []
    for marker in sorted(source_job_root.glob("run-*/epoch-*/.dexonomy-init-owner.json")):
        owner = json.loads(marker.read_text())
        run_root = Path(owner["run_root"])
        epoch_root = Path(owner["persistent_epoch_root"])
        epoch = owner["epoch"]
        probe = pipeline._probe_owned_init_scratch(
            environment=source_environment, run_root=run_root,
            epoch_root=epoch_root, epoch_id=epoch,
        )
        if probe is None or probe[0] != marker.parent:
            raise RuntimeError(f"unverified source owner: {marker}")
        source = probe[0]
        logs = source / "log/grasp_admm_0"
        candidates = list(logs.glob(".path_log.txt.pending-*.txt"))
        if len(candidates) > 1:
            raise RuntimeError(f"ambiguous pending grasp logs: {logs}")
        committed_log = logs / "path_log.txt"
        if committed_log.is_file():
            candidates.insert(0, committed_log)
        if not candidates:
            continue
        # A flushed line is a return from a completed worker chunk. A final
        # incomplete buffered line is omitted and its input will be recomputed.
        relative_paths = []
        seen = set()
        for candidate in candidates:
            for raw in candidate.read_bytes().splitlines(keepends=True):
                if not raw.endswith(b"\n"):
                    continue
                path = Path(os.fsdecode(raw[:-1]))
                relative = path.relative_to(source / "init_data")
                if ".." in relative.parts or relative.suffix != ".npy":
                    raise RuntimeError(f"invalid returned input path: {path}")
                if relative not in seen:
                    seen.add(relative)
                    relative_paths.append(relative)
        if not relative_paths:
            continue
        destination, _ = pipeline._prepare_init_scratch(
            environment=destination_environment, run_root=run_root,
            epoch_root=epoch_root, epoch_id=epoch,
        )
        destination_log = destination / "log/grasp_admm_0/path_log.txt"
        if destination_log.exists():
            raise RuntimeError(f"destination replay already exists: {destination_log}")
        accepted = []
        copied = 0
        replay_bytes = 0
        rejected = []
        for relative in relative_paths:
            original = source / "grasp_data/wave_000000" / relative
            if original.is_symlink():
                raise RuntimeError(f"unexpected output symlink: {original}")
            if original.exists():
                try:
                    # These are trusted outputs written by this user's workers.
                    value = np.load(original, allow_pickle=True).item()
                    if not isinstance(value, dict) or "n_evo" not in value:
                        raise ValueError("invalid grasp payload")
                except (OSError, ValueError, EOFError, pickle.UnpicklingError):
                    rejected.append(str(relative))
                    continue
                target = destination / "grasp_data/wave_000000" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, target)
                original_bytes = original.read_bytes()
                if hashlib.sha256(original_bytes).digest() != hashlib.sha256(target.read_bytes()).digest():
                    raise RuntimeError(f"copy verification failed: {target}")
                replay_bytes += len(original_bytes)
                copied += 1
            # A returned input can legitimately have no output (rejected grasp).
            accepted.append(str(destination / "init_data" / relative))
        destination_log.parent.mkdir(parents=True, exist_ok=True)
        with destination_log.open("x") as stream:
            stream.write("".join(path + "\n" for path in accepted))
            stream.flush()
            os.fsync(stream.fileno())
        report = dict(source_job=source_job, destination_job=destination_job,
                      family=run_root.name, epoch=epoch, returned_inputs=len(accepted),
                      copied_outputs=copied, copied_bytes=replay_bytes,
                      rejected_outputs=rejected)
        reports.append(report)
        print(json.dumps(report), flush=True)
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-jobs", nargs="+", required=True)
    parser.add_argument("--destination-job", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not args.destination_job.isdigit() or any(not job.isdigit() for job in args.source_jobs):
        parser.error("job IDs must be numeric")
    if args.destination_job in args.source_jobs:
        parser.error("source and destination jobs must differ")
    reports = []
    for job in args.source_jobs:
        reports.extend(transfer(job, args.destination_job))
    args.report.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
