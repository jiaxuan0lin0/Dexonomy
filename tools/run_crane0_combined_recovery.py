#!/usr/bin/env python3
"""Run both checkpoint-compatible queues inside one five-GPU Slurm job."""
from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import time


def main() -> int:
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    cpus = sorted(os.sched_getaffinity(0))
    if len(gpus) != 5 or any(not gpu for gpu in gpus) or len(cpus) < 73:
        raise RuntimeError("combined recovery requires five GPUs and at least 73 CPUs")
    if int(os.environ.get("SLURM_MEM_PER_NODE", "0")) < 256000:
        raise RuntimeError("combined recovery requires 256000 MiB of allocated memory")
    repo = Path(__file__).resolve().parents[1]
    groups = (
        ("crane0", "16", gpus[:1], cpus[:13], 32000),
        ("crane6_on_crane0", "4,10-12", gpus[1:], cpus[13:73], 224000),
    )
    children: list[subprocess.Popen] = []
    stopping = False

    def stop(_signal: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for profile, templates, devices, affinity, memory in groups:
            environment = os.environ.copy()
            environment.update(
                CUDA_VISIBLE_DEVICES=",".join(devices),
                SLURM_CPUS_PER_TASK=str(len(affinity)),
                SLURM_MEM_PER_NODE=str(memory),
            )
            print(f"Combined job: profile={profile} templates={templates} GPUs={devices}", flush=True)
            children.append(subprocess.Popen(
                ["bash", str(repo / "tools/run_sharpa_recovery_queue.sh"), profile, templates],
                env=environment, cwd=repo, start_new_session=True,
                preexec_fn=lambda ids=affinity: os.sched_setaffinity(0, ids),
            ))
        while any(child.poll() is None for child in children):
            if stopping:
                return 130
            time.sleep(1)
        return 0 if all(child.returncode == 0 for child in children) else 1
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        deadline = time.monotonic() + 25
        for child in children:
            try:
                child.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    raise SystemExit(main())
