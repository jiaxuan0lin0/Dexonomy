#!/usr/bin/env python3
"""One worker lane of a multi-family campaign: claim a family, run it to its epoch limit, repeat.

    python tools/production/campaign_lane.py --campaign output/production/<campaign> --lane crane0

``<campaign>/campaign.json`` names the families (in priority order) and the run_family arguments
shared by all of them.  Claims live in ``<campaign>/queue``:

* ``claims/<ordinal>.json`` — the lane and Slurm job working on a family (exclusive create under a lock);
* ``done/<ordinal>.json``   — the family reached its epoch limit;
* ``failed/<ordinal>.json`` — every attempt of one claim failed (the watchdog may requeue it).

A lane first resumes the claims of its own Slurm job (after a requeue), then takes the first family
that is neither claimed, done nor failed.  Each family runs as ``run_node_local.sh python
run_family.py ...`` with up to ``attempts`` tries; run_family resumes committed work.  On SIGTERM
the lane forwards the signal, waits for run_family to stop cleanly and exits 143 keeping its claim,
so a requeued job continues the same family.  Exits 0 when no family is left.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PYTHON = "~/miniconda3/envs/dexonomy-gpu/bin/python"
QUICK_FAILURE_SECONDS = 15 * 60
stop_requested = False
child: subprocess.Popen | None = None


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] lane: {message}", flush=True)


def atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, path)


class Queue:
    def __init__(self, campaign: Path):
        self.root = campaign / "queue"
        for sub in ("claims", "done", "failed", "disabled"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self.lock_path = self.root / ".lock"

    def __enter__(self):
        self.fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.lockf(self.fd, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        fcntl.lockf(self.fd, fcntl.LOCK_UN)
        os.close(self.fd)

    def path(self, kind: str, ordinal: int) -> Path:
        return self.root / kind / f"{ordinal:02d}.json"

    def claim(self, families: list[dict], lane: str, job: str) -> dict | None:
        for family in families:  # own claims first (requeued job)
            path = self.path("claims", family["ordinal"])
            if path.is_file() and json.loads(path.read_text()).get("job") == job:
                return family
        for family in families:
            ordinal = family["ordinal"]
            if "lanes" in family and lane not in family["lanes"]:
                continue  # e.g. needs more GPU memory than this lane has
            if any(self.path(kind, ordinal).exists() for kind in ("claims", "done", "failed")):
                continue
            fd = os.open(self.path("claims", ordinal), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            with os.fdopen(fd, "w") as stream:
                json.dump({"lane": lane, "job": job, "host": socket.gethostname(),
                           "claimed_at": time.time()}, stream)
            return family
        return None

    def finish(self, family: dict, kind: str, record: dict) -> None:
        atomic_json(self.path(kind, family["ordinal"]), record)
        self.path("claims", family["ordinal"]).unlink(missing_ok=True)


FOREIGN_GPU_MEMORY_MB = 2048


def usable_gpus() -> tuple[list[int], int]:
    """Indices (into CUDA_VISIBLE_DEVICES) of allocated GPUs that no other process occupies.

    Slurm can hand out a GPU that a process started outside Slurm already fills (crane1,
    2026-11-09: two A5000s with 22 GB in use), and a CUDA context there fails at once.
    Before each family the lane skips every allocated GPU with more than 2 GB in use.

    nvidia-smi lists only the allocated GPUs where devices are constrained (crane1) but every
    GPU of the node in the batch step elsewhere (crane6); then the allocated ones are found by
    their global ids (SLURM_JOB_GPUS / SLURM_STEP_GPUS).  If the mapping is not certain, all
    visible GPUs are used, as without the check.
    """
    visible = [v for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v != ""]
    count = len(visible)
    everything = list(range(count))
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=120,
        ).stdout
        rows = {int(i): int(u) for i, u in (line.split(",") for line in out.strip().splitlines())}
    except (OSError, subprocess.SubprocessError, ValueError):
        return everything, count
    if len(rows) == count:
        mine = [rows[i] for i in sorted(rows)]
    else:
        ids = os.environ.get("SLURM_JOB_GPUS") or os.environ.get("SLURM_STEP_GPUS") or ""
        global_ids = sorted(int(v) for v in ids.split(",") if v.strip().isdigit())
        if len(global_ids) != count or any(g not in rows for g in global_ids):
            return everything, count
        mine = [rows[g] for g in global_ids]
    return [i for i, used in enumerate(mine) if used < FOREIGN_GPU_MEMORY_MB], count


def run_family(campaign: dict, family: dict, run_root: Path, gpus: list[int] | None = None,
               lane_args: list[str] = ()) -> int:
    global child
    command = [
        str(REPO / "tools/production/run_node_local.sh"), PYTHON, str(REPO / "tools/production/run_family.py"),
        "--run-root", str(run_root), "--family", str(family["ordinal"]),
        "--epoch-limit", str(campaign["epoch_limit"]), "--n-cfg", str(campaign["n_cfg"]),
        "--hand", campaign["hand"], "--object-set", campaign["object_set"],
        *[arg for item in campaign["grasp_overrides"] for arg in ("--grasp-override", item)],
        *lane_args,
    ]
    if gpus is not None:
        command += ["--gpus", ",".join(str(index) for index in gpus)]
    log("exec " + " ".join(command))
    child = subprocess.Popen(command)
    while True:
        try:
            return child.wait()
        except InterruptedError:
            continue


def on_term(signum, _frame):
    global stop_requested
    stop_requested = True
    log(f"signal {signum}: stopping the running family and keeping its claim")
    if child is not None and child.poll() is None:
        child.send_signal(signal.SIGTERM)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--lane", required=True)
    args = parser.parse_args(argv)
    campaign_root = args.campaign.resolve()
    campaign = json.loads((campaign_root / "campaign.json").read_text())
    job = os.environ.get("SLURM_JOB_ID", f"local-{os.getpid()}")
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    log(f"lane {args.lane} job {job} on {socket.gethostname()} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} cpus={len(os.sched_getaffinity(0))}")
    attempts = int(campaign.get("attempts", 3))
    quick_failures = 0
    # Execution-only run_family options of this lane, e.g. one init process per 24 GB GPU.
    lane_args = next((list(lane.get("run_family_args", [])) for lane in campaign.get("lanes", [])
                      if lane["name"] == args.lane), [])
    while not stop_requested:
        with Queue(campaign_root) as queue:
            family = queue.claim(campaign["families"], args.lane, job)
        if family is None:
            log("no family left; exiting")
            return 0
        run_root = campaign_root / "families" / family["dir"]
        log(f"family {family['ordinal']} ({family['dir']})")
        family_started = time.time()
        status = None
        for attempt in range(1, attempts + 1):
            gpus, visible = usable_gpus()
            while not gpus and not stop_requested:
                log(f"all {visible} allocated GPUs are occupied by other processes; waiting 10 min")
                time.sleep(600)
                gpus, visible = usable_gpus()
            if stop_requested:
                break
            if len(gpus) < visible:
                log(f"GPUs {sorted(set(range(visible)) - set(gpus))} of {visible} are occupied by other "
                    f"processes; running on {gpus}")
            started = time.time()
            status = run_family(campaign, family, run_root, None if len(gpus) == visible else gpus,
                                lane_args)
            log(f"family {family['ordinal']} attempt {attempt}/{attempts} exited {status} "
                f"after {(time.time() - started) / 60:.1f} min")
            if status == 0 or stop_requested or status in (2, 143):
                break
            time.sleep(120)
        if stop_requested or status == 143:
            return 143  # claim kept: the requeued job (or the watchdog) resumes it
        quick = status != 0 and time.time() - family_started < QUICK_FAILURE_SECONDS
        quick_failures = quick_failures + 1 if quick else 0
        if quick_failures >= 2:
            # Two families in a row failing within minutes is a lane problem (GPU mapping,
            # arguments, node), not a family problem: stop instead of draining the queue.
            with Queue(campaign_root) as queue:
                queue.path("claims", family["ordinal"]).unlink(missing_ok=True)
                atomic_json(queue.root / "disabled" / f"{args.lane}.json",
                            {"job": job, "host": socket.gethostname(), "at": time.time(),
                             "last_family": family["ordinal"], "exit_status": status})
            log(f"family {family['ordinal']} failed within minutes after another quick failure; "
                f"lane {args.lane} disabled (queue/disabled/{args.lane}.json)")
            return 3
        record = {"lane": args.lane, "job": job, "host": socket.gethostname(),
                  "finished_at": time.time(), "exit_status": status}
        with Queue(campaign_root) as queue:
            queue.finish(family, "done" if status == 0 else "failed", record)
        log(f"family {family['ordinal']} {'done' if status == 0 else 'FAILED'}")
    return 143


if __name__ == "__main__":
    sys.exit(main())
