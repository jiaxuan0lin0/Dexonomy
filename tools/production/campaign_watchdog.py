#!/usr/bin/env python3
"""Keep a campaign's lanes running until every family reaches its epoch limit.

    python tools/production/campaign_watchdog.py --campaign output/production/<campaign>

Every ``--interval`` seconds it

* submits each lane of ``campaign.json`` that has no job (pending or running) while families are
  left (at most ``--max-lane-submits`` times per lane);
* releases claims whose Slurm job no longer exists, so another lane resumes the family;
* requeues families that failed every attempt, at most ``--max-family-retries`` times;
* requeues a running lane whose stage progress counter (run_family prints it every 5 min, also
  while a stage hangs) has not moved for ``--progress-stall`` s, or whose log has been silent for
  ``--stall-requeue`` s, at most ``--max-requeues`` times per job (warns after ``--stall-warn`` s);
* writes ``watchdog/status.json`` and appends events (one line each) to ``watchdog/events.log``.

Exits 0 once every family is done.  Runs as a small Slurm job (slurm/dexonomy_campaign_watchdog.sbatch).
The lanes run in this repository with this script's Python environment (or DEXONOMY_ENV).  Their
partition, time limit and resources are the ``sbatch`` options of each lane in ``campaign.json``.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOGS = REPO / "output" / "slurm_logs"
PROGRESS = re.compile(r"(epoch \d+ \w+) progress: (\d+)/(\d+)")


def last_progress(log: Path) -> str | None:
    """'<epoch N stage> done/total' of the last progress line in the log tail, if any."""
    try:
        with open(log, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - 65536))
            tail = stream.read().decode("utf-8", "replace")
    except OSError:
        return None
    lines = [line for line in tail.splitlines() if " progress: " in line or ": started" in line
             or " completed in " in line]
    if not lines:
        return None
    match = PROGRESS.search(lines[-1])
    return f"{match.group(1)} {match.group(2)}/{match.group(3)}" if match else None


class Watchdog:
    def __init__(self, args):
        self.args = args
        self.root = args.campaign.resolve()
        self.campaign = json.loads((self.root / "campaign.json").read_text())
        self.queue = self.root / "queue"
        self.dir = self.root / "watchdog"
        self.dir.mkdir(exist_ok=True)
        for sub in ("claims", "done", "failed", "disabled"):
            (self.queue / sub).mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.is_file() else {
            "lane_submits": {}, "family_retries": {}, "epochs_seen": {}, "warned": {}}
        self.prefix = self.campaign["job_prefix"]

    # ---------------------------------------------------------------- utils
    def event(self, kind: str, message: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {kind} {message}"
        with open(self.dir / "events.log", "a") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    def save(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        os.replace(tmp, self.state_path)

    def squeue(self) -> dict[str, dict]:
        out = subprocess.run(
            ["squeue", "-u", getpass.getuser(), "-h", "-o", "%i|%j|%T|%N|%r|%M"],
            check=True, capture_output=True, text=True, timeout=120,
        ).stdout
        jobs = {}
        for line in out.splitlines():
            job, name, state, node, reason, elapsed = line.split("|")
            jobs[job] = {"name": name, "state": state, "node": node, "reason": reason, "elapsed": elapsed}
        return jobs

    def lane_job_name(self, lane: str) -> str:
        return f"{self.prefix}_lane_{lane}"

    def family_epochs(self, family: dict) -> list[dict]:
        done = []
        for epoch in range(int(self.campaign["epoch_limit"])):
            path = self.root / "families" / family["dir"] / "epochs" / f"epoch_{epoch:02d}" / "checkpoint.json"
            try:
                checkpoint = json.loads(path.read_text())
            except (OSError, ValueError):
                break
            if checkpoint.get("status") != "completed":
                break
            done.append(checkpoint)
        return done

    # ---------------------------------------------------------------- one pass
    def tick(self) -> bool:
        jobs = self.squeue()
        families = self.campaign["families"]
        done = {int(p.stem) for p in (self.queue / "done").glob("*.json")}
        failed = {int(p.stem) for p in (self.queue / "failed").glob("*.json")}

        # Claims of vanished jobs go back to the queue (run_family resumes committed work).
        claims = {}
        for path in (self.queue / "claims").glob("*.json"):
            try:
                claim = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if str(claim.get("job")) not in jobs:
                path.unlink(missing_ok=True)
                self.event("RELEASE", f"family {path.stem}: job {claim.get('job')} ({claim.get('lane')}) is gone")
            else:
                claims[int(path.stem)] = claim

        # Families whose attempts all failed: retry a few times, then give up loudly.
        for ordinal in sorted(failed):
            key = str(ordinal)
            retries = self.state["family_retries"].get(key, 0)
            if retries < self.args.max_family_retries:
                (self.queue / "failed" / f"{ordinal:02d}.json").unlink(missing_ok=True)
                self.state["family_retries"][key] = retries + 1
                self.event("RETRY", f"family {ordinal}: failed claim requeued ({retries + 1}/{self.args.max_family_retries})")
            elif not self.state["warned"].get(f"gaveup-{ordinal}"):
                self.state["warned"][f"gaveup-{ordinal}"] = True
                self.event("ALERT", f"family {ordinal}: failed {retries + 1} claims; left for manual inspection")
        failed = {int(p.stem) for p in (self.queue / "failed").glob("*.json")}

        # Progress and epoch-completion events.
        summary = []
        for family in families:
            epochs = self.family_epochs(family)
            key = str(family["ordinal"])
            seen = self.state["epochs_seen"].get(key, 0)
            for checkpoint in epochs[seen:]:
                counts = checkpoint.get("counts", {})
                minutes = sum(checkpoint.get("execution", {}).get("stage_seconds", {}).values()) / 60
                self.event("EPOCH", f"family {family['ordinal']} ({family['dir']}) epoch {checkpoint['epoch']} done "
                           f"on {checkpoint.get('execution', {}).get('host', '?').split('.')[0]} in {minutes:.0f} min: "
                           f"init={counts.get('init')} grasp={counts.get('grasp')} success={counts.get('success')}")
            self.state["epochs_seen"][key] = len(epochs)
            state = ("done" if family["ordinal"] in done else "failed" if family["ordinal"] in failed
                     else "running" if family["ordinal"] in claims else "queued")
            summary.append({"ordinal": family["ordinal"], "dir": family["dir"], "state": state,
                            "epochs_done": len(epochs), "lane": claims.get(family["ordinal"], {}).get("lane")})
        remaining = [f for f in summary if f["state"] != "done"]

        # Lanes: keep one job per lane while work is left; watch for silent logs.
        lanes = []
        for lane in self.campaign["lanes"]:
            name = self.lane_job_name(lane["name"])
            mine = [(job, info) for job, info in jobs.items() if info["name"] == name]
            record = {"lane": lane["name"], "jobs": [{"job": j, **i} for j, i in mine]}
            if (self.queue / "disabled" / f"{lane['name']}.json").exists():
                record["disabled"] = True
                if not self.state["warned"].get(f"disabled-{lane['name']}"):
                    self.state["warned"][f"disabled-{lane['name']}"] = True
                    self.event("ALERT", f"lane {lane['name']} disabled itself after two quick family "
                               f"failures (queue/disabled/{lane['name']}.json); not resubmitting")
                lanes.append(record)
                continue
            allowed = {f["ordinal"]: f.get("lanes") for f in families}
            claimable = any(f["state"] == "queued" and (allowed[f["ordinal"]] is None
                                                       or lane["name"] in allowed[f["ordinal"]])
                            for f in remaining)
            if not mine and claimable:
                count = self.state["lane_submits"].get(lane["name"], 0)
                if count < self.args.max_lane_submits:
                    job = self.submit(lane)
                    self.state["lane_submits"][lane["name"]] = count + 1
                    record["jobs"] = [{"job": job, "state": "SUBMITTED"}]
                elif not self.state["warned"].get(f"lane-{lane['name']}"):
                    self.state["warned"][f"lane-{lane['name']}"] = True
                    self.event("ALERT", f"lane {lane['name']}: {count} submissions used; not resubmitting")
            for job, info in mine:
                if info["state"] != "RUNNING":
                    continue
                log = LOGS / f"{name}-{job}.out"
                silent = time.time() - log.stat().st_mtime if log.exists() else 0.0
                record["silent_seconds"] = round(silent)
                # run_family prints "<stage> progress: done/total" every 5 min even when a stage
                # hangs, so a frozen counter is the stall signal; a silent log is the fallback.
                progress = last_progress(log)
                tracked = self.state.setdefault("progress", {}).get(job)
                if progress is None or tracked is None or tracked["key"] != progress:
                    self.state["progress"][job] = {"key": progress, "since": time.time()}
                    frozen = 0.0
                else:
                    frozen = time.time() - tracked["since"]
                record["progress"], record["progress_frozen_seconds"] = progress, round(frozen)
                warn_key = f"stall-{job}"
                reason = None
                if progress is not None and frozen > self.args.progress_stall:
                    reason = f"progress '{progress}' unchanged for {frozen / 60:.0f} min"
                elif silent > self.args.stall_requeue:
                    reason = f"log silent {silent / 60:.0f} min"
                if reason:
                    count = self.state.setdefault("requeues", {}).get(job, 0)
                    if count < self.args.max_requeues:
                        subprocess.run(["scontrol", "requeue", job], check=False, timeout=120)
                        self.state["requeues"][job] = count + 1
                        self.state["progress"].pop(job, None)
                        self.event("REQUEUE", f"lane {lane['name']} job {job}: {reason}; requeued "
                                   f"({count + 1}/{self.args.max_requeues})")
                    elif not self.state["warned"].get(f"requeue-{job}"):
                        self.state["warned"][f"requeue-{job}"] = True
                        self.event("ALERT", f"lane {lane['name']} job {job}: {reason}; requeue limit reached")
                    self.state["warned"].pop(warn_key, None)
                elif silent > self.args.stall_warn and not self.state["warned"].get(warn_key):
                    self.state["warned"][warn_key] = True
                    self.event("STALL", f"lane {lane['name']} job {job}: log silent {silent / 60:.0f} min")
                elif silent <= self.args.stall_warn:
                    self.state["warned"].pop(warn_key, None)
            lanes.append(record)

        status = {
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "watchdog_job": os.environ.get("SLURM_JOB_ID"),
            "families_done": len(families) - len(remaining),
            "families_total": len(families),
            "epochs_done": sum(f["epochs_done"] for f in summary),
            "epochs_total": len(families) * int(self.campaign["epoch_limit"]),
            "families": summary,
            "lanes": lanes,
        }
        tmp = self.dir / "status.json.tmp"
        tmp.write_text(json.dumps(status, indent=1))
        os.replace(tmp, self.dir / "status.json")
        self.save()
        return not remaining

    def submit(self, lane: dict) -> str:
        command = ["sbatch", "--parsable", f"--job-name={self.lane_job_name(lane['name'])}", *lane["sbatch"],
                   str(REPO / "slurm/dexonomy_campaign_lane.sbatch"), str(self.root), lane["name"]]
        LOGS.mkdir(parents=True, exist_ok=True)  # Slurm does not create the log folder
        env = {**os.environ, "DEXONOMY_REPO_ROOT": str(REPO)}
        env.setdefault("DEXONOMY_ENV", sys.prefix)
        # The lane script's log path is relative to the submission directory.
        result = subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            self.event("ALERT", f"lane {lane['name']}: sbatch failed: {result.stderr.strip()}")
            return "?"
        job = result.stdout.strip().split(";")[0]
        self.event("SUBMIT", f"lane {lane['name']}: job {job} ({' '.join(lane['sbatch'])})")
        return job

    def run(self) -> int:
        self.event("START", f"watchdog job {os.environ.get('SLURM_JOB_ID')} for {self.root.name}")
        while True:
            try:
                if self.tick():
                    self.event("ALL_DONE", f"all {len(self.campaign['families'])} families reached "
                               f"epoch limit {self.campaign['epoch_limit']}")
                    return 0
            except Exception as exc:  # keep watching through transient Slurm/NFS errors
                self.event("ERROR", f"{type(exc).__name__}: {exc}")
            time.sleep(self.args.interval)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=300)
    parser.add_argument("--stall-warn", type=float, default=3600)
    parser.add_argument("--stall-requeue", type=float, default=3 * 3600)
    parser.add_argument("--max-lane-submits", type=int, default=20)
    parser.add_argument("--max-family-retries", type=int, default=2)
    parser.add_argument("--progress-stall", type=float, default=3600,
                        help="requeue a lane whose stage progress counter is frozen this long (s)")
    parser.add_argument("--max-requeues", type=int, default=3, help="stall requeues per Slurm job")
    parser.add_argument("--once", action="store_true", help="one pass, then exit (for checks)")
    args = parser.parse_args(argv)
    watchdog = Watchdog(args)
    if args.once:
        watchdog.tick()
        return 0
    return watchdog.run()


if __name__ == "__main__":
    sys.exit(main())
