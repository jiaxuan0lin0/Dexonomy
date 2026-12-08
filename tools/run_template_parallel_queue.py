#!/usr/bin/env python3
"""Run independent template pipelines in bounded one-GPU lanes.

The existing epoch dispatcher remains the owner of run roots, claims, locks,
and strict resume validation.  This helper partitions the GPUs and CPU affinity
of one Slurm allocation into independent lanes.  Every child sees one logical
GPU (cuda:0), while the parent remains alive to supervise retries and cleanup.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass
class RunningTemplate:
    template_id: int
    slot: int
    process: subprocess.Popen[bytes]


PROCESS_GROUP_TERM_SECONDS = 10.0
PROCESS_GROUP_KILL_SECONDS = 10.0
PROCESS_GROUP_POLL_SECONDS = 0.1
GPU_IDLE_TIMEOUT_SECONDS = 30.0
GPU_IDLE_POLL_SECONDS = 0.5


def parse_template_ids(raw: str) -> tuple[int, ...]:
    selected: set[int] = set()
    for token in raw.split(","):
        token = token.strip()
        if not token:
            raise argparse.ArgumentTypeError("template list contains an empty item")
        if "-" in token:
            pieces = token.split("-")
            if len(pieces) != 2 or not all(piece.isdigit() for piece in pieces):
                raise argparse.ArgumentTypeError(f"invalid template range: {token!r}")
            first, last = (int(piece) for piece in pieces)
            if first > last:
                raise argparse.ArgumentTypeError(f"descending template range: {token!r}")
            values = range(first, last + 1)
        else:
            if not token.isdigit():
                raise argparse.ArgumentTypeError(f"invalid template ID: {token!r}")
            values = (int(token),)
        for value in values:
            if not 0 <= value < 33:
                raise argparse.ArgumentTypeError(f"template ID outside 0-32: {value}")
            if value in selected:
                raise argparse.ArgumentTypeError(f"duplicate template ID: {value}")
            selected.add(value)
    if not selected:
        raise argparse.ArgumentTypeError("template list must not be empty")
    return tuple(sorted(selected))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--templates", required=True, type=parse_template_ids)
    parser.add_argument("--slots", required=True, type=int)
    parser.add_argument("--cpus-per-template", required=True, type=int)
    parser.add_argument("--mem-per-template-mb", required=True, type=int)
    parser.add_argument("--campaign-root", required=True)
    parser.add_argument("--bootstrap-campaign-root", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--dispatcher", required=True)
    parser.add_argument("--dexrun", required=True)
    parser.add_argument("--init-workers", required=True, type=int)
    parser.add_argument("--eval-workers", required=True, type=int)
    parser.add_argument("--processes-per-grasp-gpu", required=True, type=int)
    parser.add_argument("--epoch-limit", type=int, default=10)
    parser.add_argument("--retry-seconds", type=float, default=60.0)
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=1,
        help=(
            "maximum launches per template in one queue invocation; the "
            "production default fails closed after the first nonzero exit"
        ),
    )
    parser.add_argument("--launch-preflight-auditor")
    parser.add_argument("--launch-preflight-auditor-sha256")
    parser.add_argument("--launch-preflight-profile")
    parser.add_argument("--launch-preflight-snapshot-root")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if (
        args.slots < 1
        or args.cpus_per_template < 1
        or args.mem_per_template_mb < 1
    ):
        parser.error(
            "--slots, --cpus-per-template, and --mem-per-template-mb "
            "must be positive"
        )
    if args.retry_seconds < 0:
        parser.error("--retry-seconds cannot be negative")
    if args.max_attempts < 1:
        parser.error("--max-attempts must be positive")
    for name in ("init_workers", "eval_workers", "processes_per_grasp_gpu"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not 1 <= args.epoch_limit <= 10:
        parser.error("--epoch-limit must be between 1 and 10")
    launch_preflight = (
        args.launch_preflight_auditor,
        args.launch_preflight_auditor_sha256,
        args.launch_preflight_profile,
        args.launch_preflight_snapshot_root,
    )
    if any(value is not None for value in launch_preflight) and not all(
        value is not None for value in launch_preflight
    ):
        parser.error("all four --launch-preflight-* options must be supplied together")
    if args.launch_preflight_auditor_sha256 is not None and (
        len(args.launch_preflight_auditor_sha256) != 64
        or any(character not in "0123456789abcdef" for character in args.launch_preflight_auditor_sha256)
    ):
        parser.error("--launch-preflight-auditor-sha256 must be lowercase SHA256")
    return args


def template_command(args: argparse.Namespace, template_id: int) -> list[str]:
    return [
        args.python,
        args.dispatcher,
        "--campaign-root",
        args.campaign_root,
        "--bootstrap-campaign-root",
        args.bootstrap_campaign_root,
        "--families",
        str(template_id),
        "--n-cfg",
        "0",
        "--gpus",
        "0",
        "--stage-mode",
        "barrier_all_gpus",
        "--repo",
        args.repo,
        "--dexrun",
        args.dexrun,
        "--init-workers",
        str(args.init_workers),
        "--eval-workers",
        str(args.eval_workers),
        "--processes-per-grasp-gpu",
        str(args.processes_per_grasp_gpu),
        "--epoch-limit",
        str(args.epoch_limit),
    ]


def allocation_lanes(args: argparse.Namespace) -> tuple[tuple[str, tuple[int, ...]], ...]:
    if "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError("parallel template queue requires a Slurm allocation")
    allocated_cpu_ids = tuple(sorted(os.sched_getaffinity(0)))
    allocated_cpus = len(allocated_cpu_ids)
    required_cpus = args.slots * args.cpus_per_template
    if required_cpus > allocated_cpus:
        raise RuntimeError(
            f"template slots require {required_cpus} CPUs but job has {allocated_cpus}"
        )
    allocated_memory = int(
        os.environ.get(
            "SLURM_MEM_PER_NODE",
            os.environ.get("SLURM_MEM_PER_NODE_PACK_GROUP_0", "0"),
        )
    )
    required_memory = args.slots * args.mem_per_template_mb
    if allocated_memory and required_memory > allocated_memory:
        raise RuntimeError(
            f"template slots require {required_memory} MiB but job has "
            f"{allocated_memory} MiB"
        )
    visible_gpus = tuple(
        value.strip()
        for value in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if value.strip()
    )
    if len(visible_gpus) != args.slots:
        raise RuntimeError(
            f"template queue requires exactly {args.slots} visible GPUs; "
            f"found {len(visible_gpus)}"
        )
    lanes = []
    for slot, gpu_id in enumerate(visible_gpus):
        start = slot * args.cpus_per_template
        stop = start + args.cpus_per_template
        lanes.append((gpu_id, allocated_cpu_ids[start:stop]))
    return tuple(lanes)


def _process_group_exists(process_group: int) -> bool:
    try:
        os.killpg(process_group, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_for_process_group_exit(
    process_group: int,
    timeout: float,
    leader: subprocess.Popen[bytes] | subprocess.Popen[str] | None = None,
) -> bool:
    deadline = time.monotonic() + timeout
    while True:
        # Reap an exited process-group leader before probing the PGID.  A zombie
        # leader still answers killpg(..., 0), which previously made shutdown
        # wait through TERM/KILL timeouts even after every worker had exited.
        if leader is not None:
            leader.poll()
        if not _process_group_exists(process_group):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(PROCESS_GROUP_POLL_SECONDS)


def clean_template_process_group(item: RunningTemplate) -> None:
    """Reap every process in a completed lane before its GPU can be reused."""

    process_group = item.process.pid
    item.process.poll()
    if not _process_group_exists(process_group):
        return
    try:
        os.killpg(process_group, signal.SIGTERM)
    except ProcessLookupError:
        return
    if _wait_for_process_group_exit(
        process_group, PROCESS_GROUP_TERM_SECONDS, item.process
    ):
        return
    try:
        os.killpg(process_group, signal.SIGKILL)
    except ProcessLookupError:
        return
    if not _wait_for_process_group_exit(
        process_group, PROCESS_GROUP_KILL_SECONDS, item.process
    ):
        raise RuntimeError(
            f"template {item.template_id} process group {process_group} survived "
            "SIGKILL; refusing to reuse its GPU lane"
        )


def _gpu_compute_processes(gpu_id: str) -> tuple[str, ...]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--id",
            gpu_id,
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"cannot inspect GPU lane {gpu_id}: "
            + (result.stderr.strip() or f"nvidia-smi exit {result.returncode}")
        )
    return tuple(line.strip() for line in result.stdout.splitlines() if line.strip())


def wait_for_gpu_lane_idle(gpu_id: str) -> None:
    deadline = time.monotonic() + GPU_IDLE_TIMEOUT_SECONDS
    while True:
        processes = _gpu_compute_processes(gpu_id)
        if not processes:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"GPU lane {gpu_id} still has compute processes after "
                f"{GPU_IDLE_TIMEOUT_SECONDS:.0f}s: {', '.join(processes)}; "
                "refusing to launch or reuse the lane"
            )
        time.sleep(GPU_IDLE_POLL_SECONDS)


def terminate_all(running: dict[int, RunningTemplate]) -> None:
    errors: list[str] = []
    for item in running.values():
        try:
            clean_template_process_group(item)
        except RuntimeError as exc:
            errors.append(str(exc))
    if errors:
        raise RuntimeError("; ".join(errors))


def _sha256_regular(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"launch preflight auditor is absent or unsafe: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_launch_preflight(args: argparse.Namespace, repo: Path) -> None:
    if args.launch_preflight_auditor is None:
        return
    auditor_input = Path(args.launch_preflight_auditor).expanduser()
    actual_sha256 = _sha256_regular(auditor_input)
    if actual_sha256 != args.launch_preflight_auditor_sha256:
        raise RuntimeError(
            "launch preflight auditor SHA changed: "
            f"{actual_sha256} != {args.launch_preflight_auditor_sha256}"
        )
    auditor = auditor_input.resolve()
    result = subprocess.run(
        [
            args.python,
            str(auditor),
            "--profile",
            args.launch_preflight_profile,
            "--snapshot-root",
            args.launch_preflight_snapshot_root,
        ],
        cwd=repo,
        env=os.environ.copy(),
        stdout=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"launch preflight failed with exit {result.returncode}; "
            "no new template lane was started"
        )


def run_queue(args: argparse.Namespace) -> int:
    if args.dry_run:
        for index, template_id in enumerate(args.templates):
            slot = index % args.slots
            print(
                f"slot={slot} CUDA_VISIBLE_DEVICES=<gpu-{slot}> "
                + " ".join(template_command(args, template_id))
            )
        return 0

    lanes = allocation_lanes(args)
    repo = Path(args.repo).expanduser().resolve()
    if not repo.is_dir():
        raise RuntimeError(f"repository does not exist: {repo}")
    pending = list(args.templates)
    retry_at: dict[int, float] = {template_id: 0.0 for template_id in pending}
    attempts: dict[int, int] = {template_id: 0 for template_id in pending}
    running: dict[int, RunningTemplate] = {}
    completed: set[int] = set()
    failed: dict[int, int] = {}
    stopping = False

    def request_stop(_signum: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    try:
        while pending or running:
            if stopping:
                terminate_all(running)
                return 130

            now = time.monotonic()
            launchable = [value for value in pending if retry_at[value] <= now]
            busy_slots = {item.slot for item in running.values()}
            free_slots = [slot for slot in range(args.slots) if slot not in busy_slots]
            if launchable and free_slots:
                # Re-audit immediately before every launch wave, including a
                # slot that becomes free days after the queue started.  This
                # closes the live-tools gap between the supervisor's initial
                # preflight and later family-process creation.
                _run_launch_preflight(args, repo)
            while launchable and free_slots:
                template_id = launchable.pop(0)
                slot = free_slots.pop(0)
                pending.remove(template_id)
                command = template_command(args, template_id)
                gpu_id, cpu_ids = lanes[slot]
                wait_for_gpu_lane_idle(gpu_id)
                child_env = os.environ.copy()
                child_env["CUDA_VISIBLE_DEVICES"] = gpu_id
                child_env["GPU_DEVICE_ORDINAL"] = gpu_id
                child_env["SLURM_CPUS_PER_TASK"] = str(args.cpus_per_template)
                attempts[template_id] += 1
                print(
                    f"Template {template_id}: launching one-GPU pipeline; "
                    f"slot={slot} gpu={gpu_id} cpus={len(cpu_ids)} "
                    f"attempt={attempts[template_id]}/{args.max_attempts} "
                    f"active={len(running) + 1}/{args.slots}",
                    flush=True,
                )
                process = subprocess.Popen(
                    command,
                    cwd=repo,
                    env=child_env,
                    start_new_session=True,
                    preexec_fn=lambda ids=cpu_ids: os.sched_setaffinity(0, ids),
                )
                running[process.pid] = RunningTemplate(template_id, slot, process)

            made_progress = False
            for pid, item in tuple(running.items()):
                status = item.process.poll()
                if status is None:
                    continue
                del running[pid]
                made_progress = True
                clean_template_process_group(item)
                if status == 0:
                    completed.add(item.template_id)
                    print(
                        f"Template {item.template_id}: completed; "
                        f"done={len(completed)}/{len(args.templates)}",
                        flush=True,
                    )
                else:
                    if attempts[item.template_id] >= args.max_attempts:
                        failed[item.template_id] = status
                        print(
                            f"Template {item.template_id}: step exited {status}; "
                            "automatic retry limit reached, failing closed",
                            file=sys.stderr,
                            flush=True,
                        )
                    else:
                        retry_at[item.template_id] = (
                            time.monotonic() + args.retry_seconds
                        )
                        pending.append(item.template_id)
                        pending.sort()
                        print(
                            f"Template {item.template_id}: step exited {status}; "
                            f"preserved for bounded retry in "
                            f"{args.retry_seconds:.0f}s",
                            file=sys.stderr,
                            flush=True,
                        )

            if not made_progress:
                time.sleep(1.0)
    finally:
        if running:
            terminate_all(running)
    if failed:
        print(
            "Template queue failed closed: "
            + ", ".join(
                f"{template_id}=exit-{status}"
                for template_id, status in sorted(failed.items())
            ),
            file=sys.stderr,
            flush=True,
        )
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return run_queue(parse_args(argv))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
