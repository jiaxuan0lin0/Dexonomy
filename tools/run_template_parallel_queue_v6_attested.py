#!/usr/bin/env python3
"""Run v5 template lanes behind storage-attested per-lane launch admission.

Scientific commands, CPU/GPU lane partitioning, retry timing, and v5 family
resume ownership are inherited unchanged from ``run_template_parallel_queue``.
The only launch change is a private broker admission: every newly spawned
dispatcher finishes its locked resume inspection and reports readiness over an
inherited socketpair.  The broker then revalidates the node-local proof and
releases that dispatcher immediately.  A slow or failed sibling therefore
cannot hold already-ready lanes behind a whole-wave barrier.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import secrets
import selectors
import signal
import socket
import stat
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

try:
    from tools import run_template_parallel_queue as v5_queue
except ModuleNotFoundError as exc:
    if exc.name != "tools":
        raise
    import run_template_parallel_queue as v5_queue  # type: ignore[no-redef]


READY_SCHEMA = "dexonomy-v6-launch-wave-ready-v1"
ATTESTATION_SCHEMA = "dexonomy-v6-launch-wave-attestation-v1"
MAX_PACKET_BYTES = 64 * 1024
ATTESTATION_TTL_NS = 60 * 1_000_000_000
READY_TIMEOUT_NS = 30 * 60 * 1_000_000_000
READY_STATUS_INTERVAL_SECONDS = 60.0
READY_TERMINATE_GRACE_SECONDS = 10.0
DISPATCHER_BASENAME = "run_epoch_pipeline_family_dispatch_v6_attested.py"
LOGICAL_REPO = Path(".")
EXPECTED_DISPATCHER_SHA256 = (
    "fb9515adecbcc39ba027cb38f145612857b5e614403576fe598e97d807b9c206"
)


@dataclass
class WaveEndpoint:
    item: v5_queue.RunningTemplate
    capability: socket.socket
    nonce: str
    launched_monotonic_ns: int
    ready_deadline_monotonic_ns: int
    ready: dict[str, Any] | None = None


def _canonical_node() -> str:
    return socket.gethostname().split(".", 1)[0]


def _sha256_regular_no_follow(path: Path) -> str:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    digest = hashlib.sha256()
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise RuntimeError(f"v6 pinned path is not a regular file: {path}")
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)
    finally:
        os.close(descriptor)


def _reject_symlink_components(path: Path) -> None:
    absolute = path.absolute()
    current = Path(absolute.anchor)
    for component in absolute.parts[1:]:
        current /= component
        try:
            mode = os.lstat(current).st_mode
        except FileNotFoundError as exc:
            raise RuntimeError(f"v6 pinned path component is absent: {current}") from exc
        if stat.S_ISLNK(mode):
            raise RuntimeError(f"v6 pinned path component is a symlink: {current}")


def _verify_wave_dispatcher(args: Any) -> None:
    local_root_raw = os.environ.get("DEXONOMY_V6_LOCAL_CODE_ROOT", "")
    if not local_root_raw:
        raise RuntimeError("DEXONOMY_V6_LOCAL_CODE_ROOT is absent")
    local_root = Path(local_root_raw).expanduser().absolute()
    if local_root.is_symlink() or not local_root.is_dir() or not str(local_root).startswith("/tmp/"):
        raise RuntimeError("v6 local code root is absent or unsafe")
    expected = (local_root / "tools" / DISPATCHER_BASENAME).absolute()
    candidate = Path(args.dispatcher).expanduser().absolute()
    if candidate != expected:
        raise RuntimeError(
            f"v6 wave dispatcher path differs: {candidate} != {expected}"
        )
    _reject_symlink_components(candidate)
    actual = _sha256_regular_no_follow(candidate)
    if actual != EXPECTED_DISPATCHER_SHA256:
        raise RuntimeError(
            "v6 wave dispatcher SHA changed: "
            f"{actual} != {EXPECTED_DISPATCHER_SHA256}"
        )


def _decode_packet(payload: bytes) -> dict[str, Any]:
    if not payload or len(payload) >= MAX_PACKET_BYTES:
        raise RuntimeError("v6 readiness packet is empty or oversized")
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("v6 readiness packet is not JSON") from exc
    if not isinstance(value, dict):
        raise RuntimeError("v6 readiness packet is not an object")
    return value


def _validate_ready(
    value: dict[str, Any],
    *,
    endpoint: WaveEndpoint,
    args: Any,
    wave: int,
    job_id: str,
    node: str,
    received_monotonic_ns: int,
) -> None:
    exact_keys = {
        "schema",
        "status",
        "job_id",
        "node",
        "wave",
        "template_id",
        "slot",
        "child_pid",
        "broker_pid",
        "nonce",
        "ready_monotonic_ns",
        "auditor_sha256",
        "profile",
        "snapshot_root",
        "launch_archive_sha256",
        "environment_archive_sha256",
        "envelope_sha256",
        "storage_nonce",
        "storage_issued_at_utc",
        "storage_expires_at_utc",
        "raw_result_sha256",
        "admission_wall_time_ns",
        "admission_monotonic_ns",
        "admission_boot_id",
        "job_nonce",
    }
    expected = {
        "schema": READY_SCHEMA,
        "job_id": job_id,
        "node": node,
        "wave": wave,
        "template_id": endpoint.item.template_id,
        "slot": endpoint.item.slot,
        "child_pid": endpoint.item.process.pid,
        "broker_pid": os.getpid(),
        "nonce": endpoint.nonce,
        "auditor_sha256": args.launch_preflight_auditor_sha256,
        "profile": args.launch_preflight_profile,
        "snapshot_root": args.launch_preflight_snapshot_root,
        "launch_archive_sha256": os.environ.get(
            "DEXONOMY_V6_LAUNCH_ARCHIVE_SHA256", ""
        ),
        "environment_archive_sha256": os.environ.get(
            "DEXONOMY_V6_ENV_ARCHIVE_SHA256", ""
        ),
        "envelope_sha256": os.environ.get("DEXONOMY_V6_ENVELOPE_SHA256", ""),
        "storage_nonce": os.environ.get("DEXONOMY_V6_STORAGE_NONCE", ""),
        "storage_issued_at_utc": os.environ.get(
            "DEXONOMY_V6_STORAGE_ISSUED_AT_UTC", ""
        ),
        "storage_expires_at_utc": os.environ.get(
            "DEXONOMY_V6_STORAGE_EXPIRES_AT_UTC", ""
        ),
        "raw_result_sha256": os.environ.get(
            "DEXONOMY_V6_RAW_RESULT_SHA256", ""
        ),
        "admission_wall_time_ns": int(
            os.environ.get("DEXONOMY_V6_ADMISSION_WALL_TIME_NS", "0")
        ),
        "admission_monotonic_ns": int(
            os.environ.get("DEXONOMY_V6_ADMISSION_MONOTONIC_NS", "0")
        ),
        "admission_boot_id": os.environ.get(
            "DEXONOMY_V6_ADMISSION_BOOT_ID", ""
        ),
        "job_nonce": os.environ.get("DEXONOMY_V6_JOB_NONCE", ""),
    }
    if set(value) != exact_keys:
        raise RuntimeError("v6 readiness fields differ")
    if value.get("status") not in {"launch", "skip"}:
        raise RuntimeError("v6 readiness status differs")
    for key, expected_value in expected.items():
        if value.get(key) != expected_value:
            raise RuntimeError(f"v6 readiness binding differs: {key}")
    ready_clock = value.get("ready_monotonic_ns")
    if (
        not isinstance(ready_clock, int)
        or isinstance(ready_clock, bool)
        or ready_clock < endpoint.launched_monotonic_ns
        or ready_clock > received_monotonic_ns
        or received_monotonic_ns > endpoint.ready_deadline_monotonic_ns
    ):
        raise RuntimeError("v6 readiness monotonic clock differs")


def _failure_packet(error: str) -> bytes:
    value = {
        "schema": ATTESTATION_SCHEMA,
        "passed": False,
        "error": error[:2048],
    }
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _verify_storage_proof(args: Any, *, job_id: str, node: str) -> dict[str, Any]:
    verifier = Path(args.launch_preflight_auditor).expanduser().absolute()
    _reject_symlink_components(verifier)
    actual = _sha256_regular_no_follow(verifier)
    if actual != args.launch_preflight_auditor_sha256:
        raise RuntimeError(
            f"v6 local envelope verifier SHA changed: {actual} != "
            f"{args.launch_preflight_auditor_sha256}"
        )
    audited_snapshot = os.environ.get("DEXONOMY_V6_AUDITED_SNAPSHOT_ROOT", "")
    if not audited_snapshot:
        raise RuntimeError("DEXONOMY_V6_AUDITED_SNAPSHOT_ROOT is absent")
    result = subprocess.run(
        [
            "/usr/bin/python3",
            "-I",
            str(verifier),
            "--profile",
            args.launch_preflight_profile,
            "--snapshot-root",
            audited_snapshot,
        ],
        cwd="/tmp",
        env=os.environ.copy(),
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "storage audit proof rejected: "
            + (result.stderr.strip() or f"exit {result.returncode}")
        )
    try:
        proof = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("storage audit verifier did not return JSON") from exc
    expected = {
        "schema": "dexonomy-sharpa-storage-audit-proof-v1",
        "passed": True,
        "job_id": job_id,
        "node": node,
        "profile": args.launch_preflight_profile,
        "snapshot_root": audited_snapshot,
        "envelope_sha256": os.environ.get("DEXONOMY_V6_ENVELOPE_SHA256", ""),
        "storage_nonce": os.environ.get("DEXONOMY_V6_STORAGE_NONCE", ""),
        "storage_issued_at_utc": os.environ.get(
            "DEXONOMY_V6_STORAGE_ISSUED_AT_UTC", ""
        ),
        "storage_expires_at_utc": os.environ.get(
            "DEXONOMY_V6_STORAGE_EXPIRES_AT_UTC", ""
        ),
        "raw_result_sha256": os.environ.get(
            "DEXONOMY_V6_RAW_RESULT_SHA256", ""
        ),
        "runtime_aggregate": (
            "a4ee03cea288d543e2ff8a95634f84b3e73728811ed38e8075aa72b14498b491"
        ),
        "sharpa_closure_aggregate": (
            "707469a613a460175f9a8c47380bbe109280abb51de8b3ed0d8312b887607dd8"
        ),
        "template_aggregate": (
            "e3663d794459893dc6be0b8871de5bc5e291275f8b09f62714a498204a8503cf"
        ),
        "admission_job_id": job_id,
        "admission_node": node,
        "admission_wall_time_ns": int(
            os.environ.get("DEXONOMY_V6_ADMISSION_WALL_TIME_NS", "0")
        ),
        "admission_monotonic_ns": int(
            os.environ.get("DEXONOMY_V6_ADMISSION_MONOTONIC_NS", "0")
        ),
        "admission_boot_id": os.environ.get(
            "DEXONOMY_V6_ADMISSION_BOOT_ID", ""
        ),
        "job_nonce": os.environ.get("DEXONOMY_V6_JOB_NONCE", ""),
    }
    if not isinstance(proof, dict) or proof != expected:
        raise RuntimeError("storage audit proof binding or result identity differs")
    return proof


def _send_failure(endpoints: Sequence[WaveEndpoint], error: str) -> None:
    payload = _failure_packet(error)
    for endpoint in endpoints:
        try:
            endpoint.capability.setblocking(True)
            endpoint.capability.send(payload)
        except OSError:
            pass


def _close_endpoints(endpoints: Sequence[WaveEndpoint]) -> None:
    for endpoint in endpoints:
        try:
            endpoint.capability.close()
        except OSError:
            pass


def _process_state(pid: int) -> str:
    """Return a diagnostic Linux process state without making it authoritative."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text(encoding="ascii").split()
    except (OSError, UnicodeError):
        return "?"
    return fields[2] if len(fields) >= 3 else "?"


def _signal_endpoint(endpoint: WaveEndpoint, signum: int) -> None:
    """Signal only one dispatcher's session/process group."""
    try:
        os.killpg(endpoint.item.process.pid, signum)
    except ProcessLookupError:
        pass


def _remove_endpoint(
    selector: selectors.BaseSelector,
    pending: dict[int, WaveEndpoint],
    endpoint: WaveEndpoint,
) -> None:
    descriptor = endpoint.capability.fileno()
    if descriptor >= 0:
        try:
            selector.unregister(endpoint.capability)
        except (KeyError, ValueError):
            pass
        pending.pop(descriptor, None)
    try:
        endpoint.capability.close()
    except OSError:
        pass


def _attestation_packet(
    *,
    endpoint: WaveEndpoint,
    args: Any,
    wave: int,
    job_id: str,
    node: str,
    storage_proof: dict[str, Any],
    audit_start_monotonic_ns: int,
    audit_end_monotonic_ns: int,
    release_monotonic_ns: int,
) -> bytes:
    assert endpoint.ready is not None
    value = {
        "schema": ATTESTATION_SCHEMA,
        "passed": True,
        "job_id": job_id,
        "node": node,
        "wave": wave,
        "template_id": endpoint.item.template_id,
        "slot": endpoint.item.slot,
        "child_pid": endpoint.item.process.pid,
        "broker_pid": os.getpid(),
        "nonce": endpoint.nonce,
        "ready_monotonic_ns": endpoint.ready["ready_monotonic_ns"],
        "audit_start_monotonic_ns": audit_start_monotonic_ns,
        "audit_end_monotonic_ns": audit_end_monotonic_ns,
        "release_monotonic_ns": release_monotonic_ns,
        "valid_until_monotonic_ns": release_monotonic_ns + ATTESTATION_TTL_NS,
        "auditor_sha256": args.launch_preflight_auditor_sha256,
        "profile": args.launch_preflight_profile,
        "snapshot_root": args.launch_preflight_snapshot_root,
        "launch_archive_sha256": os.environ[
            "DEXONOMY_V6_LAUNCH_ARCHIVE_SHA256"
        ],
        "environment_archive_sha256": os.environ[
            "DEXONOMY_V6_ENV_ARCHIVE_SHA256"
        ],
        "envelope_sha256": storage_proof["envelope_sha256"],
        "storage_nonce": storage_proof["storage_nonce"],
        "storage_issued_at_utc": storage_proof["storage_issued_at_utc"],
        "storage_expires_at_utc": storage_proof["storage_expires_at_utc"],
        "raw_result_sha256": storage_proof["raw_result_sha256"],
        "admission_wall_time_ns": storage_proof["admission_wall_time_ns"],
        "admission_monotonic_ns": storage_proof["admission_monotonic_ns"],
        "admission_boot_id": storage_proof["admission_boot_id"],
        "job_nonce": storage_proof["job_nonce"],
    }
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    if len(payload) >= MAX_PACKET_BYTES:
        raise RuntimeError("v6 launch-wave attestation packet is oversized")
    return payload


def _coordinate_wave(
    *,
    endpoints: Sequence[WaveEndpoint],
    args: Any,
    wave: int,
    job_id: str,
    node: str,
    stop_requested: Callable[[], bool],
) -> bool:
    pending = {endpoint.capability.fileno(): endpoint for endpoint in endpoints}
    terminating: dict[int, tuple[WaveEndpoint, float]] = {}
    released = 0
    rejected = 0
    next_status = time.monotonic() + READY_STATUS_INTERVAL_SECONDS
    selector = selectors.DefaultSelector()
    try:
        for endpoint in endpoints:
            endpoint.capability.setblocking(False)
            selector.register(endpoint.capability, selectors.EVENT_READ, endpoint)
        while pending or terminating:
            if stop_requested():
                survivors = tuple(pending.values())
                _send_failure(survivors, "queue stop requested before lane admission")
                for endpoint in survivors:
                    _signal_endpoint(endpoint, signal.SIGTERM)
                return False

            now = time.monotonic()
            now_ns = time.monotonic_ns()
            for pid, (endpoint, kill_deadline) in tuple(terminating.items()):
                if endpoint.item.process.poll() is not None:
                    terminating.pop(pid, None)
                elif now >= kill_deadline:
                    _signal_endpoint(endpoint, signal.SIGKILL)
                    terminating.pop(pid, None)
                    print(
                        f"v6 launch wave {wave}: template "
                        f"{endpoint.item.template_id} did not exit after TERM; "
                        "sent KILL",
                        file=sys.stderr,
                        flush=True,
                    )

            for descriptor, endpoint in tuple(pending.items()):
                status = endpoint.item.process.poll()
                if status is not None:
                    error = (
                        f"dispatcher {endpoint.item.template_id} exited "
                        f"{status} before lane readiness"
                    )
                    print(f"ERROR: {error}", file=sys.stderr, flush=True)
                    _remove_endpoint(selector, pending, endpoint)
                    rejected += 1
                elif now_ns >= endpoint.ready_deadline_monotonic_ns:
                    elapsed = (now_ns - endpoint.launched_monotonic_ns) / 1e9
                    error = (
                        f"dispatcher {endpoint.item.template_id} readiness timed "
                        f"out after {elapsed:.1f}s; state="
                        f"{_process_state(endpoint.item.process.pid)}"
                    )
                    print(f"ERROR: {error}", file=sys.stderr, flush=True)
                    _send_failure((endpoint,), error)
                    _remove_endpoint(selector, pending, endpoint)
                    _signal_endpoint(endpoint, signal.SIGTERM)
                    terminating[endpoint.item.process.pid] = (
                        endpoint,
                        now + READY_TERMINATE_GRACE_SECONDS,
                    )
                    rejected += 1

            if now >= next_status and pending:
                for endpoint in pending.values():
                    current_ns = time.monotonic_ns()
                    elapsed = max(
                        0.0,
                        (current_ns - endpoint.launched_monotonic_ns) / 1e9,
                    )
                    remaining = max(
                        0.0,
                        (
                            endpoint.ready_deadline_monotonic_ns - current_ns
                        )
                        / 1e9,
                    )
                    print(
                        f"v6 launch wave {wave}: waiting for template "
                        f"{endpoint.item.template_id} pid="
                        f"{endpoint.item.process.pid} state="
                        f"{_process_state(endpoint.item.process.pid)} "
                        f"elapsed={elapsed:.1f}s deadline_in={remaining:.1f}s",
                        flush=True,
                    )
                next_status = now + READY_STATUS_INTERVAL_SECONDS

            events = selector.select(timeout=1.0) if pending else ()
            for key, _mask in events:
                endpoint = key.data
                assert isinstance(endpoint, WaveEndpoint)
                if endpoint.capability.fileno() not in pending:
                    continue
                try:
                    payload = endpoint.capability.recv(MAX_PACKET_BYTES)
                    value = _decode_packet(payload)
                    received = time.monotonic_ns()
                    _validate_ready(
                        value,
                        endpoint=endpoint,
                        args=args,
                        wave=wave,
                        job_id=job_id,
                        node=node,
                        received_monotonic_ns=received,
                    )
                except (OSError, RuntimeError) as exc:
                    error = f"dispatcher {endpoint.item.template_id} readiness rejected: {exc}"
                    print(f"ERROR: {error}", file=sys.stderr, flush=True)
                    _send_failure((endpoint,), error)
                    _remove_endpoint(selector, pending, endpoint)
                    _signal_endpoint(endpoint, signal.SIGTERM)
                    terminating[endpoint.item.process.pid] = (
                        endpoint,
                        time.monotonic() + READY_TERMINATE_GRACE_SECONDS,
                    )
                    rejected += 1
                    continue
                endpoint.ready = value
                audit_start = time.monotonic_ns()
                try:
                    storage_proof = _verify_storage_proof(
                        args, job_id=job_id, node=node
                    )
                    audit_end = time.monotonic_ns()
                    release = time.monotonic_ns()
                    attestation = _attestation_packet(
                        endpoint=endpoint,
                        args=args,
                        wave=wave,
                        job_id=job_id,
                        node=node,
                        storage_proof=storage_proof,
                        audit_start_monotonic_ns=audit_start,
                        audit_end_monotonic_ns=audit_end,
                        release_monotonic_ns=release,
                    )
                    endpoint.capability.settimeout(2.0)
                    sent = endpoint.capability.send(attestation)
                    if sent != len(attestation):
                        raise RuntimeError("attestation packet was partially sent")
                except (OSError, RuntimeError, ValueError) as exc:
                    error = (
                        f"dispatcher {endpoint.item.template_id} lane audit "
                        f"failed: {exc}"
                    )
                    print(f"ERROR: {error}", file=sys.stderr, flush=True)
                    _send_failure((endpoint,), error)
                    _remove_endpoint(selector, pending, endpoint)
                    _signal_endpoint(endpoint, signal.SIGTERM)
                    terminating[endpoint.item.process.pid] = (
                        endpoint,
                        time.monotonic() + READY_TERMINATE_GRACE_SECONDS,
                    )
                    rejected += 1
                    continue
                _remove_endpoint(selector, pending, endpoint)
                released += 1
                print(
                    f"v6 launch wave {wave}: storage proof released template "
                    f"{endpoint.item.template_id} immediately; "
                    f"released={released}/{len(endpoints)}",
                    flush=True,
                )
        print(
            f"v6 launch wave {wave}: lane admission complete; "
            f"released={released} rejected={rejected}",
            flush=True,
        )
        return rejected == 0
    finally:
        selector.close()
        _close_endpoints(endpoints)


def _launch_wave(
    *,
    args: Any,
    repo: Path,
    lanes: tuple[tuple[str, tuple[int, ...]], ...],
    pending: list[int],
    running: dict[int, v5_queue.RunningTemplate],
    launchable: list[int],
    free_slots: list[int],
    wave: int,
    job_id: str,
    node: str,
) -> list[WaveEndpoint]:
    _verify_wave_dispatcher(args)
    endpoints: list[WaveEndpoint] = []
    while launchable and free_slots:
        template_id = launchable.pop(0)
        slot = free_slots.pop(0)
        pending.remove(template_id)
        command = v5_queue.template_command(args, template_id)
        gpu_id, cpu_ids = lanes[slot]
        child_env = os.environ.copy()
        child_env["CUDA_VISIBLE_DEVICES"] = gpu_id
        child_env["GPU_DEVICE_ORDINAL"] = gpu_id
        child_env["SLURM_CPUS_PER_TASK"] = str(args.cpus_per_template)
        parent_capability, child_capability = socket.socketpair(
            socket.AF_UNIX, socket.SOCK_SEQPACKET
        )
        nonce = secrets.token_hex(32)
        child_env.update(
            {
                "DEXONOMY_V6_ATTEST_FD": str(child_capability.fileno()),
                "DEXONOMY_V6_ATTEST_JOB_ID": job_id,
                "DEXONOMY_V6_ATTEST_NODE": node,
                "DEXONOMY_V6_ATTEST_WAVE": str(wave),
                "DEXONOMY_V6_ATTEST_TEMPLATE_ID": str(template_id),
                "DEXONOMY_V6_ATTEST_SLOT": str(slot),
                "DEXONOMY_V6_ATTEST_BROKER_PID": str(os.getpid()),
                "DEXONOMY_V6_ATTEST_NONCE": nonce,
            }
        )
        print(
            f"Template {template_id}: launching one-GPU pipeline; "
            f"slot={slot} gpu={gpu_id} cpus={len(cpu_ids)} "
            f"active={len(running) + 1}/{args.slots}",
            flush=True,
        )
        launched_monotonic_ns = time.monotonic_ns()
        try:
            process = subprocess.Popen(
                command,
                # The dispatcher command carries the absolute scientific
                # --repo argument, and its eventual shard still runs with the
                # original NFS repository cwd.  Keeping only this pre-readiness
                # launcher cwd local prevents Popen's pre-exec chdir error pipe
                # from blocking the broker before a deadline exists.
                cwd="/tmp",
                env=child_env,
                start_new_session=True,
                pass_fds=(child_capability.fileno(),),
                preexec_fn=lambda ids=cpu_ids: os.sched_setaffinity(0, ids),
            )
        except BaseException:
            parent_capability.close()
            child_capability.close()
            raise
        child_capability.close()
        item = v5_queue.RunningTemplate(template_id, slot, process)
        running[process.pid] = item
        endpoints.append(
            WaveEndpoint(
                item,
                parent_capability,
                nonce,
                launched_monotonic_ns,
                launched_monotonic_ns + READY_TIMEOUT_NS,
            )
        )
    return endpoints


def run_queue(args: Any) -> int:
    if args.dry_run:
        return v5_queue.run_queue(args)
    if args.launch_preflight_auditor is None:
        raise RuntimeError("v6 attested queue requires all launch-preflight options")

    lanes = v5_queue.allocation_lanes(args)
    # Keep the first NFS touch inside a tracked dispatcher.  resolve()/is_dir()
    # here could block the broker before any per-lane readiness deadline exists.
    # The production profile already freezes the logical repository path, so an
    # exact lexical match is both stricter and free of storage I/O.
    if args.repo != str(LOGICAL_REPO):
        raise RuntimeError(
            f"v6 logical repository differs: {args.repo!r} != {str(LOGICAL_REPO)!r}"
        )
    repo = LOGICAL_REPO
    local_root_raw = os.environ.get("DEXONOMY_V6_LOCAL_CODE_ROOT", "")
    if not local_root_raw:
        raise RuntimeError("v6 attested queue lacks DEXONOMY_V6_LOCAL_CODE_ROOT")
    expected_queue = (
        Path(local_root_raw).expanduser().resolve()
        / "tools/run_template_parallel_queue.py"
    )
    if Path(v5_queue.__file__).resolve() != expected_queue:
        raise RuntimeError("v6 queue imported its base queue outside local launch code")
    archive_sha = os.environ.get("DEXONOMY_V6_LAUNCH_ARCHIVE_SHA256", "")
    if len(archive_sha) != 64 or any(
        character not in "0123456789abcdef" for character in archive_sha
    ):
        raise RuntimeError("v6 queue lacks the pinned launch archive identity")
    environment_archive_sha = os.environ.get(
        "DEXONOMY_V6_ENV_ARCHIVE_SHA256", ""
    )
    if len(environment_archive_sha) != 64 or any(
        character not in "0123456789abcdef"
        for character in environment_archive_sha
    ):
        raise RuntimeError("v6 queue lacks the pinned environment archive identity")
    job_id = os.environ.get("SLURM_JOB_ID", "")
    if not job_id:
        raise RuntimeError("v6 attested queue lacks SLURM_JOB_ID")
    node = _canonical_node()
    pending = list(args.templates)
    retry_at: dict[int, float] = {template_id: 0.0 for template_id in pending}
    attempts: dict[int, int] = {template_id: 0 for template_id in pending}
    running: dict[int, v5_queue.RunningTemplate] = {}
    completed: set[int] = set()
    failed: dict[int, int] = {}
    stopping = False
    wave = 0

    def request_stop(_signum: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    try:
        while pending or running:
            if stopping:
                v5_queue.terminate_all(running)
                return 130

            now = time.monotonic()
            launchable = [value for value in pending if retry_at[value] <= now]
            busy_slots = {item.slot for item in running.values()}
            free_slots = [slot for slot in range(args.slots) if slot not in busy_slots]
            if launchable and free_slots:
                wave += 1
                endpoints = _launch_wave(
                    args=args,
                    repo=repo,
                    lanes=lanes,
                    pending=pending,
                    running=running,
                    launchable=launchable,
                    free_slots=free_slots,
                    wave=wave,
                    job_id=job_id,
                    node=node,
                )
                for endpoint in endpoints:
                    attempts[endpoint.item.template_id] += 1
                _coordinate_wave(
                    endpoints=endpoints,
                    args=args,
                    wave=wave,
                    job_id=job_id,
                    node=node,
                    stop_requested=lambda: stopping,
                )

            made_progress = False
            for pid, item in tuple(running.items()):
                status = item.process.poll()
                if status is None:
                    continue
                del running[pid]
                made_progress = True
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
            v5_queue.terminate_all(running)
    if failed:
        print(
            "Attested template queue failed closed: "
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
        return run_queue(v5_queue.parse_args(argv))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
