#!/usr/bin/env python3
"""Attested v6 dispatcher for the unchanged v5 whole-family runner.

The queue gives every dispatcher a private inherited ``SOCK_SEQPACKET``
capability.  A dispatcher first performs the same locked resume inspection as
v5, then waits on that capability while the queue revalidates the node-local
storage proof for that lane.  Ready lanes are released independently, so a
slow sibling cannot hold the whole launch wave.  No filesystem token is used,
so there is no attestation path for a symlink or stale file to replace.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
import time
from typing import Any, Sequence

try:
    from tools import run_epoch_pipeline as epoch_runner
    from tools import run_epoch_pipeline_family_dispatch as legacy_dispatch
    from tools import run_epoch_pipeline_family_dispatch_v5 as v5_dispatch
    from tools import run_epoch_pipeline_family_shard_v6_local as family_shard_v6
except ModuleNotFoundError as exc:
    if exc.name != "tools":
        raise
    import run_epoch_pipeline as epoch_runner  # type: ignore[no-redef]
    import run_epoch_pipeline_family_dispatch as legacy_dispatch  # type: ignore[no-redef]
    import run_epoch_pipeline_family_dispatch_v5 as v5_dispatch  # type: ignore[no-redef]
    import run_epoch_pipeline_family_shard_v6_local as family_shard_v6  # type: ignore[no-redef]


FamilyDispatchError = legacy_dispatch.FamilyDispatchError
_parse_args = legacy_dispatch._parse_args

READY_SCHEMA = "dexonomy-v6-launch-wave-ready-v1"
ATTESTATION_SCHEMA = "dexonomy-v6-launch-wave-attestation-v1"
MAX_PACKET_BYTES = 64 * 1024
MAX_ATTESTATION_TTL_NS = 120 * 1_000_000_000
ATTEST_ENV_PREFIX = "DEXONOMY_V6_ATTEST_"
ATTEST_ENV_NAMES = (
    "FD",
    "JOB_ID",
    "NODE",
    "WAVE",
    "TEMPLATE_ID",
    "SLOT",
    "BROKER_PID",
    "NONCE",
)


def _canonical_node() -> str:
    return socket.gethostname().split(".", 1)[0]


def _lower_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _exact_int(raw: str, *, label: str, minimum: int) -> int:
    if not raw.isdigit():
        raise FamilyDispatchError(f"v6 attestation {label} is not an unsigned integer")
    value = int(raw)
    if value < minimum or str(value) != raw:
        raise FamilyDispatchError(f"v6 attestation {label} is not canonical")
    return value


def _required_environment(name: str) -> str:
    value = os.environ.get(f"{ATTEST_ENV_PREFIX}{name}", "")
    if not value:
        raise FamilyDispatchError(f"v6 attestation environment lacks {name}")
    return value


def _clear_attestation_environment() -> None:
    for name in ATTEST_ENV_NAMES:
        os.environ.pop(f"{ATTEST_ENV_PREFIX}{name}", None)


def _decode_packet(payload: bytes, *, label: str) -> dict[str, Any]:
    if not payload or len(payload) >= MAX_PACKET_BYTES:
        raise FamilyDispatchError(f"v6 {label} packet is empty or oversized")
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FamilyDispatchError(f"v6 {label} packet is not canonical JSON") from exc
    if not isinstance(value, dict):
        raise FamilyDispatchError(f"v6 {label} packet is not an object")
    return value


def _validate_attestation(
    value: dict[str, Any],
    *,
    expected: dict[str, Any],
    received_monotonic_ns: int,
) -> None:
    if value.get("passed") is not True:
        error = value.get("error")
        detail = error if isinstance(error, str) and error else "broker rejected launch wave"
        raise FamilyDispatchError(f"v6 launch-wave audit failed: {detail}")
    exact_keys = {
        "schema",
        "passed",
        "job_id",
        "node",
        "wave",
        "template_id",
        "slot",
        "child_pid",
        "broker_pid",
        "nonce",
        "ready_monotonic_ns",
        "audit_start_monotonic_ns",
        "audit_end_monotonic_ns",
        "release_monotonic_ns",
        "valid_until_monotonic_ns",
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
    if set(value) != exact_keys or value.get("schema") != ATTESTATION_SCHEMA:
        raise FamilyDispatchError("v6 launch-wave attestation schema or fields differ")
    for key in (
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
    ):
        if value.get(key) != expected[key]:
            raise FamilyDispatchError(f"v6 launch-wave attestation binding differs: {key}")
    audit_start = value.get("audit_start_monotonic_ns")
    audit_end = value.get("audit_end_monotonic_ns")
    release = value.get("release_monotonic_ns")
    valid_until = value.get("valid_until_monotonic_ns")
    if not all(
        isinstance(item, int) and not isinstance(item, bool)
        for item in (audit_start, audit_end, release, valid_until)
    ):
        raise FamilyDispatchError("v6 launch-wave attestation clocks are not integers")
    if not (
        expected["ready_monotonic_ns"]
        <= audit_start
        <= audit_end
        <= release
        <= received_monotonic_ns
    ):
        raise FamilyDispatchError("v6 launch-wave attestation clock order differs")
    if not release <= valid_until <= release + MAX_ATTESTATION_TTL_NS:
        raise FamilyDispatchError("v6 launch-wave attestation lifetime differs")
    if received_monotonic_ns > valid_until:
        raise FamilyDispatchError("v6 launch-wave attestation expired before child release")


def _await_wave_attestation(*, ordinal: int, status: str) -> None:
    if status not in {"launch", "skip"}:
        raise FamilyDispatchError(f"invalid v6 launch-wave readiness status: {status}")
    fd = _exact_int(_required_environment("FD"), label="fd", minimum=3)
    job_id = _required_environment("JOB_ID")
    node = _required_environment("NODE")
    wave = _exact_int(_required_environment("WAVE"), label="wave", minimum=1)
    template_id = _exact_int(
        _required_environment("TEMPLATE_ID"), label="template ID", minimum=0
    )
    slot = _exact_int(_required_environment("SLOT"), label="slot", minimum=0)
    broker_pid = _exact_int(
        _required_environment("BROKER_PID"), label="broker PID", minimum=1
    )
    nonce = _required_environment("NONCE")
    auditor_sha256 = os.environ.get("DEXONOMY_V5_AUDITOR_SHA256", "")
    profile = os.environ.get("DEXONOMY_V5_PROFILE", "")
    snapshot_root = os.environ.get("DEXONOMY_V5_SNAPSHOT_ROOT", "")
    launch_archive_sha256 = os.environ.get(
        "DEXONOMY_V6_LAUNCH_ARCHIVE_SHA256", ""
    )
    environment_archive_sha256 = os.environ.get(
        "DEXONOMY_V6_ENV_ARCHIVE_SHA256", ""
    )
    envelope_sha256 = os.environ.get("DEXONOMY_V6_ENVELOPE_SHA256", "")
    storage_nonce = os.environ.get("DEXONOMY_V6_STORAGE_NONCE", "")
    storage_issued_at_utc = os.environ.get(
        "DEXONOMY_V6_STORAGE_ISSUED_AT_UTC", ""
    )
    storage_expires_at_utc = os.environ.get(
        "DEXONOMY_V6_STORAGE_EXPIRES_AT_UTC", ""
    )
    raw_result_sha256 = os.environ.get("DEXONOMY_V6_RAW_RESULT_SHA256", "")
    admission_wall_time_ns = _exact_int(
        os.environ.get("DEXONOMY_V6_ADMISSION_WALL_TIME_NS", ""),
        label="admission wall clock",
        minimum=1,
    )
    admission_monotonic_ns = _exact_int(
        os.environ.get("DEXONOMY_V6_ADMISSION_MONOTONIC_NS", ""),
        label="admission monotonic clock",
        minimum=1,
    )
    admission_boot_id = os.environ.get("DEXONOMY_V6_ADMISSION_BOOT_ID", "")
    job_nonce = os.environ.get("DEXONOMY_V6_JOB_NONCE", "")
    if template_id != ordinal:
        raise FamilyDispatchError(
            f"v6 attestation template binding differs: {template_id} != {ordinal}"
        )
    if job_id != os.environ.get("SLURM_JOB_ID", ""):
        raise FamilyDispatchError("v6 attestation job binding differs from Slurm")
    if node != _canonical_node():
        raise FamilyDispatchError("v6 attestation node binding differs from hostname")
    if broker_pid != os.getppid():
        raise FamilyDispatchError("v6 attestation broker PID differs from parent")
    if not _lower_sha256(nonce):
        raise FamilyDispatchError("v6 attestation nonce is not 256-bit lowercase hex")
    if not _lower_sha256(auditor_sha256) or not profile or not snapshot_root:
        raise FamilyDispatchError("v6 attestation lacks the pinned audit identity")
    if not all(
        _lower_sha256(value)
        for value in (
            launch_archive_sha256,
            environment_archive_sha256,
            envelope_sha256,
            storage_nonce,
            raw_result_sha256,
        )
    ) or not storage_issued_at_utc or not storage_expires_at_utc:
        raise FamilyDispatchError("v6 attestation lacks the storage proof identity")
    if not admission_boot_id or not _lower_sha256(job_nonce):
        raise FamilyDispatchError("v6 attestation lacks the job admission identity")

    try:
        descriptor_stat = os.fstat(fd)
    except OSError as exc:
        raise FamilyDispatchError("v6 attestation capability is not open") from exc
    if not stat.S_ISSOCK(descriptor_stat.st_mode):
        raise FamilyDispatchError("v6 attestation capability is not a socket")

    ready_monotonic_ns = time.monotonic_ns()
    expected: dict[str, Any] = {
        "job_id": job_id,
        "node": node,
        "wave": wave,
        "template_id": template_id,
        "slot": slot,
        "child_pid": os.getpid(),
        "broker_pid": broker_pid,
        "nonce": nonce,
        "ready_monotonic_ns": ready_monotonic_ns,
        "auditor_sha256": auditor_sha256,
        "profile": profile,
        "snapshot_root": snapshot_root,
        "launch_archive_sha256": launch_archive_sha256,
        "environment_archive_sha256": environment_archive_sha256,
        "envelope_sha256": envelope_sha256,
        "storage_nonce": storage_nonce,
        "storage_issued_at_utc": storage_issued_at_utc,
        "storage_expires_at_utc": storage_expires_at_utc,
        "raw_result_sha256": raw_result_sha256,
        "admission_wall_time_ns": admission_wall_time_ns,
        "admission_monotonic_ns": admission_monotonic_ns,
        "admission_boot_id": admission_boot_id,
        "job_nonce": job_nonce,
    }
    ready = {
        "schema": READY_SCHEMA,
        "status": status,
        **expected,
    }
    payload = json.dumps(ready, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(payload) >= MAX_PACKET_BYTES:
        raise FamilyDispatchError("v6 readiness packet is oversized")

    capability = socket.socket(fileno=fd)
    try:
        if capability.family != socket.AF_UNIX or capability.getsockopt(
            socket.SOL_SOCKET, socket.SO_TYPE
        ) != socket.SOCK_SEQPACKET:
            raise FamilyDispatchError(
                "v6 attestation capability is not an AF_UNIX SOCK_SEQPACKET socket"
            )
        sent = capability.send(payload)
        if sent != len(payload):
            raise FamilyDispatchError("v6 readiness packet was only partially sent")
        response = capability.recv(MAX_PACKET_BYTES)
        received_monotonic_ns = time.monotonic_ns()
    finally:
        capability.close()
        _clear_attestation_environment()
    attestation = _decode_packet(response, label="attestation")
    _validate_attestation(
        attestation,
        expected=expected,
        received_monotonic_ns=received_monotonic_ns,
    )


def dispatch(
    *,
    selected_ids: Sequence[int],
    campaign_root_raw: str,
    runner_argv: Sequence[str],
    bootstrap_campaign_root_raw: str | None = None,
) -> int:
    if len(selected_ids) != 1:
        raise FamilyDispatchError("v6 attested dispatcher requires exactly one family")
    if bootstrap_campaign_root_raw is not None and legacy_dispatch._contains_option(
        runner_argv, "--bootstrap-epoch0-family-root"
    ):
        raise FamilyDispatchError(
            "--bootstrap-epoch0-family-root is owned by "
            "--bootstrap-campaign-root for family dispatch"
        )
    local_root_raw = os.environ.get("DEXONOMY_V6_LOCAL_CODE_ROOT", "")
    if not local_root_raw:
        raise FamilyDispatchError("DEXONOMY_V6_LOCAL_CODE_ROOT is absent")
    local_root_input = Path(local_root_raw).expanduser()
    if local_root_input.is_symlink() or not local_root_input.is_dir():
        raise FamilyDispatchError("v6 local code root is absent or unsafe")
    local_root = local_root_input.resolve()
    if not str(local_root).startswith("/tmp/"):
        raise FamilyDispatchError("v6 local code root is not job-local")
    wrapper_path = Path(family_shard_v6.__file__).resolve()
    expected_imported_runner = (local_root / "tools/run_epoch_pipeline.py").resolve()
    if Path(epoch_runner.__file__).resolve() != expected_imported_runner:
        raise FamilyDispatchError(
            "v6 dispatcher imported the epoch runner outside local launch code"
        )
    placeholder_root = local_root / ".family-dispatch-v6-attested-argument-check"
    base_args = epoch_runner.parse_args(
        ["--run-root", str(placeholder_root), *runner_argv]
    )
    repo = Path(base_args.repo).expanduser().resolve()
    expected_wrapper = local_root / "tools/run_epoch_pipeline_family_shard_v6_local.py"
    if wrapper_path != expected_wrapper.resolve():
        raise FamilyDispatchError(
            f"imported local v6 family wrapper differs: {wrapper_path} "
            f"!= {expected_wrapper.resolve()}"
        )
    campaign_root = legacy_dispatch._safe_campaign_path(
        repo, campaign_root_raw, label="campaign root", must_exist=False
    )
    bootstrap_campaign_root = None
    if bootstrap_campaign_root_raw is not None:
        bootstrap_campaign_root = legacy_dispatch._safe_campaign_path(
            repo,
            bootstrap_campaign_root_raw,
            label="bootstrap campaign root",
            must_exist=True,
        )
        legacy_dispatch._validate_separate_campaigns(
            campaign_root, bootstrap_campaign_root
        )
    campaign_root.mkdir(parents=True, exist_ok=True)
    records = legacy_dispatch._selected_records(base_args, selected_ids)
    for record in records:
        ordinal = int(record["ordinal"])
        run_root = legacy_dispatch._family_root(campaign_root, record)
        legacy_dispatch._reject_symlink_components(
            run_root, label="family run root"
        )
        family_runner_argv = legacy_dispatch._with_bootstrap_source(
            runner_argv,
            legacy_dispatch._bootstrap_family_root(
                bootstrap_campaign_root, record
            ),
        )
        with legacy_dispatch._family_lock(campaign_root, record):
            resume = run_root.exists() or run_root.is_symlink()
            if run_root.is_symlink() or (resume and not run_root.is_dir()):
                raise FamilyDispatchError(f"family run root is invalid: {run_root}")
            if resume:
                prepared_args = epoch_runner.parse_args(
                    legacy_dispatch._runner_argv_for_family(
                        family_runner_argv, run_root, resume=True
                    )
                )
                family_shard_v6.prepare_family_shard(
                    prepared_args,
                    selected_ids=(ordinal,),
                    campaign_root_raw=str(campaign_root),
                )
                if legacy_dispatch._completed_family_is_valid(run_root):
                    _await_wave_attestation(ordinal=ordinal, status="skip")
                    print(
                        f"Family {ordinal}={record['name']}: complete, skipping "
                        f"{run_root}",
                        flush=True,
                    )
                    continue
            print(
                f"Family {ordinal}={record['name']}: "
                f"{'resuming' if resume else 'starting'} v5 {run_root}",
                flush=True,
            )
            _await_wave_attestation(ordinal=ordinal, status="launch")
            result = subprocess.run(
                v5_dispatch._wrapper_command(
                    wrapper_path=wrapper_path,
                    runner_argv=family_runner_argv,
                    campaign_root=campaign_root,
                    run_root=run_root,
                    ordinal=ordinal,
                    resume=resume,
                ),
                cwd=repo,
                check=False,
            )
            if result.returncode != 0:
                print(
                    f"Family {ordinal}={record['name']} stopped with exit "
                    f"{result.returncode}; preserved for per-family v5 resume",
                    file=sys.stderr,
                    flush=True,
                )
                return result.returncode
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args, runner_argv = _parse_args(argv)
        return dispatch(
            selected_ids=args.families,
            campaign_root_raw=args.campaign_root,
            runner_argv=runner_argv,
            bootstrap_campaign_root_raw=args.bootstrap_campaign_root,
        )
    except (epoch_runner.PipelineError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
