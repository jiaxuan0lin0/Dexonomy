#!/usr/bin/env python3
"""Verify one canonical storage-side full-audit envelope without NFS walking."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
import sys
import time
from typing import Any, Sequence


ENVELOPE_SCHEMA = "dexonomy-sharpa-storage-full-audit-envelope-v1"
RESULT_SCHEMA = "dexonomy-sharpa-production-v5-read-only-audit"
PROOF_SCHEMA = "dexonomy-sharpa-storage-audit-proof-v1"
EXPECTED_AUDITOR_PATH = (
    "tools/audit_sharpa_production_v5_crane0_nfs_timeout_wrapper.py"
)
EXPECTED_AUDITOR_SHA256 = (
    "90c88f7f23938d2dd344e1b6d1ced8f3d9be3bcff6ad29b03bdacf2f6994a8a3"
)
EXPECTED_SNAPSHOT = (
    "output/production/source_snapshots/"
    "dexonomy-v5-sharpa-218c129e486d6e08314dcb3c869ffb86bb40f20594d312d039f943c2cf8bcc2b"
)
EXPECTED_PROFILE_TEMPLATES = tuple(range(16, 24))
EXPECTED_RUNTIME_AGGREGATE = (
    "a4ee03cea288d543e2ff8a95634f84b3e73728811ed38e8075aa72b14498b491"
)
EXPECTED_SHARPA_AGGREGATE = (
    "707469a613a460175f9a8c47380bbe109280abb51de8b3ed0d8312b887607dd8"
)
EXPECTED_TEMPLATE_AGGREGATE = (
    "e3663d794459893dc6be0b8871de5bc5e291275f8b09f62714a498204a8503cf"
)
MAX_ENVELOPE_LIFETIME_SECONDS = 2 * 60 * 60
ISSUANCE_FUTURE_SKEW_SECONDS = 60


class EnvelopeError(RuntimeError):
    pass


def _lower_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _reject_symlink_components(path: Path) -> None:
    absolute = path.absolute()
    current = Path(absolute.anchor)
    for component in absolute.parts[1:]:
        current /= component
        try:
            mode = os.lstat(current).st_mode
        except FileNotFoundError as exc:
            raise EnvelopeError(f"envelope path component is absent: {current}") from exc
        if stat.S_ISLNK(mode):
            raise EnvelopeError(f"envelope path component is a symlink: {current}")


def _read_regular_no_follow(path: Path) -> bytes:
    _reject_symlink_components(path)
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise EnvelopeError(f"envelope is not a regular file: {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                return b"".join(chunks)
            chunks.append(chunk)
    finally:
        os.close(descriptor)


def _utc_epoch(raw: object, *, label: str) -> float:
    if not isinstance(raw, str):
        raise EnvelopeError(f"{label} is not a UTC string")
    try:
        parsed = datetime.strptime(raw, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        )
    except ValueError as exc:
        raise EnvelopeError(f"{label} is not canonical UTC") from exc
    return parsed.timestamp()


def _audit_family_records(value: object) -> None:
    if not isinstance(value, list) or len(value) != 26:
        raise EnvelopeError("storage audit family cover differs")
    owner_by_ordinal = {
        **{ordinal: "crane6" for ordinal in (*range(0, 5), *range(10, 13))},
        **{ordinal: "crane2" for ordinal in (*range(5, 10), *range(13, 16))},
        **{ordinal: "crane0" for ordinal in range(16, 24)},
        **{ordinal: "crane5" for ordinal in range(24, 26)},
    }
    for ordinal, record in enumerate(value):
        if not isinstance(record, dict) or set(record) != {
            "completed_epochs",
            "ordinal",
            "owner",
        }:
            raise EnvelopeError(f"storage audit family {ordinal} fields differ")
        completed = record["completed_epochs"]
        if (
            record["ordinal"] != ordinal
            or record["owner"] != owner_by_ordinal[ordinal]
            or not isinstance(completed, list)
            or completed != list(range(len(completed)))
            or len(completed) > 10
        ):
            raise EnvelopeError(f"storage audit family {ordinal} state differs")


def verify_envelope(
    *,
    path: Path,
    expected_sha256: str,
    profile: str,
    snapshot_root: str,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    if not _lower_sha256(expected_sha256):
        raise EnvelopeError("expected envelope SHA256 is invalid")
    payload = _read_regular_no_follow(path)
    actual_sha256 = hashlib.sha256(payload).hexdigest()
    if actual_sha256 != expected_sha256:
        raise EnvelopeError(
            f"storage audit envelope SHA changed: {actual_sha256} != {expected_sha256}"
        )
    try:
        envelope = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EnvelopeError("storage audit envelope is not JSON") from exc
    if not isinstance(envelope, dict):
        raise EnvelopeError("storage audit envelope is not an object")
    canonical = (
        json.dumps(envelope, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    if payload != canonical:
        raise EnvelopeError("storage audit envelope bytes are not canonical")
    expected_envelope_keys = {
        "audit_elapsed_seconds",
        "audit_host",
        "auditor_path",
        "auditor_sha256",
        "expires_at_utc",
        "issued_at_utc",
        "nonce",
        "profile",
        "raw_result_sha256",
        "result",
        "schema",
        "snapshot_root",
    }
    if set(envelope) != expected_envelope_keys:
        raise EnvelopeError("storage audit envelope fields differ")
    if (
        envelope["schema"] != ENVELOPE_SCHEMA
        or envelope["profile"] != profile
        or profile != "crane0"
        or envelope["snapshot_root"] != snapshot_root
        or snapshot_root != EXPECTED_SNAPSHOT
        or envelope["audit_host"] != "storage.local"
        or envelope["auditor_path"] != EXPECTED_AUDITOR_PATH
        or envelope["auditor_sha256"] != EXPECTED_AUDITOR_SHA256
        or not _lower_sha256(envelope["raw_result_sha256"])
        or not _lower_sha256(envelope["nonce"])
        or not isinstance(envelope["audit_elapsed_seconds"], (int, float))
        or isinstance(envelope["audit_elapsed_seconds"], bool)
        or envelope["audit_elapsed_seconds"] <= 0
    ):
        raise EnvelopeError("storage audit envelope identity differs")

    issued_epoch = _utc_epoch(envelope["issued_at_utc"], label="issued_at_utc")
    expires_epoch = _utc_epoch(envelope["expires_at_utc"], label="expires_at_utc")
    if not 0 < expires_epoch - issued_epoch <= MAX_ENVELOPE_LIFETIME_SECONDS:
        raise EnvelopeError("storage audit envelope lifetime differs")
    observed_now = time.time() if now_epoch is None else now_epoch
    admission_names = (
        "DEXONOMY_V6_ADMISSION_JOB_ID",
        "DEXONOMY_V6_ADMISSION_NODE",
        "DEXONOMY_V6_ADMISSION_WALL_TIME_NS",
        "DEXONOMY_V6_ADMISSION_MONOTONIC_NS",
        "DEXONOMY_V6_ADMISSION_BOOT_ID",
        "DEXONOMY_V6_JOB_NONCE",
    )
    admission_raw = tuple(os.environ.get(name, "") for name in admission_names)
    if any(admission_raw) and not all(admission_raw):
        raise EnvelopeError("job admission proof is partial")
    if all(admission_raw):
        (
            admission_job,
            admission_node,
            wall_raw,
            monotonic_raw,
            admission_boot_id,
            job_nonce,
        ) = admission_raw
        if not wall_raw.isdigit() or not monotonic_raw.isdigit():
            raise EnvelopeError("job admission clocks are not canonical integers")
        admission_wall_ns = int(wall_raw)
        admission_monotonic_ns = int(monotonic_raw)
        current_monotonic_ns = time.monotonic_ns()
        current_wall_ns = time.time_ns()
        try:
            current_boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(
                encoding="ascii"
            ).strip()
        except OSError as exc:
            raise EnvelopeError("cannot read local boot identity") from exc
        if (
            admission_job != os.environ.get("SLURM_JOB_ID", "dry-run")
            or admission_node != socket.gethostname().split(".", 1)[0]
            or admission_boot_id != current_boot_id
            or not _lower_sha256(job_nonce)
        ):
            raise EnvelopeError("job admission identity differs")
        if not int(issued_epoch * 1_000_000_000) <= admission_wall_ns <= int(
            expires_epoch * 1_000_000_000
        ):
            raise EnvelopeError("job was not admitted during envelope validity")
        if not 0 < admission_monotonic_ns <= current_monotonic_ns:
            raise EnvelopeError("job admission monotonic clock differs")
        wall_elapsed = current_wall_ns - admission_wall_ns
        monotonic_elapsed = current_monotonic_ns - admission_monotonic_ns
        if wall_elapsed < 0 or abs(wall_elapsed - monotonic_elapsed) > 300 * 1_000_000_000:
            raise EnvelopeError("job admission wall/monotonic clocks diverged")
    else:
        admission_job = ""
        admission_node = ""
        admission_wall_ns = 0
        admission_monotonic_ns = 0
        admission_boot_id = ""
        job_nonce = ""
        if observed_now < issued_epoch - ISSUANCE_FUTURE_SKEW_SECONDS:
            raise EnvelopeError("storage audit envelope was issued in the future")
        if observed_now > expires_epoch:
            raise EnvelopeError("storage audit envelope expired")

    result = envelope["result"]
    if not isinstance(result, dict) or set(result) != {
        "families",
        "passed",
        "profile",
        "profile_templates",
        "runtime_aggregate",
        "runtime_files",
        "schema",
        "sharpa_closure_aggregate",
        "sharpa_closure_bytes",
        "sharpa_closure_files",
        "snapshot_import_origin",
        "snapshot_root",
        "template_aggregate",
        "template_files",
    }:
        raise EnvelopeError("storage full-audit result fields differ")
    if (
        result["schema"] != RESULT_SCHEMA
        or result["passed"] is not True
        or result["profile"] != profile
        or result["profile_templates"] != list(EXPECTED_PROFILE_TEMPLATES)
        or result["snapshot_root"] != snapshot_root
        or result["snapshot_import_origin"] != f"{snapshot_root}/dexonomy/main.py"
        or result["runtime_aggregate"] != EXPECTED_RUNTIME_AGGREGATE
        or result["runtime_files"] != 63
        or result["sharpa_closure_aggregate"] != EXPECTED_SHARPA_AGGREGATE
        or result["sharpa_closure_files"] != 56
        or result["sharpa_closure_bytes"] != 6_361_666
        or result["template_aggregate"] != EXPECTED_TEMPLATE_AGGREGATE
        or result["template_files"] != 33
    ):
        raise EnvelopeError("storage full-audit result identity differs")
    _audit_family_records(result["families"])
    return {
        "schema": PROOF_SCHEMA,
        "passed": True,
        "job_id": os.environ.get("SLURM_JOB_ID", "dry-run"),
        "node": socket.gethostname().split(".", 1)[0],
        "profile": profile,
        "snapshot_root": snapshot_root,
        "envelope_sha256": actual_sha256,
        "storage_nonce": envelope["nonce"],
        "storage_issued_at_utc": envelope["issued_at_utc"],
        "storage_expires_at_utc": envelope["expires_at_utc"],
        "raw_result_sha256": envelope["raw_result_sha256"],
        "runtime_aggregate": result["runtime_aggregate"],
        "sharpa_closure_aggregate": result["sharpa_closure_aggregate"],
        "template_aggregate": result["template_aggregate"],
        "admission_job_id": admission_job,
        "admission_node": admission_node,
        "admission_wall_time_ns": admission_wall_ns,
        "admission_monotonic_ns": admission_monotonic_ns,
        "admission_boot_id": admission_boot_id,
        "job_nonce": job_nonce,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--profile", choices=("crane0",), required=True)
    parser.add_argument("--snapshot-root", required=True)
    parser.add_argument("--envelope", type=Path)
    parser.add_argument("--expected-sha256")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        envelope_raw = args.envelope or os.environ.get(
            "DEXONOMY_V6_ENVELOPE_LOCAL_PATH", ""
        )
        expected = args.expected_sha256 or os.environ.get(
            "DEXONOMY_V6_ENVELOPE_SHA256", ""
        )
        if not envelope_raw:
            raise EnvelopeError("storage audit envelope path is absent")
        audited_snapshot = os.environ.get(
            "DEXONOMY_V6_AUDITED_SNAPSHOT_ROOT", args.snapshot_root
        )
        proof = verify_envelope(
            path=Path(envelope_raw),
            expected_sha256=expected,
            profile=args.profile,
            snapshot_root=audited_snapshot,
        )
        print(json.dumps(proof, sort_keys=True, separators=(",", ":")), flush=True)
        return 0
    except (EnvelopeError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
