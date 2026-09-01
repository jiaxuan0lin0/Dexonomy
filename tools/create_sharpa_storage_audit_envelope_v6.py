#!/usr/bin/env python3
"""Create, never overwrite, a short-lived canonical v6 storage audit envelope."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import stat
import subprocess
import sys
import time
from typing import Sequence


REPO = Path(__file__).resolve().parents[1]
AUDITOR = REPO / "tools/audit_sharpa_production_v5_crane0_nfs_timeout_wrapper.py"
AUDITOR_SHA256 = "90c88f7f23938d2dd344e1b6d1ced8f3d9be3bcff6ad29b03bdacf2f6994a8a3"
SNAPSHOT = (
    REPO
    / "output/production/source_snapshots/"
    "dexonomy-v5-sharpa-218c129e486d6e08314dcb3c869ffb86bb40f20594d312d039f943c2cf8bcc2b"
)


def _sha256_regular(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"auditor is absent or unsafe: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).replace(microsecond=0).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def create(output: Path, *, lifetime_seconds: int) -> tuple[str, str]:
    actual_auditor = _sha256_regular(AUDITOR)
    if actual_auditor != AUDITOR_SHA256:
        raise RuntimeError(
            f"storage auditor SHA changed: {actual_auditor} != {AUDITOR_SHA256}"
        )
    started = time.monotonic()
    result = subprocess.run(
        [
            sys.executable,
            str(AUDITOR),
            "--profile",
            "crane0",
            "--snapshot-root",
            str(SNAPSHOT),
        ],
        cwd=REPO,
        capture_output=True,
        check=False,
    )
    elapsed = time.monotonic() - started
    if result.returncode != 0:
        raise RuntimeError(
            "storage full audit failed: "
            + result.stderr.decode("utf-8", errors="replace").strip()
        )
    try:
        audit_result = json.loads(result.stdout)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("storage full audit did not return JSON") from exc
    if (
        not isinstance(audit_result, dict)
        or audit_result.get("schema")
        != "dexonomy-sharpa-production-v5-read-only-audit"
        or audit_result.get("passed") is not True
        or audit_result.get("profile") != "crane0"
        or audit_result.get("snapshot_root") != str(SNAPSHOT)
    ):
        raise RuntimeError("storage full audit result identity differs")

    issued = datetime.now(timezone.utc).replace(microsecond=0)
    expires = issued + timedelta(seconds=lifetime_seconds)
    hostname = socket.gethostname().split(".", 1)[0]
    audit_host = "storage.local" if hostname == "storage" else hostname
    envelope = {
        "schema": "dexonomy-sharpa-storage-full-audit-envelope-v1",
        "issued_at_utc": _canonical_utc(issued),
        "expires_at_utc": _canonical_utc(expires),
        "profile": "crane0",
        "snapshot_root": str(SNAPSHOT),
        "audit_host": audit_host,
        "audit_elapsed_seconds": round(elapsed, 6),
        "auditor_path": str(AUDITOR.relative_to(REPO)),
        "auditor_sha256": AUDITOR_SHA256,
        "raw_result_sha256": hashlib.sha256(result.stdout).hexdigest(),
        "result": audit_result,
        "nonce": secrets.token_hex(32),
    }
    payload = (
        json.dumps(envelope, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    destination = output.expanduser().absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.parent.is_symlink():
        raise RuntimeError("envelope output parent is a symlink")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(destination, flags, 0o400)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise RuntimeError("envelope output is not regular")
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    directory_fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return hashlib.sha256(payload).hexdigest(), envelope["raw_result_sha256"]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lifetime-seconds", type=int, default=7200)
    args = parser.parse_args(argv)
    if not 60 <= args.lifetime_seconds <= 7200:
        parser.error("--lifetime-seconds must be in 60..7200")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        envelope_sha, raw_sha = create(
            args.output, lifetime_seconds=args.lifetime_seconds
        )
        print(
            json.dumps(
                {
                    "envelope": str(args.output.expanduser().absolute()),
                    "envelope_sha256": envelope_sha,
                    "raw_result_sha256": raw_sha,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
