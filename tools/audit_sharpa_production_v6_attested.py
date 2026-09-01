#!/usr/bin/env python3
"""Storage-side build audit for the v6 launch-wave attestation boundary.

All scientific/runtime/campaign checks are delegated to the exact pinned v5
timeout-only auditor.  This boundary additionally pins every new launch-only
module and artifact without importing those modules before their bytes are
verified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from typing import Any, Sequence


REPO = Path(__file__).resolve().parents[1]
V5_AUDITOR = REPO / "tools/audit_sharpa_production_v5_crane0_nfs_timeout_wrapper.py"
V6_PINNED_FILES = {
    "tools/audit_sharpa_production_v5_crane0_nfs_timeout_wrapper.py": (
        "90c88f7f23938d2dd344e1b6d1ced8f3d9be3bcff6ad29b03bdacf2f6994a8a3"
    ),
    "tools/run_template_parallel_queue_v6_attested.py": (
        "1b0e429b85f37696cdbf9543fa865157ca3733a883251d3183d6695ab01174fa"
    ),
    "tools/run_epoch_pipeline_family_dispatch_v6_attested.py": (
        "fb9515adecbcc39ba027cb38f145612857b5e614403576fe598e97d807b9c206"
    ),
    "tools/run_epoch_pipeline_family_shard_v6_local.py": (
        "0d12289052263f5070b584deb5afbe47af922e0d0501c1301d5d50fb1c28fe98"
    ),
    "tools/verify_sharpa_storage_audit_envelope_v6.py": (
        "a7c6a16c27399f56f712b1dec4ab0cb7f23ff146eaa1809537c98889f9d2f0ad"
    ),
    "tools/verify_local_launch_imports_v6.py": (
        "1c540f5fa362a95f99ba602db4b1f3a0aa0c919436c417a6268a9a42149e9822"
    ),
    "tools/verify_node_local_stage_v6.py": (
        "96229b71fa61445706cf47e8e1433040036d3ea46161f119d8f02dfc618ea2ce"
    ),
    "tools/create_sharpa_storage_audit_envelope_v6.py": (
        "489d1385969d9cc0129515324fe22a54a544cda94709a8de59e2bc62bd6eaad6"
    ),
    "tools/run_sharpa_template_supervisor_v6_storage_attested_crane0_wrapper.sh": (
        "0e24c9c032a08bebd0d0814c55f719ce16263613a8afc47ec43abfccaec95f33"
    ),
    "output/production/launch_bundles/zstd-linux-x86_64-479620d20f6ec48f.bin": (
        "479620d20f6ec48f251d6bd37046611016ed9a69afd6531a1f013a0f4622965a"
    ),
}


class AuditError(RuntimeError):
    pass


def _reject_symlink_components(path: Path) -> None:
    absolute = path.absolute()
    current = Path(absolute.anchor)
    for component in absolute.parts[1:]:
        current /= component
        try:
            mode = os.lstat(current).st_mode
        except FileNotFoundError as exc:
            raise AuditError(f"v6 pinned path component is absent: {current}") from exc
        if stat.S_ISLNK(mode):
            raise AuditError(f"v6 pinned path component is a symlink: {current}")


def _sha256_regular_no_follow(path: Path) -> str:
    _reject_symlink_components(path)
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    digest = hashlib.sha256()
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise AuditError(f"v6 pinned path is not a regular file: {path}")
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)
    finally:
        os.close(descriptor)


def _audit_v6_pins() -> dict[str, str]:
    observed: dict[str, str] = {}
    for relative, expected in V6_PINNED_FILES.items():
        actual = _sha256_regular_no_follow(REPO / relative)
        if actual != expected:
            raise AuditError(
                f"v6 pinned launch source changed: {relative} {actual} != {expected}"
            )
        observed[relative] = actual
    return observed


def _run_v5_audit(*, profile: str, snapshot_root: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            sys.executable,
            str(V5_AUDITOR),
            "--profile",
            profile,
            "--snapshot-root",
            str(snapshot_root),
        ],
        cwd=REPO,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit {result.returncode}"
        raise AuditError(f"pinned v5 scientific audit failed: {detail}")
    try:
        value = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise AuditError("pinned v5 scientific audit did not return JSON") from exc
    if (
        not isinstance(value, dict)
        or value.get("schema") != "dexonomy-sharpa-production-v5-read-only-audit"
        or value.get("passed") is not True
        or value.get("profile") != profile
    ):
        raise AuditError("pinned v5 scientific audit result identity differs")
    return value


def audit(profile: str, snapshot_root: Path) -> dict[str, Any]:
    pins = _audit_v6_pins()
    scientific = _run_v5_audit(profile=profile, snapshot_root=snapshot_root)
    result = dict(scientific)
    result.update(
        {
            "schema": "dexonomy-sharpa-production-v6-attested-read-only-audit",
            "v5_scientific_schema": scientific["schema"],
            "v6_launch_pins": pins,
            "launch_attestation": "private-sock-seqpacket-independent-lane-v1",
            "passed": True,
        }
    )
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument(
        "--profile", choices=("crane0", "crane2", "crane5", "crane6"), required=True
    )
    parser.add_argument("--snapshot-root", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        print(
            json.dumps(
                audit(args.profile, args.snapshot_root), indent=2, sort_keys=True
            )
        )
        return 0
    except (AuditError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
