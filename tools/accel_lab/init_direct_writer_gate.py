#!/usr/bin/env python3
"""Compare 320 no-overwrite small-file commits with one exact bundle commit.

The input is a previously proven lab-only exact init tree.  All bytes are read
before either timed commit, so the timings measure publication rather than
source-cache state.  The reference is SHA-snapshotted before and after, and
both outputs are deeply verified against it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.accel_lab.init_exact_lab import (
    ALLOWED_OUTPUT_ROOT,
    _aggregate_identity,
    _canonical_json_bytes,
    _create_direct_bundle,
    _inventory,
    _sha256_bytes,
    _tree_sha_snapshot,
    _validate_output_root,
    _verify_direct_bundle,
    _write_json_create,
)


def _commit_small_files(records: list[tuple[str, bytes]], root: Path) -> None:
    root.mkdir(parents=True, exist_ok=False)
    touched_directories = set()
    for logical_path, payload in records:
        destination = root / logical_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temporary, destination)
            except FileExistsError as exc:
                raise FileExistsError(
                    f"refusing to replace small-file result: {destination}"
                ) from exc
        finally:
            if temporary.exists():
                temporary.unlink()
        touched_directories.add(destination.parent)
    # Match the direct bundle's durable no-overwrite publication contract.
    for directory in sorted(touched_directories):
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _verify_small_files(
    records: list[tuple[str, bytes]], root: Path
) -> dict[str, object]:
    expected = dict(records)
    inventory = _inventory(root)
    mismatches = []
    for logical_path in sorted(set(expected) | set(inventory)):
        if logical_path not in expected:
            mismatches.append({"path": logical_path, "reason": "unexpected"})
        elif logical_path not in inventory:
            mismatches.append({"path": logical_path, "reason": "missing"})
        elif inventory[logical_path].read_bytes() != expected[logical_path]:
            mismatches.append({"path": logical_path, "reason": "bytes differ"})
    actual_records = [
        (logical, inventory[logical].read_bytes()) for logical in sorted(inventory)
    ]
    return {
        "passed": not mismatches,
        "record_count": len(inventory),
        "mismatch_count": len(mismatches),
        "mismatch_examples": mismatches[:32],
        "identity": _aggregate_identity(actual_records),
    }


def _manifest_payload(
    *,
    records: list[tuple[str, bytes]],
    source_snapshot: dict[str, object],
    bundle_summary: dict[str, object],
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "kind": "dexonomy_init_direct_writer_lab",
        "record_count": len(records),
        "ordered_paths": [path for path, _ in records],
        "source_snapshot_sha256": source_snapshot["snapshot_sha256"],
        "payload_identity": _aggregate_identity(records),
        "bundle": {
            key: bundle_summary[key]
            for key in (
                "bundle_id",
                "record_count",
                "payload_bytes",
                "payload_sha256",
                "bundle_bytes",
                "bundle_sha256",
                "first_path",
                "last_path",
            )
        },
    }


def run(args: argparse.Namespace) -> int:
    output_root = _validate_output_root(args.output_root)
    reference_root = args.reference_root.resolve()
    try:
        reference_root.relative_to(ALLOWED_OUTPUT_ROOT)
    except ValueError as exc:
        raise ValueError(
            f"reference must be below {ALLOWED_OUTPUT_ROOT}: {reference_root}"
        ) from exc
    if reference_root.is_symlink() or not reference_root.is_dir():
        raise ValueError(f"unsafe reference tree: {reference_root}")
    output_root.mkdir(parents=True, exist_ok=False)

    before = _tree_sha_snapshot(reference_root)
    if before["record_count"] != args.expected_records:
        raise RuntimeError(
            f"reference count {before['record_count']} != {args.expected_records}"
        )
    _write_json_create(output_root / "reference_snapshot_before.json", before)

    read_started = time.perf_counter()
    inventory = _inventory(reference_root)
    records = [
        (logical, inventory[logical].read_bytes()) for logical in sorted(inventory)
    ]
    read_elapsed = time.perf_counter() - read_started
    reference_identity = _aggregate_identity(records)

    small_root = output_root / "small_files"
    small_started = time.perf_counter()
    _commit_small_files(records, small_root)
    small_commit_elapsed = time.perf_counter() - small_started

    bundle_path = output_root / "direct" / "bundle-000000.dxnp"
    bundle_started = time.perf_counter()
    bundle_summary = _create_direct_bundle(records, bundle_path)
    bundle_commit_elapsed = time.perf_counter() - bundle_started

    manifest = _manifest_payload(
        records=records,
        source_snapshot=before,
        bundle_summary=bundle_summary,
    )
    manifest_started = time.perf_counter()
    _write_json_create(output_root / "direct" / "manifest.json", manifest)
    manifest_commit_elapsed = time.perf_counter() - manifest_started

    small_verify_started = time.perf_counter()
    small_verify = _verify_small_files(records, small_root)
    small_verify_elapsed = time.perf_counter() - small_verify_started

    bundle_verify_started = time.perf_counter()
    bundle_verify = _verify_direct_bundle(
        bundle=bundle_path,
        reference_root=reference_root,
        records=records,
    )
    bundle_verify_elapsed = time.perf_counter() - bundle_verify_started

    after = _tree_sha_snapshot(reference_root)
    reference_unchanged = before == after
    order_exact = manifest["ordered_paths"] == [path for path, _ in records]
    payload_sha_exact = (
        bundle_summary["payload_sha256"]
        == reference_identity["payload_sha256"]
    )
    passed = bool(
        reference_unchanged
        and order_exact
        and payload_sha_exact
        and small_verify["passed"]
        and bundle_verify["passed"]
        and small_verify["identity"] == reference_identity
    )
    report = {
        "status": "go_exact" if passed else "no_go",
        "reference_root": str(reference_root),
        "reference_record_count": len(records),
        "reference_identity": reference_identity,
        "gates": {
            "reference_unchanged": reference_unchanged,
            "order_exact": order_exact,
            "payload_sha_exact": payload_sha_exact,
            "small_files_exact": small_verify,
            "direct_bundle_exact": bundle_verify,
        },
        "timing_s": {
            "source_read_outside_commit": read_elapsed,
            "small_files_commit": small_commit_elapsed,
            "direct_bundle_commit": bundle_commit_elapsed,
            "direct_manifest_commit": manifest_commit_elapsed,
            "direct_bundle_plus_manifest_commit": (
                bundle_commit_elapsed + manifest_commit_elapsed
            ),
            "small_files_verify": small_verify_elapsed,
            "direct_bundle_verify": bundle_verify_elapsed,
        },
        "speedup": {
            "commit_vs_bundle_only": (
                small_commit_elapsed / bundle_commit_elapsed
            ),
            "commit_vs_bundle_plus_manifest": (
                small_commit_elapsed
                / (bundle_commit_elapsed + manifest_commit_elapsed)
            ),
        },
        "bundle_summary": bundle_summary,
        "reference_before_sha256": before["snapshot_sha256"],
        "reference_after_sha256": after["snapshot_sha256"],
    }
    _write_json_create(output_root / "report.json", report)
    return 0 if passed else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--expected-records", type=int, default=320)
    args = parser.parse_args()
    args.reference_root = args.reference_root.resolve()
    args.output_root = args.output_root.resolve()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
