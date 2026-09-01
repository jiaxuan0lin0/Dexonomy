#!/usr/bin/env python3
"""Bounded exact packed-input I/O gate for the frozen 256 eval records.

This sidecar benchmark does not alter the evaluator or any production input.
It copies the original ``.npy`` bytes into one lab-only exact bundle, excludes
that fixture build from hot timings, and then compares:

* recursive production-tree enumeration plus individual ``numpy.load``;
* compact manifest enumeration plus bundle ``pread``/decode.

Both modes are measured sequentially and with one fixed worker count.  The
gate first requires byte-for-byte payload equality and decoded-value equality
for every selected record.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import socket
import struct
import sys
import time
from typing import Any, Sequence


SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_REPO = SCRIPT_PATH.parents[2]
if str(DEFAULT_REPO) not in sys.path:
    sys.path.insert(0, str(DEFAULT_REPO))

import numpy as np

from tools.exact_npy_pack import PackReader, create_bundle_from_records


ALLOWED_OUTPUT_RELATIVE = Path("output/optimization/crane5_accel_lab")
SCHEMA_VERSION = 1
_PACKED_READER: PackReader | None = None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(_canonical_json_bytes(value))
            stream.write(b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _update_digest(digest: Any, value: Any) -> None:
    """Hash decoded values with dtype/shape/bit-level scalar preservation."""
    if value is None:
        digest.update(b"N")
    elif isinstance(value, np.ndarray):
        digest.update(b"A")
        digest.update(value.dtype.str.encode("utf-8"))
        digest.update(_canonical_json_bytes(list(value.shape)))
        if value.dtype.hasobject:
            for item in value.flat:
                _update_digest(digest, item)
        else:
            digest.update(np.ascontiguousarray(value).tobytes(order="C"))
    elif isinstance(value, np.generic):
        digest.update(b"G")
        scalar = np.asarray(value)
        digest.update(scalar.dtype.str.encode("utf-8"))
        if scalar.dtype.hasobject:
            _update_digest(digest, value.item())
        else:
            digest.update(scalar.tobytes())
    elif isinstance(value, dict):
        digest.update(b"D")
        for key in sorted(value, key=lambda item: (type(item).__name__, repr(item))):
            _update_digest(digest, key)
            _update_digest(digest, value[key])
    elif isinstance(value, (list, tuple)):
        digest.update(b"L" if isinstance(value, list) else b"T")
        digest.update(struct.pack("<Q", len(value)))
        for item in value:
            _update_digest(digest, item)
    elif isinstance(value, bytes):
        digest.update(b"B")
        digest.update(struct.pack("<Q", len(value)))
        digest.update(value)
    elif isinstance(value, str):
        encoded = value.encode("utf-8")
        digest.update(b"S")
        digest.update(struct.pack("<Q", len(encoded)))
        digest.update(encoded)
    elif isinstance(value, bool):
        digest.update(b"Z1" if value else b"Z0")
    elif isinstance(value, int):
        digest.update(b"I")
        digest.update(str(value).encode("ascii"))
    elif isinstance(value, float):
        digest.update(b"F")
        digest.update(struct.pack("<d", value))
    else:
        raise TypeError(f"unsupported decoded type in exact gate: {type(value)!r}")


def _decoded_sha256(value: Any) -> str:
    digest = hashlib.sha256()
    _update_digest(digest, value)
    return digest.hexdigest()


def _load_individual(path: str) -> str:
    node = np.load(path, allow_pickle=True)
    try:
        value = node.item()
    finally:
        if hasattr(node, "close"):
            node.close()
    if not isinstance(value, dict):
        raise TypeError(f"record is not a dictionary: {path}")
    return _decoded_sha256(value)


def _init_packed_worker(bundle: str) -> None:
    global _PACKED_READER
    _PACKED_READER = PackReader(Path(bundle), use_mmap=False)


def _load_packed_worker(logical_path: str) -> str:
    if _PACKED_READER is None:
        raise RuntimeError("packed worker reader was not initialized")
    return _decoded_sha256(_PACKED_READER.load_dict(logical_path))


def _load_selection(path: Path, repo: Path) -> tuple[Path, list[dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as stream:
        document = json.load(stream)
    if (
        not isinstance(document, dict)
        or document.get("kind") != "dexonomy-eval-fastpath-selection"
        or Path(str(document.get("repo"))).resolve() != repo
        or not isinstance(document.get("records"), list)
    ):
        raise RuntimeError(f"invalid frozen selection: {path}")
    input_root = Path(str(document.get("input_root"))).resolve()
    records = [dict(item) for item in document["records"]]
    if len(records) != 256:
        raise RuntimeError(f"this gate requires the frozen 256 records, got {len(records)}")
    seen: set[str] = set()
    for record in records:
        logical = str(record["input_relative"])
        source = Path(str(record["input_path"])).resolve()
        if logical in seen:
            raise RuntimeError(f"duplicate frozen logical path: {logical}")
        seen.add(logical)
        if source != (input_root / logical).resolve() or not source.is_file():
            raise RuntimeError(f"frozen source conflict: {source}")
        if _sha256_file(source) != record["input_sha256"]:
            raise RuntimeError(f"frozen source changed: {source}")
    return input_root, sorted(records, key=lambda item: item["input_relative"])


def _validate_launch(args: argparse.Namespace) -> tuple[Path, Path]:
    repo = args.repo.expanduser().resolve()
    if repo != DEFAULT_REPO or not (repo / "dexonomy").is_dir():
        raise RuntimeError(f"unexpected repository root: {repo}")
    if os.environ.get("SLURM_JOB_ID") != str(args.expected_slurm_job_id):
        raise RuntimeError(
            f"must run in Slurm job {args.expected_slurm_job_id}; "
            f"got {os.environ.get('SLURM_JOB_ID')!r}"
        )
    host = socket.gethostname().split(".", 1)[0]
    if host != args.expected_host:
        raise RuntimeError(f"expected host {args.expected_host}, got {host}")
    if args.workers != 16:
        raise RuntimeError("the bounded confirmation fixes the winning worker count at 16")
    if args.repeats < 1 or args.repeats > 5:
        raise RuntimeError("repeats must be in 1..5")
    source_manifest = args.selection_manifest.expanduser().resolve()
    if not source_manifest.is_file():
        raise RuntimeError(f"selection manifest is missing: {source_manifest}")
    allowed = (repo / ALLOWED_OUTPUT_RELATIVE).resolve()
    output_root = args.output_root.expanduser().resolve()
    try:
        output_root.relative_to(allowed)
    except ValueError as exc:
        raise RuntimeError(f"output root escapes accel lab: {output_root}") from exc
    if not args.run_id or args.run_id in {".", ".."} or "/" in args.run_id:
        raise RuntimeError(f"unsafe run-id: {args.run_id!r}")
    run_root = output_root / args.run_id
    if run_root.exists() or run_root.is_symlink():
        raise RuntimeError(f"refusing to overwrite run output: {run_root}")
    return repo, run_root


def _legacy_enumerate(legacy_root: Path, selected: set[str]) -> tuple[list[str], int]:
    matches: list[str] = []
    visited = 0
    pattern = str(legacy_root / "**" / "*.npy")
    for raw_path in glob.iglob(pattern, recursive=True):
        visited += 1
        # Do not resolve: the bounded legacy fixture contains symlinks to the
        # immutable selected production records and preserves their logical
        # directory tree.
        relative = Path(raw_path).relative_to(legacy_root).as_posix()
        if relative in selected:
            matches.append(relative)
    matches.sort()
    if set(matches) != selected or len(matches) != len(selected):
        raise RuntimeError("recursive legacy enumeration did not recover frozen selection")
    return matches, visited


def _packed_enumerate(manifest: Path) -> tuple[str, list[str]]:
    with manifest.open("r", encoding="utf-8") as stream:
        document = json.load(stream)
    if document.get("kind") != "dexonomy-packed-eval-fixture":
        raise RuntimeError(f"invalid packed fixture manifest: {manifest}")
    logical_paths = [str(item["logical_path"]) for item in document["records"]]
    if len(logical_paths) != 256 or len(set(logical_paths)) != 256:
        raise RuntimeError("packed fixture manifest does not contain 256 unique records")
    return str(document["bundle"]), logical_paths


def _run_legacy(
    legacy_root: Path,
    selected: set[str],
    expected: dict[str, str],
    workers: int,
) -> dict[str, Any]:
    total_started = time.perf_counter()
    phase = time.perf_counter()
    logical_paths, visited = _legacy_enumerate(legacy_root, selected)
    enumeration_seconds = time.perf_counter() - phase
    physical_paths = [str(legacy_root / logical) for logical in logical_paths]
    phase = time.perf_counter()
    if workers == 1:
        decoded = [_load_individual(path) for path in physical_paths]
    else:
        context = mp.get_context("spawn")
        with context.Pool(processes=workers) as pool:
            decoded = pool.map(_load_individual, physical_paths, chunksize=1)
    decode_seconds = time.perf_counter() - phase
    actual = dict(zip(logical_paths, decoded, strict=True))
    return {
        "mode": "legacy_recursive_glob_individual_numpy_load",
        "workers": workers,
        "enumeration_seconds": enumeration_seconds,
        "decode_seconds": decode_seconds,
        "total_seconds": time.perf_counter() - total_started,
        "visited_npy_count": visited,
        "selected_count": len(logical_paths),
        "decoded_exact": actual == expected,
        "decoded_mismatch_count": sum(actual.get(key) != value for key, value in expected.items()),
    }


def _run_packed(
    manifest: Path,
    expected: dict[str, str],
    workers: int,
) -> dict[str, Any]:
    total_started = time.perf_counter()
    phase = time.perf_counter()
    bundle, logical_paths = _packed_enumerate(manifest)
    enumeration_seconds = time.perf_counter() - phase
    phase = time.perf_counter()
    if workers == 1:
        with PackReader(Path(bundle), use_mmap=False) as reader:
            decoded = [_decoded_sha256(reader.load_dict(path)) for path in logical_paths]
    else:
        context = mp.get_context("spawn")
        with context.Pool(
            processes=workers, initializer=_init_packed_worker, initargs=(bundle,)
        ) as pool:
            decoded = pool.map(_load_packed_worker, logical_paths, chunksize=1)
    decode_seconds = time.perf_counter() - phase
    actual = dict(zip(logical_paths, decoded, strict=True))
    return {
        "mode": "manifest_bundle_pread_numpy_decode",
        "workers": workers,
        "enumeration_seconds": enumeration_seconds,
        "decode_seconds": decode_seconds,
        "total_seconds": time.perf_counter() - total_started,
        "visited_manifest_count": len(logical_paths),
        "selected_count": len(logical_paths),
        "decoded_exact": actual == expected,
        "decoded_mismatch_count": sum(actual.get(key) != value for key, value in expected.items()),
    }


def _raw_and_decoded_gate(
    records: Sequence[dict[str, Any]], bundle: Path
) -> tuple[dict[str, Any], dict[str, str]]:
    started = time.perf_counter()
    expected: dict[str, str] = {}
    mismatches: list[dict[str, str]] = []
    payload_bytes = 0
    with PackReader(bundle, use_mmap=False) as reader:
        if tuple(reader.paths()) != tuple(record["input_relative"] for record in records):
            raise RuntimeError("bundle index order differs from frozen sorted selection")
        for record in records:
            logical = str(record["input_relative"])
            source = Path(str(record["input_path"]))
            source_raw = source.read_bytes()
            packed_raw = reader.read_raw(logical, verify_crc=True)
            payload_bytes += len(source_raw)
            source_value = np.load(source, allow_pickle=True)
            try:
                source_decoded = source_value.item()
            finally:
                if hasattr(source_value, "close"):
                    source_value.close()
            packed_decoded = reader.load_dict(logical)
            source_digest = _decoded_sha256(source_decoded)
            packed_digest = _decoded_sha256(packed_decoded)
            expected[logical] = source_digest
            if source_raw != packed_raw or source_digest != packed_digest:
                mismatches.append(
                    {
                        "logical_path": logical,
                        "source_raw_sha256": hashlib.sha256(source_raw).hexdigest(),
                        "packed_raw_sha256": hashlib.sha256(packed_raw).hexdigest(),
                        "source_decoded_sha256": source_digest,
                        "packed_decoded_sha256": packed_digest,
                    }
                )
    return (
        {
            "exact": not mismatches,
            "record_count": len(records),
            "payload_bytes": payload_bytes,
            "raw_byte_equal_count": len(records) - len(mismatches),
            "decoded_equal_count": len(records) - len(mismatches),
            "mismatch_count": len(mismatches),
            "mismatches": mismatches,
            "elapsed_seconds": time.perf_counter() - started,
        },
        expected,
    )


def _summaries(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for workers in (1, 16):
        for mode in (
            "legacy_recursive_glob_individual_numpy_load",
            "manifest_bundle_pread_numpy_decode",
        ):
            selected = [run for run in runs if run["workers"] == workers and run["mode"] == mode]
            totals = sorted(float(run["total_seconds"]) for run in selected)
            middle = len(totals) // 2
            median = totals[middle] if len(totals) % 2 else (totals[middle - 1] + totals[middle]) / 2
            summaries.append(
                {
                    "mode": mode,
                    "workers": workers,
                    "repeat_count": len(selected),
                    "median_total_seconds": median,
                    "min_total_seconds": min(totals),
                    "max_total_seconds": max(totals),
                    "all_decoded_exact": all(run["decoded_exact"] for run in selected),
                }
            )
    return summaries


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--selection-manifest", required=True, type=Path)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_REPO / ALLOWED_OUTPUT_RELATIVE / "eval_packed_io",
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--expected-slurm-job-id", required=True)
    parser.add_argument("--expected-host", default="crane5")
    return parser


def _build_legacy_fixture(records: Sequence[dict[str, Any]], root: Path) -> None:
    root.mkdir(parents=True, exist_ok=False)
    for record in records:
        output = root / str(record["input_relative"])
        output.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(str(record["input_path"]), output)


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    repo, run_root = _validate_launch(args)
    source_manifest = args.selection_manifest.expanduser().resolve()
    _input_root, records = _load_selection(source_manifest, repo)
    run_root.mkdir(parents=True, exist_ok=False)

    bundle = run_root / "fixture" / "selected-256.dexnpy"
    fixture_manifest = run_root / "fixture" / "manifest.json"
    legacy_root = run_root / "fixture" / "legacy-tree"
    build_started = time.perf_counter()
    _build_legacy_fixture(records, legacy_root)
    legacy_fixture_build_seconds = time.perf_counter() - build_started
    bundle_build_started = time.perf_counter()
    bundle_report = create_bundle_from_records(
        [(str(record["input_relative"]), Path(str(record["input_path"]))) for record in records],
        bundle,
    )
    fixture_document = {
        "schema_version": SCHEMA_VERSION,
        "kind": "dexonomy-packed-eval-fixture",
        "bundle": str(bundle),
        "bundle_sha256": _sha256_file(bundle),
        "selection_manifest": str(source_manifest),
        "selection_manifest_sha256": _sha256_file(source_manifest),
        "record_count": len(records),
        "records": [
            {
                "logical_path": record["input_relative"],
                "source": record["input_path"],
                "source_sha256": record["input_sha256"],
            }
            for record in records
        ],
    }
    _atomic_json(fixture_manifest, fixture_document)
    bundle_fixture_build_seconds = time.perf_counter() - bundle_build_started
    fixture_build_seconds = time.perf_counter() - build_started

    gate, expected = _raw_and_decoded_gate(records, bundle)
    partial = {
        "schema_version": SCHEMA_VERSION,
        "kind": "dexonomy-eval-packed-io-benchmark",
        "status": "running" if gate["exact"] else "failed",
        "run_root": str(run_root),
        "hardware": {
            "hostname": platform.node(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "python": sys.version,
            "numpy": np.__version__,
        },
        "script_sha256": _sha256_file(SCRIPT_PATH),
        "fixture": {
            "build_excluded_from_hot_timing": True,
            "build_seconds": fixture_build_seconds,
            "legacy_tree_build_seconds": legacy_fixture_build_seconds,
            "bundle_and_manifest_build_seconds": bundle_fixture_build_seconds,
            "legacy_tree": str(legacy_root),
            "legacy_tree_record_count": len(records),
            "legacy_glob_scope": "frozen-256-fixture-only",
            "bundle": bundle_report,
            "manifest": str(fixture_manifest),
            "manifest_sha256": _sha256_file(fixture_manifest),
        },
        "exactness_gate": gate,
        "runs": [],
    }
    _atomic_json(run_root / "report.partial.json", partial)
    if not gate["exact"]:
        _atomic_json(run_root / "report.json", partial)
        return 2

    selected = set(expected)
    for repeat in range(args.repeats):
        order = ("legacy", "packed") if repeat % 2 == 0 else ("packed", "legacy")
        for workers in (1, args.workers):
            for name in order:
                if name == "legacy":
                    result = _run_legacy(legacy_root, selected, expected, workers)
                else:
                    result = _run_packed(fixture_manifest, expected, workers)
                result["repeat"] = repeat
                result["order_in_pair"] = order.index(name)
                partial["runs"].append(result)
                _atomic_json(run_root / "report.partial.json", partial)

    partial["summaries"] = _summaries(partial["runs"])
    lookup = {
        (summary["workers"], summary["mode"]): summary
        for summary in partial["summaries"]
    }
    partial["packed_speedup_by_workers"] = {
        str(workers): (
            lookup[(workers, "legacy_recursive_glob_individual_numpy_load")]["median_total_seconds"]
            / lookup[(workers, "manifest_bundle_pread_numpy_decode")]["median_total_seconds"]
        )
        for workers in (1, args.workers)
    }
    partial["all_exact"] = gate["exact"] and all(run["decoded_exact"] for run in partial["runs"])
    partial["status"] = "passed" if partial["all_exact"] else "failed"
    partial["finished_unix_seconds"] = time.time()
    _atomic_json(run_root / "report.json", partial)
    return 0 if partial["all_exact"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
