#!/usr/bin/env python3
"""Fair lab gate for local init writes followed by persistent exact packing.

This script does not generate any new candidates.  It loads a frozen real
``.npy`` init fixture before the timed section and compares two publication
paths with the same production ``_atomic_save_init_output`` writer:

* baseline: write the small-file tree to a fresh persistent root, then pack;
* candidate: write the same tree to fresh job-local scratch, then pack to a
  fresh persistent root.

Both timed totals include writing, exact packing (including the packer's new
bundle verification), and a second decoded/source-byte deep verification.
Fixture loading, trial-directory scaffolding, cross-trial comparison, and the
report write are recorded but excluded symmetrically.  The default ABBA order
bounds warm-cache and ordering bias without a worker sweep.

The experiment is deliberately restricted to a new directory below
``output/optimization/crane5_accel_lab`` and an explicit fresh ``/tmp`` (or
``SLURM_TMPDIR``) directory.  It never removes or replaces the frozen fixture.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import stat
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.exact_npy_dataset import ExactNpyDataset, build_dataset
from tools.exact_npy_pack import PackError, raw_bundle_identity


ALLOWED_OUTPUT_ROOT = (
    REPO_ROOT / "output" / "optimization" / "crane5_accel_lab"
).resolve()
DEFAULT_SEQUENCE = ("baseline", "candidate", "candidate", "baseline")
DEFAULT_CHUNK_RECORDS = 8192


class InjectedCrash(RuntimeError):
    """A deliberate lab-only interruption at an exact-pack commit boundary."""


def _canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_create(path: Path, value: object) -> None:
    """Durably create an audit file without replacing an earlier result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=False) as stream:
            stream.write(_canonical_json_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        os.close(descriptor)
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _safe_logical_path(value: str) -> str:
    logical = PurePosixPath(value)
    if (
        not value
        or logical.is_absolute()
        or "." in logical.parts
        or ".." in logical.parts
        or logical.as_posix() != value
    ):
        raise ValueError(f"unsafe/non-canonical fixture path: {value!r}")
    if len(logical.parts) < 2 or not value.endswith(".npy"):
        raise ValueError(
            "fixture records must be .npy files below a top-level template: "
            f"{value!r}"
        )
    return value


def _inventory(root: Path) -> list[tuple[str, Path]]:
    """Return every regular .npy file in canonical order, rejecting extras."""
    root = root.resolve()
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"fixture/source root is not a safe directory: {root}")
    records: list[tuple[str, Path]] = []

    def visit(directory: Path) -> None:
        try:
            entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        except OSError as exc:
            raise ValueError(f"cannot scan source tree: {directory}") from exc
        for entry in entries:
            path = Path(entry.path)
            if entry.is_symlink():
                raise ValueError(f"source tree contains a symlink: {path}")
            if entry.is_dir(follow_symlinks=False):
                visit(path)
                continue
            if not entry.is_file(follow_symlinks=False) or not entry.name.endswith(
                ".npy"
            ):
                raise ValueError(f"source tree contains an unexpected entry: {path}")
            relative = _safe_logical_path(path.relative_to(root).as_posix())
            records.append((relative, path))

    visit(root)
    if not records:
        raise ValueError(f"source tree contains no .npy records: {root}")
    if any(current[0] <= previous[0] for previous, current in zip(records, records[1:])):
        raise ValueError("source logical paths are not unique and strictly ordered")
    return records


def _content_identity(records: Iterable[tuple[str, bytes]]) -> dict[str, object]:
    """Path-bound raw identity using the canonical DXNP identity domain."""
    return raw_bundle_identity(records)


def _snapshot_tree(root: Path) -> tuple[dict[str, object], list[tuple[str, bytes]]]:
    records: list[tuple[str, bytes]] = []
    entries: list[dict[str, object]] = []
    for logical_path, path in _inventory(root):
        before_stat = path.stat(follow_symlinks=False)
        if not stat.S_ISREG(before_stat.st_mode) or before_stat.st_size < 1:
            raise ValueError(f"source record is not a non-empty regular file: {path}")
        raw = path.read_bytes()
        after_stat = path.stat(follow_symlinks=False)
        if (
            before_stat.st_dev,
            before_stat.st_ino,
            before_stat.st_size,
            before_stat.st_mtime_ns,
        ) != (
            after_stat.st_dev,
            after_stat.st_ino,
            after_stat.st_size,
            after_stat.st_mtime_ns,
        ):
            raise RuntimeError(f"fixture changed while being read: {path}")
        records.append((logical_path, raw))
        entries.append(
            {
                "path": logical_path,
                "size": len(raw),
                "sha256": _sha256_bytes(raw),
                "mode": stat.S_IMODE(after_stat.st_mode),
                "device": after_stat.st_dev,
                "inode": after_stat.st_ino,
                "mtime_ns": after_stat.st_mtime_ns,
            }
        )
    content = _content_identity(records)
    snapshot_payload = {
        "record_count": len(entries),
        "payload_bytes": sum(int(entry["size"]) for entry in entries),
        "content_identity": content,
        "entries": entries,
    }
    snapshot = dict(snapshot_payload)
    snapshot["snapshot_sha256"] = _sha256_bytes(
        _canonical_json_bytes(snapshot_payload)
    )
    return snapshot, records


def _decode_payloads_exact(
    records: Sequence[tuple[str, bytes]],
) -> list[tuple[str, dict[str, Any]]]:
    """Decode once outside timing and prove reserialization is byte-identical."""
    decoded: list[tuple[str, dict[str, Any]]] = []
    mismatches: list[str] = []
    for logical_path, raw in records:
        value = np.load(io.BytesIO(raw), allow_pickle=True)
        if not isinstance(value, np.ndarray) or value.shape != ():
            raise ValueError(f"fixture is not a scalar saved dictionary: {logical_path}")
        payload = value.item()
        if not isinstance(payload, dict):
            raise ValueError(f"fixture payload is not a dictionary: {logical_path}")
        stream = io.BytesIO()
        np.save(stream, payload)
        if stream.getvalue() != raw:
            mismatches.append(logical_path)
        decoded.append((logical_path, payload))
    if mismatches:
        raise RuntimeError(
            "production np.save replay is not raw-byte exact for fixture records: "
            + ", ".join(mismatches[:16])
        )
    return decoded


def _get_production_writer() -> Callable[[Path, dict], None]:
    # Keep the heavyweight production import outside every timed trial.
    from dexonomy.op.gen_init import _atomic_save_init_output

    return _atomic_save_init_output


def _write_records(
    records: Sequence[tuple[str, dict[str, Any]]],
    root: Path,
    writer: Callable[[Path, dict], None],
) -> None:
    if root.exists() or root.is_symlink():
        raise FileExistsError(f"refusing to reuse small-file root: {root}")
    for logical_path, payload in records:
        writer(root / logical_path, payload)


def _bundle_file_facts(manifest_path: Path, manifest: dict) -> list[dict[str, object]]:
    facts: list[dict[str, object]] = []
    for entry in manifest["bundles"]:
        bundle = (manifest_path.parent / entry["path"]).resolve()
        facts.append(
            {
                "ordinal": entry["ordinal"],
                "bundle_id": entry["bundle_id"],
                "payload_sha256": entry["payload_sha256"],
                "record_count": entry["record_count"],
                "first_path": entry["first_path"],
                "last_path": entry["last_path"],
                "file_sha256": _sha256_file(bundle),
                "file_bytes": bundle.stat().st_size,
            }
        )
    return facts


def _trial_facts(
    manifest_path: Path,
    source_root: Path,
    fixture_records: Sequence[tuple[str, bytes]],
) -> dict[str, object]:
    dataset = ExactNpyDataset(manifest_path)
    packed_records = list(dataset.iter_raw(verify_crc=True))
    expected_paths = [path for path, _ in fixture_records]
    packed_paths = [path for path, _ in packed_records]
    mismatches = [
        logical_path
        for (logical_path, expected), (actual_path, actual) in zip(
            fixture_records, packed_records
        )
        if logical_path != actual_path or expected != actual
    ]
    if len(packed_records) != len(fixture_records):
        mismatches.append("<record-count>")
    raw_manifest = manifest_path.read_bytes()
    manifest = dataset.dataset
    normalized = dict(manifest)
    normalized.pop("source_root", None)
    return {
        "manifest_path": str(manifest_path),
        "source_root": str(source_root),
        "manifest_sha256": _sha256_bytes(raw_manifest),
        "normalized_manifest_sha256": _sha256_bytes(
            _canonical_json_bytes(normalized)
        ),
        "dataset_id": manifest["dataset_id"],
        "record_count": manifest["record_count"],
        "payload_bytes": manifest["payload_bytes"],
        "bundle_count": manifest["bundle_count"],
        "logical_order_exact": packed_paths == expected_paths,
        "all_raw_bytes_exact": not mismatches,
        "raw_mismatch_count": len(mismatches),
        "raw_mismatch_examples": mismatches[:16],
        "packed_content_identity": _content_identity(packed_records),
        "bundles": _bundle_file_facts(manifest_path, manifest),
    }


def _run_trial(
    *,
    ordinal: int,
    mode: str,
    persistent_root: Path,
    scratch_root: Path,
    decoded_records: Sequence[tuple[str, dict[str, Any]]],
    fixture_records: Sequence[tuple[str, bytes]],
    writer: Callable[[Path, dict], None],
    chunk_records: int,
) -> dict[str, object]:
    if mode not in ("baseline", "candidate"):
        raise ValueError(f"unknown trial mode: {mode}")
    trial_root = persistent_root / f"trial-{ordinal:02d}-{mode}"
    trial_root.mkdir(parents=False, exist_ok=False)
    if mode == "baseline":
        source_root = trial_root / "persistent-small-files"
        source_location = "persistent"
    else:
        scratch_trial = scratch_root / f"trial-{ordinal:02d}-{mode}"
        scratch_trial.mkdir(parents=False, exist_ok=False)
        source_root = scratch_trial / "local-small-files"
        source_location = "job-local-scratch"
    dataset_root = trial_root / "persistent-packed"

    total_started = time.perf_counter()
    stage_started = time.perf_counter()
    _write_records(decoded_records, source_root, writer)
    write_seconds = time.perf_counter() - stage_started

    stage_started = time.perf_counter()
    manifest = build_dataset(
        source_root,
        dataset_root,
        chunk_records=chunk_records,
        resume=False,
        verify_new_bundles=True,
    )
    pack_seconds = time.perf_counter() - stage_started

    manifest_path = dataset_root / "manifest.json"
    if manifest.get("dataset_id") != ExactNpyDataset(manifest_path).dataset["dataset_id"]:
        raise RuntimeError("published dataset identity changed after build")
    stage_started = time.perf_counter()
    deep_verification = ExactNpyDataset(manifest_path).verify(
        source_root=source_root, decode=True
    )
    deep_verify_seconds = time.perf_counter() - stage_started
    timed_total_seconds = time.perf_counter() - total_started

    # Explicit per-record and cross-trial facts are outside the symmetric hot
    # timing; the timed deep verify above already checks CRC, source bytes, and
    # numpy decoding for every record.
    facts_started = time.perf_counter()
    facts = _trial_facts(manifest_path, source_root, fixture_records)
    facts_seconds = time.perf_counter() - facts_started
    return {
        "ordinal": ordinal,
        "mode": mode,
        "source_location": source_location,
        "trial_root": str(trial_root),
        "source_root": str(source_root),
        "dataset_root": str(dataset_root),
        "timing_s": {
            "write_small_files": write_seconds,
            "pack_including_new_bundle_verify": pack_seconds,
            "second_decoded_source_deep_verify": deep_verify_seconds,
            "included_storage_chain_total": timed_total_seconds,
            "cross_trial_facts_excluded": facts_seconds,
        },
        "deep_verification": deep_verification,
        "facts": facts,
    }


def _manifest_comparison_key(facts: dict[str, object]) -> dict[str, object]:
    return {
        key: facts[key]
        for key in (
            "normalized_manifest_sha256",
            "dataset_id",
            "record_count",
            "payload_bytes",
            "bundle_count",
            "logical_order_exact",
            "all_raw_bytes_exact",
            "packed_content_identity",
            "bundles",
        )
    }


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[midpoint]
    return (ordered[midpoint - 1] + ordered[midpoint]) / 2.0


class _OneShotFault:
    def __init__(self, point: str, bundle_ordinal: int | None = None):
        self.point = point
        self.bundle_ordinal = bundle_ordinal
        self.fired = False

    def __call__(self, point: str, context: dict[str, object]) -> None:
        if self.fired or point != self.point:
            return
        if (
            self.bundle_ordinal is not None
            and context.get("bundle_ordinal") != self.bundle_ordinal
        ):
            return
        self.fired = True
        raise InjectedCrash(f"injected crash at {point}")


def _tiny_payloads() -> list[tuple[str, dict[str, Any]]]:
    records: list[tuple[str, dict[str, Any]]] = []
    for template in ("00_TinyA", "01_TinyB"):
        for index in range(3):
            records.append(
                (
                    f"{template}/object/floating/scale001/0_{index}_grasp.npy",
                    {
                        "pose": np.arange(12, dtype=np.float32).reshape(3, 4)
                        + index,
                        "score": np.array([index, index + 0.25], dtype=np.float64),
                        "template": template,
                    },
                )
            )
    return records


def _assert_dataset_equal(left: Path, right: Path) -> dict[str, object]:
    left_dataset = ExactNpyDataset(left)
    right_dataset = ExactNpyDataset(right)
    left_records = list(left_dataset.iter_raw())
    right_records = list(right_dataset.iter_raw())
    if left_records != right_records:
        raise AssertionError("recovered raw records differ from clean dataset")
    left_ids = [entry["bundle_id"] for entry in left_dataset.dataset["bundles"]]
    right_ids = [entry["bundle_id"] for entry in right_dataset.dataset["bundles"]]
    if (
        left_dataset.dataset["dataset_id"] != right_dataset.dataset["dataset_id"]
        or left_ids != right_ids
    ):
        raise AssertionError("recovered dataset/bundle identities differ")
    return {
        "dataset_id": left_dataset.dataset["dataset_id"],
        "bundle_ids": left_ids,
        "record_count": len(left_records),
        "raw_exact": True,
    }


def run_tiny_recovery_gates(work_root: Path) -> dict[str, object]:
    """Exercise scratch loss and exact-pack crash windows on six local records."""
    work_root = work_root.resolve()
    work_root.mkdir(parents=True, exist_ok=False)
    writer = _get_production_writer()
    records = _tiny_payloads()

    clean_source = work_root / "clean-source"
    _write_records(records, clean_source, writer)
    clean_dataset = work_root / "clean-dataset"
    clean_manifest = build_dataset(
        clean_source,
        clean_dataset,
        chunk_records=2,
        verify_new_bundles=True,
    )
    clean_path = clean_dataset / "manifest.json"
    clean_before, clean_raw = _snapshot_tree(clean_source)

    lost_source = work_root / "lost-scratch"
    _write_records(records, lost_source, writer)
    lost_before, _ = _snapshot_tree(lost_source)
    # This is the only deletion in the lab: a freshly-created six-record tree
    # strictly below the caller-owned temporary work root.
    if lost_source.parent != work_root or not lost_source.name.startswith("lost-"):
        raise AssertionError("unsafe scratch-loss test target")
    shutil.rmtree(lost_source)
    if lost_source.exists() or lost_source.is_symlink():
        raise AssertionError("scratch-loss simulation did not remove its tiny tree")
    _write_records(records, lost_source, writer)
    lost_after, lost_raw = _snapshot_tree(lost_source)
    if clean_raw != lost_raw or lost_before["content_identity"] != lost_after["content_identity"]:
        raise AssertionError("scratch-loss replay changed raw init bytes")
    scratch_replay_dataset = work_root / "scratch-replay-dataset"
    build_dataset(
        lost_source,
        scratch_replay_dataset,
        chunk_records=2,
        verify_new_bundles=True,
    )
    scratch_gate = _assert_dataset_equal(
        clean_path, scratch_replay_dataset / "manifest.json"
    )

    crash_results: dict[str, object] = {}
    crash_points = (
        ("before_bundle_publish", "bundle_after_fsync", 0),
        ("after_bundle_publish", "dataset_after_bundle_commit", 0),
        ("before_manifest_publish", "dataset_before_manifest_publish", None),
    )
    for label, point, bundle_ordinal in crash_points:
        dataset_root = work_root / f"crash-{label}"
        fault = _OneShotFault(point, bundle_ordinal)
        try:
            build_dataset(
                clean_source,
                dataset_root,
                chunk_records=2,
                fault_injector=fault,
                verify_new_bundles=True,
            )
        except InjectedCrash:
            pass
        else:
            raise AssertionError(f"fault did not fire: {point}")
        if not fault.fired:
            raise AssertionError(f"fault callback did not fire: {point}")
        manifest_existed_after_crash = (dataset_root / "manifest.json").exists()
        build_dataset(
            clean_source,
            dataset_root,
            chunk_records=2,
            resume=True,
            verify_new_bundles=True,
        )
        crash_results[label] = {
            "fault_point": point,
            "manifest_existed_after_crash": manifest_existed_after_crash,
            "recovery": _assert_dataset_equal(
                clean_path, dataset_root / "manifest.json"
            ),
        }

    clean_after, _ = _snapshot_tree(clean_source)
    if clean_before != clean_after:
        raise AssertionError("tiny clean source changed during recovery gates")
    return {
        "passed": True,
        "record_count": len(records),
        "clean_dataset_id": clean_manifest["dataset_id"],
        "scratch_loss_rerun": scratch_gate,
        "crash_recovery": crash_results,
        "clean_source_snapshot_sha256": clean_before["snapshot_sha256"],
    }


def _decode_mount_path(value: str) -> str:
    for escaped, decoded in (("\\040", " "), ("\\011", "\t"), ("\\012", "\n"), ("\\134", "\\")):
        value = value.replace(escaped, decoded)
    return value


def _nearest_existing(path: Path) -> Path:
    candidate = path.resolve()
    while not candidate.exists():
        if candidate.parent == candidate:
            raise ValueError(f"path has no existing ancestor: {path}")
        candidate = candidate.parent
    return candidate


def _filesystem_facts(path: Path) -> dict[str, object]:
    ancestor = _nearest_existing(path)
    facts: dict[str, object] = {
        "requested_path": str(path),
        "existing_ancestor": str(ancestor),
        "device": ancestor.stat().st_dev,
    }
    try:
        candidates: list[tuple[int, dict[str, object]]] = []
        for line in Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines():
            left, right = line.split(" - ", 1)
            left_fields = left.split()
            right_fields = right.split()
            mount_point = Path(_decode_mount_path(left_fields[4])).resolve()
            try:
                ancestor.relative_to(mount_point)
            except ValueError:
                continue
            candidates.append(
                (
                    len(mount_point.parts),
                    {
                        "mount_point": str(mount_point),
                        "filesystem_type": right_fields[0],
                        "mount_source": _decode_mount_path(right_fields[1]),
                    },
                )
            )
        if candidates:
            _, mount = max(candidates, key=lambda item: item[0])
            facts.update(mount)
    except (OSError, UnicodeError, ValueError, IndexError):
        facts["mountinfo"] = "unavailable"
    return facts


def _validate_paths(fixture_root: Path, output_root: Path, scratch_root: Path) -> tuple[Path, Path, Path, dict[str, object]]:
    fixture_root = fixture_root.resolve()
    output_root = output_root.resolve()
    scratch_root = scratch_root.resolve()
    try:
        output_relative = output_root.relative_to(ALLOWED_OUTPUT_ROOT)
    except ValueError as exc:
        raise ValueError(f"output must be below {ALLOWED_OUTPUT_ROOT}") from exc
    if (
        len(output_relative.parts) != 1
        or not output_relative.name.startswith("init_local_scratch_pack_")
    ):
        raise ValueError(
            "output must be one fresh init_local_scratch_pack_* directory below "
            f"{ALLOWED_OUTPUT_ROOT}"
        )
    if output_root.exists() or output_root.is_symlink():
        raise FileExistsError(f"refusing to reuse experiment output: {output_root}")
    if fixture_root.is_symlink() or not fixture_root.is_dir():
        raise ValueError(f"unsafe/missing fixture root: {fixture_root}")
    try:
        fixture_root.relative_to(ALLOWED_OUTPUT_ROOT)
    except ValueError as exc:
        raise ValueError(f"fixture must be below {ALLOWED_OUTPUT_ROOT}") from exc
    if scratch_root.exists() or scratch_root.is_symlink():
        raise FileExistsError(f"refusing to reuse scratch root: {scratch_root}")

    allowed_scratch_parents = [Path("/tmp").resolve()]
    slurm_tmpdir = os.environ.get("SLURM_TMPDIR")
    if slurm_tmpdir:
        allowed_scratch_parents.insert(0, Path(slurm_tmpdir).resolve())
    if not any(
        scratch_root != parent and scratch_root.is_relative_to(parent)
        for parent in allowed_scratch_parents
        if parent.is_dir()
    ):
        raise ValueError(
            "scratch must be a fresh child below /tmp or the active SLURM_TMPDIR"
        )
    for left, right, label in (
        (fixture_root, output_root, "fixture/output"),
        (fixture_root, scratch_root, "fixture/scratch"),
        (output_root, scratch_root, "output/scratch"),
    ):
        if left == right or left.is_relative_to(right) or right.is_relative_to(left):
            raise ValueError(f"unsafe overlapping roots: {label}")

    filesystem = {
        "fixture": _filesystem_facts(fixture_root),
        "persistent_output": _filesystem_facts(output_root),
        "job_local_scratch": _filesystem_facts(scratch_root),
    }
    if (
        filesystem["persistent_output"]["device"]
        == filesystem["job_local_scratch"]["device"]
    ):
        raise ValueError(
            "scratch and persistent output resolve to the same filesystem device; "
            "this is not a local-vs-persistent gate"
        )
    network_filesystems = {
        "9p",
        "beegfs",
        "ceph",
        "cifs",
        "fuse.sshfs",
        "gpfs",
        "lustre",
        "nfs",
        "nfs4",
        "smb3",
    }
    if filesystem["job_local_scratch"].get("filesystem_type") in network_filesystems:
        raise ValueError(
            "scratch resolves to a known network filesystem, not job-local storage: "
            f"{filesystem['job_local_scratch']}"
        )
    return fixture_root, output_root, scratch_root, filesystem


def run_benchmark(args: argparse.Namespace) -> int:
    fixture_root, output_root, scratch_root, filesystem = _validate_paths(
        args.fixture_root, args.output_root, args.scratch_root
    )
    preload_started = time.perf_counter()
    fixture_before, fixture_records = _snapshot_tree(fixture_root)
    if fixture_before["record_count"] != args.expected_records:
        raise RuntimeError(
            f"fixture has {fixture_before['record_count']} records; "
            f"expected {args.expected_records}"
        )
    fixture_content_id = str(fixture_before["content_identity"]["bundle_id"])
    if args.expected_fixture_content_id and fixture_content_id != args.expected_fixture_content_id:
        raise RuntimeError(
            "fixture content identity differs from the frozen expected value: "
            f"{fixture_content_id} != {args.expected_fixture_content_id}"
        )
    decoded_records = _decode_payloads_exact(fixture_records)
    writer = _get_production_writer()
    preload_seconds = time.perf_counter() - preload_started

    output_root.mkdir(parents=True, exist_ok=False)
    scratch_root.mkdir(parents=True, exist_ok=False)
    _write_json_create(output_root / "fixture_snapshot_before.json", fixture_before)

    tiny_started = time.perf_counter()
    tiny_gates = run_tiny_recovery_gates(scratch_root / "tiny-recovery-gates")
    tiny_seconds = time.perf_counter() - tiny_started

    trials: list[dict[str, object]] = []
    for ordinal, mode in enumerate(args.sequence):
        trials.append(
            _run_trial(
                ordinal=ordinal,
                mode=mode,
                persistent_root=output_root,
                scratch_root=scratch_root,
                decoded_records=decoded_records,
                fixture_records=fixture_records,
                writer=writer,
                chunk_records=args.chunk_records,
            )
        )

    fixture_after, _ = _snapshot_tree(fixture_root)
    fixture_unchanged = fixture_before == fixture_after
    comparison_keys = [_manifest_comparison_key(trial["facts"]) for trial in trials]
    all_trial_content_exact = all(key == comparison_keys[0] for key in comparison_keys)
    all_manifest_physical_paths_distinct = len(
        {trial["facts"]["manifest_sha256"] for trial in trials}
    ) == len(trials)
    expected_identity = fixture_before["content_identity"]
    each_trial_exact = all(
        trial["facts"]["logical_order_exact"]
        and trial["facts"]["all_raw_bytes_exact"]
        and trial["facts"]["packed_content_identity"] == expected_identity
        for trial in trials
    )

    totals_by_mode: dict[str, list[float]] = {"baseline": [], "candidate": []}
    for trial in trials:
        totals_by_mode[trial["mode"]].append(
            float(trial["timing_s"]["included_storage_chain_total"])
        )
    medians = {
        mode: _median(values) for mode, values in totals_by_mode.items() if values
    }
    speedup = medians["baseline"] / medians["candidate"]
    passed = bool(
        fixture_unchanged
        and tiny_gates["passed"]
        and all_trial_content_exact
        and each_trial_exact
        and all_manifest_physical_paths_distinct
    )
    report = {
        "status": "go_exact" if passed else "no_go",
        "schema_version": 1,
        "experiment": "init_local_scratch_to_persistent_exact_pack",
        "fixture_root": str(fixture_root),
        "output_root": str(output_root),
        "scratch_root": str(scratch_root),
        "filesystem": filesystem,
        "configuration": {
            "expected_records": args.expected_records,
            "chunk_records": args.chunk_records,
            "sequence": list(args.sequence),
            "writer": "dexonomy.op.gen_init._atomic_save_init_output",
            "packer": "tools.exact_npy_dataset.build_dataset",
        },
        "timing_contract": {
            "included": [
                "all _atomic_save_init_output calls and directory creation",
                "persistent exact bundle and manifest publication",
                "build-time new-bundle source-byte verification",
                "second source-byte, CRC, and numpy-decode deep verification",
            ],
            "excluded_symmetrically": [
                "frozen fixture read and payload decode",
                "production module import",
                "fresh outer trial-directory scaffold",
                "cross-trial raw comparison and report publication",
            ],
            "preload_seconds": preload_seconds,
            "tiny_recovery_gate_seconds": tiny_seconds,
        },
        "fixture_before": fixture_before,
        "fixture_after": fixture_after,
        "gates": {
            "fixture_unchanged": fixture_unchanged,
            "fixture_content_id": fixture_content_id,
            "expected_fixture_content_id": args.expected_fixture_content_id,
            "all_trial_content_identity_equal": all_trial_content_exact,
            "each_path_order_and_raw_payload_exact": each_trial_exact,
            "physical_manifest_sha_all_distinct": all_manifest_physical_paths_distinct,
            "physical_manifest_sha_note": (
                "expected to differ because source_root is a physical path; "
                "dataset_id and normalized_manifest_sha256 are content comparisons"
            ),
            "tiny_recovery": tiny_gates,
        },
        "trials": trials,
        "summary": {
            "included_storage_chain_median_s": medians,
            "baseline_over_candidate_speedup": speedup,
            "baseline_samples": len(totals_by_mode["baseline"]),
            "candidate_samples": len(totals_by_mode["candidate"]),
        },
    }
    _write_json_create(output_root / "report.json", report)
    return 0 if passed else 2


def _parse_sequence(value: str) -> tuple[str, ...]:
    sequence = tuple(part.strip() for part in value.split(",") if part.strip())
    if not sequence or any(mode not in ("baseline", "candidate") for mode in sequence):
        raise argparse.ArgumentTypeError("sequence entries must be baseline/candidate")
    if sequence.count("baseline") != sequence.count("candidate"):
        raise argparse.ArgumentTypeError("sequence must contain equal baseline/candidate trials")
    return sequence


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="run the frozen real-fixture ABBA gate")
    run.add_argument("--fixture-root", required=True, type=Path)
    run.add_argument("--output-root", required=True, type=Path)
    run.add_argument("--scratch-root", required=True, type=Path)
    run.add_argument("--expected-records", type=int, default=320)
    run.add_argument("--expected-fixture-content-id")
    run.add_argument("--chunk-records", type=int, default=DEFAULT_CHUNK_RECORDS)
    run.add_argument(
        "--sequence",
        type=_parse_sequence,
        default=DEFAULT_SEQUENCE,
        help="comma-separated fair order (default: baseline,candidate,candidate,baseline)",
    )

    tiny = subparsers.add_parser("tiny-gates", help="run only local crash/replay gates")
    tiny.add_argument(
        "--work-root",
        type=Path,
        help="fresh local directory; omitted uses an auto-cleaned TemporaryDirectory",
    )
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    if args.command == "run":
        args.fixture_root = args.fixture_root.resolve()
        args.output_root = args.output_root.resolve()
        args.scratch_root = args.scratch_root.resolve()
        return run_benchmark(args)
    if args.work_root is not None:
        result = run_tiny_recovery_gates(args.work_root.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix="dexonomy-init-pack-tiny-") as temporary:
            result = run_tiny_recovery_gates(Path(temporary) / "gate")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
