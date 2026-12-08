#!/usr/bin/env python3
"""Build and shard a resumable dataset of exact-byte ``.npy`` bundles.

The production unit is one immutable, single-template bundle containing at
most 4096 or 8192 records.  No source file is modified, extracted, hard-linked,
or rewritten.  Dataset and shard manifests contain bundle descriptors only, so
their size is proportional to the number of bundles rather than the number of
records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path, PurePosixPath

try:
    from tools.production.exact_npy_pack import (
        FaultInjector,
        PackError,
        PackReader,
        _iter_sources,
        _safe_relative_path,
        create_bundle_from_records,
        source_bundle_identity,
    )
except ModuleNotFoundError as exc:
    # ``python tools/production/exact_npy_dataset.py`` puts tools/, not the repository
    # root, on sys.path.  Keep direct CLI execution dependency-free.
    if exc.name != "tools":
        raise
    from exact_npy_pack import (  # type: ignore[no-redef]
        FaultInjector,
        PackError,
        PackReader,
        _iter_sources,
        _safe_relative_path,
        create_bundle_from_records,
        source_bundle_identity,
    )


DATASET_SCHEMA_VERSION = 1
DATASET_KIND = "dexonomy_exact_npy_dataset"
SHARD_SCHEMA_VERSION = 1
SHARD_KIND = "dexonomy_exact_npy_bundle_shard"
BUILD_MARKER = ".exact-npy-dataset-build.json"
SHARD_MARKER = ".exact-npy-shard-build.json"
DATASET_MANIFEST = "manifest.json"
SHARD_SUMMARY = "summary.json"
PRODUCTION_CHUNK_RECORDS = (4096, 8192)
MAX_CHUNK_RECORDS = max(PRODUCTION_CHUNK_RECORDS)
FaultCallback = Callable[[str, dict[str, object]], None]


def _inject(
    injector: FaultCallback | None,
    point: str,
    context: dict[str, object],
) -> None:
    if injector is not None:
        injector(point, dict(context))


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise PackError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys
        )
    except (OSError, UnicodeError, ValueError) as exc:
        raise PackError(f"cannot read JSON file: {path}") from exc
    if not isinstance(value, dict):
        raise PackError(f"JSON root must be an object: {path}")
    return value


def _canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _json_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fsync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_json_create(
    path: Path,
    value: dict,
    *,
    allow_equal: bool = False,
) -> bool:
    """Create one JSON commit without ever replacing an existing path."""
    path = path.resolve()
    if path.exists() or path.is_symlink():
        if allow_equal and path.is_file() and not path.is_symlink():
            if _read_json(path) == value:
                return False
        raise PackError(f"refusing to overwrite existing JSON: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(_canonical_json_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise PackError(f"refusing to overwrite existing JSON: {path}") from exc
        temporary.unlink()
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()
    return True


def _chunks(
    source_root: Path, chunk_records: int
) -> Iterator[list[tuple[str, Path]]]:
    """Stream deterministic chunks without ever crossing a top-level template."""
    active_template: str | None = None
    seen_templates: set[str] = set()
    chunk: list[tuple[str, Path]] = []
    for logical_path, source in _iter_sources(source_root):
        parts = PurePosixPath(logical_path).parts
        if len(parts) < 2:
            raise PackError(
                "dataset records must be below a top-level template directory: "
                f"{logical_path!r}"
            )
        template_name = parts[0]
        if active_template != template_name:
            if chunk:
                yield chunk
                chunk = []
            if template_name in seen_templates:
                raise PackError(
                    f"template records are not contiguous: {template_name!r}"
                )
            seen_templates.add(template_name)
            active_template = template_name
        chunk.append((logical_path, source))
        if len(chunk) == chunk_records:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _bundle_filename(ordinal: int) -> str:
    return f"bundle-{ordinal:06d}.dxnp"


def _bundle_manifest_entry(
    ordinal: int, summary: dict[str, object]
) -> dict[str, object]:
    bundle_id = summary.get("bundle_id")
    if not isinstance(bundle_id, str):
        raise PackError(f"bundle {ordinal} has no content identity")
    return {
        "ordinal": ordinal,
        "path": f"bundles/{_bundle_filename(ordinal)}",
        "bundle_id": bundle_id,
        "record_count": int(summary["record_count"]),
        "payload_bytes": int(summary["payload_bytes"]),
        "payload_sha256": str(summary["payload_sha256"]),
        "bundle_bytes": int(summary["bundle_bytes"]),
        "first_path": str(summary["first_path"]),
        "last_path": str(summary["last_path"]),
    }


def _dataset_identity_payload(manifest: dict) -> dict:
    identity_version = manifest.get("identity_version", 1)
    if identity_version == 1:
        # Compatibility with the first prototype manifest.
        identity_bundles = manifest["bundles"]
    elif identity_version == 2:
        identity_bundles = [
            {
                key: entry[key]
                for key in (
                    "ordinal",
                    "path",
                    "bundle_id",
                    "record_count",
                    "payload_bytes",
                    "payload_sha256",
                    "first_path",
                    "last_path",
                )
            }
            for entry in manifest["bundles"]
        ]
    else:
        raise PackError(f"unsupported dataset identity version: {identity_version}")
    payload = {
        "schema_version": manifest["schema_version"],
        "kind": manifest["kind"],
        "chunk_records": manifest["chunk_records"],
        "bundle_count": manifest["bundle_count"],
        "record_count": manifest["record_count"],
        "payload_bytes": manifest["payload_bytes"],
        # bundle_bytes is intentionally excluded: it can vary if a different
        # zlib implementation emits a differently-sized but equivalent index.
        "bundles": identity_bundles,
    }
    if identity_version >= 2:
        payload["identity_version"] = identity_version
    return payload


def _validate_hex_digest(value, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise PackError(f"invalid {label}: {value!r}")
    return value


def validate_dataset_manifest(value: dict) -> dict:
    if value.get("schema_version") != DATASET_SCHEMA_VERSION:
        raise PackError("unsupported exact-npy dataset schema")
    if value.get("kind") != DATASET_KIND:
        raise PackError("not an exact-npy dataset manifest")
    if value.get("identity_version", 1) not in (1, 2):
        raise PackError("unsupported exact-npy dataset identity version")
    chunk_records = value.get("chunk_records")
    bundles = value.get("bundles")
    if (
        not isinstance(chunk_records, int)
        or chunk_records < 1
        or chunk_records > MAX_CHUNK_RECORDS
    ):
        raise PackError(
            f"dataset chunk_records must be between 1 and {MAX_CHUNK_RECORDS}"
        )
    if not isinstance(bundles, list) or not bundles:
        raise PackError("dataset must contain at least one bundle")
    if value.get("bundle_count") != len(bundles):
        raise PackError("dataset bundle count mismatch")

    ids: set[str] = set()
    previous_last: str | None = None
    total_records = total_payload = 0
    for ordinal, entry in enumerate(bundles):
        if not isinstance(entry, dict) or entry.get("ordinal") != ordinal:
            raise PackError(f"invalid bundle ordinal at position {ordinal}")
        expected_path = f"bundles/{_bundle_filename(ordinal)}"
        if entry.get("path") != expected_path:
            raise PackError(f"invalid bundle path at ordinal {ordinal}")
        bundle_id = _validate_hex_digest(entry.get("bundle_id"), "bundle id")
        if bundle_id in ids:
            raise PackError(f"duplicate bundle id: {bundle_id}")
        ids.add(bundle_id)
        _validate_hex_digest(entry.get("payload_sha256"), "payload SHA256")
        count = entry.get("record_count")
        payload_bytes = entry.get("payload_bytes")
        bundle_bytes = entry.get("bundle_bytes")
        if (
            not isinstance(count, int)
            or count < 1
            or count > chunk_records
            or not isinstance(payload_bytes, int)
            or payload_bytes < 1
            or not isinstance(bundle_bytes, int)
            or bundle_bytes < payload_bytes
        ):
            raise PackError(f"invalid bundle sizes at ordinal {ordinal}")
        first_path = _safe_relative_path(entry.get("first_path", ""))
        last_path = _safe_relative_path(entry.get("last_path", ""))
        if first_path > last_path:
            raise PackError(f"invalid bundle path bounds at ordinal {ordinal}")
        if previous_last is not None and first_path <= previous_last:
            raise PackError(f"overlapping/duplicate path bounds at ordinal {ordinal}")
        previous_last = last_path
        total_records += count
        total_payload += payload_bytes
    # Per-template packing intentionally leaves a short tail before the next
    # template.  A short bundle followed by the same template is truncation,
    # not a valid boundary, and remains rejected.
    for ordinal, (entry, next_entry) in enumerate(zip(bundles, bundles[1:])):
        if entry["record_count"] == chunk_records:
            continue
        current_parts = PurePosixPath(entry["last_path"]).parts
        next_parts = PurePosixPath(next_entry["first_path"]).parts
        if not current_parts or not next_parts or current_parts[0] == next_parts[0]:
            raise PackError(
                f"non-final partial bundle {ordinal} is not at a template boundary"
            )
    if value.get("record_count") != total_records:
        raise PackError("dataset record count mismatch")
    if value.get("payload_bytes") != total_payload:
        raise PackError("dataset payload byte count mismatch")
    dataset_id = _validate_hex_digest(value.get("dataset_id"), "dataset id")
    if dataset_id != _json_sha256(_dataset_identity_payload(value)):
        raise PackError("dataset identity mismatch")
    source_root = value.get("source_root")
    if not isinstance(source_root, str) or not Path(source_root).is_absolute():
        raise PackError("dataset source_root must be absolute")
    return value


def _bundle_path(manifest_path: Path, entry: dict) -> Path:
    relative = _safe_relative_path(entry["path"])
    path = (manifest_path.parent / relative).resolve()
    expected_root = (manifest_path.parent / "bundles").resolve()
    try:
        path.relative_to(expected_root)
    except ValueError as exc:
        raise PackError(f"bundle path escapes dataset: {path}") from exc
    return path


def _validate_bundle_entry(
    reader: PackReader,
    entry: dict,
    *,
    deep: bool = False,
    source_root: Path | None = None,
) -> tuple[str, ...]:
    summary = reader.summary()
    for key in (
        "bundle_id",
        "record_count",
        "payload_bytes",
        "payload_sha256",
        "bundle_bytes",
        "first_path",
        "last_path",
    ):
        if summary[key] != entry[key]:
            raise PackError(
                f"bundle manifest mismatch for {reader.path}: {key} "
                f"{summary[key]!r} != {entry[key]!r}"
            )
    paths = reader.paths()
    if any(current <= previous for previous, current in zip(paths, paths[1:])):
        raise PackError(f"bundle paths are not strictly ordered: {reader.path}")
    if deep or source_root is not None:
        reader.verify(source_root=source_root, decode=False)
    return paths


def _validate_existing_bundle(
    bundle_path: Path,
    chunk: list[tuple[str, Path]],
) -> dict[str, object]:
    expected_paths = tuple(logical_path for logical_path, _ in chunk)
    with PackReader(bundle_path, use_mmap=True) as reader:
        if reader.paths() != expected_paths:
            raise PackError(f"committed bundle source paths changed: {bundle_path}")
        reader.verify(decode=False)
        summary = reader.summary()
    source_identity = source_bundle_identity(chunk)
    for key in ("bundle_id", "record_count", "payload_bytes", "payload_sha256"):
        if summary[key] != source_identity[key]:
            raise PackError(f"committed bundle differs from source: {bundle_path} ({key})")
    return summary


def _prepare_build_root(
    source_root: Path,
    logical_source_root: Path,
    dataset_root: Path,
    chunk_records: int,
    resume: bool,
) -> dict:
    if not source_root.is_dir():
        raise PackError(f"source root is not a directory: {source_root}")
    if dataset_root == source_root:
        raise PackError("dataset root must differ from source root")
    try:
        dataset_root.relative_to(source_root)
    except ValueError:
        pass
    else:
        raise PackError("dataset root must not be inside source root")
    if dataset_root.exists() and not dataset_root.is_dir():
        raise PackError(f"dataset root is not a directory: {dataset_root}")
    existing = list(dataset_root.iterdir()) if dataset_root.is_dir() else []
    marker_path = dataset_root / BUILD_MARKER
    if existing and not resume:
        raise PackError(f"refusing to overwrite non-empty dataset root: {dataset_root}")
    if existing and not marker_path.is_file():
        raise PackError(f"unmarked dataset root cannot be resumed: {dataset_root}")
    dataset_root.mkdir(parents=True, exist_ok=True)
    marker = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "kind": "dexonomy_exact_npy_dataset_build",
        # The physical source may be a job-local scratch tree that disappears
        # between retries.  Bind the durable build to the stable logical input
        # namespace instead; every existing bundle is still checked byte for
        # byte against the physical source supplied by this invocation.
        "source_root": str(logical_source_root),
        "chunk_records": chunk_records,
    }
    if marker_path.exists():
        if marker_path.is_symlink() or _read_json(marker_path) != marker:
            raise PackError(f"dataset build marker mismatch: {marker_path}")
    else:
        _atomic_json_create(marker_path, marker)
    return marker


def build_dataset(
    source_root: Path,
    dataset_root: Path,
    *,
    chunk_records: int,
    logical_source_root: Path | None = None,
    resume: bool = False,
    fault_injector: FaultCallback | None = None,
    verify_new_bundles: bool = True,
) -> dict:
    """Build or safely resume a deterministic multi-bundle dataset."""
    if (
        not isinstance(chunk_records, int)
        or chunk_records < 1
        or chunk_records > MAX_CHUNK_RECORDS
    ):
        raise PackError(f"chunk_records must be between 1 and {MAX_CHUNK_RECORDS}")
    source_root = source_root.expanduser().resolve()
    dataset_root = dataset_root.expanduser().resolve()
    if logical_source_root is None:
        logical_source_root = source_root
    else:
        logical_source_root = logical_source_root.expanduser().resolve()
    _prepare_build_root(
        source_root,
        logical_source_root,
        dataset_root,
        chunk_records,
        resume,
    )
    bundle_root = dataset_root / "bundles"
    bundle_root.mkdir(exist_ok=True)
    manifest_path = dataset_root / DATASET_MANIFEST
    committed_manifest = None
    if manifest_path.exists() or manifest_path.is_symlink():
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise PackError(f"dataset manifest is not a regular file: {manifest_path}")
        committed_manifest = validate_dataset_manifest(_read_json(manifest_path))
        if (
            committed_manifest["source_root"] != str(logical_source_root)
            or committed_manifest["chunk_records"] != chunk_records
        ):
            raise PackError("committed dataset configuration differs from resume")

    bundle_entries: list[dict[str, object]] = []
    expected_bundle_names: set[str] = set()
    for ordinal, chunk in enumerate(_chunks(source_root, chunk_records)):
        bundle_name = _bundle_filename(ordinal)
        expected_bundle_names.add(bundle_name)
        bundle_path = bundle_root / bundle_name
        context = {"bundle_ordinal": ordinal, "bundle_path": str(bundle_path)}
        if committed_manifest is not None and ordinal >= committed_manifest["bundle_count"]:
            raise PackError("source has records beyond the committed dataset")
        if bundle_path.exists() or bundle_path.is_symlink():
            if bundle_path.is_symlink() or not bundle_path.is_file():
                raise PackError(f"committed bundle is not a regular file: {bundle_path}")
            summary = _validate_existing_bundle(bundle_path, chunk)
        else:
            if committed_manifest is not None:
                raise PackError(f"committed dataset bundle is missing: {bundle_path}")
            pack_injector: FaultInjector | None = None
            if fault_injector is not None:
                def pack_injector(point, inner_context, *, _context=context):
                    merged = dict(_context)
                    merged.update(inner_context)
                    fault_injector(point, merged)
            summary = create_bundle_from_records(
                chunk,
                bundle_path,
                fault_injector=pack_injector,
                fault_context=context,
            )
            with PackReader(bundle_path, use_mmap=verify_new_bundles) as reader:
                if reader.paths() != tuple(path for path, _ in chunk):
                    raise PackError(f"new bundle paths changed: {bundle_path}")
                if verify_new_bundles:
                    reader.verify(source_root=source_root, decode=False)
                verified_summary = reader.summary()
            for key in (
                "bundle_id",
                "record_count",
                "payload_bytes",
                "payload_sha256",
            ):
                if summary[key] != verified_summary[key]:
                    raise PackError(f"new bundle verification failed: {bundle_path}")
        manifest_entry = _bundle_manifest_entry(ordinal, summary)
        if (
            committed_manifest is not None
            and manifest_entry != committed_manifest["bundles"][ordinal]
        ):
            raise PackError(f"committed bundle descriptor changed: {bundle_path}")
        bundle_entries.append(manifest_entry)
        _inject(fault_injector, "dataset_after_bundle_commit", context)

    if not bundle_entries:
        raise PackError(f"no .npy records found below {source_root}")
    if (
        committed_manifest is not None
        and len(bundle_entries) != committed_manifest["bundle_count"]
    ):
        raise PackError("source has fewer records than the committed dataset")
    for path in bundle_root.iterdir():
        if path.name.startswith(".") and path.name.endswith(".tmp"):
            continue
        if path.name not in expected_bundle_names:
            raise PackError(f"unexpected file in bundle directory: {path}")

    identity_version = (
        committed_manifest.get("identity_version", 1)
        if committed_manifest is not None
        else 2
    )
    manifest: dict[str, object] = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "kind": DATASET_KIND,
        "source_root": str(logical_source_root),
        "chunk_records": chunk_records,
        "bundle_count": len(bundle_entries),
        "record_count": sum(int(entry["record_count"]) for entry in bundle_entries),
        "payload_bytes": sum(int(entry["payload_bytes"]) for entry in bundle_entries),
        "bundles": bundle_entries,
    }
    if identity_version >= 2:
        manifest["identity_version"] = identity_version
    manifest["dataset_id"] = _json_sha256(_dataset_identity_payload(manifest))
    validate_dataset_manifest(manifest)
    if committed_manifest is not None and manifest != committed_manifest:
        raise PackError("deterministic rebuild differs from committed dataset")
    _inject(
        fault_injector,
        "dataset_before_manifest_publish",
        {"manifest_path": str(manifest_path)},
    )
    _atomic_json_create(manifest_path, manifest, allow_equal=resume)
    _inject(
        fault_injector,
        "dataset_after_manifest_publish",
        {"manifest_path": str(manifest_path), "dataset_id": manifest["dataset_id"]},
    )
    return manifest


def _validate_shard_manifest(value: dict, dataset: dict) -> list[int]:
    if value.get("schema_version") != SHARD_SCHEMA_VERSION or value.get("kind") != SHARD_KIND:
        raise PackError("not an exact-npy bundle shard manifest")
    if value.get("dataset_id") != dataset["dataset_id"]:
        raise PackError("shard dataset identity mismatch")
    ordinals = value.get("bundle_ordinals")
    ids = value.get("bundle_ids")
    if not isinstance(ordinals, list) or not isinstance(ids, list):
        raise PackError("shard bundle selection must be lists")
    if len(ordinals) != len(ids) or len(ordinals) != value.get("bundle_count"):
        raise PackError("shard bundle count mismatch")
    if any(not isinstance(ordinal, int) for ordinal in ordinals):
        raise PackError("shard ordinal must be an integer")
    if ordinals != sorted(ordinals) or len(ordinals) != len(set(ordinals)):
        raise PackError("shard ordinals must be unique and sorted")
    bundles = dataset["bundles"]
    if any(ordinal < 0 or ordinal >= len(bundles) for ordinal in ordinals):
        raise PackError("shard ordinal is out of range")
    expected_ids = [bundles[ordinal]["bundle_id"] for ordinal in ordinals]
    if ids != expected_ids:
        raise PackError("shard bundle IDs do not match dataset ordinals")
    expected_records = sum(bundles[ordinal]["record_count"] for ordinal in ordinals)
    expected_payload = sum(bundles[ordinal]["payload_bytes"] for ordinal in ordinals)
    if (
        value.get("record_count") != expected_records
        or value.get("payload_bytes") != expected_payload
    ):
        raise PackError("shard size totals mismatch")
    identity_payload = {
        "dataset_id": value["dataset_id"],
        "shard_index": value.get("shard_index"),
        "shard_count": value.get("shard_count"),
        "bundle_ordinals": ordinals,
        "bundle_ids": ids,
    }
    if value.get("shard_id") != _json_sha256(identity_payload):
        raise PackError("shard identity mismatch")
    return ordinals


class ExactNpyDataset:
    """Iterate a complete dataset or one bundle shard as logical records."""

    def __init__(self, manifest_path: Path):
        self.manifest_path = manifest_path.expanduser().resolve()
        outer = _read_json(self.manifest_path)
        if outer.get("kind") == DATASET_KIND:
            self.dataset_manifest_path = self.manifest_path
            self.dataset = validate_dataset_manifest(outer)
            self.bundle_ordinals = list(range(self.dataset["bundle_count"]))
            self.shard = None
        elif outer.get("kind") == SHARD_KIND:
            reference = outer.get("dataset_manifest")
            if not isinstance(reference, str) or not reference:
                raise PackError("shard has no dataset manifest reference")
            referenced_path = Path(reference)
            if not referenced_path.is_absolute():
                referenced_path = self.manifest_path.parent / referenced_path
            self.dataset_manifest_path = referenced_path.resolve()
            expected_sha = _validate_hex_digest(
                outer.get("dataset_manifest_sha256"), "dataset manifest SHA256"
            )
            if _file_sha256(self.dataset_manifest_path) != expected_sha:
                raise PackError("referenced dataset manifest SHA256 mismatch")
            self.dataset = validate_dataset_manifest(
                _read_json(self.dataset_manifest_path)
            )
            self.bundle_ordinals = _validate_shard_manifest(outer, self.dataset)
            self.shard = outer
        else:
            raise PackError(f"unknown exact-npy manifest kind: {self.manifest_path}")

    @property
    def record_count(self) -> int:
        return sum(
            self.dataset["bundles"][ordinal]["record_count"]
            for ordinal in self.bundle_ordinals
        )

    def iter_raw(self, *, verify_crc: bool = True) -> Iterator[tuple[str, bytes]]:
        for ordinal in self.bundle_ordinals:
            entry = self.dataset["bundles"][ordinal]
            path = _bundle_path(self.dataset_manifest_path, entry)
            with PackReader(path, use_mmap=True) as reader:
                paths = _validate_bundle_entry(reader, entry)
                for logical_path in paths:
                    yield logical_path, reader.read_raw(
                        logical_path, verify_crc=verify_crc
                    )

    def __iter__(self) -> Iterator[tuple[str, dict]]:
        for ordinal in self.bundle_ordinals:
            entry = self.dataset["bundles"][ordinal]
            path = _bundle_path(self.dataset_manifest_path, entry)
            with PackReader(path, use_mmap=True) as reader:
                paths = _validate_bundle_entry(reader, entry)
                for logical_path in paths:
                    yield logical_path, reader.load_dict(logical_path)

    def verify(
        self,
        *,
        source_root: Path | None = None,
        decode: bool = False,
    ) -> dict[str, object]:
        started = time.perf_counter()
        source = source_root.expanduser().resolve() if source_root is not None else None
        total_records = total_payload = 0
        previous_last: str | None = None
        for ordinal in self.bundle_ordinals:
            entry = self.dataset["bundles"][ordinal]
            path = _bundle_path(self.dataset_manifest_path, entry)
            with PackReader(path, use_mmap=True) as reader:
                paths = _validate_bundle_entry(
                    reader, entry, deep=True, source_root=source
                )
                if previous_last is not None and paths[0] <= previous_last:
                    raise PackError("duplicate/overlapping logical paths across bundles")
                previous_last = paths[-1]
                if decode:
                    for logical_path in paths:
                        reader.load_dict(logical_path)
                total_records += len(paths)
                total_payload += reader.index["payload_bytes"]
        if total_records != self.record_count:
            raise PackError("verified dataset record count mismatch")
        return {
            "manifest": str(self.manifest_path),
            "dataset_id": self.dataset["dataset_id"],
            "bundle_count": len(self.bundle_ordinals),
            "record_count": total_records,
            "payload_bytes": total_payload,
            "source_byte_equal": source is not None,
            "decoded": decode,
            "elapsed_seconds": time.perf_counter() - started,
        }


def _assign_bundles(dataset: dict, shard_count: int) -> list[list[int]]:
    selected = [[] for _ in range(shard_count)]
    record_loads = [0] * shard_count
    byte_loads = [0] * shard_count
    bundles = dataset["bundles"]
    order = sorted(
        range(len(bundles)),
        key=lambda ordinal: (
            -bundles[ordinal]["record_count"],
            -bundles[ordinal]["payload_bytes"],
            bundles[ordinal]["bundle_id"],
            ordinal,
        ),
    )
    for ordinal in order:
        shard_index = min(
            range(shard_count),
            key=lambda index: (record_loads[index], byte_loads[index], index),
        )
        selected[shard_index].append(ordinal)
        record_loads[shard_index] += bundles[ordinal]["record_count"]
        byte_loads[shard_index] += bundles[ordinal]["payload_bytes"]
    for ordinals in selected:
        ordinals.sort()
    return selected


def create_bundle_shards(
    dataset_manifest: Path,
    output_dir: Path,
    *,
    shard_count: int,
    resume: bool = False,
    fault_injector: FaultCallback | None = None,
) -> dict:
    if not isinstance(shard_count, int) or shard_count < 1:
        raise PackError("shard_count must be positive")
    dataset_manifest = dataset_manifest.expanduser().resolve()
    dataset = validate_dataset_manifest(_read_json(dataset_manifest))
    if shard_count > dataset["bundle_count"]:
        raise PackError("shard_count must not exceed dataset bundle_count")
    dataset_manifest_sha = _file_sha256(dataset_manifest)
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists() and not output_dir.is_dir():
        raise PackError(f"shard output is not a directory: {output_dir}")
    existing = list(output_dir.iterdir()) if output_dir.is_dir() else []
    marker_path = output_dir / SHARD_MARKER
    if existing and not resume:
        raise PackError(f"refusing to overwrite non-empty shard output: {output_dir}")
    if existing and not marker_path.is_file():
        raise PackError(f"unmarked shard output cannot be resumed: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    marker = {
        "schema_version": SHARD_SCHEMA_VERSION,
        "kind": "dexonomy_exact_npy_shard_build",
        "dataset_manifest": str(dataset_manifest),
        "dataset_manifest_sha256": dataset_manifest_sha,
        "dataset_id": dataset["dataset_id"],
        "shard_count": shard_count,
    }
    if marker_path.exists():
        if marker_path.is_symlink() or _read_json(marker_path) != marker:
            raise PackError("shard build marker mismatch")
    else:
        _atomic_json_create(marker_path, marker)

    assignments = _assign_bundles(dataset, shard_count)
    shard_payloads = []
    reference = os.path.relpath(dataset_manifest, output_dir)
    for shard_index, ordinals in enumerate(assignments):
        ids = [dataset["bundles"][ordinal]["bundle_id"] for ordinal in ordinals]
        identity_payload = {
            "dataset_id": dataset["dataset_id"],
            "shard_index": shard_index,
            "shard_count": shard_count,
            "bundle_ordinals": ordinals,
            "bundle_ids": ids,
        }
        payload = {
            "schema_version": SHARD_SCHEMA_VERSION,
            "kind": SHARD_KIND,
            "dataset_manifest": reference,
            "dataset_manifest_sha256": dataset_manifest_sha,
            "dataset_id": dataset["dataset_id"],
            "shard_index": shard_index,
            "shard_count": shard_count,
            "bundle_count": len(ordinals),
            "record_count": sum(
                dataset["bundles"][ordinal]["record_count"] for ordinal in ordinals
            ),
            "payload_bytes": sum(
                dataset["bundles"][ordinal]["payload_bytes"] for ordinal in ordinals
            ),
            "bundle_ordinals": ordinals,
            "bundle_ids": ids,
            "shard_id": _json_sha256(identity_payload),
        }
        _validate_shard_manifest(payload, dataset)
        shard_path = output_dir / f"shard-{shard_index:03d}.json"
        _inject(
            fault_injector,
            "shard_before_manifest_publish",
            {"shard_index": shard_index, "manifest_path": str(shard_path)},
        )
        _atomic_json_create(shard_path, payload, allow_equal=resume)
        shard_payloads.append(payload)

    flat_ordinals = [
        ordinal for payload in shard_payloads for ordinal in payload["bundle_ordinals"]
    ]
    union = set(flat_ordinals)
    summary = {
        "schema_version": SHARD_SCHEMA_VERSION,
        "kind": "dexonomy_exact_npy_shard_summary",
        "dataset_manifest": reference,
        "dataset_manifest_sha256": dataset_manifest_sha,
        "dataset_id": dataset["dataset_id"],
        "shard_count": shard_count,
        "bundle_count": dataset["bundle_count"],
        "record_count": dataset["record_count"],
        "shard_bundle_counts": [payload["bundle_count"] for payload in shard_payloads],
        "shard_record_counts": [payload["record_count"] for payload in shard_payloads],
        "union_bundle_count": len(union),
        "overlap_bundle_count": len(flat_ordinals) - len(union),
        "valid_union": union == set(range(dataset["bundle_count"])),
    }
    if not summary["valid_union"] or summary["overlap_bundle_count"]:
        raise PackError("bundle shard union is incomplete or overlapping")
    _atomic_json_create(output_dir / SHARD_SUMMARY, summary, allow_equal=resume)
    return summary


class _NamedFault:
    def __init__(self, point: str, bundle_ordinal: int | None):
        self.point = point
        self.bundle_ordinal = bundle_ordinal
        self.triggered = False

    def __call__(self, point: str, context: dict[str, object]) -> None:
        if self.triggered or point != self.point:
            return
        if self.bundle_ordinal is not None and context.get("bundle_ordinal") != self.bundle_ordinal:
            return
        self.triggered = True
        raise RuntimeError(f"injected exact-npy fault at {point}")


def _print_json(value: dict) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="build/resume bundle dataset")
    build_parser.add_argument("--source-root", required=True, type=Path)
    build_parser.add_argument("--dataset-root", required=True, type=Path)
    build_parser.add_argument(
        "--chunk-records", required=True, type=int, choices=PRODUCTION_CHUNK_RECORDS
    )
    build_parser.add_argument("--resume", action="store_true")
    build_parser.add_argument("--skip-new-bundle-deep-verify", action="store_true")
    build_parser.add_argument(
        "--fault-at",
        choices=(
            "bundle_after_payload",
            "bundle_after_footer",
            "bundle_after_fsync",
            "bundle_after_publish",
            "dataset_after_bundle_commit",
            "dataset_before_manifest_publish",
            "dataset_after_manifest_publish",
        ),
        help=argparse.SUPPRESS,
    )
    build_parser.add_argument("--fault-bundle-ordinal", type=int, help=argparse.SUPPRESS)

    verify_parser = subparsers.add_parser("verify", help="deep-verify dataset/shard")
    verify_parser.add_argument("--manifest", required=True, type=Path)
    verify_parser.add_argument("--source-root", type=Path)
    verify_parser.add_argument("--decode", action="store_true")

    shard_parser = subparsers.add_parser("shard", help="split bundle IDs across ranks")
    shard_parser.add_argument("--dataset-manifest", required=True, type=Path)
    shard_parser.add_argument("--output-dir", required=True, type=Path)
    shard_parser.add_argument("--shards", required=True, type=int)
    shard_parser.add_argument("--resume", action="store_true")

    inspect_parser = subparsers.add_parser("inspect", help="show dataset/shard summary")
    inspect_parser.add_argument("--manifest", required=True, type=Path)

    args = parser.parse_args()
    if args.command == "build":
        fault = (
            _NamedFault(args.fault_at, args.fault_bundle_ordinal)
            if args.fault_at
            else None
        )
        manifest = build_dataset(
            args.source_root,
            args.dataset_root,
            chunk_records=args.chunk_records,
            resume=args.resume,
            fault_injector=fault,
            verify_new_bundles=not args.skip_new_bundle_deep_verify,
        )
        _print_json(
            {
                key: manifest[key]
                for key in (
                    "dataset_id",
                    "bundle_count",
                    "record_count",
                    "payload_bytes",
                    "chunk_records",
                )
            }
        )
    elif args.command == "verify":
        _print_json(
            ExactNpyDataset(args.manifest).verify(
                source_root=args.source_root, decode=args.decode
            )
        )
    elif args.command == "shard":
        _print_json(
            create_bundle_shards(
                args.dataset_manifest,
                args.output_dir,
                shard_count=args.shards,
                resume=args.resume,
            )
        )
    elif args.command == "inspect":
        dataset = ExactNpyDataset(args.manifest)
        _print_json(
            {
                "manifest": str(dataset.manifest_path),
                "dataset_id": dataset.dataset["dataset_id"],
                "bundle_count": len(dataset.bundle_ordinals),
                "record_count": dataset.record_count,
                "is_shard": dataset.shard is not None,
            }
        )


if __name__ == "__main__":
    main()
