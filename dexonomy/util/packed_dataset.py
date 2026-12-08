"""Read-only runtime adapter for exact-byte Dexonomy bundle datasets.

The writers and administrative CLI live in ``tools/production/exact_npy_*``.  This module
is deliberately package-local so installed ``dexrun`` workers do not depend on
the repository's tools directory.  It validates the same on-disk format and
owns a bounded process-local mmap reader cache.
"""

from __future__ import annotations

import atexit
import heapq
import hashlib
import io
import json
import mmap
import os
import struct
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from multiprocessing.util import Finalize
from pathlib import Path, PurePosixPath
from typing import Callable, Iterator

import numpy as np


PACK_SCHEMA_VERSION = 1
PACK_HEADER = b"DEXONOMY-NPY-PACK-V1\n"
PACK_FOOTER_MAGIC = b"DXNIDX01"
PACK_FOOTER = struct.Struct("<8sQQ32s")
DATASET_SCHEMA_VERSION = 1
DATASET_KIND = "dexonomy_exact_npy_dataset"
SHARD_SCHEMA_VERSION = 1
SHARD_KIND = "dexonomy_exact_npy_bundle_shard"
MAX_SCENE_BUNDLE_RECORDS = 8192
DEFAULT_SCENE_READER_CACHE_SIZE = 64


class PackedInputError(RuntimeError):
    """A packed input manifest or bundle is missing, corrupt, or ambiguous."""


@dataclass(frozen=True)
class PackedRecordRef:
    """Pickle-safe pointer to one logical record inside an immutable bundle."""

    bundle_path: str
    logical_path: str


@dataclass(frozen=True)
class PackedSceneInputUnit:
    """All packed record references for one complete logical scene."""

    scene_key: tuple[str, ...]
    input_sources: tuple[PackedRecordRef, ...]


@dataclass(frozen=True)
class PackedSceneLayout:
    """Bounded layout facts needed before starting scene-local workers."""

    template_names: tuple[str, ...]
    bundle_count: int
    reader_cache_size: int


def _safe_relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "." in path.parts:
        raise PackedInputError(f"unsafe logical path: {value!r}")
    normalized = path.as_posix()
    if normalized != value or normalized.startswith("/"):
        raise PackedInputError(f"non-canonical logical path: {value!r}")
    return normalized


def logical_input_path(init_dir: str, record: PackedRecordRef) -> str:
    """Map a record to the same logical path a normal init tree would expose."""
    parts = PurePosixPath(_safe_relative_path(record.logical_path)).parts
    return os.path.join(str(init_dir), *parts)


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise PackedInputError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _read_json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise PackedInputError(f"manifest is not a regular file: {path}")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (OSError, UnicodeError, ValueError) as exc:
        raise PackedInputError(f"cannot read packed input manifest: {path}") from exc
    if not isinstance(value, dict):
        raise PackedInputError(f"manifest root must be an object: {path}")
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
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise PackedInputError(f"cannot hash manifest: {path}") from exc
    return digest.hexdigest()


def _hex_digest(value, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise PackedInputError(f"invalid {label}: {value!r}")
    return value


def _dataset_identity_payload(manifest: dict) -> dict:
    identity_version = manifest.get("identity_version", 1)
    if identity_version == 1:
        bundles = manifest["bundles"]
    elif identity_version == 2:
        bundles = [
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
        raise PackedInputError(
            f"unsupported dataset identity version: {identity_version}"
        )
    payload = {
        "schema_version": manifest["schema_version"],
        "kind": manifest["kind"],
        "chunk_records": manifest["chunk_records"],
        "bundle_count": manifest["bundle_count"],
        "record_count": manifest["record_count"],
        "payload_bytes": manifest["payload_bytes"],
        "bundles": bundles,
    }
    if identity_version >= 2:
        payload["identity_version"] = identity_version
    return payload


def _validate_dataset_manifest(value: dict) -> dict:
    if value.get("schema_version") != DATASET_SCHEMA_VERSION:
        raise PackedInputError("unsupported packed dataset schema")
    if value.get("kind") != DATASET_KIND:
        raise PackedInputError("not a packed dataset manifest")
    if value.get("identity_version", 1) not in (1, 2):
        raise PackedInputError("unsupported packed dataset identity version")
    chunk_records = value.get("chunk_records")
    bundles = value.get("bundles")
    if not isinstance(chunk_records, int) or chunk_records < 1:
        raise PackedInputError("packed dataset chunk_records must be positive")
    if not isinstance(bundles, list) or not bundles:
        raise PackedInputError("packed dataset has no bundles")
    if value.get("bundle_count") != len(bundles):
        raise PackedInputError("packed dataset bundle count mismatch")

    bundle_ids: set[str] = set()
    total_records = total_payload = 0
    previous_last: str | None = None
    for ordinal, entry in enumerate(bundles):
        if not isinstance(entry, dict) or entry.get("ordinal") != ordinal:
            raise PackedInputError(f"invalid bundle ordinal {ordinal}")
        expected_path = f"bundles/bundle-{ordinal:06d}.dxnp"
        if entry.get("path") != expected_path:
            raise PackedInputError(f"invalid bundle path at ordinal {ordinal}")
        bundle_id = _hex_digest(entry.get("bundle_id"), "bundle id")
        if bundle_id in bundle_ids:
            raise PackedInputError(f"duplicate bundle id: {bundle_id}")
        bundle_ids.add(bundle_id)
        _hex_digest(entry.get("payload_sha256"), "payload SHA256")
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
            raise PackedInputError(f"invalid bundle sizes at ordinal {ordinal}")
        first_path = _safe_relative_path(entry.get("first_path", ""))
        last_path = _safe_relative_path(entry.get("last_path", ""))
        if first_path > last_path:
            raise PackedInputError(f"invalid path bounds at bundle {ordinal}")
        if previous_last is not None and first_path <= previous_last:
            raise PackedInputError(f"duplicate/overlapping bundle paths at {ordinal}")
        previous_last = last_path
        total_records += count
        total_payload += payload_bytes
    # A template-major dataset deliberately ends each template in a possibly
    # short bundle.  Retain the old full-bundle invariant everywhere else so a
    # truncated bundle cannot be disguised as a template boundary.
    for ordinal, (entry, next_entry) in enumerate(zip(bundles, bundles[1:])):
        if entry["record_count"] == chunk_records:
            continue
        current_parts = PurePosixPath(entry["last_path"]).parts
        next_parts = PurePosixPath(next_entry["first_path"]).parts
        if not current_parts or not next_parts or current_parts[0] == next_parts[0]:
            raise PackedInputError(
                f"non-final partial bundle {ordinal} is not at a template boundary"
            )
    if value.get("record_count") != total_records:
        raise PackedInputError("packed dataset record count mismatch")
    if value.get("payload_bytes") != total_payload:
        raise PackedInputError("packed dataset payload byte count mismatch")
    dataset_id = _hex_digest(value.get("dataset_id"), "dataset id")
    if dataset_id != _json_sha256(_dataset_identity_payload(value)):
        raise PackedInputError("packed dataset identity mismatch")
    return value


def _resolve_bundle_path(dataset_manifest: Path, entry: dict) -> Path:
    relative = _safe_relative_path(entry["path"])
    path = (dataset_manifest.parent / relative).resolve()
    expected_root = (dataset_manifest.parent / "bundles").resolve()
    try:
        path.relative_to(expected_root)
    except ValueError as exc:
        raise PackedInputError(f"bundle escapes dataset root: {path}") from exc
    if path.is_symlink() or not path.is_file():
        raise PackedInputError(f"bundle is missing or not a regular file: {path}")
    return path


class PackedBundleReader:
    """Validated mmap reader for one exact-byte bundle."""

    def __init__(self, path: Path):
        self.path = path.resolve()
        try:
            self._fd = os.open(self.path, os.O_RDONLY)
        except OSError as exc:
            raise PackedInputError(f"cannot open packed bundle: {self.path}") from exc
        self._size = os.fstat(self._fd).st_size
        self._mmap: mmap.mmap | None = None
        self.closed = False
        try:
            self.index, self._entries = self._read_index()
            self._mmap = mmap.mmap(self._fd, length=0, access=mmap.ACCESS_READ)
        except BaseException:
            os.close(self._fd)
            self.closed = True
            raise

    def _pread_exact(self, size: int, offset: int) -> bytes:
        blocks = []
        remaining = size
        position = offset
        while remaining:
            block = os.pread(self._fd, remaining, position)
            if not block:
                raise PackedInputError(
                    f"short bundle read: {self.path} offset={offset} size={size}"
                )
            blocks.append(block)
            position += len(block)
            remaining -= len(block)
        return b"".join(blocks)

    def _read_index(self) -> tuple[dict, dict[str, dict]]:
        if self._size < len(PACK_HEADER) + PACK_FOOTER.size:
            raise PackedInputError(f"bundle is too small: {self.path}")
        if self._pread_exact(len(PACK_HEADER), 0) != PACK_HEADER:
            raise PackedInputError(f"invalid bundle header: {self.path}")
        footer = self._pread_exact(PACK_FOOTER.size, self._size - PACK_FOOTER.size)
        magic, index_offset, index_size, index_digest = PACK_FOOTER.unpack(footer)
        if magic != PACK_FOOTER_MAGIC:
            raise PackedInputError(f"invalid bundle footer: {self.path}")
        if (
            index_offset < len(PACK_HEADER)
            or index_size < 1
            or index_offset + index_size + PACK_FOOTER.size != self._size
        ):
            raise PackedInputError(f"invalid bundle index bounds: {self.path}")
        compressed = self._pread_exact(index_size, index_offset)
        if hashlib.sha256(compressed).digest() != index_digest:
            raise PackedInputError(f"bundle index SHA256 mismatch: {self.path}")
        try:
            index = json.loads(
                zlib.decompress(compressed), object_pairs_hook=_reject_duplicate_keys
            )
        except (ValueError, zlib.error) as exc:
            raise PackedInputError(f"cannot decode bundle index: {self.path}") from exc
        if not isinstance(index, dict) or index.get("schema_version") != PACK_SCHEMA_VERSION:
            raise PackedInputError(f"unsupported bundle schema: {self.path}")
        entries = index.get("entries")
        if not isinstance(entries, list) or not entries:
            raise PackedInputError(f"bundle has no records: {self.path}")
        if index.get("record_count") != len(entries):
            raise PackedInputError(f"bundle record count mismatch: {self.path}")
        if index.get("payload_bytes") != index_offset - len(PACK_HEADER):
            raise PackedInputError(f"bundle payload size mismatch: {self.path}")
        _hex_digest(index.get("payload_sha256"), "bundle payload SHA256")
        _hex_digest(index.get("bundle_id"), "bundle id")

        by_path = {}
        previous_end = len(PACK_HEADER)
        for entry in entries:
            if not isinstance(entry, dict):
                raise PackedInputError(f"invalid bundle entry: {self.path}")
            logical_path = _safe_relative_path(entry.get("path", ""))
            offset = entry.get("offset")
            size = entry.get("size")
            checksum = entry.get("crc32")
            if (
                not isinstance(offset, int)
                or offset != previous_end
                or not isinstance(size, int)
                or size < 1
                or offset + size > index_offset
                or not isinstance(checksum, int)
                or checksum < 0
                or checksum > 0xFFFFFFFF
            ):
                raise PackedInputError(f"invalid record bounds: {logical_path}")
            if logical_path in by_path:
                raise PackedInputError(f"duplicate logical record: {logical_path}")
            by_path[logical_path] = entry
            previous_end = offset + size
        if previous_end != index_offset:
            raise PackedInputError(f"unindexed bundle payload: {self.path}")
        return index, by_path

    def paths(self) -> tuple[str, ...]:
        return tuple(self._entries)

    def read_raw(self, logical_path: str) -> bytes:
        if self.closed or self._mmap is None:
            raise PackedInputError(f"packed bundle reader is closed: {self.path}")
        logical_path = _safe_relative_path(logical_path)
        try:
            entry = self._entries[logical_path]
        except KeyError as exc:
            raise PackedInputError(
                f"record is missing from bundle {self.path}: {logical_path}"
            ) from exc
        payload = self._mmap[entry["offset"] : entry["offset"] + entry["size"]]
        if zlib.crc32(payload) & 0xFFFFFFFF != entry["crc32"]:
            raise PackedInputError(
                f"record CRC32 mismatch in {self.path}: {logical_path}"
            )
        return payload

    def load_dict(self, logical_path: str) -> dict:
        try:
            value = np.load(io.BytesIO(self.read_raw(logical_path)), allow_pickle=True)
            result = value.item()
        except Exception as exc:
            raise PackedInputError(
                f"cannot decode packed record {logical_path} from {self.path}"
            ) from exc
        if not isinstance(result, dict):
            raise PackedInputError(f"packed record is not a dict: {logical_path}")
        return result

    def close(self) -> None:
        if self.closed:
            return
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        os.close(self._fd)
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


class PackedDatasetManifest:
    """Validate a full dataset or shard and expose bundle record references."""

    def __init__(self, manifest_path: Path):
        self.manifest_path = manifest_path.expanduser().resolve()
        outer = _read_json(self.manifest_path)
        self.manifest_kind = outer.get("kind")
        if outer.get("kind") == DATASET_KIND:
            self.dataset_manifest_path = self.manifest_path
            self.dataset = _validate_dataset_manifest(outer)
            self.bundle_ordinals = list(range(self.dataset["bundle_count"]))
        elif outer.get("kind") == SHARD_KIND:
            self.dataset_manifest_path, self.dataset, self.bundle_ordinals = (
                self._load_shard(outer)
            )
        else:
            raise PackedInputError(f"unknown packed manifest kind: {self.manifest_path}")

    def _load_shard(self, shard: dict) -> tuple[Path, dict, list[int]]:
        if shard.get("schema_version") != SHARD_SCHEMA_VERSION:
            raise PackedInputError("unsupported packed shard schema")
        reference = shard.get("dataset_manifest")
        if not isinstance(reference, str) or not reference:
            raise PackedInputError("packed shard has no dataset manifest reference")
        dataset_path = Path(reference)
        if not dataset_path.is_absolute():
            dataset_path = self.manifest_path.parent / dataset_path
        dataset_path = dataset_path.resolve()
        expected_sha = _hex_digest(
            shard.get("dataset_manifest_sha256"), "dataset manifest SHA256"
        )
        if _file_sha256(dataset_path) != expected_sha:
            raise PackedInputError("packed shard dataset manifest SHA256 mismatch")
        dataset = _validate_dataset_manifest(_read_json(dataset_path))
        if shard.get("dataset_id") != dataset["dataset_id"]:
            raise PackedInputError("packed shard dataset identity mismatch")
        ordinals = shard.get("bundle_ordinals")
        ids = shard.get("bundle_ids")
        if not isinstance(ordinals, list) or not isinstance(ids, list):
            raise PackedInputError("packed shard selection must be lists")
        if ordinals != sorted(ordinals) or len(ordinals) != len(set(ordinals)):
            raise PackedInputError("packed shard ordinals must be unique and sorted")
        if len(ordinals) != len(ids) or len(ordinals) != shard.get("bundle_count"):
            raise PackedInputError("packed shard bundle count mismatch")
        bundles = dataset["bundles"]
        if any(
            not isinstance(ordinal, int)
            or ordinal < 0
            or ordinal >= len(bundles)
            for ordinal in ordinals
        ):
            raise PackedInputError("packed shard bundle ordinal is out of range")
        expected_ids = [bundles[ordinal]["bundle_id"] for ordinal in ordinals]
        if ids != expected_ids:
            raise PackedInputError("packed shard bundle IDs do not match ordinals")
        expected_records = sum(bundles[ordinal]["record_count"] for ordinal in ordinals)
        expected_payload = sum(bundles[ordinal]["payload_bytes"] for ordinal in ordinals)
        if (
            shard.get("record_count") != expected_records
            or shard.get("payload_bytes") != expected_payload
        ):
            raise PackedInputError("packed shard totals mismatch")
        identity_payload = {
            "dataset_id": shard["dataset_id"],
            "shard_index": shard.get("shard_index"),
            "shard_count": shard.get("shard_count"),
            "bundle_ordinals": ordinals,
            "bundle_ids": ids,
        }
        if shard.get("shard_id") != _json_sha256(identity_payload):
            raise PackedInputError("packed shard identity mismatch")
        return dataset_path, dataset, ordinals

    @property
    def record_count(self) -> int:
        return sum(
            self.dataset["bundles"][ordinal]["record_count"]
            for ordinal in self.bundle_ordinals
        )

    @staticmethod
    def _scene_path_parts(logical_path: str) -> tuple[str, ...]:
        logical_path = _safe_relative_path(logical_path)
        parts = PurePosixPath(logical_path).parts
        if len(parts) < 3 or not parts[-1].endswith(".npy"):
            raise PackedInputError(
                "packed scene-local records must be shaped like "
                f"template/scene/file.npy, got {logical_path!r}"
            )
        return tuple(parts)

    def _scene_bundle_groups(
        self, *, max_templates: int
    ) -> tuple[tuple[str, tuple[dict, ...]], ...]:
        """Group manifest entries without opening bundles or record payloads."""
        max_templates = int(max_templates)
        if max_templates < 1:
            raise PackedInputError("scene_schedule_max_templates must be positive")
        if self.dataset["chunk_records"] > MAX_SCENE_BUNDLE_RECORDS:
            raise PackedInputError(
                "packed scene-local bundles must contain at most "
                f"{MAX_SCENE_BUNDLE_RECORDS} records"
            )
        all_ordinals = list(range(self.dataset["bundle_count"]))
        if self.bundle_ordinals != all_ordinals:
            raise PackedInputError(
                "packed scene-major iteration requires the complete dataset; "
                "bundle shards can split scenes or templates"
            )

        groups: list[tuple[str, list[dict]]] = []
        seen_templates: set[str] = set()
        for ordinal in self.bundle_ordinals:
            entry = self.dataset["bundles"][ordinal]
            if entry["record_count"] > MAX_SCENE_BUNDLE_RECORDS:
                raise PackedInputError(
                    f"bundle {ordinal} exceeds the scene-local record bound"
                )
            first_parts = self._scene_path_parts(entry["first_path"])
            last_parts = self._scene_path_parts(entry["last_path"])
            if first_parts[0] != last_parts[0]:
                raise PackedInputError(
                    f"packed scene-local bundle {ordinal} mixes templates "
                    f"{first_parts[0]!r} and {last_parts[0]!r}"
                )
            template_name = first_parts[0]
            if not groups or groups[-1][0] != template_name:
                if template_name in seen_templates:
                    raise PackedInputError(
                        f"template {template_name!r} has non-contiguous bundles"
                    )
                seen_templates.add(template_name)
                groups.append((template_name, []))
                if len(groups) > max_templates:
                    raise PackedInputError(
                        f"packed dataset has more than {max_templates} templates"
                    )
            groups[-1][1].append(entry)
        if not groups:
            raise PackedInputError("packed scene-local dataset has no templates")
        return tuple((name, tuple(entries)) for name, entries in groups)

    def scene_layout(self, *, max_templates: int = 128) -> PackedSceneLayout:
        """Validate manifest-level scene layout and choose a safe reader cache.

        The default cache holds all normally expected template cursors (33 in
        the Sharpa dataset) with headroom.  Datasets with more templates grow
        the recommendation automatically rather than silently thrashing.
        """
        groups = self._scene_bundle_groups(max_templates=max_templates)
        return PackedSceneLayout(
            template_names=tuple(name for name, _entries in groups),
            bundle_count=sum(len(entries) for _name, entries in groups),
            reader_cache_size=max(DEFAULT_SCENE_READER_CACHE_SIZE, len(groups)),
        )

    def iter_scene_units(
        self,
        *,
        include_record: Callable[[PackedRecordRef], bool] | None = None,
        max_templates: int = 128,
        max_records_per_scene: int = 4096,
    ) -> Iterator[PackedSceneInputUnit]:
        """Lazily merge one bundle cursor per template into complete scenes.

        Only one current bundle reader per template and the current scene's
        references are retained.  Bundle payloads are never decoded.  The
        ordering is identical to the normal-tree scheduler's
        ``(scene_key, template-relative-path, template-name)`` merge key.
        """
        max_records_per_scene = int(max_records_per_scene)
        if max_records_per_scene < 1:
            raise PackedInputError(
                "scene_schedule_max_records_per_scene must be positive"
            )
        groups = self._scene_bundle_groups(max_templates=max_templates)
        if include_record is None:
            include_record = lambda _record: True
        cursors = [
            _PackedTemplateCursor(
                self.dataset_manifest_path, template_name, entries
            )
            for template_name, entries in groups
        ]
        try:
            merged = heapq.merge(
                *cursors,
                key=lambda item: (item[0], item[1], item[2]),
            )
            active_key: tuple[str, ...] | None = None
            active_sources: list[PackedRecordRef] = []
            for scene_key, _relative_parts, _template_name, record in merged:
                if active_key is not None and scene_key != active_key:
                    if active_sources:
                        yield PackedSceneInputUnit(active_key, tuple(active_sources))
                    active_sources.clear()
                active_key = scene_key
                if not include_record(record):
                    continue
                active_sources.append(record)
                if len(active_sources) > max_records_per_scene:
                    raise PackedInputError(
                        f"Scene {scene_key} exceeds the configured bound of "
                        f"{max_records_per_scene} records; refusing to split a "
                        "production scene implicitly"
                    )
            if active_key is not None and active_sources:
                yield PackedSceneInputUnit(active_key, tuple(active_sources))
        finally:
            for cursor in cursors:
                cursor.close()

    def iter_record_refs(self) -> Iterator[PackedRecordRef]:
        yielded = 0
        previous_path: str | None = None
        for ordinal in self.bundle_ordinals:
            entry = self.dataset["bundles"][ordinal]
            bundle_path = _resolve_bundle_path(self.dataset_manifest_path, entry)
            with PackedBundleReader(bundle_path) as reader:
                if reader.index["bundle_id"] != entry["bundle_id"]:
                    raise PackedInputError(f"bundle ID mismatch: {bundle_path}")
                if reader.index["payload_sha256"] != entry["payload_sha256"]:
                    raise PackedInputError(f"bundle payload identity mismatch: {bundle_path}")
                if reader._size != entry["bundle_bytes"]:
                    raise PackedInputError(f"bundle file size mismatch: {bundle_path}")
                paths = reader.paths()
                if len(paths) != entry["record_count"]:
                    raise PackedInputError(f"bundle record count mismatch: {bundle_path}")
                if paths[0] != entry["first_path"] or paths[-1] != entry["last_path"]:
                    raise PackedInputError(f"bundle path bounds mismatch: {bundle_path}")
                for logical_path in paths:
                    if previous_path is not None and logical_path <= previous_path:
                        raise PackedInputError(
                            f"duplicate/out-of-order packed record: {logical_path}"
                        )
                    previous_path = logical_path
                    yielded += 1
                    yield PackedRecordRef(str(bundle_path), logical_path)
        if yielded != self.record_count:
            raise PackedInputError(
                f"packed manifest yielded {yielded}, expected {self.record_count} records"
            )


class _PackedTemplateCursor:
    """One lazy, validated cursor across one template's bundles."""

    def __init__(
        self,
        dataset_manifest_path: Path,
        template_name: str,
        entries: tuple[dict, ...],
    ):
        self.dataset_manifest_path = dataset_manifest_path
        self.template_name = template_name
        self._entries = iter(entries)
        self._reader: PackedBundleReader | None = None
        self._paths: Iterator[str] = iter(())
        self._previous_path: str | None = None
        self._previous_sort_key: tuple | None = None
        self._previous_scene_key: tuple[str, ...] | None = None

    def __iter__(self):
        return self

    @staticmethod
    def _is_prefix(left: tuple[str, ...], right: tuple[str, ...]) -> bool:
        return len(left) < len(right) and right[: len(left)] == left

    def _open_next_bundle(self) -> bool:
        self.close()
        try:
            entry = next(self._entries)
        except StopIteration:
            return False
        bundle_path = _resolve_bundle_path(self.dataset_manifest_path, entry)
        reader = PackedBundleReader(bundle_path)
        try:
            if reader.index["bundle_id"] != entry["bundle_id"]:
                raise PackedInputError(f"bundle ID mismatch: {bundle_path}")
            if reader.index["payload_sha256"] != entry["payload_sha256"]:
                raise PackedInputError(
                    f"bundle payload identity mismatch: {bundle_path}"
                )
            if reader._size != entry["bundle_bytes"]:
                raise PackedInputError(f"bundle file size mismatch: {bundle_path}")
            paths = reader.paths()
            if len(paths) != entry["record_count"]:
                raise PackedInputError(
                    f"bundle record count mismatch: {bundle_path}"
                )
            if paths[0] != entry["first_path"] or paths[-1] != entry["last_path"]:
                raise PackedInputError(f"bundle path bounds mismatch: {bundle_path}")
        except BaseException:
            reader.close()
            raise
        self._reader = reader
        self._paths = iter(paths)
        return True

    def __next__(
        self,
    ) -> tuple[tuple[str, ...], tuple[str, ...], str, PackedRecordRef]:
        while True:
            try:
                logical_path = next(self._paths)
            except StopIteration:
                if not self._open_next_bundle():
                    raise StopIteration
                continue
            if self._reader is None:
                raise PackedInputError("packed template cursor has no bundle reader")
            parts = PackedDatasetManifest._scene_path_parts(logical_path)
            if parts[0] != self.template_name:
                raise PackedInputError(
                    f"bundle group for {self.template_name!r} contains record "
                    f"from template {parts[0]!r}: {logical_path!r}"
                )
            if self._previous_path is not None and logical_path <= self._previous_path:
                raise PackedInputError(
                    f"duplicate/out-of-order packed record: {logical_path}"
                )
            scene_key = tuple(parts[1:-1])
            relative_parts = tuple(parts[1:])
            sort_key = (scene_key, relative_parts, self.template_name)
            if (
                self._previous_sort_key is not None
                and sort_key <= self._previous_sort_key
            ):
                raise PackedInputError(
                    f"packed template records are not scene-major: {logical_path}"
                )
            previous_scene = self._previous_scene_key
            if previous_scene is not None and scene_key != previous_scene:
                if self._is_prefix(previous_scene, scene_key) or self._is_prefix(
                    scene_key, previous_scene
                ):
                    raise PackedInputError(
                        "packed scene-local input requires leaf scene directories; "
                        f"mixed scene layout near {logical_path!r}"
                    )
            self._previous_path = logical_path
            self._previous_sort_key = sort_key
            self._previous_scene_key = scene_key
            record = PackedRecordRef(str(self._reader.path), logical_path)
            return scene_key, relative_parts, self.template_name, record

    def close(self) -> None:
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        self._paths = iter(())


class _ProcessReaderCache:
    def __init__(self):
        self.owner_pid = os.getpid()
        self.limit = 0
        self.readers: OrderedDict[str, PackedBundleReader] = OrderedDict()
        self.finalizer: Finalize | None = None

    def _ensure_owner(self) -> None:
        pid = os.getpid()
        if pid != self.owner_pid:
            self.close()
            self.owner_pid = pid
            self.finalizer = None
        if self.finalizer is None or not self.finalizer.still_active():
            self.finalizer = Finalize(
                None,
                reset_packed_reader_cache,
                exitpriority=20,
            )

    def get(self, path: str, limit: int) -> PackedBundleReader:
        if not isinstance(limit, int) or limit < 1:
            raise PackedInputError("packed_reader_cache_size must be positive")
        self._ensure_owner()
        self.limit = limit
        reader = self.readers.pop(path, None)
        if reader is None:
            reader = PackedBundleReader(Path(path))
        self.readers[path] = reader
        while len(self.readers) > limit:
            _, evicted = self.readers.popitem(last=False)
            evicted.close()
        return reader

    def close(self) -> None:
        for reader in self.readers.values():
            reader.close()
        self.readers.clear()
        self.limit = 0


_READER_CACHE = _ProcessReaderCache()


def load_packed_record(record: PackedRecordRef, cache_size: int) -> dict:
    reader = _READER_CACHE.get(record.bundle_path, int(cache_size))
    return reader.load_dict(record.logical_path)


def reset_packed_reader_cache() -> None:
    _READER_CACHE.close()


def packed_reader_cache_info() -> dict[str, object]:
    return {
        "owner_pid": _READER_CACHE.owner_pid,
        "limit": _READER_CACHE.limit,
        "paths": tuple(_READER_CACHE.readers),
        "closed": tuple(reader.closed for reader in _READER_CACHE.readers.values()),
    }


atexit.register(reset_packed_reader_cache)
