#!/usr/bin/env python3
"""Pack many ``.npy`` records into one lossless, randomly-readable bundle.

The payload of every record is copied byte-for-byte.  The only interpretation
performed by this tool is validation with ``numpy.load`` when requested.  The
same canonical writer is used by packed init datasets and direct catalog
publication, so file-backed and raw-byte inputs have one wire identity.

Bundle layout::

    HEADER | concatenated original .npy bytes | zlib(JSON index) | FOOTER

The index records a safe logical relative path plus offset, size, and CRC32 for
each payload.  It is kept inside the bundle so publishing a bundle is one
atomic rename and one inode.  Production bundles should be bounded (for
example, 4096--8192 records each), making the in-memory index small.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import mmap
import os
import stat
import struct
import tempfile
import time
import zlib
from itertools import islice
from pathlib import Path, PurePosixPath
from collections.abc import Callable, Iterable, Iterator

import numpy as np


SCHEMA_VERSION = 1
HEADER = b"DEXONOMY-NPY-PACK-V1\n"
FOOTER_MAGIC = b"DXNIDX01"
FOOTER = struct.Struct("<8sQQ32s")
COPY_BLOCK_BYTES = 1024 * 1024
BUNDLE_ID_DOMAIN = b"DEXONOMY-EXACT-NPY-BUNDLE-V1\0"
FaultInjector = Callable[[str, dict[str, object]], None]


class PackError(RuntimeError):
    """The bundle is malformed, corrupt, or conflicts with requested output."""


def _safe_relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "." in path.parts:
        raise PackError(f"unsafe logical path: {value!r}")
    normalized = path.as_posix()
    if normalized != value or normalized.startswith("/"):
        raise PackError(f"non-canonical logical path: {value!r}")
    return normalized


def _iter_sources(source_root: Path) -> Iterator[tuple[str, Path]]:
    """Walk without a global path list, in strict logical-path order."""

    def visit(directory: Path) -> Iterator[tuple[str, Path]]:
        try:
            entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        except OSError as exc:
            raise PackError(f"cannot scan source directory: {directory}") from exc
        for entry in entries:
            source = Path(entry.path)
            if entry.is_symlink():
                raise PackError(f"source tree must not contain symlinks: {source}")
            if entry.is_dir(follow_symlinks=False):
                yield from visit(source)
            elif entry.name.endswith(".npy"):
                if not entry.is_file(follow_symlinks=False):
                    raise PackError(f"source record must be a regular file: {source}")
                relative = source.relative_to(source_root).as_posix()
                yield _safe_relative_path(relative), source

    yield from visit(source_root)


def _identity_prefix(bundle_hash, logical_path: str, size: int) -> None:
    encoded_path = logical_path.encode("utf-8")
    bundle_hash.update(struct.pack("<I", len(encoded_path)))
    bundle_hash.update(encoded_path)
    bundle_hash.update(struct.pack("<Q", size))


def _copy_record(
    logical_path: str,
    source: Path,
    destination,
    payload_hash,
    bundle_hash,
) -> tuple[int, int]:
    size = 0
    checksum = 0
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(source, flags)
    except OSError as exc:
        raise PackError(f"cannot open source record safely: {source}") from exc
    with os.fdopen(descriptor, "rb") as stream:
        source_stat = os.fstat(stream.fileno())
        if not stat.S_ISREG(source_stat.st_mode) or source_stat.st_size < 1:
            raise PackError(f"source record must be a non-empty regular file: {source}")
        _identity_prefix(bundle_hash, logical_path, source_stat.st_size)
        while True:
            block = stream.read(COPY_BLOCK_BYTES)
            if not block:
                break
            if destination is not None:
                destination.write(block)
            payload_hash.update(block)
            bundle_hash.update(block)
            checksum = zlib.crc32(block, checksum)
            size += len(block)
        if size != source_stat.st_size:
            raise PackError(f"source record changed size while reading: {source}")
    return size, checksum & 0xFFFFFFFF


def source_bundle_identity(records: Iterable[tuple[str, Path]]) -> dict[str, object]:
    """Hash a bounded source chunk using the same identity as a written bundle."""
    payload_hash = hashlib.sha256()
    bundle_hash = hashlib.sha256(BUNDLE_ID_DOMAIN)
    seen: set[str] = set()
    count = payload_bytes = 0
    first_path = last_path = None
    for raw_path, raw_source in records:
        logical_path = _safe_relative_path(raw_path)
        source = Path(raw_source)
        if logical_path in seen:
            raise PackError(f"duplicate logical path: {logical_path!r}")
        seen.add(logical_path)
        size, _ = _copy_record(
            logical_path, source, None, payload_hash, bundle_hash
        )
        count += 1
        payload_bytes += size
        first_path = logical_path if first_path is None else first_path
        last_path = logical_path
    if count == 0:
        raise PackError("cannot identify an empty bundle")
    return {
        "bundle_id": bundle_hash.hexdigest(),
        "record_count": count,
        "payload_bytes": payload_bytes,
        "payload_sha256": payload_hash.hexdigest(),
        "first_path": first_path,
        "last_path": last_path,
    }


def raw_bundle_identity(records: Iterable[tuple[str, bytes]]) -> dict[str, object]:
    """Hash bounded in-memory records with the normal DXNP identity."""
    payload_hash = hashlib.sha256()
    bundle_hash = hashlib.sha256(BUNDLE_ID_DOMAIN)
    seen: set[str] = set()
    count = payload_bytes = 0
    first_path = last_path = None
    for raw_path, payload in records:
        logical_path = _safe_relative_path(raw_path)
        if not isinstance(payload, bytes) or not payload:
            raise PackError(f"raw record must be non-empty bytes: {logical_path!r}")
        if logical_path in seen:
            raise PackError(f"duplicate logical path: {logical_path!r}")
        seen.add(logical_path)
        _identity_prefix(bundle_hash, logical_path, len(payload))
        bundle_hash.update(payload)
        payload_hash.update(payload)
        count += 1
        payload_bytes += len(payload)
        first_path = logical_path if first_path is None else first_path
        last_path = logical_path
    if count == 0:
        raise PackError("cannot identify an empty bundle")
    return {
        "bundle_id": bundle_hash.hexdigest(),
        "record_count": count,
        "payload_bytes": payload_bytes,
        "payload_sha256": payload_hash.hexdigest(),
        "first_path": first_path,
        "last_path": last_path,
    }


def _inject(
    injector: FaultInjector | None,
    point: str,
    context: dict[str, object],
) -> None:
    if injector is not None:
        injector(point, dict(context))


def create_bundle_from_records(
    records: Iterable[tuple[str, Path]],
    output: Path,
    *,
    fault_injector: FaultInjector | None = None,
    fault_context: dict[str, object] | None = None,
) -> dict[str, object]:
    """Atomically publish one bounded exact-byte bundle.

    ``records`` is consumed once and must contain unique logical relative paths.
    The destination is never replaced if it already exists.
    """
    output = output.resolve()
    if output.exists() or output.is_symlink():
        raise PackError(f"refusing to overwrite existing output: {output}")

    context: dict[str, object] = {"output": str(output)}
    if fault_context:
        context.update(fault_context)
    output.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    temporary = Path(temporary_name)
    entries: list[dict[str, int | str]] = []
    seen: set[str] = set()
    payload_hash = hashlib.sha256()
    bundle_hash = hashlib.sha256(BUNDLE_ID_DOMAIN)
    try:
        with os.fdopen(file_descriptor, "wb") as destination:
            destination.write(HEADER)
            for raw_path, raw_source in records:
                logical_path = _safe_relative_path(raw_path)
                source = Path(raw_source)
                if logical_path in seen:
                    raise PackError(f"duplicate logical path: {logical_path!r}")
                seen.add(logical_path)
                offset = destination.tell()
                size, checksum = _copy_record(
                    logical_path,
                    source,
                    destination,
                    payload_hash,
                    bundle_hash,
                )
                entries.append(
                    {
                        "path": logical_path,
                        "offset": offset,
                        "size": size,
                        "crc32": checksum,
                    }
                )
            if not entries:
                raise PackError("cannot create an empty bundle")

            payload_end = destination.tell()
            index = {
                "schema_version": SCHEMA_VERSION,
                "bundle_id": bundle_hash.hexdigest(),
                "record_count": len(entries),
                "payload_bytes": payload_end - len(HEADER),
                "payload_sha256": payload_hash.hexdigest(),
                "entries": entries,
            }
            context.update(
                bundle_id=index["bundle_id"], record_count=len(entries)
            )
            _inject(fault_injector, "bundle_after_payload", context)
            raw_index = json.dumps(
                index, ensure_ascii=False, separators=(",", ":"), sort_keys=True
            ).encode("utf-8")
            compressed_index = zlib.compress(raw_index, level=9)
            index_offset = destination.tell()
            destination.write(compressed_index)
            destination.write(
                FOOTER.pack(
                    FOOTER_MAGIC,
                    index_offset,
                    len(compressed_index),
                    hashlib.sha256(compressed_index).digest(),
                )
            )
            _inject(fault_injector, "bundle_after_footer", context)
            destination.flush()
            os.fsync(destination.fileno())
            _inject(fault_injector, "bundle_after_fsync", context)
        try:
            os.link(temporary, output)
        except FileExistsError as exc:
            raise PackError(f"refusing to overwrite existing output: {output}") from exc
        temporary.unlink()
        directory_fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        _inject(fault_injector, "bundle_after_publish", context)
    finally:
        if temporary.exists():
            temporary.unlink()

    return {
        "bundle": str(output),
        "bundle_id": index["bundle_id"],
        "record_count": len(entries),
        "payload_bytes": index["payload_bytes"],
        "payload_sha256": index["payload_sha256"],
        "first_path": entries[0]["path"],
        "last_path": entries[-1]["path"],
        "bundle_bytes": output.stat().st_size,
        "raw_index_bytes": len(raw_index),
        "compressed_index_bytes": len(compressed_index),
        "index_compression_ratio": len(compressed_index) / len(raw_index),
    }


def create_bundle_from_raw_records(
    records: Iterable[tuple[str, bytes]],
    output: Path,
    *,
    fault_injector: FaultInjector | None = None,
    fault_context: dict[str, object] | None = None,
) -> dict[str, object]:
    """Atomically publish raw bytes in the canonical DXNP wire format.

    The resulting bundle is byte-identical to :func:`create_bundle_from_records`
    given files containing the same bytes in the same logical order.
    """
    output = output.resolve()
    if output.exists() or output.is_symlink():
        raise PackError(f"refusing to overwrite existing output: {output}")
    context: dict[str, object] = {"output": str(output)}
    if fault_context:
        context.update(fault_context)
    output.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    temporary = Path(temporary_name)
    entries: list[dict[str, int | str]] = []
    seen: set[str] = set()
    payload_hash = hashlib.sha256()
    bundle_hash = hashlib.sha256(BUNDLE_ID_DOMAIN)
    try:
        with os.fdopen(file_descriptor, "wb") as destination:
            destination.write(HEADER)
            for raw_path, payload in records:
                logical_path = _safe_relative_path(raw_path)
                if not isinstance(payload, bytes) or not payload:
                    raise PackError(
                        f"raw record must be non-empty bytes: {logical_path!r}"
                    )
                if logical_path in seen:
                    raise PackError(f"duplicate logical path: {logical_path!r}")
                seen.add(logical_path)
                offset = destination.tell()
                _identity_prefix(bundle_hash, logical_path, len(payload))
                bundle_hash.update(payload)
                payload_hash.update(payload)
                destination.write(payload)
                entries.append(
                    {
                        "path": logical_path,
                        "offset": offset,
                        "size": len(payload),
                        "crc32": zlib.crc32(payload) & 0xFFFFFFFF,
                    }
                )
            if not entries:
                raise PackError("cannot create an empty bundle")
            payload_end = destination.tell()
            index = {
                "schema_version": SCHEMA_VERSION,
                "bundle_id": bundle_hash.hexdigest(),
                "record_count": len(entries),
                "payload_bytes": payload_end - len(HEADER),
                "payload_sha256": payload_hash.hexdigest(),
                "entries": entries,
            }
            context.update(bundle_id=index["bundle_id"], record_count=len(entries))
            _inject(fault_injector, "bundle_after_payload", context)
            raw_index = json.dumps(
                index, ensure_ascii=False, separators=(",", ":"), sort_keys=True
            ).encode("utf-8")
            compressed_index = zlib.compress(raw_index, level=9)
            index_offset = destination.tell()
            destination.write(compressed_index)
            destination.write(
                FOOTER.pack(
                    FOOTER_MAGIC,
                    index_offset,
                    len(compressed_index),
                    hashlib.sha256(compressed_index).digest(),
                )
            )
            _inject(fault_injector, "bundle_after_footer", context)
            destination.flush()
            os.fsync(destination.fileno())
            _inject(fault_injector, "bundle_after_fsync", context)
        try:
            os.link(temporary, output)
        except FileExistsError as exc:
            raise PackError(f"refusing to overwrite existing output: {output}") from exc
        temporary.unlink()
        directory_fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        _inject(fault_injector, "bundle_after_publish", context)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "bundle": str(output),
        "bundle_id": index["bundle_id"],
        "record_count": len(entries),
        "payload_bytes": index["payload_bytes"],
        "payload_sha256": index["payload_sha256"],
        "first_path": entries[0]["path"],
        "last_path": entries[-1]["path"],
        "bundle_bytes": output.stat().st_size,
        "raw_index_bytes": len(raw_index),
        "compressed_index_bytes": len(compressed_index),
        "index_compression_ratio": len(compressed_index) / len(raw_index),
    }


def create_bundle(source_root: Path, output: Path, max_records: int | None = None) -> dict:
    """Atomically create one exact-byte bundle and return its compact summary."""
    source_root = source_root.resolve()
    if not source_root.is_dir():
        raise PackError(f"source root is not a directory: {source_root}")
    if max_records is not None and max_records < 1:
        raise PackError("max_records must be positive")
    sources = _iter_sources(source_root)
    if max_records is not None:
        sources = islice(sources, max_records)
    try:
        return create_bundle_from_records(sources, output)
    except PackError as exc:
        if "empty bundle" in str(exc):
            raise PackError(f"no .npy records found below {source_root}") from exc
        raise


class PackReader:
    """Read exact record bytes by logical path using process-safe ``pread``."""

    def __init__(self, bundle: Path, use_mmap: bool = False):
        self.path = bundle.resolve()
        self._fd = os.open(self.path, os.O_RDONLY)
        self._size = os.fstat(self._fd).st_size
        self._mmap: mmap.mmap | None = None
        try:
            self.index, self._entries = self._read_index()
            if use_mmap:
                self._mmap = mmap.mmap(self._fd, length=0, access=mmap.ACCESS_READ)
        except BaseException:
            os.close(self._fd)
            self._fd = -1
            raise

    def close(self) -> None:
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> "PackReader":
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    def _pread_exact(self, size: int, offset: int) -> bytes:
        blocks: list[bytes] = []
        remaining = size
        position = offset
        while remaining:
            block = os.pread(self._fd, remaining, position)
            if not block:
                raise PackError(
                    f"short read in {self.path}: offset={offset} size={size}"
                )
            blocks.append(block)
            position += len(block)
            remaining -= len(block)
        return b"".join(blocks)

    def _read_index(self) -> tuple[dict, dict[str, dict]]:
        minimum_size = len(HEADER) + FOOTER.size
        if self._size < minimum_size:
            raise PackError(f"bundle is too small: {self.path}")
        if self._pread_exact(len(HEADER), 0) != HEADER:
            raise PackError(f"invalid bundle header: {self.path}")
        footer_bytes = self._pread_exact(FOOTER.size, self._size - FOOTER.size)
        magic, index_offset, index_size, index_digest = FOOTER.unpack(footer_bytes)
        if magic != FOOTER_MAGIC:
            raise PackError(f"invalid bundle footer: {self.path}")
        if (
            index_offset < len(HEADER)
            or index_size < 1
            or index_offset + index_size + FOOTER.size != self._size
        ):
            raise PackError(f"invalid index bounds: {self.path}")
        compressed = self._pread_exact(index_size, index_offset)
        if hashlib.sha256(compressed).digest() != index_digest:
            raise PackError(f"index SHA256 mismatch: {self.path}")
        try:
            index = json.loads(zlib.decompress(compressed))
        except (ValueError, zlib.error) as exc:
            raise PackError(f"cannot decode bundle index: {self.path}") from exc
        if index.get("schema_version") != SCHEMA_VERSION:
            raise PackError(f"unsupported schema version in {self.path}")
        entries_list = index.get("entries")
        if not isinstance(entries_list, list) or not entries_list:
            raise PackError(f"bundle index has no entries: {self.path}")
        if index.get("record_count") != len(entries_list):
            raise PackError(f"record count mismatch: {self.path}")
        payload_bytes = index.get("payload_bytes")
        payload_sha256 = index.get("payload_sha256")
        if payload_bytes != index_offset - len(HEADER):
            raise PackError(f"payload byte count/index bounds mismatch: {self.path}")
        if (
            not isinstance(payload_sha256, str)
            or len(payload_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in payload_sha256
            )
        ):
            raise PackError(f"invalid payload SHA256: {self.path}")
        bundle_id = index.get("bundle_id")
        if bundle_id is not None and (
            not isinstance(bundle_id, str)
            or len(bundle_id) != 64
            or any(character not in "0123456789abcdef" for character in bundle_id)
        ):
            raise PackError(f"invalid bundle id: {self.path}")

        entries: dict[str, dict] = {}
        previous_end = len(HEADER)
        for entry in entries_list:
            if not isinstance(entry, dict):
                raise PackError(f"invalid entry in {self.path}")
            logical_path = _safe_relative_path(entry.get("path", ""))
            offset = entry.get("offset")
            size = entry.get("size")
            checksum = entry.get("crc32")
            if (
                not isinstance(offset, int)
                or not isinstance(size, int)
                or not isinstance(checksum, int)
                or checksum < 0
                or checksum > 0xFFFFFFFF
                or size < 1
                or offset != previous_end
                or offset + size > index_offset
            ):
                raise PackError(f"invalid entry bounds for {logical_path!r}")
            if logical_path in entries:
                raise PackError(f"duplicate logical path: {logical_path!r}")
            entries[logical_path] = entry
            previous_end = offset + size
        if previous_end != index_offset:
            raise PackError(f"unindexed payload bytes in {self.path}")
        return index, entries

    def paths(self) -> tuple[str, ...]:
        return tuple(self._entries)

    def summary(self) -> dict[str, object]:
        paths = self.paths()
        return {
            "bundle": str(self.path),
            "bundle_id": self.index.get("bundle_id"),
            "record_count": len(paths),
            "payload_bytes": self.index["payload_bytes"],
            "payload_sha256": self.index["payload_sha256"],
            "first_path": paths[0],
            "last_path": paths[-1],
            "bundle_bytes": self._size,
        }

    def read_raw(self, logical_path: str, verify_crc: bool = True) -> bytes:
        logical_path = _safe_relative_path(logical_path)
        try:
            entry = self._entries[logical_path]
        except KeyError as exc:
            raise KeyError(logical_path) from exc
        if self._mmap is None:
            payload = self._pread_exact(entry["size"], entry["offset"])
        else:
            payload = self._mmap[entry["offset"] : entry["offset"] + entry["size"]]
        if verify_crc and zlib.crc32(payload) & 0xFFFFFFFF != entry["crc32"]:
            raise PackError(f"record CRC32 mismatch: {logical_path}")
        return payload

    def load(self, logical_path: str):
        return np.load(io.BytesIO(self.read_raw(logical_path)), allow_pickle=True)

    def load_dict(self, logical_path: str) -> dict:
        value = self.load(logical_path)
        try:
            result = value.item()
        finally:
            if hasattr(value, "close"):
                value.close()
        if not isinstance(result, dict):
            raise PackError(f"record is not a dictionary: {logical_path}")
        return result

    def verify(self, source_root: Path | None = None, decode: bool = False) -> dict:
        started = time.perf_counter()
        payload_hash = hashlib.sha256()
        bundle_hash = hashlib.sha256(BUNDLE_ID_DOMAIN)
        source_root = source_root.resolve() if source_root is not None else None
        total_bytes = 0
        for logical_path in self.paths():
            payload = self.read_raw(logical_path, verify_crc=True)
            _identity_prefix(bundle_hash, logical_path, len(payload))
            bundle_hash.update(payload)
            payload_hash.update(payload)
            total_bytes += len(payload)
            if source_root is not None:
                source = source_root / logical_path
                if not source.is_file() or source.read_bytes() != payload:
                    raise PackError(f"source byte mismatch: {logical_path}")
            if decode:
                self.load_dict(logical_path)
        if payload_hash.hexdigest() != self.index.get("payload_sha256"):
            raise PackError(f"payload SHA256 mismatch: {self.path}")
        if total_bytes != self.index.get("payload_bytes"):
            raise PackError(f"payload byte count mismatch: {self.path}")
        expected_bundle_id = self.index.get("bundle_id")
        if expected_bundle_id is not None and bundle_hash.hexdigest() != expected_bundle_id:
            raise PackError(f"bundle identity mismatch: {self.path}")
        return {
            "bundle": str(self.path),
            "bundle_id": expected_bundle_id,
            "record_count": len(self._entries),
            "payload_bytes": total_bytes,
            "source_byte_equal": source_root is not None,
            "decoded": decode,
            "elapsed_seconds": time.perf_counter() - started,
        }


def _print_json(value: dict) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    pack_parser = subparsers.add_parser("pack", help="atomically create one bundle")
    pack_parser.add_argument("--source-root", required=True, type=Path)
    pack_parser.add_argument("--output", required=True, type=Path)
    pack_parser.add_argument("--max-records", type=int)

    inspect_parser = subparsers.add_parser("inspect", help="show bundle metadata")
    inspect_parser.add_argument("--bundle", required=True, type=Path)

    verify_parser = subparsers.add_parser("verify", help="deep-read every record")
    verify_parser.add_argument("--bundle", required=True, type=Path)
    verify_parser.add_argument("--source-root", type=Path)
    verify_parser.add_argument("--decode", action="store_true")

    args = parser.parse_args()
    if args.command == "pack":
        _print_json(create_bundle(args.source_root, args.output, args.max_records))
    elif args.command == "inspect":
        with PackReader(args.bundle) as reader:
            _print_json(
                {
                    "bundle": str(reader.path),
                    "bundle_bytes": reader.path.stat().st_size,
                    "record_count": len(reader.paths()),
                    "payload_bytes": reader.index["payload_bytes"],
                    "payload_sha256": reader.index["payload_sha256"],
                }
            )
    elif args.command == "verify":
        with PackReader(args.bundle) as reader:
            _print_json(reader.verify(args.source_root, args.decode))


if __name__ == "__main__":
    main()
