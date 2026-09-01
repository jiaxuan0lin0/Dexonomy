"""Atomic, resumable result bundles for one packed grasp input bundle.

A committed result represents every record of exactly one immutable input
bundle.  Successful grasps retain their original ``.npy`` bytes; normal filter
failures are represented by a no-output bitmap.  Missing outcomes and worker
errors make commit impossible.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import mmap
import os
import struct
import tempfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np

from dexonomy.util.packed_dataset import (
    PackedBundleReader,
)


RESULT_SCHEMA_VERSION = 1
RESULT_HEADER = b"DEXONOMY-GRASP-RESULT-V1\n"
RESULT_FOOTER_MAGIC = b"DXGRIDX1"
RESULT_FOOTER = struct.Struct("<8sQQ32s")
RESULT_ID_DOMAIN = b"DEXONOMY-GRASP-RESULT-ID-V1\0"
COPY_BLOCK_BYTES = 1024 * 1024
FaultInjector = Callable[[str, dict[str, object]], None]


class GraspResultError(RuntimeError):
    """A result is incomplete, corrupt, mismatched, or would overwrite data."""


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise GraspResultError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


@dataclass(frozen=True)
class GraspResultRef:
    result_bundle_path: str
    result_bundle_id: str
    logical_path: str
    input_index: int
    output_index: int


def _safe_relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "." in path.parts:
        raise GraspResultError(f"unsafe logical path: {value!r}")
    normalized = path.as_posix()
    if normalized != value or normalized.startswith("/"):
        raise GraspResultError(f"non-canonical logical path: {value!r}")
    return normalized


def _hex_digest(value, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise GraspResultError(f"invalid {label}: {value!r}")
    return value


def _inject(
    injector: FaultInjector | None,
    point: str,
    context: dict[str, object],
) -> None:
    if injector is not None:
        injector(point, dict(context))


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_no_replace(temporary: Path, output: Path) -> None:
    try:
        os.link(temporary, output)
    except FileExistsError as exc:
        raise GraspResultError(f"refusing to overwrite result: {output}") from exc
    temporary.unlink()
    _fsync_directory(output.parent)


def _bitmap(flags: list[bool]) -> bytes:
    payload = bytearray((len(flags) + 7) // 8)
    for index, flag in enumerate(flags):
        if flag:
            payload[index // 8] |= 1 << (index % 8)
    return bytes(payload)


def _bitmap_text(payload: bytes) -> str:
    return base64.b64encode(payload).decode("ascii")


def _decode_bitmap(value, count: int, label: str) -> bytes:
    if not isinstance(value, str):
        raise GraspResultError(f"{label} bitmap must be base64 text")
    try:
        payload = base64.b64decode(value, validate=True)
    except (ValueError, TypeError) as exc:
        raise GraspResultError(f"cannot decode {label} bitmap") from exc
    expected_bytes = (count + 7) // 8
    if len(payload) != expected_bytes:
        raise GraspResultError(f"{label} bitmap size mismatch")
    if count % 8 and payload and payload[-1] >> (count % 8):
        raise GraspResultError(f"{label} bitmap has nonzero padding bits")
    return payload


def _bit(payload: bytes, index: int) -> bool:
    return bool(payload[index // 8] & (1 << (index % 8)))


def _popcount(payload: bytes) -> int:
    return sum(byte.bit_count() for byte in payload)


def serialize_npy_dict(data: dict) -> bytes:
    if not isinstance(data, dict):
        raise GraspResultError("successful grasp output must be a dict")
    stream = io.BytesIO()
    np.save(stream, data)
    return stream.getvalue()


def _validate_npy_dict(payload: bytes, logical_path: str) -> None:
    if not isinstance(payload, bytes) or not payload:
        raise GraspResultError(f"empty/non-byte grasp output: {logical_path}")
    try:
        value = np.load(io.BytesIO(payload), allow_pickle=True).item()
    except Exception as exc:
        raise GraspResultError(f"invalid grasp .npy bytes: {logical_path}") from exc
    if not isinstance(value, dict):
        raise GraspResultError(f"grasp output is not a dict: {logical_path}")


def _identity_prefix(
    digest,
    input_bundle_id: str,
    input_payload_sha256: str,
    input_record_count: int,
    processed_bitmap: bytes,
    output_bitmap: bytes,
    no_output_bitmap: bytes,
) -> None:
    digest.update(RESULT_ID_DOMAIN)
    digest.update(bytes.fromhex(input_bundle_id))
    digest.update(bytes.fromhex(input_payload_sha256))
    digest.update(struct.pack("<Q", input_record_count))
    for bitmap in (processed_bitmap, output_bitmap, no_output_bitmap):
        digest.update(struct.pack("<I", len(bitmap)))
        digest.update(bitmap)


def _identity_record(
    digest,
    input_index: int,
    logical_path: str,
    payload: bytes,
) -> None:
    encoded_path = logical_path.encode("utf-8")
    digest.update(struct.pack("<QI", input_index, len(encoded_path)))
    digest.update(encoded_path)
    digest.update(struct.pack("<Q", len(payload)))
    digest.update(payload)


class GraspResultBuilder:
    """Collect one strict outcome per input record, then atomically commit."""

    def __init__(self, input_bundle: Path, output: Path):
        self.input_bundle = input_bundle.expanduser().resolve()
        self.output = output.expanduser().resolve()
        with PackedBundleReader(self.input_bundle) as reader:
            self.input_bundle_id = _hex_digest(
                reader.index.get("bundle_id"), "input bundle id"
            )
            self.input_payload_sha256 = _hex_digest(
                reader.index.get("payload_sha256"), "input payload SHA256"
            )
            self.input_paths = reader.paths()
        self._path_to_index = {
            logical_path: index for index, logical_path in enumerate(self.input_paths)
        }
        if len(self._path_to_index) != len(self.input_paths):
            raise GraspResultError("input bundle contains duplicate logical paths")
        self._outcomes: list[tuple[str, bytes | None] | None] = [
            None
        ] * len(self.input_paths)
        self._errors: dict[int, str] = {}

    def _index(self, logical_path: str) -> int:
        logical_path = _safe_relative_path(logical_path)
        try:
            return self._path_to_index[logical_path]
        except KeyError as exc:
            raise GraspResultError(
                f"outcome path is not in input bundle: {logical_path}"
            ) from exc

    def _claim(self, logical_path: str) -> int:
        index = self._index(logical_path)
        if self._outcomes[index] is not None or index in self._errors:
            raise GraspResultError(f"duplicate outcome: {logical_path}")
        return index

    def add_success(self, logical_path: str, output: bytes | dict) -> None:
        index = self._claim(logical_path)
        payload = serialize_npy_dict(output) if isinstance(output, dict) else bytes(output)
        _validate_npy_dict(payload, logical_path)
        self._outcomes[index] = ("success", payload)

    def add_no_output(self, logical_path: str) -> None:
        index = self._claim(logical_path)
        self._outcomes[index] = ("no_output", None)

    def add_error(self, logical_path: str, error: BaseException | str) -> None:
        index = self._claim(logical_path)
        self._errors[index] = f"{type(error).__name__}: {error}"
        raise GraspResultError(
            f"strict grasp processing error at {logical_path}: {self._errors[index]}"
        )

    def _validate_complete(self) -> None:
        if self._errors:
            raise GraspResultError("cannot commit a result bundle containing errors")
        missing = [
            self.input_paths[index]
            for index, outcome in enumerate(self._outcomes)
            if outcome is None
        ]
        if missing:
            preview = ", ".join(missing[:3])
            raise GraspResultError(
                f"cannot commit result bundle with {len(missing)} missing outcomes: {preview}"
            )

    def commit(
        self,
        *,
        fault_injector: FaultInjector | None = None,
    ) -> dict[str, object]:
        self._validate_complete()
        if self.output.exists() or self.output.is_symlink():
            raise GraspResultError(f"refusing to overwrite result: {self.output}")
        success_flags = [outcome[0] == "success" for outcome in self._outcomes]
        no_output_flags = [not flag for flag in success_flags]
        processed = _bitmap([True] * len(self._outcomes))
        output_bitmap = _bitmap(success_flags)
        no_output_bitmap = _bitmap(no_output_flags)
        context = {
            "output": str(self.output),
            "input_bundle_id": self.input_bundle_id,
            "input_record_count": len(self.input_paths),
        }

        self.output.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{self.output.name}.", suffix=".tmp", dir=self.output.parent
        )
        temporary = Path(temporary_name)
        entries = []
        payload_hash = hashlib.sha256()
        result_hash = hashlib.sha256()
        _identity_prefix(
            result_hash,
            self.input_bundle_id,
            self.input_payload_sha256,
            len(self.input_paths),
            processed,
            output_bitmap,
            no_output_bitmap,
        )
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(RESULT_HEADER)
                output_index = 0
                for input_index, outcome in enumerate(self._outcomes):
                    assert outcome is not None
                    if outcome[0] != "success":
                        continue
                    payload = outcome[1]
                    assert payload is not None
                    logical_path = self.input_paths[input_index]
                    offset = stream.tell()
                    stream.write(payload)
                    payload_hash.update(payload)
                    _identity_record(result_hash, input_index, logical_path, payload)
                    entries.append(
                        {
                            "output_index": output_index,
                            "input_index": input_index,
                            "path": logical_path,
                            "offset": offset,
                            "size": len(payload),
                            "crc32": zlib.crc32(payload) & 0xFFFFFFFF,
                        }
                    )
                    output_index += 1
                index = {
                    "schema_version": RESULT_SCHEMA_VERSION,
                    "result_bundle_id": result_hash.hexdigest(),
                    "input_bundle_id": self.input_bundle_id,
                    "input_payload_sha256": self.input_payload_sha256,
                    "input_record_count": len(self.input_paths),
                    "payload_bytes": stream.tell() - len(RESULT_HEADER),
                    "payload_sha256": payload_hash.hexdigest(),
                    "processed_bitmap": _bitmap_text(processed),
                    "output_bitmap": _bitmap_text(output_bitmap),
                    "no_output_bitmap": _bitmap_text(no_output_bitmap),
                    "status_counts": {
                        "processed": len(self.input_paths),
                        "output": len(entries),
                        "no_output": len(self.input_paths) - len(entries),
                        "error": 0,
                    },
                    "entries": entries,
                }
                context["result_bundle_id"] = index["result_bundle_id"]
                _inject(fault_injector, "result_after_payload", context)
                raw_index = json.dumps(
                    index,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                ).encode("utf-8")
                compressed = zlib.compress(raw_index, level=9)
                index_offset = stream.tell()
                stream.write(compressed)
                stream.write(
                    RESULT_FOOTER.pack(
                        RESULT_FOOTER_MAGIC,
                        index_offset,
                        len(compressed),
                        hashlib.sha256(compressed).digest(),
                    )
                )
                _inject(fault_injector, "result_after_footer", context)
                stream.flush()
                os.fsync(stream.fileno())
                _inject(fault_injector, "result_after_fsync", context)
            _publish_no_replace(temporary, self.output)
            _inject(fault_injector, "result_after_publish", context)
        finally:
            if temporary.exists():
                temporary.unlink()
        return {
            "result_bundle": str(self.output),
            "result_bundle_id": index["result_bundle_id"],
            "input_bundle_id": self.input_bundle_id,
            "input_record_count": len(self.input_paths),
            "output_count": len(entries),
            "no_output_count": len(self.input_paths) - len(entries),
            "payload_bytes": index["payload_bytes"],
            "payload_sha256": index["payload_sha256"],
            "result_bundle_bytes": self.output.stat().st_size,
            "resumed": False,
        }


class GraspResultBundleReader:
    def __init__(self, path: Path):
        self.path = path.expanduser().resolve()
        try:
            self._fd = os.open(self.path, os.O_RDONLY)
        except OSError as exc:
            raise GraspResultError(f"cannot open result bundle: {self.path}") from exc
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
                raise GraspResultError(
                    f"short result read: {self.path} offset={offset} size={size}"
                )
            blocks.append(block)
            position += len(block)
            remaining -= len(block)
        return b"".join(blocks)

    def _read_index(self) -> tuple[dict, tuple[dict, ...]]:
        if self._size < len(RESULT_HEADER) + RESULT_FOOTER.size:
            raise GraspResultError(f"result bundle is too small: {self.path}")
        if self._pread_exact(len(RESULT_HEADER), 0) != RESULT_HEADER:
            raise GraspResultError(f"invalid result header: {self.path}")
        footer = self._pread_exact(
            RESULT_FOOTER.size, self._size - RESULT_FOOTER.size
        )
        magic, index_offset, index_size, index_digest = RESULT_FOOTER.unpack(footer)
        if magic != RESULT_FOOTER_MAGIC:
            raise GraspResultError(f"invalid result footer: {self.path}")
        if (
            index_offset < len(RESULT_HEADER)
            or index_size < 1
            or index_offset + index_size + RESULT_FOOTER.size != self._size
        ):
            raise GraspResultError(f"invalid result index bounds: {self.path}")
        compressed = self._pread_exact(index_size, index_offset)
        if hashlib.sha256(compressed).digest() != index_digest:
            raise GraspResultError(f"result index SHA256 mismatch: {self.path}")
        try:
            index = json.loads(
                zlib.decompress(compressed),
                object_pairs_hook=_reject_duplicate_keys,
            )
        except (ValueError, zlib.error) as exc:
            raise GraspResultError(f"cannot decode result index: {self.path}") from exc
        if not isinstance(index, dict) or index.get("schema_version") != RESULT_SCHEMA_VERSION:
            raise GraspResultError(f"unsupported result schema: {self.path}")
        result_id = _hex_digest(index.get("result_bundle_id"), "result bundle id")
        _hex_digest(index.get("input_bundle_id"), "input bundle id")
        _hex_digest(index.get("input_payload_sha256"), "input payload SHA256")
        _hex_digest(index.get("payload_sha256"), "result payload SHA256")
        input_count = index.get("input_record_count")
        entries = index.get("entries")
        if not isinstance(input_count, int) or input_count < 1:
            raise GraspResultError("invalid result input record count")
        if not isinstance(entries, list):
            raise GraspResultError("invalid result entries")
        if index.get("payload_bytes") != index_offset - len(RESULT_HEADER):
            raise GraspResultError("result payload byte count mismatch")
        processed = _decode_bitmap(index.get("processed_bitmap"), input_count, "processed")
        output = _decode_bitmap(index.get("output_bitmap"), input_count, "output")
        no_output = _decode_bitmap(
            index.get("no_output_bitmap"), input_count, "no-output"
        )
        for input_index in range(input_count):
            if not _bit(processed, input_index):
                raise GraspResultError(f"unprocessed result index {input_index}")
            if _bit(output, input_index) == _bit(no_output, input_index):
                raise GraspResultError(
                    f"result status is missing/overlapping at input {input_index}"
                )
        counts = index.get("status_counts")
        expected_counts = {
            "processed": input_count,
            "output": _popcount(output),
            "no_output": _popcount(no_output),
            "error": 0,
        }
        if counts != expected_counts or len(entries) != expected_counts["output"]:
            raise GraspResultError("result status counts mismatch")

        previous_end = len(RESULT_HEADER)
        previous_input_index = -1
        paths = set()
        normalized = []
        for output_index, entry in enumerate(entries):
            if not isinstance(entry, dict) or entry.get("output_index") != output_index:
                raise GraspResultError(f"invalid output ordinal {output_index}")
            input_index = entry.get("input_index")
            logical_path = _safe_relative_path(entry.get("path", ""))
            offset = entry.get("offset")
            size = entry.get("size")
            checksum = entry.get("crc32")
            if (
                not isinstance(input_index, int)
                or input_index <= previous_input_index
                or input_index >= input_count
                or not _bit(output, input_index)
                or not isinstance(offset, int)
                or offset != previous_end
                or not isinstance(size, int)
                or size < 1
                or offset + size > index_offset
                or not isinstance(checksum, int)
                or checksum < 0
                or checksum > 0xFFFFFFFF
            ):
                raise GraspResultError(f"invalid result entry: {logical_path}")
            if logical_path in paths:
                raise GraspResultError(f"duplicate result path: {logical_path}")
            paths.add(logical_path)
            normalized.append(entry)
            previous_input_index = input_index
            previous_end = offset + size
        if previous_end != index_offset:
            raise GraspResultError("unindexed result payload bytes")
        if result_id != index["result_bundle_id"]:
            raise AssertionError("unreachable result id normalization failure")
        self.processed_bitmap = processed
        self.output_bitmap = output
        self.no_output_bitmap = no_output
        self._by_path = {entry["path"]: entry for entry in normalized}
        return index, tuple(normalized)

    def summary(self) -> dict[str, object]:
        counts = self.index["status_counts"]
        return {
            "result_bundle": str(self.path),
            "result_bundle_id": self.index["result_bundle_id"],
            "input_bundle_id": self.index["input_bundle_id"],
            "input_record_count": self.index["input_record_count"],
            "output_count": counts["output"],
            "no_output_count": counts["no_output"],
            "payload_bytes": self.index["payload_bytes"],
            "payload_sha256": self.index["payload_sha256"],
            "result_bundle_bytes": self._size,
        }

    def refs(self) -> tuple[GraspResultRef, ...]:
        return tuple(
            GraspResultRef(
                result_bundle_path=str(self.path),
                result_bundle_id=self.index["result_bundle_id"],
                logical_path=entry["path"],
                input_index=entry["input_index"],
                output_index=entry["output_index"],
            )
            for entry in self._entries
        )

    def _entry(self, ref_or_path: GraspResultRef | str) -> dict:
        if isinstance(ref_or_path, GraspResultRef):
            if (
                Path(ref_or_path.result_bundle_path).resolve() != self.path
                or ref_or_path.result_bundle_id != self.index["result_bundle_id"]
            ):
                raise GraspResultError("result reference targets another bundle")
            try:
                entry = self._entries[ref_or_path.output_index]
            except IndexError as exc:
                raise GraspResultError("result output index is out of range") from exc
            if (
                entry["path"] != ref_or_path.logical_path
                or entry["input_index"] != ref_or_path.input_index
            ):
                raise GraspResultError("result reference metadata mismatch")
            return entry
        logical_path = _safe_relative_path(ref_or_path)
        try:
            return self._by_path[logical_path]
        except KeyError as exc:
            raise GraspResultError(
                f"result path not found uniquely: {logical_path}"
            ) from exc

    def read_raw(self, ref_or_path: GraspResultRef | str) -> bytes:
        if self.closed or self._mmap is None:
            raise GraspResultError("result reader is closed")
        entry = self._entry(ref_or_path)
        payload = self._mmap[entry["offset"] : entry["offset"] + entry["size"]]
        if zlib.crc32(payload) & 0xFFFFFFFF != entry["crc32"]:
            raise GraspResultError(f"result CRC32 mismatch: {entry['path']}")
        return payload

    def load_dict(self, ref_or_path: GraspResultRef | str) -> dict:
        entry = self._entry(ref_or_path)
        payload = self.read_raw(ref_or_path)
        try:
            result = np.load(io.BytesIO(payload), allow_pickle=True).item()
        except Exception as exc:
            raise GraspResultError(f"cannot decode result: {entry['path']}") from exc
        if not isinstance(result, dict):
            raise GraspResultError(f"result is not a dict: {entry['path']}")
        return result

    def validate_against_input(self, input_bundle: Path) -> None:
        with PackedBundleReader(input_bundle) as input_reader:
            if input_reader.index["bundle_id"] != self.index["input_bundle_id"]:
                raise GraspResultError("result/input bundle ID mismatch")
            if (
                input_reader.index["payload_sha256"]
                != self.index["input_payload_sha256"]
            ):
                raise GraspResultError("result/input payload SHA256 mismatch")
            paths = input_reader.paths()
            if len(paths) != self.index["input_record_count"]:
                raise GraspResultError("result/input record count mismatch")
            for entry in self._entries:
                if paths[entry["input_index"]] != entry["path"]:
                    raise GraspResultError("result logical path/input index mismatch")

    def verify(self, input_bundle: Path | None = None, decode: bool = False) -> dict:
        payload_hash = hashlib.sha256()
        result_hash = hashlib.sha256()
        _identity_prefix(
            result_hash,
            self.index["input_bundle_id"],
            self.index["input_payload_sha256"],
            self.index["input_record_count"],
            self.processed_bitmap,
            self.output_bitmap,
            self.no_output_bitmap,
        )
        total = 0
        for entry in self._entries:
            payload = self.read_raw(entry["path"])
            payload_hash.update(payload)
            _identity_record(
                result_hash,
                entry["input_index"],
                entry["path"],
                payload,
            )
            total += len(payload)
            if decode:
                self.load_dict(entry["path"])
        if payload_hash.hexdigest() != self.index["payload_sha256"]:
            raise GraspResultError("result payload SHA256 mismatch")
        if total != self.index["payload_bytes"]:
            raise GraspResultError("result payload byte total mismatch")
        if result_hash.hexdigest() != self.index["result_bundle_id"]:
            raise GraspResultError("result bundle identity mismatch")
        if input_bundle is not None:
            self.validate_against_input(input_bundle)
        return self.summary()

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


def process_input_bundle(
    input_bundle: Path,
    result_bundle: Path,
    processor: Callable[[str, dict], bytes | dict | None],
    *,
    resume: bool = False,
    fault_injector: FaultInjector | None = None,
) -> dict[str, object]:
    """Process a whole input chunk; any exception leaves no new commit."""
    input_bundle = input_bundle.expanduser().resolve()
    result_bundle = result_bundle.expanduser().resolve()
    if result_bundle.exists() or result_bundle.is_symlink():
        if not resume or result_bundle.is_symlink() or not result_bundle.is_file():
            raise GraspResultError(f"refusing to overwrite result: {result_bundle}")
        with GraspResultBundleReader(result_bundle) as reader:
            summary = reader.verify(input_bundle=input_bundle, decode=False)
        return dict(summary, resumed=True)

    builder = GraspResultBuilder(input_bundle, result_bundle)
    with PackedBundleReader(input_bundle) as reader:
        if reader.paths() != builder.input_paths:
            raise GraspResultError("input bundle changed between validation and processing")
        for logical_path in builder.input_paths:
            try:
                outcome = processor(logical_path, reader.load_dict(logical_path))
            except BaseException:
                # No temporary or final result exists until every record has a
                # strict outcome, so propagation is the transaction abort.
                raise
            if outcome is None:
                builder.add_no_output(logical_path)
            elif isinstance(outcome, (bytes, bytearray, memoryview, dict)):
                builder.add_success(logical_path, outcome)
            else:
                raise GraspResultError(
                    f"processor returned unsupported outcome for {logical_path}: "
                    f"{type(outcome).__name__}"
                )
    return builder.commit(fault_injector=fault_injector)


def _atomic_materialize(payload: bytes, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        _publish_no_replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()


def materialize_successes(
    result_bundle: Path,
    destination_root: Path,
    *,
    resume: bool = False,
) -> dict[str, object]:
    destination_root = destination_root.expanduser().resolve()
    written = existing = 0
    with GraspResultBundleReader(result_bundle) as reader:
        for ref in reader.refs():
            relative = Path(*PurePosixPath(_safe_relative_path(ref.logical_path)).parts)
            output = destination_root / relative
            payload = reader.read_raw(ref)
            if output.exists() or output.is_symlink():
                if (
                    not resume
                    or output.is_symlink()
                    or not output.is_file()
                    or output.read_bytes() != payload
                ):
                    raise GraspResultError(
                        f"materialized output exists and differs/refuses overwrite: {output}"
                    )
                existing += 1
                continue
            _atomic_materialize(payload, output)
            written += 1
        summary = reader.summary()
    return {
        "result_bundle_id": summary["result_bundle_id"],
        "output_count": summary["output_count"],
        "written": written,
        "existing": existing,
        "destination_root": str(destination_root),
    }
