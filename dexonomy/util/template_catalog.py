"""Read-only adapter for an append-only exact-byte template catalog.

Each catalog node describes only the bundles published by one epoch and pins
the preceding node by identity.  Bundle payloads are immutable; opening a
catalog validates bundle indexes and identities without re-hashing historical
payloads.  Individual records are CRC-checked by :class:`PackedBundleReader`
when they are read.

The catalog contains evolved templates only.  A caller that keeps the original
template at ``bank[0]`` should map catalog ``global_id == 0`` to ``bank[1]``.
"""

from __future__ import annotations

import bisect
import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterator

from dexonomy.util.packed_dataset import PackedBundleReader, PackedInputError


CATALOG_SCHEMA_VERSION = 1
CATALOG_KIND = "dexonomy_append_only_template_catalog"
DEFAULT_BUNDLE_RECORDS = 8192
MAX_BUNDLE_RECORDS = 8192

_CATALOG_KEYS = {
    "schema_version",
    "kind",
    "epoch",
    "chunk_records",
    "previous_catalog",
    "previous_catalog_id",
    "bundle_count",
    "delta_record_count",
    "total_record_count",
    "bundles",
    "catalog_id",
}
_BUNDLE_KEYS = {
    "ordinal",
    "path",
    "bundle_id",
    "record_count",
    "payload_bytes",
    "payload_sha256",
    "bundle_bytes",
    "first_path",
    "last_path",
    "first_global_id",
    "last_global_id",
}


class TemplateCatalogError(RuntimeError):
    """The catalog chain or one of its immutable bundles is invalid."""


@dataclass(frozen=True)
class TemplateRef:
    """Stable pointer to one evolved template in the cumulative catalog."""

    global_id: int
    epoch: int
    bundle_id: str
    bundle_path: str
    logical_path: str


@dataclass(frozen=True)
class _BundleDescriptor:
    epoch: int
    bundle_id: str
    bundle_path: str
    first_global_id: int
    last_global_id: int
    paths: tuple[str, ...]
    manifest_entry: dict


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise TemplateCatalogError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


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


def _catalog_identity(value: dict) -> str:
    payload = dict(value)
    payload.pop("catalog_id", None)
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _hex_digest(value, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise TemplateCatalogError(f"invalid {label}: {value!r}")
    return value


def _nonnegative_integer(value, label: str) -> int:
    if type(value) is not int or value < 0:
        raise TemplateCatalogError(f"{label} must be a non-negative integer")
    return value


def _positive_integer(value, label: str) -> int:
    if type(value) is not int or value < 1:
        raise TemplateCatalogError(f"{label} must be a positive integer")
    return value


def validate_logical_path(value: str, *, label: str = "logical path") -> str:
    """Return a canonical safe POSIX relative path or raise."""

    if not isinstance(value, str) or not value or "\\" in value:
        raise TemplateCatalogError(f"unsafe {label}: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or "." in path.parts or ".." in path.parts:
        raise TemplateCatalogError(f"unsafe {label}: {value!r}")
    normalized = path.as_posix()
    if normalized != value or normalized.startswith("/"):
        raise TemplateCatalogError(f"non-canonical {label}: {value!r}")
    return normalized


def _read_catalog(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise TemplateCatalogError(f"catalog is not a regular file: {path}")
    try:
        raw = path.read_text(encoding="utf-8")
        value = json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
    except TemplateCatalogError:
        raise
    except (OSError, UnicodeError, ValueError) as exc:
        raise TemplateCatalogError(f"cannot read catalog: {path}") from exc
    if not isinstance(value, dict):
        raise TemplateCatalogError(f"catalog root must be an object: {path}")
    return value


def _validate_catalog_node(value: dict, path: Path) -> dict:
    if set(value) != _CATALOG_KEYS:
        missing = sorted(_CATALOG_KEYS - set(value))
        extra = sorted(set(value) - _CATALOG_KEYS)
        raise TemplateCatalogError(
            f"invalid catalog fields at {path}: missing={missing}, extra={extra}"
        )
    if value["schema_version"] != CATALOG_SCHEMA_VERSION:
        raise TemplateCatalogError(f"unsupported catalog schema: {path}")
    if value["kind"] != CATALOG_KIND:
        raise TemplateCatalogError(f"not a template catalog: {path}")
    epoch = _nonnegative_integer(value["epoch"], "catalog epoch")
    chunk_records = _positive_integer(value["chunk_records"], "chunk_records")
    if chunk_records > MAX_BUNDLE_RECORDS:
        raise TemplateCatalogError(
            f"chunk_records exceeds {MAX_BUNDLE_RECORDS}: {path}"
        )

    previous_path = value["previous_catalog"]
    previous_id = value["previous_catalog_id"]
    if epoch == 0:
        if previous_path is not None or previous_id is not None:
            raise TemplateCatalogError("epoch 0 must not have a previous catalog")
    else:
        expected = f"catalogs/epoch-{epoch - 1:06d}.json"
        if previous_path != expected:
            raise TemplateCatalogError(
                f"catalog {epoch} must reference {expected!r}"
            )
        _hex_digest(previous_id, "previous catalog id")

    bundles = value["bundles"]
    if not isinstance(bundles, list):
        raise TemplateCatalogError(f"catalog bundles must be a list: {path}")
    bundle_count = _nonnegative_integer(value["bundle_count"], "bundle_count")
    if bundle_count != len(bundles):
        raise TemplateCatalogError(f"catalog bundle count mismatch: {path}")
    delta_count = _nonnegative_integer(
        value["delta_record_count"], "delta_record_count"
    )
    _nonnegative_integer(value["total_record_count"], "total_record_count")

    counted = 0
    for ordinal, entry in enumerate(bundles):
        if not isinstance(entry, dict) or set(entry) != _BUNDLE_KEYS:
            raise TemplateCatalogError(
                f"invalid bundle fields at epoch {epoch}, ordinal {ordinal}"
            )
        if entry["ordinal"] != ordinal:
            raise TemplateCatalogError(
                f"invalid bundle ordinal at epoch {epoch}: {entry['ordinal']!r}"
            )
        expected_path = (
            f"bundles/epoch-{epoch:06d}/bundle-{ordinal:06d}.dxnp"
        )
        if validate_logical_path(entry["path"], label="bundle path") != expected_path:
            raise TemplateCatalogError(
                f"invalid bundle path at epoch {epoch}, ordinal {ordinal}"
            )
        _hex_digest(entry["bundle_id"], "bundle id")
        _hex_digest(entry["payload_sha256"], "payload SHA256")
        count = _positive_integer(entry["record_count"], "bundle record_count")
        if count > chunk_records:
            raise TemplateCatalogError(
                f"bundle {ordinal} exceeds catalog chunk_records"
            )
        if ordinal < len(bundles) - 1 and count != chunk_records:
            raise TemplateCatalogError(
                f"non-final bundle {ordinal} is not a full chunk"
            )
        _positive_integer(entry["payload_bytes"], "bundle payload_bytes")
        _positive_integer(entry["bundle_bytes"], "bundle bytes")
        validate_logical_path(entry["first_path"], label="first logical path")
        validate_logical_path(entry["last_path"], label="last logical path")
        first_id = _nonnegative_integer(
            entry["first_global_id"], "first_global_id"
        )
        last_id = _nonnegative_integer(entry["last_global_id"], "last_global_id")
        if last_id - first_id + 1 != count:
            raise TemplateCatalogError(
                f"bundle global-ID span mismatch at epoch {epoch}, ordinal {ordinal}"
            )
        counted += count
    if counted != delta_count:
        raise TemplateCatalogError(f"catalog delta count mismatch: {path}")

    catalog_id = _hex_digest(value["catalog_id"], "catalog id")
    if catalog_id != _catalog_identity(value):
        raise TemplateCatalogError(f"catalog identity mismatch: {path}")
    return value


def _safe_catalog_target(root: Path, relative: str) -> Path:
    relative = validate_logical_path(relative, label="catalog path")
    target = root / PurePosixPath(relative)
    resolved = target.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise TemplateCatalogError(f"catalog path escapes root: {relative!r}") from exc
    if target.is_symlink() or not target.is_file():
        raise TemplateCatalogError(f"catalog is missing or not regular: {target}")
    return resolved


def _safe_bundle_target(root: Path, relative: str) -> Path:
    relative = validate_logical_path(relative, label="bundle path")
    target = root / PurePosixPath(relative)
    resolved = target.resolve()
    bundle_root = (root / "bundles").resolve()
    try:
        resolved.relative_to(bundle_root)
    except ValueError as exc:
        raise TemplateCatalogError(f"bundle path escapes bundle root: {relative!r}") from exc
    if target.is_symlink() or not target.is_file():
        raise TemplateCatalogError(f"bundle is missing or not regular: {target}")
    return resolved


class TemplateCatalogReader:
    """Validate and randomly read one cumulative append-only catalog chain."""

    def __init__(self, catalog_path: Path, *, reader_cache_size: int = 8):
        if type(reader_cache_size) is not int or reader_cache_size < 1:
            raise TemplateCatalogError("reader_cache_size must be positive")
        requested = Path(catalog_path).expanduser()
        if requested.is_symlink() or not requested.is_file():
            raise TemplateCatalogError(
                f"catalog is not a regular file: {requested}"
            )
        self.catalog_path = requested.resolve()
        if self.catalog_path.parent.name != "catalogs":
            raise TemplateCatalogError(
                "catalog must be stored below a catalogs directory"
            )
        self.root = self.catalog_path.parent.parent.resolve()
        self._reader_cache_size = reader_cache_size
        self._readers: OrderedDict[str, PackedBundleReader] = OrderedDict()
        self.closed = False
        self._nodes = self._load_chain()
        self.epoch = self._nodes[-1][1]["epoch"]
        self.catalog_id = self._nodes[-1][1]["catalog_id"]
        self.record_count = self._nodes[-1][1]["total_record_count"]
        self._bundles = self._validate_bundles()
        self._bundle_first_ids = tuple(
            descriptor.first_global_id for descriptor in self._bundles
        )

    def _load_chain(self) -> tuple[tuple[Path, dict], ...]:
        current = self.catalog_path
        backwards: list[tuple[Path, dict]] = []
        visited: set[Path] = set()
        while True:
            if current in visited:
                raise TemplateCatalogError(f"catalog chain cycle at {current}")
            visited.add(current)
            value = _validate_catalog_node(_read_catalog(current), current)
            epoch = value["epoch"]
            expected = self.root / "catalogs" / f"epoch-{epoch:06d}.json"
            if current != expected.resolve():
                raise TemplateCatalogError(
                    f"catalog filename does not match epoch {epoch}: {current}"
                )
            backwards.append((current, value))
            if epoch == 0:
                break
            current = _safe_catalog_target(self.root, value["previous_catalog"])

        nodes = tuple(reversed(backwards))
        running_total = 0
        next_global_id = 0
        previous_value = None
        for position, (_path, value) in enumerate(nodes):
            if value["epoch"] != position:
                raise TemplateCatalogError(
                    f"catalog chain skips epoch {position}"
                )
            if previous_value is not None:
                if value["previous_catalog_id"] != previous_value["catalog_id"]:
                    raise TemplateCatalogError(
                        f"previous catalog identity mismatch at epoch {position}"
                    )
            running_total += value["delta_record_count"]
            if value["total_record_count"] != running_total:
                raise TemplateCatalogError(
                    f"cumulative record count mismatch at epoch {position}"
                )
            for entry in value["bundles"]:
                if entry["first_global_id"] != next_global_id:
                    raise TemplateCatalogError(
                        f"non-contiguous global ID at epoch {position}"
                    )
                next_global_id = entry["last_global_id"] + 1
            previous_value = value
        if next_global_id != running_total:
            raise TemplateCatalogError("catalog global-ID total mismatch")
        return nodes

    @staticmethod
    def _check_bundle_index(
        reader: PackedBundleReader, entry: dict, bundle_path: Path
    ) -> tuple[str, ...]:
        if reader.index["bundle_id"] != entry["bundle_id"]:
            raise TemplateCatalogError(f"bundle ID mismatch: {bundle_path}")
        if reader.index["payload_sha256"] != entry["payload_sha256"]:
            raise TemplateCatalogError(
                f"bundle payload identity mismatch: {bundle_path}"
            )
        if reader.index["payload_bytes"] != entry["payload_bytes"]:
            raise TemplateCatalogError(f"bundle payload size mismatch: {bundle_path}")
        if reader._size != entry["bundle_bytes"]:
            raise TemplateCatalogError(f"bundle file size mismatch: {bundle_path}")
        paths = reader.paths()
        if len(paths) != entry["record_count"]:
            raise TemplateCatalogError(f"bundle record count mismatch: {bundle_path}")
        if paths[0] != entry["first_path"] or paths[-1] != entry["last_path"]:
            raise TemplateCatalogError(f"bundle path bounds mismatch: {bundle_path}")
        return paths

    def _validate_bundles(self) -> tuple[_BundleDescriptor, ...]:
        descriptors: list[_BundleDescriptor] = []
        logical_paths: set[str] = set()
        for _catalog_path, node in self._nodes:
            for entry in node["bundles"]:
                bundle_path = _safe_bundle_target(self.root, entry["path"])
                try:
                    with PackedBundleReader(bundle_path) as reader:
                        paths = self._check_bundle_index(reader, entry, bundle_path)
                except TemplateCatalogError:
                    raise
                except PackedInputError as exc:
                    raise TemplateCatalogError(
                        f"invalid packed bundle: {bundle_path}"
                    ) from exc
                for logical_path in paths:
                    if logical_path in logical_paths:
                        raise TemplateCatalogError(
                            f"duplicate logical path in catalog chain: {logical_path!r}"
                        )
                    logical_paths.add(logical_path)
                descriptors.append(
                    _BundleDescriptor(
                        epoch=node["epoch"],
                        bundle_id=entry["bundle_id"],
                        bundle_path=str(bundle_path),
                        first_global_id=entry["first_global_id"],
                        last_global_id=entry["last_global_id"],
                        paths=paths,
                        manifest_entry=entry,
                    )
                )
        return tuple(descriptors)

    def __len__(self) -> int:
        return self.record_count

    def _require_open(self) -> None:
        if self.closed:
            raise TemplateCatalogError("template catalog reader is closed")

    def get_ref(self, global_id: int) -> TemplateRef:
        """Locate one evolved template by its stable zero-based global ID."""

        self._require_open()
        if type(global_id) is not int or not 0 <= global_id < self.record_count:
            raise TemplateCatalogError(f"global template ID out of range: {global_id!r}")
        bundle_index = bisect.bisect_right(self._bundle_first_ids, global_id) - 1
        descriptor = self._bundles[bundle_index]
        if global_id > descriptor.last_global_id:
            raise TemplateCatalogError(f"global template ID is not mapped: {global_id}")
        logical_path = descriptor.paths[global_id - descriptor.first_global_id]
        return TemplateRef(
            global_id=global_id,
            epoch=descriptor.epoch,
            bundle_id=descriptor.bundle_id,
            bundle_path=descriptor.bundle_path,
            logical_path=logical_path,
        )

    def iter_refs(self, start: int = 0, stop: int | None = None) -> Iterator[TemplateRef]:
        """Iterate stable references in global-ID order without decoding payloads."""

        self._require_open()
        if stop is None:
            stop = self.record_count
        if (
            type(start) is not int
            or type(stop) is not int
            or start < 0
            or stop < start
            or stop > self.record_count
        ):
            raise TemplateCatalogError(
                f"invalid template reference range: start={start!r}, stop={stop!r}"
            )
        for global_id in range(start, stop):
            yield self.get_ref(global_id)

    def iter_logical_paths(self) -> Iterator[str]:
        """Iterate cumulative logical paths without allocating references."""

        self._require_open()
        for descriptor in self._bundles:
            yield from descriptor.paths

    def _canonical_ref(self, value: int | TemplateRef) -> TemplateRef:
        if isinstance(value, TemplateRef):
            canonical = self.get_ref(value.global_id)
            if value != canonical:
                raise TemplateCatalogError(
                    f"template reference does not belong to this catalog: {value!r}"
                )
            return canonical
        return self.get_ref(value)

    def _reader_for(self, reference: TemplateRef) -> PackedBundleReader:
        reader = self._readers.pop(reference.bundle_path, None)
        if reader is None:
            descriptor_index = bisect.bisect_right(
                self._bundle_first_ids, reference.global_id
            ) - 1
            descriptor = self._bundles[descriptor_index]
            try:
                reader = PackedBundleReader(Path(reference.bundle_path))
                self._check_bundle_index(
                    reader, descriptor.manifest_entry, Path(reference.bundle_path)
                )
            except TemplateCatalogError:
                if reader is not None:
                    reader.close()
                raise
            except PackedInputError as exc:
                if reader is not None:
                    reader.close()
                raise TemplateCatalogError(
                    f"invalid packed bundle: {reference.bundle_path}"
                ) from exc
        self._readers[reference.bundle_path] = reader
        while len(self._readers) > self._reader_cache_size:
            _path, evicted = self._readers.popitem(last=False)
            evicted.close()
        return reader

    def read_raw(self, value: int | TemplateRef) -> bytes:
        """Read exact ``.npy`` bytes, checking the record CRC32."""

        self._require_open()
        reference = self._canonical_ref(value)
        try:
            return self._reader_for(reference).read_raw(reference.logical_path)
        except TemplateCatalogError:
            raise
        except PackedInputError as exc:
            raise TemplateCatalogError(
                f"cannot read template global_id={reference.global_id}"
            ) from exc

    def load_dict(self, value: int | TemplateRef) -> dict:
        """Decode one exact-byte ``.npy`` record and require a dict payload."""

        self._require_open()
        reference = self._canonical_ref(value)
        try:
            return self._reader_for(reference).load_dict(reference.logical_path)
        except TemplateCatalogError:
            raise
        except PackedInputError as exc:
            raise TemplateCatalogError(
                f"cannot decode template global_id={reference.global_id}"
            ) from exc

    def close(self) -> None:
        if self.closed:
            return
        while self._readers:
            _path, reader = self._readers.popitem()
            reader.close()
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


__all__ = [
    "CATALOG_KIND",
    "CATALOG_SCHEMA_VERSION",
    "DEFAULT_BUNDLE_RECORDS",
    "MAX_BUNDLE_RECORDS",
    "TemplateCatalogError",
    "TemplateCatalogReader",
    "TemplateRef",
    "validate_logical_path",
]
