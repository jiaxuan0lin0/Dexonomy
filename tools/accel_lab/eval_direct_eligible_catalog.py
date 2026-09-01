#!/usr/bin/env python3
"""Lab-only direct eligible-manifest to exact template-catalog publisher.

This module deliberately lives below ``tools/accel_lab``.  It proves the
bundle-backed publication path without changing the production catalog API:
eligible refs are validated against their result/eval commits, raw ``.npy``
payloads are streamed into the normal ``DXNP`` wire format, and no per-record
catalog-ingress files are created.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import zlib
from collections.abc import Callable, Iterator
from typing import Any

from dexonomy.util.eval_result_bundle import EligibleTemplateManifest
from dexonomy.util.packed_dataset import PackedBundleReader, PackedInputError
from dexonomy.util.template_catalog import (
    CATALOG_KIND,
    CATALOG_SCHEMA_VERSION,
    DEFAULT_BUNDLE_RECORDS,
    MAX_BUNDLE_RECORDS,
    TemplateCatalogError,
    TemplateCatalogReader,
    _canonical_json_bytes,
    _catalog_identity,
    validate_logical_path,
)
from tools.exact_npy_pack import (
    BUNDLE_ID_DOMAIN,
    FOOTER,
    FOOTER_MAGIC,
    HEADER,
    SCHEMA_VERSION as PACK_SCHEMA_VERSION,
    PackError,
    _identity_prefix,
)
from tools.template_catalog import (
    _atomic_publish_catalog,
    _ensure_directory,
    _validate_epoch_directory,
)


FaultInjector = Callable[[str, dict[str, object]], None]
RawRecord = tuple[str, bytes]


def _inject(
    injector: FaultInjector | None,
    point: str,
    context: dict[str, object],
) -> None:
    if injector is not None:
        injector(point, dict(context))


def _normalise_raw_record(record: RawRecord) -> RawRecord:
    if not isinstance(record, (tuple, list)) or len(record) != 2:
        raise TemplateCatalogError("raw template records must be (logical_path, bytes)")
    logical_path = validate_logical_path(record[0])
    payload = record[1]
    if not isinstance(payload, bytes) or not payload:
        raise TemplateCatalogError(
            f"raw template payload must be non-empty bytes: {logical_path!r}"
        )
    return logical_path, payload


def _raw_bundle_identity(records: list[RawRecord]) -> dict[str, object]:
    payload_hash = hashlib.sha256()
    bundle_hash = hashlib.sha256(BUNDLE_ID_DOMAIN)
    seen: set[str] = set()
    payload_bytes = 0
    first_path = last_path = None
    for raw_record in records:
        logical_path, payload = _normalise_raw_record(raw_record)
        if logical_path in seen:
            raise TemplateCatalogError(f"duplicate logical path: {logical_path!r}")
        seen.add(logical_path)
        _identity_prefix(bundle_hash, logical_path, len(payload))
        bundle_hash.update(payload)
        payload_hash.update(payload)
        payload_bytes += len(payload)
        first_path = logical_path if first_path is None else first_path
        last_path = logical_path
    if not seen:
        raise TemplateCatalogError("cannot identify an empty raw bundle")
    return {
        "bundle_id": bundle_hash.hexdigest(),
        "record_count": len(seen),
        "payload_bytes": payload_bytes,
        "payload_sha256": payload_hash.hexdigest(),
        "first_path": first_path,
        "last_path": last_path,
    }


def _create_raw_bundle(records: list[RawRecord], output: Path) -> dict[str, object]:
    """Write the exact same DXNP bytes as the path-backed packer."""
    output = output.expanduser().resolve()
    if output.exists() or output.is_symlink():
        raise TemplateCatalogError(f"refusing to overwrite bundle: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    temporary = Path(temporary_name)
    entries: list[dict[str, int | str]] = []
    seen: set[str] = set()
    payload_hash = hashlib.sha256()
    bundle_hash = hashlib.sha256(BUNDLE_ID_DOMAIN)
    linked = False
    try:
        with os.fdopen(descriptor, "wb") as destination:
            destination.write(HEADER)
            for raw_record in records:
                logical_path, payload = _normalise_raw_record(raw_record)
                if logical_path in seen:
                    raise TemplateCatalogError(
                        f"duplicate logical path: {logical_path!r}"
                    )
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
                raise TemplateCatalogError("cannot create an empty raw bundle")
            payload_end = destination.tell()
            index = {
                "schema_version": PACK_SCHEMA_VERSION,
                "bundle_id": bundle_hash.hexdigest(),
                "record_count": len(entries),
                "payload_bytes": payload_end - len(HEADER),
                "payload_sha256": payload_hash.hexdigest(),
                "entries": entries,
            }
            raw_index = json.dumps(
                index,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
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
            destination.flush()
            os.fsync(destination.fileno())
        try:
            os.link(temporary, output)
            linked = True
        except FileExistsError as exc:
            raise TemplateCatalogError(
                f"refusing to overwrite bundle: {output}"
            ) from exc
        temporary.unlink()
        directory_fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if not linked:
            try:
                os.close(descriptor)
            except OSError:
                pass
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return {
        "bundle": str(output),
        "bundle_id": index["bundle_id"],
        "record_count": len(entries),
        "payload_bytes": index["payload_bytes"],
        "payload_sha256": index["payload_sha256"],
        "first_path": entries[0]["path"],
        "last_path": entries[-1]["path"],
        "bundle_bytes": output.stat().st_size,
    }


def _existing_raw_bundle_summary(
    output: Path,
    records: list[RawRecord],
    *,
    verify_payload: bool,
) -> dict[str, object]:
    if output.is_symlink() or not output.is_file():
        raise TemplateCatalogError(
            f"existing bundle is not an immutable regular file: {output}"
        )
    expected = _raw_bundle_identity(records)
    try:
        with PackedBundleReader(output) as reader:
            paths = reader.paths()
            expected_paths = tuple(path for path, _payload in records)
            if paths != expected_paths:
                raise TemplateCatalogError(
                    f"existing bundle logical paths conflict with retry: {output}"
                )
            for key in ("bundle_id", "record_count", "payload_bytes", "payload_sha256"):
                if reader.index[key] != expected[key]:
                    raise TemplateCatalogError(
                        f"existing bundle {key} conflicts with retry: {output}"
                    )
            if verify_payload:
                payload_hash = hashlib.sha256()
                for logical_path in paths:
                    payload_hash.update(reader.read_raw(logical_path))
                if payload_hash.hexdigest() != expected["payload_sha256"]:
                    raise TemplateCatalogError(
                        f"existing bundle payload conflicts with retry: {output}"
                    )
            bundle_bytes = reader._size
    except TemplateCatalogError:
        raise
    except (PackedInputError, OSError) as exc:
        raise TemplateCatalogError(
            f"cannot validate existing raw bundle during retry: {output}"
        ) from exc
    return {"bundle": str(output), **expected, "bundle_bytes": bundle_bytes}


def _publish_raw_bundle(
    records: list[RawRecord],
    output: Path,
    *,
    fault_injector: FaultInjector | None,
    context: dict[str, object],
    verify_existing_payload: bool,
) -> dict[str, object]:
    if output.exists() or output.is_symlink():
        summary = _existing_raw_bundle_summary(
            output, records, verify_payload=verify_existing_payload
        )
        reused = True
    else:
        try:
            summary = _create_raw_bundle(records, output)
            reused = False
        except TemplateCatalogError:
            if output.exists() or output.is_symlink():
                summary = _existing_raw_bundle_summary(
                    output, records, verify_payload=verify_existing_payload
                )
                reused = True
            else:
                raise
    event = dict(context)
    event.update(bundle=str(output), bundle_id=summary["bundle_id"], reused=reused)
    _inject(fault_injector, "after_bundle_publish", event)
    return summary


def _iter_eligible_raw(manifest: EligibleTemplateManifest) -> Iterator[RawRecord]:
    """Stream exact payloads while one validated result bundle is open."""
    yielded = 0
    previous_path: str | None = None
    # _validated_pair is intentionally used only in this lab adapter.  A
    # production integration should expose this as a public iter_raw API.
    for entry in manifest.manifest["entries"]:
        _result_path, result_reader, eval_reader = manifest._validated_pair(entry)
        try:
            refs = result_reader.refs()
            for output_index in eval_reader.eligible_indices():
                ref = refs[output_index]
                logical_path = validate_logical_path(ref.logical_path)
                if previous_path is not None and logical_path <= previous_path:
                    raise TemplateCatalogError(
                        f"duplicate/out-of-order eligible path: {logical_path}"
                    )
                previous_path = logical_path
                yielded += 1
                yield logical_path, result_reader.read_raw(ref)
        finally:
            result_reader.close()
    if yielded != manifest.manifest["eligible_count"]:
        raise TemplateCatalogError(
            f"eligible raw count {yielded} differs from manifest "
            f"{manifest.manifest['eligible_count']}"
        )


def publish_template_epoch_from_eligible_manifest(
    root: Path,
    epoch: int,
    eligible_manifest: Path,
    *,
    previous_catalog: Path | None = None,
    chunk_records: int = DEFAULT_BUNDLE_RECORDS,
    fault_injector: FaultInjector | None = None,
) -> Path:
    """Publish an exact normal catalog without per-record ingress files."""
    if type(epoch) is not int or epoch < 0:
        raise TemplateCatalogError("epoch must be a non-negative integer")
    if (
        type(chunk_records) is not int
        or chunk_records < 1
        or chunk_records > MAX_BUNDLE_RECORDS
    ):
        raise TemplateCatalogError(
            f"chunk_records must be in [1, {MAX_BUNDLE_RECORDS}]"
        )
    requested_root = Path(root).expanduser()
    if requested_root.is_symlink():
        raise TemplateCatalogError(f"catalog root must not be a symlink: {root}")
    catalog_root = requested_root.resolve()
    _ensure_directory(catalog_root)
    catalog_directory = catalog_root / "catalogs"
    bundle_root = catalog_root / "bundles"
    epoch_directory = bundle_root / f"epoch-{epoch:06d}"
    _ensure_directory(catalog_directory)
    _ensure_directory(bundle_root)
    _ensure_directory(epoch_directory)
    catalog_path = catalog_directory / f"epoch-{epoch:06d}.json"
    catalog_was_committed = catalog_path.exists() or catalog_path.is_symlink()

    expected_previous = catalog_directory / f"epoch-{epoch - 1:06d}.json"
    previous_id = None
    previous_total = 0
    seen_paths: set[str] = set()
    if epoch == 0:
        if previous_catalog is not None:
            raise TemplateCatalogError("epoch 0 must not specify previous_catalog")
        previous_relative = None
    else:
        selected_previous = (
            expected_previous if previous_catalog is None else Path(previous_catalog)
        )
        if selected_previous.is_symlink():
            raise TemplateCatalogError("previous_catalog must not be a symlink")
        if selected_previous.expanduser().resolve() != expected_previous.resolve():
            raise TemplateCatalogError(
                f"epoch {epoch} must follow {expected_previous}"
            )
        with TemplateCatalogReader(expected_previous) as previous_reader:
            if previous_reader.epoch != epoch - 1:
                raise TemplateCatalogError("previous catalog epoch mismatch")
            previous_id = previous_reader.catalog_id
            previous_total = previous_reader.record_count
            seen_paths.update(previous_reader.iter_logical_paths())
        previous_relative = f"catalogs/epoch-{epoch - 1:06d}.json"

    manifest = EligibleTemplateManifest(Path(eligible_manifest))
    iterator = iter(_iter_eligible_raw(manifest))
    bundle_entries: list[dict[str, object]] = []
    delta_count = 0
    while True:
        chunk: list[RawRecord] = []
        for _unused in range(chunk_records):
            try:
                logical_path, payload = next(iterator)
            except StopIteration:
                break
            if logical_path in seen_paths:
                raise TemplateCatalogError(
                    f"duplicate logical path in cumulative catalog: {logical_path!r}"
                )
            seen_paths.add(logical_path)
            chunk.append((logical_path, payload))
        if not chunk:
            break
        ordinal = len(bundle_entries)
        output = epoch_directory / f"bundle-{ordinal:06d}.dxnp"
        context = {"root": str(catalog_root), "epoch": epoch, "ordinal": ordinal}
        summary = _publish_raw_bundle(
            chunk,
            output,
            fault_injector=fault_injector,
            context=context,
            verify_existing_payload=not catalog_was_committed,
        )
        first_global_id = previous_total + delta_count
        record_count = int(summary["record_count"])
        bundle_entries.append(
            {
                "ordinal": ordinal,
                "path": f"bundles/epoch-{epoch:06d}/bundle-{ordinal:06d}.dxnp",
                "bundle_id": summary["bundle_id"],
                "record_count": record_count,
                "payload_bytes": summary["payload_bytes"],
                "payload_sha256": summary["payload_sha256"],
                "bundle_bytes": summary["bundle_bytes"],
                "first_path": summary["first_path"],
                "last_path": summary["last_path"],
                "first_global_id": first_global_id,
                "last_global_id": first_global_id + record_count - 1,
            }
        )
        delta_count += record_count

    expected_names = {
        f"bundle-{ordinal:06d}.dxnp" for ordinal in range(len(bundle_entries))
    }
    _validate_epoch_directory(epoch_directory, expected_names)
    catalog: dict[str, Any] = {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "kind": CATALOG_KIND,
        "epoch": epoch,
        "chunk_records": chunk_records,
        "previous_catalog": previous_relative,
        "previous_catalog_id": previous_id,
        "bundle_count": len(bundle_entries),
        "delta_record_count": delta_count,
        "total_record_count": previous_total + delta_count,
        "bundles": bundle_entries,
    }
    catalog["catalog_id"] = _catalog_identity(catalog)
    content = _canonical_json_bytes(catalog)
    _atomic_publish_catalog(
        catalog_path,
        content,
        fault_injector=fault_injector,
        context={
            "root": str(catalog_root),
            "epoch": epoch,
            "catalog_id": catalog["catalog_id"],
        },
    )
    return catalog_path
