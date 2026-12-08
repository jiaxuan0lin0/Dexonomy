#!/usr/bin/env python3
"""Publish immutable per-epoch deltas for an append-only template catalog."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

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
try:
    from tools.production.exact_npy_pack import (
        PackError,
        create_bundle_from_records,
        create_bundle_from_raw_records,
        raw_bundle_identity,
        source_bundle_identity,
    )
except ModuleNotFoundError as exc:
    if exc.name != "tools":
        raise
    from exact_npy_pack import (  # type: ignore[no-redef]
        PackError,
        create_bundle_from_records,
        create_bundle_from_raw_records,
        raw_bundle_identity,
        source_bundle_identity,
    )


FaultInjector = Callable[[str, dict[str, object]], None]


def _inject(
    injector: FaultInjector | None,
    point: str,
    context: dict[str, object],
) -> None:
    if injector is not None:
        injector(point, dict(context))


def _ensure_directory(path: Path) -> None:
    if path.is_symlink():
        raise TemplateCatalogError(f"catalog directory must not be a symlink: {path}")
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise TemplateCatalogError(f"cannot create catalog directory: {path}") from exc
    if path.is_symlink() or not path.is_dir():
        raise TemplateCatalogError(f"catalog path is not a directory: {path}")


def _existing_bundle_summary(
    output: Path,
    records: list[tuple[str, Path]],
    *,
    verify_payload: bool,
) -> dict[str, object]:
    """Verify that a previously published current-epoch bundle is identical."""

    if output.is_symlink() or not output.is_file():
        raise TemplateCatalogError(
            f"existing bundle is not an immutable regular file: {output}"
        )
    try:
        expected = source_bundle_identity(records)
        with PackedBundleReader(output) as reader:
            paths = reader.paths()
            expected_paths = tuple(logical_path for logical_path, _path in records)
            if paths != expected_paths:
                raise TemplateCatalogError(
                    f"existing bundle logical paths conflict with retry: {output}"
                )
            for key in (
                "bundle_id",
                "record_count",
                "payload_bytes",
                "payload_sha256",
            ):
                if reader.index[key] != expected[key]:
                    raise TemplateCatalogError(
                        f"existing bundle {key} conflicts with retry: {output}"
                    )
            if verify_payload:
                # This scans only an uncommitted orphan being resumed.  Once a
                # catalog pins a bundle, retries and later epochs never hash its
                # payload again; access-time CRC remains the corruption check.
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
    except (PackError, PackedInputError, OSError) as exc:
        raise TemplateCatalogError(
            f"cannot validate existing bundle during retry: {output}"
        ) from exc
    return {
        "bundle": str(output),
        **expected,
        "bundle_bytes": bundle_bytes,
    }


def _publish_bundle(
    records: list[tuple[str, Path]],
    output: Path,
    *,
    fault_injector: FaultInjector | None,
    context: dict[str, object],
    verify_existing_payload: bool,
) -> dict[str, object]:
    if output.exists() or output.is_symlink():
        summary = _existing_bundle_summary(
            output, records, verify_payload=verify_existing_payload
        )
        reused = True
    else:
        try:
            summary = create_bundle_from_records(records, output)
            reused = False
        except PackError as exc:
            # Another identical publisher may have won the atomic hard-link
            # race.  Validate its complete output rather than overwriting it.
            if output.exists() or output.is_symlink():
                summary = _existing_bundle_summary(
                    output, records, verify_payload=verify_existing_payload
                )
                reused = True
            else:
                raise TemplateCatalogError(
                    f"cannot publish template bundle: {output}"
                ) from exc
    event = dict(context)
    event.update(bundle=str(output), bundle_id=summary["bundle_id"], reused=reused)
    _inject(fault_injector, "after_bundle_publish", event)
    return summary


def _same_regular_file_bytes(path: Path, expected: bytes) -> bool:
    if path.is_symlink() or not path.is_file():
        raise TemplateCatalogError(
            f"catalog destination is not a regular file: {path}"
        )
    try:
        return path.read_bytes() == expected
    except OSError as exc:
        raise TemplateCatalogError(f"cannot verify existing catalog: {path}") from exc


def _atomic_publish_catalog(
    catalog_path: Path,
    content: bytes,
    *,
    fault_injector: FaultInjector | None,
    context: dict[str, object],
) -> bool:
    """Publish once, or accept a byte-identical already committed catalog."""

    if catalog_path.exists() or catalog_path.is_symlink():
        if _same_regular_file_bytes(catalog_path, content):
            return False
        raise TemplateCatalogError(
            f"refusing to overwrite conflicting catalog: {catalog_path}"
        )

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{catalog_path.name}.",
        suffix=".tmp",
        dir=catalog_path.parent,
    )
    temporary = Path(temporary_name)
    linked = False
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        _inject(fault_injector, "before_catalog_publish", context)
        try:
            os.link(temporary, catalog_path)
            linked = True
        except FileExistsError:
            if not _same_regular_file_bytes(catalog_path, content):
                raise TemplateCatalogError(
                    f"conflicting publisher won catalog race: {catalog_path}"
                )
        if linked:
            directory_fd = os.open(
                catalog_path.parent, os.O_RDONLY | os.O_DIRECTORY
            )
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        _inject(
            fault_injector,
            "after_catalog_publish",
            {**context, "reused": not linked},
        )
        return linked
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _validate_epoch_directory(directory: Path, expected_names: set[str]) -> None:
    try:
        actual = set()
        for entry in os.scandir(directory):
            if entry.name.startswith(".") and entry.name.endswith(".tmp"):
                if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                    raise TemplateCatalogError(
                        f"unsafe orphan catalog temporary: {entry.path}"
                    )
                # A process-level SIGKILL can strand a private, unpublished
                # temporary.  It has no committed name and is never consumed.
                continue
            actual.add(entry.name)
    except OSError as exc:
        raise TemplateCatalogError(f"cannot inspect epoch bundle directory: {directory}") from exc
    unexpected = sorted(actual - expected_names)
    missing = sorted(expected_names - actual)
    if unexpected or missing:
        raise TemplateCatalogError(
            f"epoch bundle set mismatch: missing={missing}, unexpected={unexpected}"
        )


def _normalise_record(raw_record) -> tuple[str, Path]:
    if not isinstance(raw_record, (tuple, list)) or len(raw_record) != 2:
        raise TemplateCatalogError(
            "template records must be (logical_path, source_path) pairs"
        )
    logical_path = validate_logical_path(raw_record[0])
    try:
        source_path = Path(raw_record[1])
    except TypeError as exc:
        raise TemplateCatalogError(
            f"invalid source path for {logical_path!r}: {raw_record[1]!r}"
        ) from exc
    return logical_path, source_path


def publish_template_epoch(
    root: Path,
    epoch: int,
    records: Iterable[tuple[str, Path]],
    *,
    previous_catalog: Path | None = None,
    chunk_records: int = DEFAULT_BUNDLE_RECORDS,
    fault_injector: FaultInjector | None = None,
) -> Path:
    """Append one immutable epoch delta and return its catalog path.

    The function accepts an empty ``records`` iterable, including for epoch 0.
    Repeating the exact same publication is idempotent.  Any conflicting
    existing bundle or catalog is rejected and never overwritten.
    """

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

    iterator = iter(records)
    bundle_entries: list[dict[str, object]] = []
    delta_count = 0
    while True:
        chunk: list[tuple[str, Path]] = []
        for _unused in range(chunk_records):
            try:
                raw_record = next(iterator)
            except StopIteration:
                break
            logical_path, source_path = _normalise_record(raw_record)
            if logical_path in seen_paths:
                raise TemplateCatalogError(
                    f"duplicate logical path in cumulative catalog: {logical_path!r}"
                )
            seen_paths.add(logical_path)
            chunk.append((logical_path, source_path))
        if not chunk:
            break

        ordinal = len(bundle_entries)
        output = epoch_directory / f"bundle-{ordinal:06d}.dxnp"
        context = {"root": str(catalog_root), "epoch": epoch, "ordinal": ordinal}
        summary = _publish_bundle(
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
                "path": (
                    f"bundles/epoch-{epoch:06d}/bundle-{ordinal:06d}.dxnp"
                ),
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

    expected_bundle_names = {
        f"bundle-{ordinal:06d}.dxnp" for ordinal in range(len(bundle_entries))
    }
    _validate_epoch_directory(epoch_directory, expected_bundle_names)

    catalog = {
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


def _normalise_raw_record(raw_record) -> tuple[str, bytes]:
    if not isinstance(raw_record, (tuple, list)) or len(raw_record) != 2:
        raise TemplateCatalogError(
            "raw template records must be (logical_path, payload_bytes) pairs"
        )
    logical_path = validate_logical_path(raw_record[0])
    payload = raw_record[1]
    if not isinstance(payload, bytes) or not payload:
        raise TemplateCatalogError(
            f"raw payload must be non-empty bytes for {logical_path!r}"
        )
    return logical_path, payload


def _existing_raw_bundle_summary(
    output: Path,
    records: list[tuple[str, bytes]],
    *,
    verify_payload: bool,
) -> dict[str, object]:
    if output.is_symlink() or not output.is_file():
        raise TemplateCatalogError(
            f"existing bundle is not an immutable regular file: {output}"
        )
    try:
        expected = raw_bundle_identity(records)
        with PackedBundleReader(output) as reader:
            paths = reader.paths()
            if paths != tuple(path for path, _payload in records):
                raise TemplateCatalogError(
                    f"existing bundle logical paths conflict with retry: {output}"
                )
            for key in (
                "bundle_id",
                "record_count",
                "payload_bytes",
                "payload_sha256",
            ):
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
    except (PackError, PackedInputError, OSError) as exc:
        raise TemplateCatalogError(
            f"cannot validate existing raw bundle during retry: {output}"
        ) from exc
    return {"bundle": str(output), **expected, "bundle_bytes": bundle_bytes}


def _publish_raw_bundle(
    records: list[tuple[str, bytes]],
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
            summary = create_bundle_from_raw_records(
                records,
                output,
                fault_injector=fault_injector,
                fault_context=context,
            )
            reused = False
        except PackError as exc:
            if output.exists() or output.is_symlink():
                summary = _existing_raw_bundle_summary(
                    output, records, verify_payload=verify_existing_payload
                )
                reused = True
            else:
                raise TemplateCatalogError(
                    f"cannot publish raw template bundle: {output}"
                ) from exc
    event = dict(context)
    event.update(bundle=str(output), bundle_id=summary["bundle_id"], reused=reused)
    _inject(fault_injector, "after_bundle_publish", event)
    return summary


def publish_template_epoch_from_raw_records(
    root: Path,
    epoch: int,
    records: Iterable[tuple[str, bytes]],
    *,
    previous_catalog: Path | None = None,
    chunk_records: int = DEFAULT_BUNDLE_RECORDS,
    fault_injector: FaultInjector | None = None,
) -> Path:
    """Append raw exact bytes without materializing per-record ingress files."""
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

    iterator = iter(records)
    bundle_entries: list[dict[str, object]] = []
    delta_count = 0
    while True:
        chunk: list[tuple[str, bytes]] = []
        for _unused in range(chunk_records):
            try:
                raw_record = next(iterator)
            except StopIteration:
                break
            logical_path, payload = _normalise_raw_record(raw_record)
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

    expected_bundle_names = {
        f"bundle-{ordinal:06d}.dxnp" for ordinal in range(len(bundle_entries))
    }
    _validate_epoch_directory(epoch_directory, expected_bundle_names)
    catalog = {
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


def publish_template_epoch_from_eligible_manifest(
    root: Path,
    epoch: int,
    eligible_manifest: Path,
    *,
    previous_catalog: Path | None = None,
    chunk_records: int = DEFAULT_BUNDLE_RECORDS,
    fault_injector: FaultInjector | None = None,
) -> Path:
    """Validate an eligible commit and publish its raw result bytes directly."""
    from dexonomy.util.eval_result_bundle import EligibleTemplateManifest

    manifest = EligibleTemplateManifest(Path(eligible_manifest))
    return publish_template_epoch_from_raw_records(
        root,
        epoch,
        manifest.iter_raw(),
        previous_catalog=previous_catalog,
        chunk_records=chunk_records,
        fault_injector=fault_injector,
    )


def iter_source_records(source_root: Path) -> Iterator[tuple[str, Path]]:
    """Yield a normal source tree in deterministic logical-path order."""

    source_root = Path(source_root).expanduser()
    if source_root.is_symlink() or not source_root.is_dir():
        raise TemplateCatalogError(
            f"source root must be a normal directory: {source_root}"
        )
    source_root = source_root.resolve()

    def visit(directory: Path) -> Iterator[tuple[str, Path]]:
        try:
            entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        except OSError as exc:
            raise TemplateCatalogError(
                f"cannot scan template source directory: {directory}"
            ) from exc
        for entry in entries:
            path = Path(entry.path)
            if entry.is_symlink():
                raise TemplateCatalogError(f"source tree contains symlink: {path}")
            if entry.is_dir(follow_symlinks=False):
                yield from visit(path)
            elif entry.name.endswith(".npy"):
                if not entry.is_file(follow_symlinks=False):
                    raise TemplateCatalogError(
                        f"source template is not a regular file: {path}"
                    )
                yield validate_logical_path(path.relative_to(source_root).as_posix()), path

    yield from visit(source_root)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--epoch", required=True, type=int)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--previous-catalog", type=Path)
    parser.add_argument("--chunk-records", type=int, default=DEFAULT_BUNDLE_RECORDS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    catalog_path = publish_template_epoch(
        args.root,
        args.epoch,
        iter_source_records(args.source_root),
        previous_catalog=args.previous_catalog,
        chunk_records=args.chunk_records,
    )
    with TemplateCatalogReader(catalog_path) as reader:
        print(
            json.dumps(
                {
                    "catalog": str(catalog_path),
                    "catalog_id": reader.catalog_id,
                    "epoch": reader.epoch,
                    "record_count": reader.record_count,
                },
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["iter_source_records", "publish_template_epoch"]
