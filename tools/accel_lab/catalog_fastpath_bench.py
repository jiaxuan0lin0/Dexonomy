#!/usr/bin/env python3
"""Benchmark a bundle-reference catalog fast path on real eligible templates.

This is an isolated acceleration-lab prototype.  It deliberately leaves the
production catalog, grasp outputs, original templates, Slurm files, and Git
state untouched.  A selected immutable production catalog bundle is first
copied byte-for-byte into the requested lab run directory; every timed path
then operates only on that private lab copy.

The two timed paths consume the same logical paths and exact ``.npy`` bytes:

* ``legacy`` materializes one staged symlink per eligible template, performs
  the current sorted rglob/resolve/SHA pass, performs four ``os.walk`` count
  passes, and finally packs a catalog bundle.
* ``direct`` publishes a compact immutable-bundle reference manifest, adopts
  the already immutable lab bundle with one no-replace hard link, and derives
  all counts from pinned bundle metadata.  It does not create per-record
  symlinks, recursively walk a tree, or re-hash payload bytes.

Both outputs use the normal Dexonomy catalog schema and are validated with the
normal runtime reader.  The script also injects crashes after bundle and
catalog publication, retries, and proves byte/order/catalog identity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable

# Direct script execution places ``tools/accel_lab`` rather than the repository
# root on sys.path.  Resolve this file, not the caller's working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dexonomy.util.packed_dataset import PackedBundleReader
from dexonomy.util.template_catalog import (
    CATALOG_KIND,
    CATALOG_SCHEMA_VERSION,
    TemplateCatalogReader,
    validate_logical_path,
)
from tools.exact_npy_pack import create_bundle_from_records
from tools.template_catalog import publish_template_epoch


LAB_OUTPUT_ROOT = Path(
    "output/optimization/crane5_accel_lab"
).resolve()
DEFAULT_TRUTH_CATALOG = Path(
    "output/production/"
    "sharpa_dgn_full_e10_catalog_v3_onegpu/families/"
    "24_25_Lateral_Tripod/template_catalog/catalogs/epoch-000000.json"
)
REF_MANIFEST_KIND = "dexonomy_accel_lab_direct_catalog_bundle_ref"
REF_MANIFEST_SCHEMA_VERSION = 1
COPY_BLOCK_BYTES = 1024 * 1024
FaultInjector = Callable[[str, dict[str, object]], None]


class LabError(RuntimeError):
    """The isolated benchmark input or output violates its exactness contract."""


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


def _json_identity(value: dict) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(COPY_BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _payload_sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_no_replace(
    path: Path,
    payload: bytes,
    *,
    fault_prefix: str,
    fault_injector: FaultInjector | None = None,
) -> bool:
    """Atomically publish bytes, or accept an existing byte-identical file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != payload:
            raise LabError(f"refusing conflicting existing file: {path}")
        return False
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    linked = False
    context = {"path": str(path)}
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if fault_injector is not None:
            fault_injector(f"{fault_prefix}_after_fsync", context)
        try:
            os.link(temporary, path)
            linked = True
        except FileExistsError:
            if path.is_symlink() or not path.is_file() or path.read_bytes() != payload:
                raise LabError(f"conflicting publisher won race: {path}")
        if linked:
            _fsync_directory(path.parent)
        if fault_injector is not None:
            fault_injector(
                f"{fault_prefix}_after_publish",
                {**context, "reused": not linked},
            )
        return linked
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _copy_truth_bundle(source: Path, destination: Path) -> dict[str, object]:
    """Copy production truth into lab storage without changing its inode/link count."""

    if destination.exists() or destination.is_symlink():
        raise LabError(f"lab truth destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with source.open("rb") as src, os.fdopen(descriptor, "wb") as dst:
            shutil.copyfileobj(src, dst, length=COPY_BLOCK_BYTES)
            dst.flush()
            os.fsync(dst.fileno())
        os.link(temporary, destination)
        temporary.unlink()
        _fsync_directory(destination.parent)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    source_sha = _sha256(source)
    destination_sha = _sha256(destination)
    if source_sha != destination_sha or source.stat().st_size != destination.stat().st_size:
        raise LabError("private truth bundle differs from production source")
    return {
        "source_file_sha256": source_sha,
        "lab_file_sha256": destination_sha,
        "source_bundle_bytes": destination.stat().st_size,
    }


def _logical_order_sha256(paths: Iterable[str]) -> str:
    digest = hashlib.sha256(b"DEXONOMY-ACCEL-LAB-LOGICAL-ORDER-V1\0")
    for path in paths:
        encoded = validate_logical_path(path).encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def _truth_bundle_from_catalog(
    catalog_path: Path, bundle_ordinal: int
) -> tuple[Path, dict, dict]:
    if catalog_path.is_symlink() or not catalog_path.is_file():
        raise LabError(f"truth catalog is not a regular file: {catalog_path}")
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    bundles = catalog.get("bundles")
    if not isinstance(bundles, list) or not 0 <= bundle_ordinal < len(bundles):
        raise LabError(f"invalid bundle ordinal {bundle_ordinal}")
    entry = bundles[bundle_ordinal]
    root = catalog_path.parent.parent
    source_bundle = (root / entry["path"]).resolve()
    expected_root = (root / "bundles").resolve()
    try:
        source_bundle.relative_to(expected_root)
    except ValueError as exc:
        raise LabError("truth bundle escapes production bundle root") from exc
    if source_bundle.is_symlink() or not source_bundle.is_file():
        raise LabError(f"truth bundle is not a regular file: {source_bundle}")
    with PackedBundleReader(source_bundle) as reader:
        if (
            reader.index["bundle_id"] != entry["bundle_id"]
            or reader.index["payload_sha256"] != entry["payload_sha256"]
            or reader.index["record_count"] != entry["record_count"]
            or reader._size != entry["bundle_bytes"]
        ):
            raise LabError("truth bundle index disagrees with production catalog")
    return source_bundle, dict(entry), catalog


def _materialize_sample(
    truth_bundle: Path, output: Path, *, record_limit: int
) -> tuple[dict[str, object], list[str]]:
    """Materialize exact record bytes once; setup is intentionally untimed."""

    output.mkdir(parents=True, exist_ok=False)
    aggregate = hashlib.sha256(b"DEXONOMY-ACCEL-LAB-RECORD-SHA-V1\0")
    payload_bytes = 0
    with PackedBundleReader(truth_bundle) as reader:
        paths = reader.paths()[:record_limit]
        for logical_path in paths:
            payload = reader.read_raw(logical_path)
            destination = output / Path(*PurePosixPath(logical_path).parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as stream:
                stream.write(payload)
            digest = _payload_sha256(payload)
            encoded = logical_path.encode("utf-8")
            aggregate.update(len(encoded).to_bytes(4, "little"))
            aggregate.update(encoded)
            aggregate.update(bytes.fromhex(digest))
            payload_bytes += len(payload)
    return (
        {
            "record_count": len(paths),
            "payload_bytes": payload_bytes,
            "logical_order_sha256": _logical_order_sha256(paths),
            "record_sha256_aggregate": aggregate.hexdigest(),
        },
        paths,
    )


def _build_staged_symlink_tree(
    records: list[tuple[str, Path]], stage_root: Path
) -> None:
    stage_root.mkdir(parents=True, exist_ok=False)
    for logical_path, source in records:
        staged = stage_root / Path(*PurePosixPath(logical_path).parts)
        staged.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(source, staged)


def _collect_legacy_staged(
    stage_root: Path, source_root: Path
) -> tuple[list[tuple[str, Path]], dict[str, str]]:
    """Mirror the current sorted rglob/resolve/per-record-SHA collection."""

    resolved_source_root = source_root.resolve()
    collected: list[tuple[str, Path]] = []
    hashes: dict[str, str] = {}
    for staged in sorted(stage_root.rglob("*.npy")):
        if not staged.is_symlink():
            raise LabError(f"legacy staged record is not a symlink: {staged}")
        source = staged.resolve(strict=True)
        try:
            source.relative_to(resolved_source_root)
        except ValueError as exc:
            raise LabError(f"legacy staged target escapes sample: {staged}") from exc
        logical_path = staged.relative_to(stage_root).as_posix()
        validate_logical_path(logical_path)
        digest = _sha256(source)
        collected.append((logical_path, source))
        hashes[logical_path] = digest
    if len(collected) != len(hashes):
        raise LabError("duplicate logical path in legacy staged collection")
    return collected, hashes


def _count_npy(root: Path) -> int:
    count = 0
    for _directory, _subdirectories, files in os.walk(root):
        count += sum(name.endswith(".npy") for name in files)
    return count


def _build_ref_manifest(
    truth_bundle: Path,
    output: Path,
    *,
    fault_injector: FaultInjector | None = None,
) -> dict[str, object]:
    with PackedBundleReader(truth_bundle) as reader:
        paths = reader.paths()
        identity = {
            "schema_version": REF_MANIFEST_SCHEMA_VERSION,
            "kind": REF_MANIFEST_KIND,
            "bundle_id": reader.index["bundle_id"],
            "payload_sha256": reader.index["payload_sha256"],
            "payload_bytes": reader.index["payload_bytes"],
            "bundle_bytes": reader._size,
            "record_count": reader.index["record_count"],
            "first_path": paths[0],
            "last_path": paths[-1],
            "logical_order_sha256": _logical_order_sha256(paths),
            "source_bundle": str(truth_bundle.resolve()),
        }
    manifest = dict(identity, manifest_id=_json_identity(identity))
    _atomic_no_replace(
        output,
        _canonical_json_bytes(manifest),
        fault_prefix="ref_manifest",
        fault_injector=fault_injector,
    )
    return manifest


def _load_ref_manifest(path: Path) -> dict[str, object]:
    if path.is_symlink() or not path.is_file():
        raise LabError(f"direct ref manifest is not a regular file: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != REF_MANIFEST_SCHEMA_VERSION:
        raise LabError("unsupported direct ref manifest schema")
    if value.get("kind") != REF_MANIFEST_KIND:
        raise LabError("not a direct ref manifest")
    identity = {key: item for key, item in value.items() if key != "manifest_id"}
    if value.get("manifest_id") != _json_identity(identity):
        raise LabError("direct ref manifest identity mismatch")
    source = Path(value["source_bundle"]).resolve()
    if source.is_symlink() or not source.is_file():
        raise LabError("direct ref source bundle is missing/not regular")
    with PackedBundleReader(source) as reader:
        paths = reader.paths()
        expected = {
            "bundle_id": reader.index["bundle_id"],
            "payload_sha256": reader.index["payload_sha256"],
            "payload_bytes": reader.index["payload_bytes"],
            "bundle_bytes": reader._size,
            "record_count": reader.index["record_count"],
            "first_path": paths[0],
            "last_path": paths[-1],
            "logical_order_sha256": _logical_order_sha256(paths),
        }
    for key, expected_value in expected.items():
        if value.get(key) != expected_value:
            raise LabError(f"direct ref manifest {key} mismatch")
    return value


def _catalog_document(manifest: dict[str, object], epoch: int = 0) -> dict:
    if epoch != 0:
        raise LabError("lab direct publisher currently accepts epoch 0 only")
    count = int(manifest["record_count"])
    entry = {
        "ordinal": 0,
        "path": "bundles/epoch-000000/bundle-000000.dxnp",
        "bundle_id": manifest["bundle_id"],
        "record_count": count,
        "payload_bytes": manifest["payload_bytes"],
        "payload_sha256": manifest["payload_sha256"],
        "bundle_bytes": manifest["bundle_bytes"],
        "first_path": manifest["first_path"],
        "last_path": manifest["last_path"],
        "first_global_id": 0,
        "last_global_id": count - 1,
    }
    catalog = {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "kind": CATALOG_KIND,
        "epoch": epoch,
        "chunk_records": count,
        "previous_catalog": None,
        "previous_catalog_id": None,
        "bundle_count": 1,
        "delta_record_count": count,
        "total_record_count": count,
        "bundles": [entry],
    }
    catalog["catalog_id"] = _json_identity(catalog)
    return catalog


def _publish_direct_catalog(
    ref_manifest_path: Path,
    catalog_root: Path,
    *,
    fault_injector: FaultInjector | None = None,
) -> Path:
    manifest = _load_ref_manifest(ref_manifest_path)
    source = Path(manifest["source_bundle"]).resolve()
    bundle = catalog_root / "bundles/epoch-000000/bundle-000000.dxnp"
    bundle.parent.mkdir(parents=True, exist_ok=True)
    if bundle.exists() or bundle.is_symlink():
        if bundle.is_symlink() or not bundle.is_file() or not os.path.samefile(source, bundle):
            raise LabError(f"conflicting direct catalog bundle: {bundle}")
        reused = True
    else:
        try:
            os.link(source, bundle)
        except FileExistsError:
            if bundle.is_symlink() or not bundle.is_file() or not os.path.samefile(source, bundle):
                raise LabError(f"conflicting direct bundle publisher: {bundle}")
        reused = False
        _fsync_directory(bundle.parent)
    if fault_injector is not None:
        fault_injector(
            "direct_after_bundle_publish",
            {"bundle": str(bundle), "reused": reused},
        )
    catalog = _catalog_document(manifest)
    catalog_path = catalog_root / "catalogs/epoch-000000.json"
    if fault_injector is not None:
        fault_injector(
            "direct_before_catalog_publish", {"catalog": str(catalog_path)}
        )
    _atomic_no_replace(
        catalog_path,
        _canonical_json_bytes(catalog),
        fault_prefix="direct_catalog",
        fault_injector=fault_injector,
    )
    return catalog_path


class OneShotFault:
    def __init__(self, point: str):
        self.point = point
        self.triggered = False

    def __call__(self, point: str, _context: dict[str, object]) -> None:
        if not self.triggered and point == self.point:
            self.triggered = True
            raise RuntimeError(f"injected crash at {point}")


def _catalog_facts(path: Path) -> dict[str, object]:
    node = json.loads(path.read_text(encoding="utf-8"))
    with TemplateCatalogReader(path) as reader:
        logical_paths = list(reader.iter_logical_paths())
        return {
            "catalog_id": reader.catalog_id,
            "record_count": reader.record_count,
            "logical_paths": logical_paths,
            "logical_order_sha256": _logical_order_sha256(logical_paths),
            "bundle_id": node["bundles"][0]["bundle_id"],
            "payload_sha256": node["bundles"][0]["payload_sha256"],
            "delta_record_count": node["delta_record_count"],
            "total_record_count": node["total_record_count"],
        }


def _verify_record_bytes(
    truth_bundle: Path, legacy_catalog: Path, direct_catalog: Path
) -> dict[str, object]:
    legacy_node = json.loads(legacy_catalog.read_text(encoding="utf-8"))
    direct_node = json.loads(direct_catalog.read_text(encoding="utf-8"))
    legacy_bundle = legacy_catalog.parent.parent / legacy_node["bundles"][0]["path"]
    direct_bundle = direct_catalog.parent.parent / direct_node["bundles"][0]["path"]
    aggregate = hashlib.sha256(b"DEXONOMY-ACCEL-LAB-VERIFY-V1\0")
    with (
        PackedBundleReader(truth_bundle) as truth,
        PackedBundleReader(legacy_bundle) as legacy,
        PackedBundleReader(direct_bundle) as direct,
    ):
        paths = truth.paths()
        if legacy.paths() != paths or direct.paths() != paths:
            raise LabError("logical order differs between truth/legacy/direct")
        for logical_path in paths:
            truth_raw = truth.read_raw(logical_path)
            legacy_raw = legacy.read_raw(logical_path)
            direct_raw = direct.read_raw(logical_path)
            if legacy_raw != truth_raw or direct_raw != truth_raw:
                raise LabError(f"payload bytes differ at {logical_path}")
            aggregate.update(bytes.fromhex(_payload_sha256(truth_raw)))
    return {
        "verified_record_count": len(paths),
        "record_payload_sha256_aggregate": aggregate.hexdigest(),
    }


def _temporary_files(root: Path) -> list[str]:
    return sorted(
        str(path.relative_to(root))
        for path in root.rglob(".*.tmp")
        if path.is_file()
    )


def _run_crash_resume_suite(
    run_root: Path,
    ref_manifest: Path,
    expected_catalog: dict[str, object],
) -> list[dict[str, object]]:
    results = []
    for point in (
        "direct_after_bundle_publish",
        "direct_before_catalog_publish",
        "direct_catalog_after_fsync",
        "direct_catalog_after_publish",
    ):
        root = run_root / f"crash_{point}"
        fault = OneShotFault(point)
        raised = False
        try:
            _publish_direct_catalog(ref_manifest, root, fault_injector=fault)
        except RuntimeError as exc:
            if str(exc) != f"injected crash at {point}":
                raise
            raised = True
        if not raised or not fault.triggered:
            raise LabError(f"fault point was not triggered: {point}")
        bundle_exists_after_crash = (
            root / "bundles/epoch-000000/bundle-000000.dxnp"
        ).is_file()
        catalog_exists_after_crash = (
            root / "catalogs/epoch-000000.json"
        ).is_file()
        resumed = _publish_direct_catalog(ref_manifest, root)
        facts = _catalog_facts(resumed)
        # A second retry proves stable idempotence after successful recovery.
        retry = _publish_direct_catalog(ref_manifest, root)
        retry_facts = _catalog_facts(retry)
        for key in (
            "catalog_id",
            "record_count",
            "logical_order_sha256",
            "bundle_id",
            "payload_sha256",
        ):
            if facts[key] != expected_catalog[key] or retry_facts[key] != facts[key]:
                raise LabError(f"crash-resume {key} mismatch at {point}")
        leftovers = _temporary_files(root)
        if leftovers:
            raise LabError(f"temporary files survived {point}: {leftovers}")
        results.append(
            {
                "fault_point": point,
                "bundle_exists_after_crash": bundle_exists_after_crash,
                "catalog_exists_after_crash": catalog_exists_after_crash,
                "resumed_catalog_id": facts["catalog_id"],
                "record_count": facts["record_count"],
                "temporary_files_after_resume": leftovers,
                "pass": True,
            }
        )
    return results


def _seconds(start: float) -> float:
    return time.perf_counter() - start


def run(args: argparse.Namespace) -> dict[str, object]:
    run_root = args.run_root.expanduser().resolve()
    try:
        run_root.relative_to(LAB_OUTPUT_ROOT)
    except ValueError as exc:
        raise LabError(f"run root must be below {LAB_OUTPUT_ROOT}") from exc
    if run_root.exists() or run_root.is_symlink():
        raise LabError(f"refusing to reuse existing run root: {run_root}")
    run_root.mkdir(parents=True)

    source_bundle, source_entry, source_catalog = _truth_bundle_from_catalog(
        args.truth_catalog.expanduser().resolve(), args.bundle_ordinal
    )
    if source_entry["record_count"] > 8192:
        raise LabError("truth sample exceeds the 8192-record experiment bound")
    private_truth = run_root / "truth/truth-bundle.dxnp"
    truth_copy = _copy_truth_bundle(source_bundle, private_truth)
    with PackedBundleReader(private_truth) as truth_reader:
        source_truth_paths = truth_reader.paths()
        if len(source_truth_paths) != source_entry["record_count"]:
            raise LabError("private truth record count mismatch")
    record_limit = min(args.record_limit, len(source_truth_paths))

    setup_start = time.perf_counter()
    sample_root = run_root / "sample_payloads"
    sample, truth_paths = _materialize_sample(
        private_truth, sample_root, record_limit=record_limit
    )
    records = [
        (logical_path, sample_root / Path(*PurePosixPath(logical_path).parts))
        for logical_path in truth_paths
    ]
    # Construct the bounded immutable truth once, outside the timed A/B.  Both
    # catalog paths then consume exactly the same records and bytes while the
    # production source and its private full copy remain untouched.
    experiment_truth = run_root / "truth/experiment-truth-bundle.dxnp"
    create_bundle_from_records(records, experiment_truth)
    with PackedBundleReader(experiment_truth) as experiment_reader:
        if experiment_reader.paths() != truth_paths:
            raise LabError("bounded experiment truth changed logical order")
        experiment_truth_facts = {
            "bundle_id": experiment_reader.index["bundle_id"],
            "payload_sha256": experiment_reader.index["payload_sha256"],
            "bundle_bytes": experiment_reader._size,
            "record_count": experiment_reader.index["record_count"],
        }
    setup_seconds = _seconds(setup_start)

    legacy_stage_root = run_root / "legacy_staged/wave_000000"
    start = time.perf_counter()
    _build_staged_symlink_tree(records, legacy_stage_root)
    legacy_stage_seconds = _seconds(start)

    start = time.perf_counter()
    legacy_records, legacy_hashes = _collect_legacy_staged(
        legacy_stage_root, sample_root
    )
    legacy_collect_seconds = _seconds(start)
    if [path for path, _source in legacy_records] != list(truth_paths):
        raise LabError("legacy rglob collection changed logical order")

    start = time.perf_counter()
    legacy_counts = [_count_npy(legacy_stage_root) for _ in range(args.count_passes)]
    legacy_count_seconds = _seconds(start)
    if legacy_counts != [len(truth_paths)] * args.count_passes:
        raise LabError("legacy count pass differs from truth record count")

    legacy_catalog_root = run_root / "legacy_catalog"
    start = time.perf_counter()
    legacy_catalog_path = publish_template_epoch(
        legacy_catalog_root,
        0,
        legacy_records,
        chunk_records=len(truth_paths),
    )
    legacy_publish_seconds = _seconds(start)

    ref_manifest_path = run_root / "direct_ref_manifest.json"
    start = time.perf_counter()
    ref_manifest = _build_ref_manifest(experiment_truth, ref_manifest_path)
    direct_manifest_seconds = _seconds(start)
    if ref_manifest["record_count"] != len(truth_paths):
        raise LabError("manifest counter differs from truth record count")

    direct_catalog_root = run_root / "direct_catalog"
    start = time.perf_counter()
    direct_catalog_path = _publish_direct_catalog(
        ref_manifest_path, direct_catalog_root
    )
    direct_publish_seconds = _seconds(start)

    verify_start = time.perf_counter()
    legacy_facts = _catalog_facts(legacy_catalog_path)
    direct_facts = _catalog_facts(direct_catalog_path)
    for key in (
        "catalog_id",
        "record_count",
        "logical_order_sha256",
        "bundle_id",
        "payload_sha256",
        "delta_record_count",
        "total_record_count",
    ):
        if legacy_facts[key] != direct_facts[key]:
            raise LabError(f"legacy/direct catalog {key} mismatch")
    payload_verification = _verify_record_bytes(
        experiment_truth, legacy_catalog_path, direct_catalog_path
    )
    verification_seconds = _seconds(verify_start)

    crash_results = _run_crash_resume_suite(
        run_root / "crash_resume", ref_manifest_path, direct_facts
    )

    legacy_total = (
        legacy_stage_seconds
        + legacy_collect_seconds
        + legacy_count_seconds
        + legacy_publish_seconds
    )
    direct_total = direct_manifest_seconds + direct_publish_seconds
    if direct_total <= 0:
        raise LabError("non-positive direct fast-path duration")
    report = {
        "schema_version": 1,
        "kind": "dexonomy_catalog_fastpath_benchmark",
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "truth": {
            "catalog_path": str(args.truth_catalog.expanduser().resolve()),
            "catalog_id": source_catalog["catalog_id"],
            "source_bundle_ordinal": args.bundle_ordinal,
            "source_bundle_id": source_entry["bundle_id"],
            "source_payload_sha256": source_entry["payload_sha256"],
            "source_record_count": source_entry["record_count"],
            "requested_record_limit": args.record_limit,
            **experiment_truth_facts,
            "production_source_link_count_unchanged_by_design": True,
            **truth_copy,
            **sample,
        },
        "setup": {
            "materialize_exact_sample_seconds_excluded_from_ab": setup_seconds,
            "reason": (
                "one-time lab fixture extraction and bounded truth repack; real legacy "
                "grasp outputs already exist as files and the future direct path already "
                "owns a result bundle"
            ),
        },
        "legacy": {
            "stage_symlinks_seconds": legacy_stage_seconds,
            "collect_rglob_resolve_sha_seconds": legacy_collect_seconds,
            "count_passes": args.count_passes,
            "count_walks_seconds": legacy_count_seconds,
            "publish_bundle_catalog_seconds": legacy_publish_seconds,
            "total_stage_seconds": legacy_total,
            "per_record_sha_count": len(legacy_hashes),
            "counts": legacy_counts,
        },
        "direct": {
            "publish_ref_manifest_counter_seconds": direct_manifest_seconds,
            "adopt_bundle_publish_catalog_seconds": direct_publish_seconds,
            "total_stage_seconds": direct_total,
            "manifest_id": ref_manifest["manifest_id"],
            "manifest_record_count": ref_manifest["record_count"],
            "payload_rehash_count": 0,
            "per_record_symlink_count": 0,
            "recursive_count_walks": 0,
        },
        "speedup": {
            "full_catalog_stage_legacy_over_direct": legacy_total / direct_total,
            "seconds_saved_per_sample": legacy_total - direct_total,
            "fraction_removed": 1.0 - direct_total / legacy_total,
            "excludes_fixture_materialization_and_posthoc_exactness_verification": True,
        },
        "exactness": {
            "legacy_catalog": {
                key: value
                for key, value in legacy_facts.items()
                if key != "logical_paths"
            },
            "direct_catalog": {
                key: value
                for key, value in direct_facts.items()
                if key != "logical_paths"
            },
            "logical_order_equal": True,
            "catalog_id_equal": True,
            "bundle_id_equal": True,
            "payload_sha256_equal": True,
            "counter_equal": True,
            **payload_verification,
            "verification_seconds_excluded_from_ab": verification_seconds,
        },
        "crash_resume": crash_results,
        "warnings": [
            "This is one real 8192-or-fewer-record bundle, not a full Epoch wall-time A/B.",
            "Direct adoption assumes upstream result bundles are immutable and eligible refs are pinned by a committed manifest.",
            "The benchmark measures shared-filesystem metadata plus bundle publication; fixture extraction and posthoc verification are excluded symmetrically.",
        ],
    }
    report_path = run_root / "report.json"
    _atomic_no_replace(
        report_path,
        _canonical_json_bytes(report),
        fault_prefix="report",
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--truth-catalog", type=Path, default=DEFAULT_TRUTH_CATALOG)
    parser.add_argument("--bundle-ordinal", type=int, default=0)
    parser.add_argument("--record-limit", type=int, default=512)
    parser.add_argument("--count-passes", type=int, default=4)
    args = parser.parse_args()
    if args.bundle_ordinal < 0:
        parser.error("--bundle-ordinal must be non-negative")
    if not 1 <= args.record_limit <= 8192:
        parser.error("--record-limit must be in [1, 8192]")
    if not 1 <= args.count_passes <= 16:
        parser.error("--count-passes must be in [1, 16]")
    return args


def main() -> None:
    report = run(parse_args())
    summary = {
        "host": report["host"],
        "record_count": report["truth"]["record_count"],
        "legacy_seconds": report["legacy"]["total_stage_seconds"],
        "direct_seconds": report["direct"]["total_stage_seconds"],
        "stage_speedup": report["speedup"][
            "full_catalog_stage_legacy_over_direct"
        ],
        "catalog_id": report["exactness"]["direct_catalog"]["catalog_id"],
        "crash_resume_passes": sum(
            bool(item["pass"]) for item in report["crash_resume"]
        ),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
