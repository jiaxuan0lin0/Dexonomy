#!/usr/bin/env python3
"""Lab-only exact gate for an append-only processed Sharpa template bank.

The production :class:`HandTemplateLoader` decodes and runs MuJoCo forward
kinematics for every record in the cumulative template catalog every time an
epoch starts.  This file deliberately does not modify that loader.  It tests a
candidate representation in which the original template and every catalog
epoch delta are processed once, atomically published, and subsequently loaded
as contiguous arrays in global-ID order.

The gate is intentionally conservative:

* a shard is addressed by the immutable source catalog-node identity;
* preprocessing code, XML, skeleton, original-template and runtime identities
  are part of the bank namespace;
* every array file is SHA-256 checked when it is loaded;
* logical-path order is re-derived from the validated source catalog and
  compared with the committed path digest;
* no incomplete staging directory is ever consumed; and
* equality means identical dtype, shape and raw C-order element bytes.

Only paths below ``tools/accel_lab`` and the caller-selected output directory
are written.  This is not a production entry point.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import re
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Mapping

# Direct ``python tools/accel_lab/...`` execution otherwise exposes only the
# accel_lab directory, while the catalog publisher lives in the repository's
# ``tools`` namespace.
REPO_IMPORT_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_IMPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_IMPORT_ROOT))

import mujoco
import numpy as np
import torch
import transforms3d

from dexonomy.data.hand_loader import HandTemplateLoader
from dexonomy.sim import HandCfg, MuJoCo_VisEnv
from dexonomy.util.file_util import load_yaml
from dexonomy.util.np_util import np_array32
from dexonomy.util.template_catalog import TemplateCatalogReader, TemplateRef
from tools.template_catalog import publish_template_epoch_from_raw_records


SCHEMA_VERSION = 1
KIND = "dexonomy_lab_processed_template_delta_bank"
FIELDS = (
    "grasp_qpos",
    "rot_c2h",
    "trans_c2h",
    "hand_cpn_c",
    "hand_skt_h",
    "n_evo",
)
CODE_IDENTITY_FILES = (
    "dexonomy/data/hand_loader.py",
    "dexonomy/sim/basic.py",
    "dexonomy/sim/mujoco_env.py",
    "dexonomy/util/np_util.py",
)


class GateError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise GateError(message)


def canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode("utf-8")


def json_identity(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(4 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def safe_directory(path: Path) -> Path:
    requested = path.expanduser()
    require(not requested.is_symlink(), f"directory must not be a symlink: {path}")
    requested.mkdir(parents=True, exist_ok=True)
    require(requested.is_dir() and not requested.is_symlink(), f"unsafe directory: {path}")
    return requested.resolve()


def safe_regular_file(path: Path, label: str) -> Path:
    require(path.is_file() and not path.is_symlink(), f"{label} is not a regular file: {path}")
    return path.resolve()


def stable_digest(seed: int, namespace: str, value: object) -> bytes:
    payload = f"dexonomy-hand-loader-v1\0{seed}\0{namespace}\0{value}".encode("utf-8")
    return hashlib.sha256(payload).digest()


def logical_path_digest(paths: Iterable[str]) -> tuple[str, int, str | None, str | None]:
    digest = hashlib.sha256()
    count = 0
    first = None
    last = None
    for value in paths:
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        if first is None:
            first = value
        last = value
        count += 1
    return digest.hexdigest(), count, first, last


def _jsonable_extra(hand_data: Mapping[str, object]) -> dict[str, object]:
    result = {}
    for key in ("tmpl_name", "hand_cbody", "required_cbody"):
        value = hand_data[key]
        if isinstance(value, np.ndarray):
            value = value.tolist()
        result[key] = value
    # Prove this metadata is canonical JSON rather than silently accepting an
    # arbitrary pickle-only object.
    canonical_json_bytes(result)
    return result


def preprocessing_identity(
    repo: Path,
    xml_path: Path,
    skeleton_path: Path,
    initial_path: Path,
    template_name: str,
    seed: int,
) -> dict[str, object]:
    code = {}
    for relative in CODE_IDENTITY_FILES:
        source = safe_regular_file(repo / relative, f"preprocessing source {relative}")
        code[relative] = sha256_file(source)
    cpu_lines = []
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith(("model name", "flags", "Features")):
                cpu_lines.append(line)
        cpu_lines = sorted(set(cpu_lines))
    value = {
        "identity_version": 1,
        "template_name": template_name,
        "deterministic_seed": seed,
        "deterministic_contact_namespace": "snapshot/{logical_path}",
        "initial_contact_namespace": f"initial/{template_name}.npy",
        "xml_sha256": sha256_file(xml_path),
        "skeleton_sha256": sha256_file(skeleton_path),
        "initial_template_sha256": sha256_file(initial_path),
        "code_sha256": code,
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "mujoco": mujoco.__version__,
            "transforms3d": transforms3d.__version__,
            "machine": platform.machine(),
            "libc": list(platform.libc_ver()),
            # MuJoCo/Numpy may dispatch different native kernels on different
            # CPUs.  Until a cross-architecture raw-exact gate proves reuse is
            # safe, conservatively keep such banks in separate namespaces.
            "cpu_signature_sha256": hashlib.sha256(
                "\n".join(cpu_lines).encode("utf-8")
            ).hexdigest(),
        },
    }
    value["identity_sha256"] = json_identity(value)
    return value


@dataclass
class PreparedBank:
    fields: dict[str, np.ndarray]
    hand_paths: tuple[str, ...]
    extra_info: dict[str, object]
    seconds: float
    timing: dict[str, float]


@dataclass(frozen=True)
class EpochRange:
    epoch: int
    start: int
    stop: int
    node: dict[str, object]
    complete: bool


def catalog_ranges(reader: TemplateCatalogReader, limit: int | None) -> list[EpochRange]:
    stop_limit = reader.record_count if limit is None else min(limit, reader.record_count)
    require(stop_limit >= 0, "record limit cannot be negative")
    ranges = []
    running = 0
    for _path, raw_node in reader._nodes:  # lab audit of the validated reader chain
        node = json.loads(json.dumps(raw_node))
        node_stop = int(node["total_record_count"])
        node_start = node_stop - int(node["delta_record_count"])
        require(node_start == running, "catalog node ranges are not contiguous")
        selected_stop = min(node_stop, stop_limit)
        if selected_stop > node_start:
            ranges.append(
                EpochRange(
                    epoch=int(node["epoch"]),
                    start=node_start,
                    stop=selected_stop,
                    node=node,
                    complete=selected_stop == node_stop,
                )
            )
        running = node_stop
        if running >= stop_limit:
            break
    require(sum(item.stop - item.start for item in ranges) == stop_limit, "catalog range coverage mismatch")
    return ranges


class Preparer:
    def __init__(
        self,
        xml_path: Path,
        skeleton_path: Path,
        seed: int,
        skeleton: Mapping[str, object] | None = None,
    ):
        self.env = MuJoCo_VisEnv(hand_cfg=HandCfg(xml_path=str(xml_path)))
        # ruamel's module-level loader used by ``load_yaml`` is not thread
        # safe.  Parallel workers therefore receive one mapping parsed by the
        # caller thread; they only iterate over this immutable input.
        if skeleton is None:
            skeleton = load_yaml(str(skeleton_path))
        skeleton_data = []
        skeleton_body_ids = []
        for body_name, points in skeleton.items():
            skeleton_data.extend(points)
            skeleton_body_ids.extend([self.env.get_body_id(body_name)] * len(points))
        loader = object.__new__(HandTemplateLoader)
        loader.skt_data = np_array32(skeleton_data)
        loader.skt_bid = np.array(skeleton_body_ids)
        loader.deterministic_seed = int(seed)
        self.loader = loader

    def prepare(
        self,
        hand_data: Mapping[str, object],
        source_path: str,
        deterministic_key: str,
    ) -> dict[str, object]:
        return self.loader._prepare_hand_data(
            self.env,
            hand_data,
            source_path=source_path,
            deterministic_key=deterministic_key,
        )


def _field_arrays(records: list[dict[str, object]]) -> dict[str, np.ndarray]:
    require(bool(records), "cannot stack an empty record list without a field schema")
    result = {}
    for field in FIELDS:
        values = [np.asarray(record[field]) for record in records]
        result[field] = np.stack(values, axis=0)
    return result


def prepare_baseline(
    catalog_path: Path,
    xml_path: Path,
    skeleton_path: Path,
    initial_path: Path,
    template_name: str,
    seed: int,
    limit: int | None,
) -> PreparedBank:
    started = time.perf_counter()
    timing = {}
    point = time.perf_counter()
    preparer = Preparer(xml_path, skeleton_path, seed)
    timing["mujoco_and_skeleton_seconds"] = time.perf_counter() - point
    point = time.perf_counter()
    initial_raw = np.load(initial_path, allow_pickle=True).item()
    initial = preparer.prepare(
        initial_raw,
        source_path=str(initial_path),
        deterministic_key=f"initial/{template_name}.npy",
    )
    extra = _jsonable_extra(initial)
    timing["initial_seconds"] = time.perf_counter() - point
    records = [initial]
    paths = [str(initial_path)]
    point = time.perf_counter()
    with TemplateCatalogReader(catalog_path) as reader:
        count = reader.record_count if limit is None else min(limit, reader.record_count)
        timing["catalog_open_seconds"] = time.perf_counter() - point
        decode_seconds = 0.0
        prepare_seconds = 0.0
        for ref in reader.iter_refs(0, count):
            tick = time.perf_counter()
            raw = reader.load_dict(ref)
            decode_seconds += time.perf_counter() - tick
            tick = time.perf_counter()
            source = f"{catalog_path}::{ref.logical_path}"
            record = preparer.prepare(
                raw,
                source_path=source,
                deterministic_key=f"snapshot/{ref.logical_path}",
            )
            prepare_seconds += time.perf_counter() - tick
            require(_jsonable_extra(record) == extra, f"template metadata differs: {ref.logical_path}")
            records.append(record)
            paths.append(source)
    timing["record_decode_seconds"] = decode_seconds
    timing["record_prepare_seconds"] = prepare_seconds
    point = time.perf_counter()
    fields = _field_arrays(records)
    timing["stack_seconds"] = time.perf_counter() - point
    total = time.perf_counter() - started
    return PreparedBank(fields, tuple(paths), extra, total, timing)


def _manifest_with_id(value: dict[str, object]) -> dict[str, object]:
    value = dict(value)
    value["manifest_id"] = json_identity(value)
    return value


def _shard_name(item: EpochRange) -> str:
    suffix = "full" if item.complete else "prefix"
    return (
        f"delta-e{item.epoch:06d}-{str(item.node['catalog_id'])[:16]}-"
        f"g{item.start:012d}-{item.stop:012d}-{suffix}"
    )


def _field_manifest(stage: Path, arrays: Mapping[str, np.ndarray]) -> dict[str, object]:
    result = {}
    for field in FIELDS:
        array = np.ascontiguousarray(arrays[field])
        destination = stage / f"{field}.npy"
        with destination.open("wb") as stream:
            np.save(stream, array, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        result[field] = {
            "file": destination.name,
            "dtype": array.dtype.str,
            "shape": list(array.shape),
            "element_nbytes": int(array.nbytes),
            "file_nbytes": destination.stat().st_size,
            "file_sha256": sha256_file(destination),
            "element_sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
        }
    return result


def publish_shard(
    root: Path,
    name: str,
    arrays: Mapping[str, np.ndarray],
    manifest_base: dict[str, object],
    fault: Callable[[str, dict[str, object]], None] | None = None,
) -> tuple[Path, bool]:
    final = root / name
    if final.exists() or final.is_symlink():
        require(final.is_dir() and not final.is_symlink(), f"published shard is unsafe: {final}")
        return final.resolve(), True
    staging_root = safe_directory(root / ".staging")
    stage = staging_root / f".{name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    stage.mkdir(mode=0o700)
    fields = _field_manifest(stage, arrays)
    if fault:
        fault("after_fields_fsync", {"name": name, "stage": str(stage)})
    manifest = _manifest_with_id(
        {
            "schema_version": SCHEMA_VERSION,
            "kind": KIND,
            **manifest_base,
            "fields": fields,
        }
    )
    manifest_path = stage / "manifest.json"
    with manifest_path.open("wb") as stream:
        stream.write(canonical_json_bytes(manifest))
        stream.flush()
        os.fsync(stream.fileno())
    fsync_directory(stage)
    if fault:
        fault("after_manifest_fsync", {"name": name, "stage": str(stage)})
    try:
        os.rename(stage, final)
    except FileExistsError:
        require(final.is_dir() and not final.is_symlink(), f"publisher race produced unsafe shard: {final}")
        return final.resolve(), True
    fsync_directory(root)
    if fault:
        fault("after_publish", {"name": name, "final": str(final)})
    return final.resolve(), False


def read_manifest(directory: Path) -> dict[str, object]:
    require(directory.is_dir() and not directory.is_symlink(), f"shard is missing or unsafe: {directory}")
    path = safe_regular_file(directory / "manifest.json", "shard manifest")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise GateError(f"cannot decode shard manifest: {path}") from exc
    require(isinstance(value, dict), f"shard manifest is not an object: {path}")
    claimed = value.get("manifest_id")
    identity_value = dict(value)
    identity_value.pop("manifest_id", None)
    require(claimed == json_identity(identity_value), f"shard manifest identity mismatch: {path}")
    require(value.get("schema_version") == SCHEMA_VERSION and value.get("kind") == KIND, f"unsupported shard: {path}")
    return value


def validate_shard(
    directory: Path,
    expected: Mapping[str, object],
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    manifest = read_manifest(directory)
    for key, value in expected.items():
        require(manifest.get(key) == value, f"shard {key} mismatch at {directory}")
    field_meta = manifest.get("fields")
    require(isinstance(field_meta, dict) and set(field_meta) == set(FIELDS), f"invalid field set: {directory}")
    arrays = {}
    allowed_names = {"manifest.json"}
    for field in FIELDS:
        meta = field_meta[field]
        require(isinstance(meta, dict), f"invalid {field} metadata")
        filename = meta.get("file")
        require(filename == f"{field}.npy", f"unsafe field filename: {filename!r}")
        path = safe_regular_file(directory / filename, f"bank field {field}")
        allowed_names.add(filename)
        require(path.stat().st_size == meta.get("file_nbytes"), f"field size mismatch: {path}")
        require(sha256_file(path) == meta.get("file_sha256"), f"field SHA mismatch: {path}")
        array = np.load(path, allow_pickle=False)
        require(array.dtype.str == meta.get("dtype"), f"field dtype mismatch: {path}")
        require(list(array.shape) == meta.get("shape"), f"field shape mismatch: {path}")
        require(array.flags.c_contiguous, f"field is not contiguous: {path}")
        require(array.nbytes == meta.get("element_nbytes"), f"element bytes mismatch: {path}")
        require(hashlib.sha256(array.tobytes(order="C")).hexdigest() == meta.get("element_sha256"), f"element SHA mismatch: {path}")
        arrays[field] = array
    actual_names = {entry.name for entry in os.scandir(directory)}
    require(actual_names == allowed_names, f"unexpected shard entries: {sorted(actual_names - allowed_names)}")
    return arrays, manifest


def _parallel_prepare_records(
    reader: TemplateCatalogReader,
    refs: Iterable[TemplateRef],
    xml_path: Path,
    skeleton_path: Path,
    seed: int,
    catalog_path: Path,
    expected_extra: Mapping[str, object],
    workers: int,
) -> Iterator[tuple[TemplateRef, dict[str, object]]]:
    require(workers >= 1, "worker count must be positive")
    local = threading.local()
    skeleton = load_yaml(str(skeleton_path))

    def work(payload: tuple[TemplateRef, dict[str, object]]):
        ref, raw = payload
        if not hasattr(local, "preparer"):
            local.preparer = Preparer(
                xml_path, skeleton_path, seed, skeleton=skeleton
            )
        result = local.preparer.prepare(
            raw,
            source_path=f"{catalog_path}::{ref.logical_path}",
            deterministic_key=f"snapshot/{ref.logical_path}",
        )
        require(_jsonable_extra(result) == expected_extra, f"template metadata differs: {ref.logical_path}")
        return ref, result

    # Decode through the single validated reader in the caller thread.  The
    # bounded ordered future queue overlaps exact-record decoding with FK while
    # keeping both memory use and global-ID commit order deterministic.
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pending: deque[concurrent.futures.Future] = deque()
        window = max(8, workers * 4)
        for ref in refs:
            raw = reader.load_dict(ref)
            pending.append(pool.submit(work, (ref, raw)))
            if len(pending) >= window:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def build_bank(
    bank_root: Path,
    repo: Path,
    catalog_path: Path,
    xml_path: Path,
    skeleton_path: Path,
    initial_path: Path,
    template_name: str,
    seed: int,
    limit: int | None,
    workers: int,
    fault: Callable[[str, dict[str, object]], None] | None = None,
) -> dict[str, object]:
    started = time.perf_counter()
    root = safe_directory(bank_root)
    semantics = preprocessing_identity(repo, xml_path, skeleton_path, initial_path, template_name, seed)
    namespace = safe_directory(root / f"sem-{semantics['identity_sha256']}")

    main_preparer = Preparer(xml_path, skeleton_path, seed)
    initial_raw = np.load(initial_path, allow_pickle=True).item()
    initial = main_preparer.prepare(
        initial_raw,
        source_path=str(initial_path),
        deterministic_key=f"initial/{template_name}.npy",
    )
    extra = _jsonable_extra(initial)
    base_arrays = {field: np.asarray(initial[field])[None] for field in FIELDS}
    base_name = f"base-{semantics['initial_template_sha256'][:16]}"
    base_manifest = {
        "shard_type": "base",
        "semantics_sha256": semantics["identity_sha256"],
        "template_name": template_name,
        "deterministic_seed": seed,
        "global_start": 0,
        "global_stop": 1,
        "record_count": 1,
        "source_identity": {
            "initial_template_sha256": semantics["initial_template_sha256"]
        },
        "logical_path_sha256": logical_path_digest(
            [f"initial/{template_name}.npy"]
        )[0],
        "logical_path_first": f"initial/{template_name}.npy",
        "logical_path_last": f"initial/{template_name}.npy",
        "extra_info": extra,
        "extra_info_sha256": json_identity(extra),
    }
    _base, base_reused = publish_shard(
        namespace,
        base_name,
        base_arrays,
        base_manifest,
        fault=None,
    )
    validate_shard(_base, base_manifest)
    del main_preparer

    built = []
    reused = []
    with TemplateCatalogReader(catalog_path) as reader:
        for item in catalog_ranges(reader, limit):
            name = _shard_name(item)
            final = namespace / name
            labels = [ref.logical_path for ref in reader.iter_refs(item.start, item.stop)]
            path_sha, path_count, path_first, path_last = logical_path_digest(labels)
            require(path_count == item.stop - item.start, "logical path count mismatch")
            source_identity = {
                "catalog_node_id": item.node["catalog_id"],
                "previous_catalog_id": item.node["previous_catalog_id"],
                "epoch": item.epoch,
                "delta_record_count": item.node["delta_record_count"],
                "total_record_count": item.node["total_record_count"],
                "bundles_sha256": json_identity(item.node["bundles"]),
            }
            expected = {
                "shard_type": "catalog_delta",
                "semantics_sha256": semantics["identity_sha256"],
                "template_name": template_name,
                "deterministic_seed": seed,
                "global_start": item.start + 1,
                "global_stop": item.stop + 1,
                "record_count": item.stop - item.start,
                "source_identity": source_identity,
                "logical_path_sha256": path_sha,
                "logical_path_first": path_first,
                "logical_path_last": path_last,
                "extra_info": extra,
                "extra_info_sha256": json_identity(extra),
            }
            if final.exists() or final.is_symlink():
                validate_shard(final, expected)
                reused.append(name)
                continue
            record_count = item.stop - item.start
            arrays = {
                field: np.empty(
                    (record_count,) + tuple(base_arrays[field].shape[1:]),
                    dtype=base_arrays[field].dtype,
                )
                for field in FIELDS
            }
            processed_count = 0
            for ref, record in _parallel_prepare_records(
                reader,
                reader.iter_refs(item.start, item.stop),
                xml_path,
                skeleton_path,
                seed,
                catalog_path,
                extra,
                workers,
            ):
                require(
                    ref.global_id == item.start + processed_count,
                    "parallel preprocessing changed global order",
                )
                for field in FIELDS:
                    value = np.asarray(record[field])
                    require(
                        value.dtype == arrays[field].dtype,
                        f"{field} dtype changed at global ID {ref.global_id}",
                    )
                    require(
                        value.shape == arrays[field].shape[1:],
                        f"{field} shape changed at global ID {ref.global_id}",
                    )
                    arrays[field][processed_count] = value
                processed_count += 1
            require(processed_count == record_count, "processed delta count mismatch")
            _path, raced = publish_shard(namespace, name, arrays, expected, fault=fault)
            if raced:
                validate_shard(final, expected)
                reused.append(name)
            else:
                built.append(name)
    return {
        "seconds": time.perf_counter() - started,
        "namespace": str(namespace),
        "semantics": semantics,
        "base_reused": base_reused,
        "delta_built": built,
        "delta_reused": reused,
        "workers": workers,
    }


def load_bank(
    bank_root: Path,
    repo: Path,
    catalog_path: Path,
    xml_path: Path,
    skeleton_path: Path,
    initial_path: Path,
    template_name: str,
    seed: int,
    limit: int | None,
) -> PreparedBank:
    started = time.perf_counter()
    timing = {}
    point = time.perf_counter()
    semantics = preprocessing_identity(repo, xml_path, skeleton_path, initial_path, template_name, seed)
    namespace = bank_root.resolve() / f"sem-{semantics['identity_sha256']}"
    base_name = f"base-{semantics['initial_template_sha256'][:16]}"
    base_path_digest = logical_path_digest([f"initial/{template_name}.npy"])[0]
    base_expected = {
        "shard_type": "base",
        "semantics_sha256": semantics["identity_sha256"],
        "template_name": template_name,
        "deterministic_seed": seed,
        "global_start": 0,
        "global_stop": 1,
        "record_count": 1,
        "source_identity": {"initial_template_sha256": semantics["initial_template_sha256"]},
        "logical_path_sha256": base_path_digest,
        "logical_path_first": f"initial/{template_name}.npy",
        "logical_path_last": f"initial/{template_name}.npy",
    }
    base_arrays, base_manifest = validate_shard(namespace / base_name, base_expected)
    extra = base_manifest["extra_info"]
    require(base_manifest["extra_info_sha256"] == json_identity(extra), "base metadata hash mismatch")
    timing["identity_and_base_seconds"] = time.perf_counter() - point

    per_field = {field: [base_arrays[field]] for field in FIELDS}
    hand_paths = [str(initial_path)]
    point = time.perf_counter()
    with TemplateCatalogReader(catalog_path) as reader:
        timing["catalog_open_seconds"] = time.perf_counter() - point
        ranges = catalog_ranges(reader, limit)
        for item in ranges:
            labels = [ref.logical_path for ref in reader.iter_refs(item.start, item.stop)]
            path_sha, path_count, path_first, path_last = logical_path_digest(labels)
            source_identity = {
                "catalog_node_id": item.node["catalog_id"],
                "previous_catalog_id": item.node["previous_catalog_id"],
                "epoch": item.epoch,
                "delta_record_count": item.node["delta_record_count"],
                "total_record_count": item.node["total_record_count"],
                "bundles_sha256": json_identity(item.node["bundles"]),
            }
            expected = {
                "shard_type": "catalog_delta",
                "semantics_sha256": semantics["identity_sha256"],
                "template_name": template_name,
                "deterministic_seed": seed,
                "global_start": item.start + 1,
                "global_stop": item.stop + 1,
                "record_count": item.stop - item.start,
                "source_identity": source_identity,
                "logical_path_sha256": path_sha,
                "logical_path_first": path_first,
                "logical_path_last": path_last,
                "extra_info": extra,
                "extra_info_sha256": json_identity(extra),
            }
            arrays, _manifest = validate_shard(namespace / _shard_name(item), expected)
            for field in FIELDS:
                per_field[field].append(arrays[field])
            require(path_count == item.stop - item.start, "loaded logical path count mismatch")
            hand_paths.extend(f"{catalog_path}::{label}" for label in labels)
    point = time.perf_counter()
    fields = {field: np.ascontiguousarray(np.concatenate(parts, axis=0)) for field, parts in per_field.items()}
    timing["concatenate_seconds"] = time.perf_counter() - point
    total = time.perf_counter() - started
    return PreparedBank(fields, tuple(hand_paths), extra, total, timing)


def bank_raw_identity(bank: PreparedBank) -> dict[str, object]:
    return {
        field: {
            "dtype": bank.fields[field].dtype.str,
            "shape": list(bank.fields[field].shape),
            "raw_sha256": hashlib.sha256(bank.fields[field].tobytes(order="C")).hexdigest(),
            "nbytes": bank.fields[field].nbytes,
        }
        for field in FIELDS
    }


def assert_banks_exact(expected: PreparedBank, actual: PreparedBank, label: str) -> None:
    require(expected.hand_paths == actual.hand_paths, f"{label}: hand path order differs")
    require(expected.extra_info == actual.extra_info, f"{label}: extra metadata differs")
    for field in FIELDS:
        left = expected.fields[field]
        right = actual.fields[field]
        require(left.dtype == right.dtype, f"{label}: {field} dtype differs")
        require(left.shape == right.shape, f"{label}: {field} shape differs")
        require(left.tobytes(order="C") == right.tobytes(order="C"), f"{label}: {field} raw bytes differ")


def assert_sampling_exact(
    expected: PreparedBank,
    actual: PreparedBank,
    seed: int,
) -> list[dict[str, object]]:
    results = []
    for sample_key, shape in (
        ("processed-bank-gate/epoch=1/batch=A", (7, 64)),
        ("processed-bank-gate/epoch=9/batch=Z", (5, 127)),
    ):
        sample_seed = int.from_bytes(stable_digest(seed, "sample", sample_key)[:8], "big")
        generator = torch.Generator(device="cpu")
        generator.manual_seed(sample_seed)
        rand_id = torch.randint(0, len(expected.hand_paths), shape, generator=generator)
        ids = rand_id.numpy()
        for field in FIELDS:
            require(
                expected.fields[field][ids].tobytes(order="C")
                == actual.fields[field][ids].tobytes(order="C"),
                f"sampled {field} differs for {sample_key}",
            )
        results.append(
            {
                "sample_key": sample_key,
                "shape": list(shape),
                "rand_id_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
                "id_min": int(ids.min()),
                "id_max": int(ids.max()),
            }
        )
    return results


def tree_snapshot(path: Path) -> dict[str, dict[str, object]]:
    result = {}
    if not path.exists():
        return result
    for item in sorted(path.rglob("*")):
        if item.is_file() and not item.is_symlink():
            stat = item.stat()
            result[item.relative_to(path).as_posix()] = {
                "sha256": sha256_file(item),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "inode": stat.st_ino,
            }
    return result


def full_size_storage_gate(
    output: Path,
    sample: PreparedBank,
    total_records: int,
    catalog_path: Path,
) -> dict[str, object]:
    """Measure full-size bank I/O without preprocessing a large real sample.

    Rows are deterministic repeats of already raw-exact real rows.  Therefore
    this gate says nothing new about scientific equality; it measures only the
    exact byte volume, SHA validation, load and contiguous-copy costs of the
    final bank size.
    """

    require(total_records >= len(sample.hand_paths), "full-size storage gate cannot shrink")
    indices = np.arange(total_records, dtype=np.int64) % len(sample.hand_paths)
    arrays = {
        field: np.ascontiguousarray(sample.fields[field][indices]) for field in FIELDS
    }
    manifest = {
        "shard_type": "synthetic_full_size_io_projection",
        "semantics_sha256": "0" * 64,
        "template_name": "io-only-not-scientific-data",
        "deterministic_seed": 0,
        "global_start": 0,
        "global_stop": total_records,
        "record_count": total_records,
        "source_identity": {"real_row_raw_identity": bank_raw_identity(sample)},
        "logical_path_sha256": "0" * 64,
        "logical_path_first": None,
        "logical_path_last": None,
        "extra_info": {},
        "extra_info_sha256": json_identity({}),
    }
    directory, reused = publish_shard(
        safe_directory(output), "full-size-array-shard", arrays, manifest
    )
    del arrays

    validation_seconds = []
    concatenate_seconds = []
    field_bytes = 0
    for _ in range(2):
        started = time.perf_counter()
        loaded, _manifest = validate_shard(directory, manifest)
        validation_seconds.append(time.perf_counter() - started)
        field_bytes = sum(value.nbytes for value in loaded.values())
        started = time.perf_counter()
        contiguous = {
            field: np.ascontiguousarray(
                np.concatenate([value[:1], value[1:]], axis=0)
            )
            for field, value in loaded.items()
        }
        concatenate_seconds.append(time.perf_counter() - started)
        require(
            all(
                contiguous[field].tobytes(order="C")
                == loaded[field].tobytes(order="C")
                for field in FIELDS
            ),
            "full-size concatenate changed element bytes",
        )
        del contiguous, loaded

    catalog_metadata_seconds = []
    logical_identities = []
    for _ in range(2):
        started = time.perf_counter()
        with TemplateCatalogReader(catalog_path) as reader:
            identity = logical_path_digest(reader.iter_logical_paths())
        catalog_metadata_seconds.append(time.perf_counter() - started)
        logical_identities.append(identity)
    require(logical_identities[0] == logical_identities[1], "catalog metadata replay differs")
    conservative_seconds = (
        max(validation_seconds)
        + max(concatenate_seconds)
        + max(catalog_metadata_seconds)
    )
    return {
        "scientific_scope": "io_only_rows_repeat_raw_exact_real_sample",
        "records": total_records,
        "field_bytes": field_bytes,
        "field_mib": field_bytes / 1024**2,
        "publish_reused": reused,
        "validation_seconds": validation_seconds,
        "concatenate_seconds": concatenate_seconds,
        "catalog_open_validate_and_full_path_digest_seconds": catalog_metadata_seconds,
        "conservative_candidate_load_seconds": conservative_seconds,
        "logical_path_identity": {
            "sha256": logical_identities[0][0],
            "count": logical_identities[0][1],
            "first": logical_identities[0][2],
            "last": logical_identities[0][3],
        },
    }


def run_crash_gates(
    output: Path,
    common: dict[str, object],
    limit: int,
) -> dict[str, object]:
    results = {}
    for point in ("after_fields_fsync", "after_manifest_fsync", "after_publish"):
        root = output / point
        fired = False

        def inject(current: str, context: dict[str, object]) -> None:
            nonlocal fired
            if not fired and current == point and str(context.get("name", "")).startswith("delta-"):
                fired = True
                raise RuntimeError(f"injected crash at {point}")

        crashed = False
        try:
            build_bank(bank_root=root, limit=limit, fault=inject, **common)
        except RuntimeError as exc:
            require("injected crash" in str(exc), f"unexpected crash gate error: {exc}")
            crashed = True
        require(fired and crashed, f"fault point did not fire: {point}")
        visible_after_crash = True
        try:
            load_bank(bank_root=root, limit=limit, **{k: common[k] for k in (
                "repo", "catalog_path", "xml_path", "skeleton_path", "initial_path", "template_name", "seed"
            )})
        except GateError:
            visible_after_crash = False
        # The crash catalog deliberately has two deltas.  Even a valid first
        # delta is not a complete cumulative bank, so the full load must remain
        # unavailable until retry publishes/reuses the remaining delta.
        require(
            not visible_after_crash,
            f"incomplete cumulative bank became visible at {point}",
        )
        retry = build_bank(bank_root=root, limit=limit, fault=None, **common)
        if point == "after_publish":
            require(
                bool(retry["delta_reused"]),
                "retry did not recognize the atomically committed delta",
            )
        loaded = load_bank(bank_root=root, limit=limit, **{k: common[k] for k in (
            "repo", "catalog_path", "xml_path", "skeleton_path", "initial_path", "template_name", "seed"
        )})
        results[point] = {
            "unpublished_visible": visible_after_crash,
            "retry": retry,
            "loaded_records": len(loaded.hand_paths),
            "staging_entries": len(
                [path for path in root.rglob("*") if path.name.endswith(".tmp")]
            ),
        }
    return results


def make_two_epoch_real_catalog(source_catalog: Path, destination: Path, each: int) -> tuple[Path, Path]:
    require(each >= 1, "incremental record count must be positive")
    raw = []
    with TemplateCatalogReader(source_catalog) as reader:
        require(reader.record_count >= 2 * each, "source catalog is too small")
        for ref in reader.iter_refs(0, 2 * each):
            raw.append((ref.logical_path, reader.read_raw(ref)))
    cat0 = publish_template_epoch_from_raw_records(destination, 0, raw[:each], chunk_records=max(1, each))
    cat1 = publish_template_epoch_from_raw_records(
        destination,
        1,
        raw[each:],
        previous_catalog=cat0,
        chunk_records=max(1, each),
    )
    return cat0, cat1


def parse_production_timing(log_path: Path) -> dict[str, object]:
    if not log_path.is_file():
        return {"available": False}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    patterns = {
        "template": r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:,\d+)?)\].*Template name:",
        "catalog": r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:,\d+)?)\].*Catalog loaded ([0-9]+)/",
        "object": r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:,\d+)?)\].*Object number: ([0-9]+)",
    }
    matches = {key: re.search(pattern, text) for key, pattern in patterns.items()}
    if not all(matches.values()):
        return {"available": False, "reason": "timing markers missing"}

    from datetime import datetime

    def stamp(value: str) -> datetime:
        # Orchestrator shell markers have whole seconds while Python logging
        # uses comma-separated microseconds; both legitimately occur in the
        # same combined log.
        return datetime.fromisoformat(value.replace(",", "."))

    template_time = stamp(matches["template"].group(1))
    catalog_time = stamp(matches["catalog"].group(1))
    object_time = stamp(matches["object"].group(1))
    loader = (catalog_time - template_time).total_seconds()
    object_scan = (object_time - catalog_time).total_seconds()
    epoch0_fixed = None
    epoch0_path = Path(str(log_path).replace("/epoch_01/", "/epoch_00/"))
    if epoch0_path != log_path and epoch0_path.is_file():
        epoch0_text = epoch0_path.read_text(encoding="utf-8", errors="replace")
        epoch0_template = re.search(patterns["template"], epoch0_text)
        epoch0_loaded = re.search(
            r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:,\d+)?)\].*"
            r"Deterministic snapshot loaded",
            epoch0_text,
        )
        if epoch0_template and epoch0_loaded:
            epoch0_fixed = (
                stamp(epoch0_loaded.group(1)) - stamp(epoch0_template.group(1))
            ).total_seconds()
    all_timestamps = re.findall(
        r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:,\d+)?)\]", text
    )
    last_time = max(stamp(value) for value in all_timestamps)
    observed_after_loader_start = (last_time - template_time).total_seconds()
    require(observed_after_loader_start > 0, "production log has non-positive observed duration")
    result = {
        "available": True,
        "path": str(log_path),
        "evolved_records": int(matches["catalog"].group(2)),
        "object_records": int(matches["object"].group(2)),
        "loader_seconds": loader,
        "loader_segment_is_upper_bound": True,
        "post_loader_object_scan_seconds": object_scan,
        "serial_segment_seconds": loader + object_scan,
        "ideal_overlap_segment_seconds": max(loader, object_scan),
        "ideal_overlap_speedup": (loader + object_scan) / max(loader, object_scan),
        "observed_incomplete_runtime_after_loader_start_seconds": observed_after_loader_start,
        "loader_elimination_end_to_end_upper_fraction": loader / observed_after_loader_start,
        "loader_plus_object_scan_elimination_upper_fraction": (
            loader + object_scan
        )
        / observed_after_loader_start,
        "upper_bound_note": (
            "the log ended before the epoch completed, so the final-epoch fractions "
            "can only be lower"
        ),
        "strict_overlap_conditions": [
            "pin and hash the immutable sorted scene-path manifest before use",
            "use only deterministic private RNGs already present in ObjSampleDataset",
            "compare path order and source identity before consuming either result",
            "abort rather than fall back if either concurrent producer fails",
        ],
    }
    if epoch0_fixed is not None and 0 <= epoch0_fixed <= loader:
        result["epoch0_fixed_setup_plus_single_template_seconds"] = epoch0_fixed
        result["catalog_incremental_segment_seconds"] = loader - epoch0_fixed
        result["catalog_incremental_segment_note"] = (
            "epoch1 Template-name→Catalog-loaded minus the same-family epoch0 "
            "Template-name→single-template-loaded segment"
        )
    return result


def run_gate(args: argparse.Namespace) -> dict[str, object]:
    require(
        not torch.cuda.is_initialized(),
        "CPU-only processed-template gate began with an initialized CUDA context",
    )
    repo = args.repo.expanduser().resolve()
    catalog = safe_regular_file(args.catalog.expanduser(), "source catalog")
    xml_path = safe_regular_file(args.xml.expanduser(), "hand XML")
    skeleton_path = safe_regular_file(args.skeleton.expanduser(), "hand skeleton")
    initial_path = safe_regular_file(args.initial.expanduser(), "initial template")
    output = safe_directory(args.output)
    require(not (output / "report.json").exists(), "refusing to overwrite an existing gate report")
    with TemplateCatalogReader(catalog) as reader:
        count = min(args.records, reader.record_count)
        source_count = reader.record_count
        source_id = reader.catalog_id
    require(count >= 2, "at least two real records are required")
    before = {
        "catalog": sha256_file(catalog),
        "initial": sha256_file(initial_path),
        "xml": sha256_file(xml_path),
        "skeleton": sha256_file(skeleton_path),
    }
    common = {
        "repo": repo,
        "catalog_path": catalog,
        "xml_path": xml_path,
        "skeleton_path": skeleton_path,
        "initial_path": initial_path,
        "template_name": args.template_name,
        "seed": args.seed,
        "workers": args.workers,
    }

    build = build_bank(bank_root=output / "abba_bank", limit=count, fault=None, **common)
    # True ABBA: candidate construction is explicitly outside the measured
    # repeated-epoch startup interval.
    a1 = prepare_baseline(catalog, xml_path, skeleton_path, initial_path, args.template_name, args.seed, count)
    b1 = load_bank(
        output / "abba_bank", repo, catalog, xml_path, skeleton_path, initial_path,
        args.template_name, args.seed, count,
    )
    b2 = load_bank(
        output / "abba_bank", repo, catalog, xml_path, skeleton_path, initial_path,
        args.template_name, args.seed, count,
    )
    a2 = prepare_baseline(catalog, xml_path, skeleton_path, initial_path, args.template_name, args.seed, count)
    for label, candidate in (("A1/B1", b1), ("A1/B2", b2), ("A1/A2", a2)):
        assert_banks_exact(a1, candidate, label)
    sampling = assert_sampling_exact(a1, b1, args.seed)
    full_io = full_size_storage_gate(
        output / "full_size_storage_gate",
        a1,
        source_count + 1,
        catalog,
    )

    # Build a genuine two-node append-only catalog from exact real source
    # bytes.  Epoch 1 must reuse epoch 0 without touching any prior bank file.
    cat0, cat1 = make_two_epoch_real_catalog(catalog, output / "incremental_catalog", args.incremental_records)
    incremental_common = dict(common)
    incremental_common["catalog_path"] = cat0
    first_build = build_bank(bank_root=output / "incremental_bank", limit=None, fault=None, **incremental_common)
    namespace = Path(first_build["namespace"])
    first_snapshot = tree_snapshot(namespace)
    incremental_common["catalog_path"] = cat1
    second_build = build_bank(bank_root=output / "incremental_bank", limit=None, fault=None, **incremental_common)
    second_snapshot = tree_snapshot(namespace)
    for relative, metadata in first_snapshot.items():
        require(second_snapshot.get(relative) == metadata, f"epoch-1 build changed prior shard: {relative}")
    incremental_baseline = prepare_baseline(
        cat1, xml_path, skeleton_path, initial_path, args.template_name, args.seed, None
    )
    incremental_loaded = load_bank(
        output / "incremental_bank", repo, cat1, xml_path, skeleton_path,
        initial_path, args.template_name, args.seed, None,
    )
    assert_banks_exact(incremental_baseline, incremental_loaded, "two-epoch incremental")

    crash_common = dict(common)
    crash_common["catalog_path"] = cat1
    crash = run_crash_gates(output / "crash_gates", crash_common, 2 * args.incremental_records)
    after = {
        "catalog": sha256_file(catalog),
        "initial": sha256_file(initial_path),
        "xml": sha256_file(xml_path),
        "skeleton": sha256_file(skeleton_path),
    }
    require(before == after, "a source artifact changed during the gate")

    baseline_median = min(a1.seconds, a2.seconds)
    candidate_median = max(b1.seconds, b2.seconds)
    conservative_speedup = baseline_median / candidate_median
    bytes_per_template = sum(a1.fields[field][0].nbytes for field in FIELDS)
    full_bank_mib = (source_count + 1) * bytes_per_template / 1024**2
    def project_current(bank: PreparedBank) -> float:
        fixed = (
            bank.timing["mujoco_and_skeleton_seconds"]
            + bank.timing["initial_seconds"]
            + bank.timing["catalog_open_seconds"]
        )
        variable = max(0.0, bank.seconds - fixed)
        return fixed + variable * source_count / count

    def project_candidate(bank: PreparedBank) -> float:
        fixed = (
            bank.timing["identity_and_base_seconds"]
            + bank.timing["catalog_open_seconds"]
        )
        variable = max(0.0, bank.seconds - fixed)
        # Only field validation/read/hash/concatenation scales with bank bytes;
        # catalog validation is already full-catalog work even in a prefix gate.
        return fixed + variable * (source_count + 1) / (count + 1)

    projected_loader = min(project_current(a1), project_current(a2))
    small_gate_candidate_projection = max(
        project_candidate(b1), project_candidate(b2)
    )
    # Prefer the measured full byte-volume gate.  Add the small measured
    # preprocessing-identity/base-manifest cost that the I/O-only gate omits.
    projected_candidate = float(full_io["conservative_candidate_load_seconds"]) + max(
        b1.timing["identity_and_base_seconds"],
        b2.timing["identity_and_base_seconds"],
    )
    production = parse_production_timing(args.production_log.expanduser())
    if production.get("available"):
        measured_loader = float(
            production.get(
                "catalog_incremental_segment_seconds",
                production["loader_seconds"],
            )
        )
        production["projected_bank_load_seconds"] = projected_candidate
        production["projected_loader_component_speedup"] = measured_loader / projected_candidate
        production["seconds_saved_per_epoch"] = max(0.0, measured_loader - projected_candidate)
        production["integration_threshold_2pct_pass"] = (
            float(production["loader_elimination_end_to_end_upper_fraction"])
            >= 0.02
        )

    result = {
        "status": "go_lab_only_raw_exact",
        "scope": "lab_only_no_production_edits_no_gpu",
        "execution_resources": {
            "hostname": platform.node(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
            "slurm_step_gpus": os.environ.get("SLURM_STEP_GPUS"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cpu_affinity_count": len(os.sched_getaffinity(0)),
            "torch_cuda_initialized": torch.cuda.is_initialized(),
        },
        "source": {
            "catalog": str(catalog),
            "catalog_id": source_id,
            "catalog_records": source_count,
            "template_name": args.template_name,
            "source_identity_before": before,
            "source_identity_after": after,
        },
        "real_schema": {
            "bytes_per_template": bytes_per_template,
            "field_bytes_per_template": {
                field: a1.fields[field][0].nbytes for field in FIELDS
            },
            "projected_full_bank_mib": full_bank_mib,
        },
        "abba": {
            "records_evolved": count,
            "records_with_original": count + 1,
            "A1_current_seconds": a1.seconds,
            "B1_bank_seconds": b1.seconds,
            "B2_bank_seconds": b2.seconds,
            "A2_current_seconds": a2.seconds,
            "current_conservative_seconds": baseline_median,
            "bank_conservative_seconds": candidate_median,
            "conservative_component_speedup": conservative_speedup,
            "all_records_all_fields_raw_exact": True,
            "path_order_exact": True,
            "metadata_exact": True,
            "sampling": sampling,
            "current_timing_A1": a1.timing,
            "current_timing_A2": a2.timing,
            "bank_timing_B1": b1.timing,
            "bank_timing_B2": b2.timing,
            "raw_identity": bank_raw_identity(a1),
        },
        "candidate_build": build,
        "full_size_storage_gate": full_io,
        "incremental_chain": {
            "records_per_epoch": args.incremental_records,
            "epoch0_build": first_build,
            "epoch1_build": second_build,
            "prior_file_count": len(first_snapshot),
            "prior_files_unchanged_sha_size_mtime_inode": True,
            "two_epoch_all_records_raw_exact": True,
        },
        "crash_resume": crash,
        "projection_from_small_gate": {
            "linear_current_loader_seconds": projected_loader,
            "scaled_small_bank_load_seconds": small_gate_candidate_projection,
            "preferred_measured_full_size_bank_load_seconds": projected_candidate,
            "warning": (
                "current preprocessing is a small-sample projection; bank load uses "
                "a measured full-byte-volume I/O gate; production loader log is preferred"
            ),
        },
        "production_evidence_and_overlap_audit": production,
        "integration_decision_rule": {
            "production_integration_permitted": False,
            "reason": (
                "production's already-observed incomplete runtime makes even total "
                "loader elimination <2% end-to-end; final fraction is lower"
            ),
        },
    }
    report = output / "report.json"
    require(
        not torch.cuda.is_initialized(),
        "CPU-only processed-template gate initialized CUDA unexpectedly",
    )
    with report.open("wb") as stream:
        stream.write(canonical_json_bytes(result))
        stream.flush()
        os.fsync(stream.fileno())
    fsync_directory(output)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repo_default = Path(__file__).resolve().parents[2]
    hand = repo_default / "assets/hand/sharpa"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=repo_default)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--template-name", required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--xml", type=Path, default=hand / "right.xml")
    parser.add_argument("--skeleton", type=Path, default=hand / "skeleton.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--records", type=int, default=512)
    parser.add_argument("--incremental-records", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--production-log", type=Path, default=Path("/nonexistent"))
    args = parser.parse_args(argv)
    if args.records < 2 or args.incremental_records < 1 or args.workers < 1:
        parser.error("records/workers must be positive and records must be >=2")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_gate(args)
    print(canonical_json_bytes(result).decode("utf-8"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
