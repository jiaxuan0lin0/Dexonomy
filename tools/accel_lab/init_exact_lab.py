#!/usr/bin/env python3
"""Exactness-first acceleration lab for Dexonomy initialization.

This is deliberately an isolated experiment.  It imports the production
operators as an oracle, but writes only below
``output/optimization/crane5_accel_lab/init_*``.  The cumulative candidates
are:

1. reuse one deterministic object-sample cache across template families;
2. process two, then four equal-contact-count families in one matcher launch,
   while retaining each family's original 10-scene RNG key and filtering it
   independently;
3. serialize the already-proven payloads straight into an exact ``.dxnp``
   bundle, without first reading the small files back.

Every candidate is gated by decoded field equality and raw ``.npy`` SHA256.
The super-batch gates are not attempted unless the preceding cumulative gate
passes.  The default four Sharpa templates all have seven contacts, which is
required for a rectangular family super-batch.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import random
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, open_dict


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
ALLOWED_OUTPUT_ROOT = (
    REPO_ROOT / "output" / "optimization" / "crane5_accel_lab"
).resolve()
DEFAULT_FAMILIES = (
    "12_Precision_Disk",
    "18_Extensior_Type",
    "31_Ring",
    "32_Ventral",
)


def _import_production():
    # Imports are delayed until after CLI/path validation.  Importing Warp
    # initializes its runtime and should never happen for ``--help``.
    from dexonomy.data.hand_loader import HandTemplateLoader
    from dexonomy.data.obj_loader import get_object_dataloader, stable_seed
    from dexonomy.op.gen_init import (
        HandObjMatcher,
        InitFilter,
        _init_sample_key,
        operate_init,
    )
    from dexonomy.util.np_util import np_array32
    from dexonomy.util.warp_util import WarpCollisionEnv

    return {
        "HandTemplateLoader": HandTemplateLoader,
        "get_object_dataloader": get_object_dataloader,
        "stable_seed": stable_seed,
        "HandObjMatcher": HandObjMatcher,
        "InitFilter": InitFilter,
        "_init_sample_key": _init_sample_key,
        "operate_init": operate_init,
        "np_array32": np_array32,
        "WarpCollisionEnv": WarpCollisionEnv,
    }


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode("utf-8")


def _write_json_create(path: Path, payload: object) -> None:
    """Create an audit file without replacing an earlier experiment."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = _canonical_json_bytes(payload)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=False) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        os.close(descriptor)


def _validate_output_root(path: Path) -> Path:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ALLOWED_OUTPUT_ROOT)
    except ValueError as exc:
        raise ValueError(
            f"output must be below {ALLOWED_OUTPUT_ROOT}, got {resolved}"
        ) from exc
    if len(relative.parts) != 1 or not relative.name.startswith("init_"):
        raise ValueError(
            "the experiment must use one fresh crane5_accel_lab/init_* directory"
        )
    if resolved.exists() or resolved.is_symlink():
        raise FileExistsError(f"refusing to reuse experiment output: {resolved}")
    return resolved


def _reset_rng(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cuda_sync() -> None:
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()


@dataclass
class StageBook:
    samples: dict[str, list[float]] = field(
        default_factory=lambda: defaultdict(list)
    )

    @contextlib.contextmanager
    def measure(self, name: str, *, synchronize: bool = False):
        if synchronize:
            _cuda_sync()
        started = time.perf_counter()
        try:
            yield
        finally:
            if synchronize:
                _cuda_sync()
            self.samples[name].append(time.perf_counter() - started)

    def summary(self) -> dict[str, dict[str, float | int]]:
        result: dict[str, dict[str, float | int]] = {}
        for name, values in sorted(self.samples.items()):
            ordered = sorted(values)
            result[name] = {
                "count": len(values),
                "total_s": float(sum(values)),
                "mean_s": float(statistics.mean(values)),
                "median_s": float(statistics.median(values)),
                "min_s": float(ordered[0]),
                "max_s": float(ordered[-1]),
            }
        return result


class NvidiaSampler:
    """Low-rate node telemetry; raw rows are retained for auditability."""

    QUERY = (
        "index,uuid,name,memory.used,memory.total,utilization.gpu,power.draw,"
        "power.limit"
    )

    def __init__(self, interval_s: float = 0.25):
        self.interval_s = interval_s
        self.rows: list[dict[str, object]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample_once(self) -> None:
        command = [
            "nvidia-smi",
            f"--query-gpu={self.QUERY}",
            "--format=csv,noheader,nounits",
        ]
        try:
            proc = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=2,
            )
            row: dict[str, object] = {
                "monotonic_s": time.perf_counter(),
                "returncode": proc.returncode,
                "stdout": proc.stdout.strip().splitlines(),
            }
            if proc.stderr.strip():
                row["stderr"] = proc.stderr.strip()
            self.rows.append(row)
        except Exception as exc:  # telemetry must not invalidate a numeric run
            self.rows.append(
                {
                    "monotonic_s": time.perf_counter(),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample_once()

    def start(self) -> None:
        self._sample_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval_s * 3))
        self._sample_once()

    def summary(self) -> dict[str, object]:
        parsed: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for sample in self.rows:
            for line in sample.get("stdout", []):
                fields = [part.strip() for part in str(line).split(",")]
                if len(fields) != 8:
                    continue
                index, uuid, name, used, total, util, power, limit = fields
                numeric = {
                    "memory_used_mib": used,
                    "memory_total_mib": total,
                    "gpu_util_percent": util,
                    "power_w": power,
                    "power_limit_w": limit,
                }
                entry = parsed[f"{index}:{uuid}:{name}"]
                for key, value in numeric.items():
                    try:
                        entry[key].append(float(value))
                    except ValueError:
                        pass
        aggregates: dict[str, object] = {}
        for gpu, metrics in parsed.items():
            aggregates[gpu] = {
                key: {
                    "mean": float(statistics.mean(values)),
                    "max": float(max(values)),
                    "samples": len(values),
                }
                for key, values in metrics.items()
                if values
            }
        return {
            "interval_s": self.interval_s,
            "sample_count": len(self.rows),
            "gpus": aggregates,
        }


@contextlib.contextmanager
def _variant_telemetry(name: str, output_root: Path):
    sampler = NvidiaSampler()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    sampler.start()
    started = time.perf_counter()
    payload: dict[str, object] = {}
    try:
        yield payload
    finally:
        _cuda_sync()
        elapsed = time.perf_counter() - started
        sampler.stop()
        payload.update(
            {
                "name": name,
                "elapsed_s": elapsed,
                "nvidia_summary": sampler.summary(),
                "torch_peak_allocated_bytes": (
                    int(torch.cuda.max_memory_allocated())
                    if torch.cuda.is_available() and torch.cuda.is_initialized()
                    else None
                ),
                "torch_peak_reserved_bytes": (
                    int(torch.cuda.max_memory_reserved())
                    if torch.cuda.is_available() and torch.cuda.is_initialized()
                    else None
                ),
            }
        )
        _write_json_create(output_root / f"{name}_telemetry_raw.json", sampler.rows)


def _base_cfg(
    *, scenes: int, workers: int, seed: int, output_root: Path
) -> DictConfig:
    config_dir = REPO_ROOT / "dexonomy" / "config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name="base", overrides=["op=init", "hand=sharpa"])
    with open_dict(cfg):
        # Accessing the Hydra runtime interpolations outside a Hydra-launched
        # process is invalid, so pin the same values explicitly.
        cfg.op_name = "init"
        cfg.hand_name = "sharpa"
        cfg.asset_root = str((REPO_ROOT / "assets").resolve())
        cfg.save_root = str(output_root)
        cfg.save_dir = str(output_root)
        cfg.init_dir = str(output_root / "init_data")
        cfg.new_tmpl_dir = None
        cfg.n_worker = int(workers)
        cfg.init_gpu = [0]
        cfg.skip_done = False
        cfg.strict_worker_errors = True
        cfg.tmpl_snapshot_deterministic = True
        cfg.tmpl_snapshot_seed = int(seed)
        cfg.tmpl_catalog_path = None
        cfg.op.device = "cuda"
        cfg.op.epoch = 1
        cfg.op.epoch_offset = 0
        cfg.op.object.n_cfg = int(scenes)
        # This is the semantic RNG block size.  It remains ten for every
        # variant, including family super-batches.
        cfg.op.object.batch_size = 10
        cfg.op.filter.general.n_final = 10
    return cfg


def _cfg_for_family(base: DictConfig, family: str, init_root: Path) -> DictConfig:
    cfg = base.copy()
    with open_dict(cfg):
        cfg.tmpl_name = family
        cfg.init_dir = str(init_root)
    return cfg


def _all_template_names() -> set[str]:
    root = REPO_ROOT / "assets" / "hand" / "sharpa" / "init_tmpl"
    return {path.stem for path in root.glob("*.npy") if path.is_file()}


def _validate_families(families: Sequence[str]) -> None:
    if len(families) != 4 or len(set(families)) != 4:
        raise ValueError("this gate requires exactly four distinct template families")
    known = _all_template_names()
    missing = sorted(set(families) - known)
    if missing:
        raise ValueError(f"unknown Sharpa template families: {missing}")
    contact_counts = {}
    root = REPO_ROOT / "assets" / "hand" / "sharpa" / "init_tmpl"
    for family in families:
        data = np.load(root / f"{family}.npy", allow_pickle=True).item()
        contact_counts[family] = int(np.asarray(data["hand_cpn_w"]).shape[0])
    if len(set(contact_counts.values())) != 1:
        raise ValueError(
            "family super-batch requires equal contact counts; got "
            f"{contact_counts}"
        )


def _serialize_payload(payload: dict) -> bytes:
    stream = io.BytesIO()
    np.save(stream, payload)
    return stream.getvalue()


class PayloadSink:
    """Atomically materialize exact payload bytes and retain them for bundling."""

    def __init__(
        self,
        root: Path,
        *,
        retain_bytes: bool = False,
        stage_book: StageBook | None = None,
    ):
        self.root = root.resolve()
        self.retain_bytes = retain_bytes
        self.stage_book = stage_book
        self.records: list[tuple[str, bytes]] = []
        self.record_count = 0
        self.payload_bytes = 0

    def emit(self, logical_path: str, payload: dict) -> None:
        safe = _safe_logical_path(logical_path)
        serialize_context = (
            self.stage_book.measure("payload_serialize")
            if self.stage_book is not None
            else contextlib.nullcontext()
        )
        with serialize_context:
            raw = _serialize_payload(payload)
        destination = (self.root / PurePosixPath(safe)).resolve()
        try:
            destination.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"payload path escapes output root: {safe}") from exc
        commit_context = (
            self.stage_book.measure("small_file_commit")
            if self.stage_book is not None
            else contextlib.nullcontext()
        )
        with commit_context:
            destination.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
            )
            temporary = Path(temporary_name)
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                try:
                    os.link(temporary, destination)
                except FileExistsError as exc:
                    raise FileExistsError(
                        f"refusing to replace init payload: {destination}"
                    ) from exc
            finally:
                if temporary.exists():
                    temporary.unlink()
        self.record_count += 1
        self.payload_bytes += len(raw)
        if self.retain_bytes:
            self.records.append((safe, raw))


def _safe_logical_path(value: str) -> str:
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or "." in path.parts
        or ".." in path.parts
        or path.as_posix() != value
        or "\\" in value
    ):
        raise ValueError(f"unsafe logical payload path: {value!r}")
    return value


def _to_device(block: dict, device: str) -> dict:
    return {
        key: (
            value.to(device, non_blocking=True)
            if isinstance(value, torch.Tensor)
            else value
        )
        for key, value in block.items()
    }


def _object_block_fingerprint(block: dict) -> str:
    """Fingerprint every deterministic object-sample field used downstream."""
    digest = hashlib.sha256(b"DEXONOMY-INIT-OBJECT-CACHE-V1\0")

    def update(label: str, value: object) -> None:
        encoded = label.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        if isinstance(value, torch.Tensor):
            cpu = value.detach().cpu().contiguous()
            meta = f"torch:{cpu.dtype}:{tuple(cpu.shape)}".encode("ascii")
            digest.update(len(meta).to_bytes(8, "big"))
            digest.update(meta)
            digest.update(cpu.numpy().tobytes(order="C"))
        elif isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            meta = f"numpy:{array.dtype.str}:{array.shape}".encode("ascii")
            digest.update(len(meta).to_bytes(8, "big"))
            digest.update(meta)
            digest.update(array.tobytes(order="C"))
        elif key_is_mesh(label, value):
            name, mesh = value  # type: ignore[misc]
            update(label + "/name", str(name))
            update(label + "/vertices", np.asarray(mesh.vertices))
            update(label + "/faces", np.asarray(mesh.faces))
            update(label + "/face_normals", np.asarray(mesh.face_normals))
            update(label + "/vertex_normals", np.asarray(mesh.vertex_normals))
        elif isinstance(value, dict):
            for child_key in sorted(value):
                update(f"{label}/{child_key}", value[child_key])
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                update(f"{label}/{index}", child)
        elif value is None or isinstance(
            value, (str, int, float, bool, np.generic)
        ):
            raw = repr(value).encode("utf-8")
            digest.update(len(raw).to_bytes(8, "big"))
            digest.update(raw)
        else:
            raise TypeError(f"unsupported object-cache field {label}: {type(value)}")

    def key_is_mesh(_label: str, value: object) -> bool:
        return (
            isinstance(value, (list, tuple))
            and len(value) == 2
            and hasattr(value[1], "vertices")
            and hasattr(value[1], "faces")
        )

    for key in sorted(block):
        update(str(key), block[key])
    return digest.hexdigest()


def _load_object_cache(
    cfg: DictConfig, prod: dict[str, Any], book: StageBook
) -> tuple[list[dict], list[str]]:
    with book.measure("object_cache_loader_construct"):
        loader = prod["get_object_dataloader"](
            cfg.op.object,
            cfg.n_worker,
            deterministic_sampling=True,
            deterministic_seed=int(cfg.tmpl_snapshot_seed),
            epoch_id=int(cfg.op.epoch_offset),
        )
    blocks: list[dict] = []
    with book.measure("object_cache_materialize"):
        for block in loader:
            blocks.append(block)
    with book.measure("object_cache_fingerprint"):
        fingerprints = [_object_block_fingerprint(block) for block in blocks]
    return blocks, fingerprints


def _new_template_loader(cfg: DictConfig, family: str, prod: dict[str, Any]):
    return prod["HandTemplateLoader"](
        xml_path=cfg.hand.xml_path,
        skt_path=cfg.hand_skt_path,
        tmpl_name=family,
        init_tmpl_dir=cfg.init_tmpl_dir,
        new_tmpl_dir=None,
        max_data_buffer=cfg.tmpl_max_buf,
        n_worker=cfg.n_worker,
        deterministic_snapshot=True,
        deterministic_seed=int(cfg.tmpl_snapshot_seed),
        template_catalog_path=None,
    )


def _family_sample_key(
    cfg: DictConfig, family: str, block: dict, prod: dict[str, Any]
) -> str:
    return prod["_init_sample_key"](
        int(cfg.op.epoch_offset),
        family,
        [str(path) for path in block["scene_path"]],
    )


def _split_matcher_result(
    combined: dict[str, torch.Tensor],
    *,
    scene_count: int,
    total_h: int,
    start: int,
    width: int,
) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    for key, value in combined.items():
        if value.shape[0] != scene_count * total_h:
            raise RuntimeError(
                f"cannot split matcher field {key}: leading shape {value.shape}"
            )
        tail = value.shape[1:]
        view = value.reshape(scene_count, total_h, *tail)
        result[key] = view[:, start : start + width].contiguous().reshape(
            scene_count * width, *tail
        )
    return result


def _build_payloads(
    *,
    cfg: DictConfig,
    family: str,
    extra: dict[str, object],
    filtered: dict[str, torch.Tensor],
    obj_sample: dict,
    sink: PayloadSink,
    prod: dict[str, Any],
    book: StageBook,
) -> None:
    with book.measure("device_to_host", synchronize=True):
        # Matcher/filter outputs may intentionally remain attached to the
        # autograd graph.  Serialization is an observation boundary: detach
        # without changing storage values before copying to the host.
        host = {
            key: value.detach().cpu().numpy() for key, value in filtered.items()
        }
    epoch_id = int(cfg.op.epoch_offset)
    with book.measure("serialize_and_file_commit"):
        for count, raw_object_id in enumerate(host["obj_id"]):
            object_id = int(raw_object_id)
            scene_cfg = obj_sample["scene_cfg"][object_id]
            scene_id = str(scene_cfg["scene_id"])
            logical_path = (
                PurePosixPath(family)
                / PurePosixPath(scene_id)
                / f"{epoch_id}_{count}_grasp.npy"
            ).as_posix()
            payload = {
                "hand_name": cfg.hand_name,
                "tmpl_name": family,
                "hand_cbody": extra["hand_cbody"],
                "required_cbody": extra["required_cbody"],
                "grasp_qpos": np.concatenate(
                    [host["grasp_pose"][count], host["grasp_qpos"][count]]
                )[None],
                "obj_cpn_w": np.concatenate(
                    [host["obj_cp_w"][count], -host["obj_cn_w"][count]], axis=-1
                ),
                "hand_cpn_w": host["hand_cpn_w"][count],
                "ext_center": host["ext_center"][count],
                "ext_wrench": host["ext_wrench"][count],
                "scene_path": obj_sample["scene_path"][object_id],
                "n_evo": prod["np_array32"]([host["n_evo"][count]]),
                "obj_pose": host["obj_pose"][count],
                "obj_scale": host["obj_scale"][count],
            }
            sink.emit(logical_path, payload)


def _run_cached_scalar(
    *,
    cfg: DictConfig,
    families: Sequence[str],
    blocks: Sequence[dict],
    output_root: Path,
    prod: dict[str, Any],
    retain_bytes: bool,
) -> tuple[dict[str, object], PayloadSink]:
    book = StageBook()
    sink = PayloadSink(
        output_root, retain_bytes=retain_bytes, stage_book=book
    )
    device = "cuda:0"
    with book.measure("collision_env_construct", synchronize=True):
        coll_env = prod["WarpCollisionEnv"](device)
    matcher = prod["HandObjMatcher"](cfg.op.matcher, device, coll_env)
    init_filter = prod["InitFilter"](cfg.op.filter, device, coll_env)
    family_times: dict[str, float] = {}
    for family in families:
        started = time.perf_counter()
        with book.measure("template_loader_construct"):
            loader = _new_template_loader(cfg, family, prod)
        try:
            for block in blocks:
                sample_key = _family_sample_key(cfg, family, block, prod)
                with book.measure("object_to_device", synchronize=True):
                    obj_sample = _to_device(block, device)
                with book.measure("collision_env_load", synchronize=True):
                    coll_env.load(obj_sample["col_plane"], obj_sample["col_mesh"])
                with book.measure("template_sample", synchronize=True):
                    tmpl_sample = loader.get_batched_data(
                        obj_sample["rot_o2c_init"].shape[:2],
                        device,
                        sample_key=sample_key,
                    )
                with book.measure("matcher_100step", synchronize=True):
                    matched = matcher.forward(tmpl_sample, obj_sample)
                filter_seed = prod["stable_seed"](
                    int(cfg.tmpl_snapshot_seed), "filter", sample_key
                )
                with book.measure("filter", synchronize=True):
                    filtered = init_filter.forward(
                        matched, deterministic_seed=filter_seed
                    )
                _build_payloads(
                    cfg=cfg,
                    family=family,
                    extra=tmpl_sample,
                    filtered=filtered,
                    obj_sample=obj_sample,
                    sink=sink,
                    prod=prod,
                    book=book,
                )
        finally:
            loader.stop()
        _cuda_sync()
        family_times[family] = time.perf_counter() - started
    return (
        {
            "stages": book.summary(),
            "family_elapsed_s": family_times,
            "record_count": sink.record_count,
            "payload_bytes": sink.payload_bytes,
        },
        sink,
    )


def _combine_template_samples(samples: Sequence[dict]) -> tuple[dict, int]:
    numeric_keys = [
        key for key, value in samples[0].items() if isinstance(value, torch.Tensor)
    ]
    if not numeric_keys:
        raise RuntimeError("template sample has no tensor fields")
    for sample in samples[1:]:
        if [
            key for key, value in sample.items() if isinstance(value, torch.Tensor)
        ] != numeric_keys:
            raise RuntimeError("template tensor fields differ across families")
    widths = {int(sample[numeric_keys[0]].shape[1]) for sample in samples}
    if len(widths) != 1:
        raise RuntimeError(f"template sample widths differ: {sorted(widths)}")
    width = next(iter(widths))
    result = {
        key: torch.cat([sample[key] for sample in samples], dim=1)
        for key in numeric_keys
    }
    # Matcher does not consume these strings/lists, but keeping the first
    # values preserves its production input contract.
    for key, value in samples[0].items():
        if key not in result:
            result[key] = value
    return result, width


def _run_family_superbatch(
    *,
    cfg: DictConfig,
    families: Sequence[str],
    factor: int,
    blocks: Sequence[dict],
    output_root: Path,
    prod: dict[str, Any],
    retain_bytes: bool,
) -> tuple[dict[str, object], PayloadSink]:
    if factor not in (2, 4) or len(families) % factor:
        raise ValueError(f"invalid family super-batch factor {factor}")
    book = StageBook()
    sink = PayloadSink(
        output_root, retain_bytes=retain_bytes, stage_book=book
    )
    device = "cuda:0"
    with book.measure("collision_env_construct", synchronize=True):
        coll_env = prod["WarpCollisionEnv"](device)
    matcher = prod["HandObjMatcher"](cfg.op.matcher, device, coll_env)
    init_filter = prod["InitFilter"](cfg.op.filter, device, coll_env)
    loaders = {}
    with book.measure("template_loader_construct"):
        for family in families:
            loaders[family] = _new_template_loader(cfg, family, prod)
    group_times: list[dict[str, object]] = []
    try:
        for group_start in range(0, len(families), factor):
            group = tuple(families[group_start : group_start + factor])
            group_started = time.perf_counter()
            for block in blocks:
                sample_keys = {
                    family: _family_sample_key(cfg, family, block, prod)
                    for family in group
                }
                with book.measure("object_to_device", synchronize=True):
                    obj_sample = _to_device(block, device)
                with book.measure("collision_env_load", synchronize=True):
                    coll_env.load(obj_sample["col_plane"], obj_sample["col_mesh"])
                samples = []
                with book.measure("template_sample_independent_rng", synchronize=True):
                    for family in group:
                        samples.append(
                            loaders[family].get_batched_data(
                                obj_sample["rot_o2c_init"].shape[:2],
                                device,
                                sample_key=sample_keys[family],
                            )
                        )
                with book.measure("template_concat", synchronize=True):
                    combined_sample, width = _combine_template_samples(samples)
                scene_count = int(obj_sample["rot_o2c_init"].shape[0])
                total_h = factor * width
                # The production matcher takes its optimization variables from
                # the object sample.  Repeat only the two per-hypothesis fields
                # in the same family-major order as the concatenated template
                # tensors.  Scene-level meshes, poses, wrench, scale and RNG
                # keys remain untouched.
                matcher_obj_sample = dict(obj_sample)
                matcher_obj_sample["rot_o2c_init"] = torch.cat(
                    [obj_sample["rot_o2c_init"]] * factor, dim=1
                )
                matcher_obj_sample["trans_o2c_init"] = torch.cat(
                    [obj_sample["trans_o2c_init"]] * factor, dim=1
                )
                with book.measure(
                    f"matcher_100step_super{factor}", synchronize=True
                ):
                    combined_result = matcher.forward(
                        combined_sample, matcher_obj_sample
                    )
                for lane, (family, sample) in enumerate(zip(group, samples)):
                    with book.measure("split_family_view", synchronize=True):
                        matched = _split_matcher_result(
                            combined_result,
                            scene_count=scene_count,
                            total_h=total_h,
                            start=lane * width,
                            width=width,
                        )
                    filter_seed = prod["stable_seed"](
                        int(cfg.tmpl_snapshot_seed),
                        "filter",
                        sample_keys[family],
                    )
                    with book.measure("filter_independent_rng", synchronize=True):
                        filtered = init_filter.forward(
                            matched, deterministic_seed=filter_seed
                        )
                    _build_payloads(
                        cfg=cfg,
                        family=family,
                        extra=sample,
                        filtered=filtered,
                        obj_sample=obj_sample,
                        sink=sink,
                        prod=prod,
                        book=book,
                    )
                # Drop the large combined buffers before the next group/block.
                del combined_result, combined_sample, matcher_obj_sample, samples
            _cuda_sync()
            group_times.append(
                {
                    "families": list(group),
                    "elapsed_s": time.perf_counter() - group_started,
                }
            )
    finally:
        for loader in loaders.values():
            loader.stop()
    return (
        {
            "factor": factor,
            "stages": book.summary(),
            "group_elapsed_s": group_times,
            "record_count": sink.record_count,
            "payload_bytes": sink.payload_bytes,
        },
        sink,
    )


def _run_family_streambatch(
    *,
    cfg: DictConfig,
    families: Sequence[str],
    factor: int,
    blocks: Sequence[dict],
    output_root: Path,
    prod: dict[str, Any],
    retain_bytes: bool,
) -> tuple[dict[str, object], PayloadSink]:
    """Run original-H family lanes concurrently without tensor shape changes.

    Each lane owns its Warp environment, matcher, filter and CUDA stream.  The
    exact production matcher sees H=8192 and executes its 100 Python iterations
    unchanged.  The only new operation is independent-stream scheduling.
    """
    if factor not in (2, 4) or len(families) != factor:
        raise ValueError(
            f"stream gate requires exactly {factor} families, got {len(families)}"
        )
    book = StageBook()
    sink = PayloadSink(
        output_root, retain_bytes=retain_bytes, stage_book=book
    )
    device = "cuda:0"
    with book.measure("lane_construct", synchronize=True):
        streams = [torch.cuda.Stream(device=0) for _ in range(factor)]
        coll_envs = [prod["WarpCollisionEnv"](device) for _ in range(factor)]
        matchers = [
            prod["HandObjMatcher"](cfg.op.matcher, device, coll_envs[lane])
            for lane in range(factor)
        ]
        filters = [
            prod["InitFilter"](cfg.op.filter, device, coll_envs[lane])
            for lane in range(factor)
        ]
    loaders = {}
    with book.measure("template_loader_construct"):
        for family in families:
            loaders[family] = _new_template_loader(cfg, family, prod)
    try:
        for block in blocks:
            sample_keys = {
                family: _family_sample_key(cfg, family, block, prod)
                for family in families
            }
            with book.measure("object_to_device", synchronize=True):
                obj_sample = _to_device(block, device)
                lane_obj_samples = []
                for _lane in range(factor):
                    lane_obj = dict(obj_sample)
                    # HandObjMatcher aliases trans_o2c_init into an optimizer
                    # parameter and mutates it in place.  Sharing the object
                    # dictionary therefore races across streams.  A production
                    # family process owns these tensors independently; clone
                    # both per-hypothesis fields to reproduce that ownership.
                    lane_obj["rot_o2c_init"] = obj_sample[
                        "rot_o2c_init"
                    ].clone()
                    lane_obj["trans_o2c_init"] = obj_sample[
                        "trans_o2c_init"
                    ].clone()
                    lane_obj_samples.append(lane_obj)
            with book.measure("lane_collision_env_load", synchronize=True):
                for coll_env in coll_envs:
                    coll_env.load(obj_sample["col_plane"], obj_sample["col_mesh"])
            samples = []
            with book.measure("template_sample_independent_rng", synchronize=True):
                for family in families:
                    samples.append(
                        loaders[family].get_batched_data(
                            obj_sample["rot_o2c_init"].shape[:2],
                            device,
                            sample_key=sample_keys[family],
                        )
                    )

            parent_stream = torch.cuda.current_stream(device=0)
            matched_results = []
            with book.measure(
                f"matcher_100step_stream{factor}", synchronize=True
            ):
                for lane, sample in enumerate(samples):
                    streams[lane].wait_stream(parent_stream)
                    with torch.cuda.stream(streams[lane]):
                        matched_results.append(
                            matchers[lane].forward(
                                sample, lane_obj_samples[lane]
                            )
                        )
                for stream in streams:
                    parent_stream.wait_stream(stream)

            # Filters are kept lane-local and scalar-ordered.  In particular,
            # QP batch shape and every private padding/FPS RNG call are exactly
            # the production values.
            for lane, (family, sample, matched) in enumerate(
                zip(families, samples, matched_results)
            ):
                filter_seed = prod["stable_seed"](
                    int(cfg.tmpl_snapshot_seed), "filter", sample_keys[family]
                )
                with book.measure("filter_independent_rng", synchronize=True):
                    filtered = filters[lane].forward(
                        matched, deterministic_seed=filter_seed
                    )
                _build_payloads(
                    cfg=cfg,
                    family=family,
                    extra=sample,
                    filtered=filtered,
                    obj_sample=lane_obj_samples[lane],
                    sink=sink,
                    prod=prod,
                    book=book,
                )
            del matched_results, samples, lane_obj_samples
    finally:
        for loader in loaders.values():
            loader.stop()
    return (
        {
            "factor": factor,
            "families": list(families),
            "stages": book.summary(),
            "record_count": sink.record_count,
            "payload_bytes": sink.payload_bytes,
        },
        sink,
    )


def _run_oracle(
    *,
    base_cfg: DictConfig,
    families: Sequence[str],
    output_root: Path,
    seed: int,
    prod: dict[str, Any],
) -> dict[str, object]:
    family_times: dict[str, float] = {}
    for family in families:
        _reset_rng(seed)
        cfg = _cfg_for_family(base_cfg, family, output_root)
        started = time.perf_counter()
        prod["operate_init"](cfg)
        _cuda_sync()
        family_times[family] = time.perf_counter() - started
    inventory = list(sorted(output_root.rglob("*.npy")))
    return {
        "family_elapsed_s": family_times,
        "record_count": len(inventory),
        "file_bytes": int(sum(path.stat().st_size for path in inventory)),
    }


def _inventory(root: Path) -> dict[str, Path]:
    result = {}
    if not root.is_dir():
        return result
    for path in sorted(root.rglob("*.npy")):
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"unsafe candidate record: {path}")
        logical = path.relative_to(root).as_posix()
        if logical in result:
            raise RuntimeError(f"duplicate candidate logical path: {logical}")
        result[logical] = path
    return result


def _tree_sha_snapshot(root: Path) -> dict[str, object]:
    inventory = _inventory(root)
    entries = [
        {
            "path": logical,
            "bytes": inventory[logical].stat().st_size,
            "sha256": _sha256_file(inventory[logical]),
        }
        for logical in sorted(inventory)
    ]
    return {
        "root": str(root.resolve()),
        "record_count": len(entries),
        "entries": entries,
        "snapshot_sha256": _sha256_bytes(_canonical_json_bytes(entries)),
    }


def _value_equal(reference: object, candidate: object) -> tuple[bool, str | None]:
    if isinstance(reference, np.ndarray):
        if not isinstance(candidate, np.ndarray):
            return False, f"type {type(reference)} != {type(candidate)}"
        if reference.dtype != candidate.dtype:
            return False, f"dtype {reference.dtype} != {candidate.dtype}"
        if reference.shape != candidate.shape:
            return False, f"shape {reference.shape} != {candidate.shape}"
        if reference.dtype.hasobject:
            equal = np.array_equal(reference, candidate)
        else:
            equal = reference.tobytes(order="C") == candidate.tobytes(order="C")
        return (True, None) if equal else (False, "array bytes differ")
    if isinstance(reference, dict):
        if not isinstance(candidate, dict):
            return False, f"type {type(reference)} != {type(candidate)}"
        if list(reference) != list(candidate):
            return False, "mapping key/order differs"
        for key in reference:
            equal, reason = _value_equal(reference[key], candidate[key])
            if not equal:
                return False, f"{key}: {reason}"
        return True, None
    if isinstance(reference, (list, tuple)):
        if type(reference) is not type(candidate) or len(reference) != len(candidate):
            return False, "sequence type/length differs"
        for index, (left, right) in enumerate(zip(reference, candidate)):
            equal, reason = _value_equal(left, right)
            if not equal:
                return False, f"{index}: {reason}"
        return True, None
    if type(reference) is not type(candidate):
        return False, f"scalar type {type(reference)} != {type(candidate)}"
    try:
        equal = bool(reference == candidate)
    except Exception:
        equal = repr(reference) == repr(candidate)
    return (True, None) if equal else (False, f"{reference!r} != {candidate!r}")


def _aggregate_identity(records: Iterable[tuple[str, bytes]]) -> dict[str, object]:
    payload_hash = hashlib.sha256()
    content_hash = hashlib.sha256(b"DEXONOMY-INIT-LAB-PAYLOAD-V1\0")
    count = total = 0
    for logical_path, raw in records:
        encoded = logical_path.encode("utf-8")
        content_hash.update(struct.pack("<I", len(encoded)))
        content_hash.update(encoded)
        content_hash.update(struct.pack("<Q", len(raw)))
        content_hash.update(raw)
        payload_hash.update(raw)
        count += 1
        total += len(raw)
    return {
        "record_count": count,
        "payload_bytes": total,
        "payload_sha256": payload_hash.hexdigest(),
        "path_bound_content_sha256": content_hash.hexdigest(),
    }


def _compare_trees(
    reference_root: Path,
    candidate_root: Path,
    *,
    families: Sequence[str] | None = None,
) -> dict[str, object]:
    reference = _inventory(reference_root)
    candidate = _inventory(candidate_root)
    if families is not None:
        allowed = set(families)
        reference = {
            path: value
            for path, value in reference.items()
            if PurePosixPath(path).parts[0] in allowed
        }
        candidate = {
            path: value
            for path, value in candidate.items()
            if PurePosixPath(path).parts[0] in allowed
        }
    reference_paths = set(reference)
    candidate_paths = set(candidate)
    missing = sorted(reference_paths - candidate_paths)
    extra = sorted(candidate_paths - reference_paths)
    common = sorted(reference_paths & candidate_paths)
    raw_mismatches: list[dict[str, str]] = []
    field_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"checked": 0, "exact": 0, "mismatch": 0}
    )
    field_examples: list[dict[str, str]] = []
    reference_records: list[tuple[str, bytes]] = []
    candidate_records: list[tuple[str, bytes]] = []
    for logical in common:
        reference_raw = reference[logical].read_bytes()
        candidate_raw = candidate[logical].read_bytes()
        reference_records.append((logical, reference_raw))
        candidate_records.append((logical, candidate_raw))
        if reference_raw != candidate_raw and len(raw_mismatches) < 16:
            raw_mismatches.append(
                {
                    "path": logical,
                    "reference_sha256": _sha256_bytes(reference_raw),
                    "candidate_sha256": _sha256_bytes(candidate_raw),
                }
            )
        reference_payload = np.load(
            io.BytesIO(reference_raw), allow_pickle=True
        ).item()
        candidate_payload = np.load(
            io.BytesIO(candidate_raw), allow_pickle=True
        ).item()
        fields = list(reference_payload)
        if fields != list(candidate_payload):
            field_examples.append(
                {"path": logical, "field": "<keys>", "reason": "key/order differs"}
            )
            continue
        for field_name in fields:
            stats = field_counts[str(field_name)]
            stats["checked"] += 1
            equal, reason = _value_equal(
                reference_payload[field_name], candidate_payload[field_name]
            )
            if equal:
                stats["exact"] += 1
            else:
                stats["mismatch"] += 1
                if len(field_examples) < 32:
                    field_examples.append(
                        {
                            "path": logical,
                            "field": str(field_name),
                            "reason": str(reason),
                        }
                    )
    raw_exact_count = sum(
        reference[path].read_bytes() == candidate[path].read_bytes()
        for path in common
    )
    reference_identity = _aggregate_identity(reference_records)
    candidate_identity = _aggregate_identity(candidate_records)
    passed = (
        not missing
        and not extra
        and raw_exact_count == len(common)
        and not field_examples
        and reference_identity == candidate_identity
    )
    return {
        "passed": passed,
        "reference_count": len(reference),
        "candidate_count": len(candidate),
        "common_count": len(common),
        "missing": missing[:32],
        "missing_count": len(missing),
        "extra": extra[:32],
        "extra_count": len(extra),
        "raw_exact_count": raw_exact_count,
        "raw_mismatch_count": len(common) - raw_exact_count,
        "raw_mismatch_examples": raw_mismatches,
        "fields": dict(sorted(field_counts.items())),
        "field_mismatch_examples": field_examples,
        "reference_identity": reference_identity,
        "candidate_identity": candidate_identity,
    }


# The direct writer intentionally emits the existing exact_npy_pack V1 format.
PACK_HEADER = b"DEXONOMY-NPY-PACK-V1\n"
PACK_FOOTER_MAGIC = b"DXNIDX01"
PACK_FOOTER = struct.Struct("<8sQQ32s")
PACK_BUNDLE_DOMAIN = b"DEXONOMY-EXACT-NPY-BUNDLE-V1\0"


def _bundle_identity_prefix(digest, logical_path: str, size: int) -> None:
    encoded = logical_path.encode("utf-8")
    digest.update(struct.pack("<I", len(encoded)))
    digest.update(encoded)
    digest.update(struct.pack("<Q", size))


def _create_direct_bundle(records: Sequence[tuple[str, bytes]], output: Path) -> dict:
    """Create an exact pack directly from in-memory ``np.save`` payloads."""
    output = output.resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to replace bundle: {output}")
    ordered = sorted((_safe_logical_path(path), raw) for path, raw in records)
    if not ordered:
        raise ValueError("cannot create an empty direct bundle")
    if len({path for path, _ in ordered}) != len(ordered):
        raise ValueError("duplicate direct-bundle logical path")
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    temporary = Path(temporary_name)
    payload_hash = hashlib.sha256()
    bundle_hash = hashlib.sha256(PACK_BUNDLE_DOMAIN)
    entries = []
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(PACK_HEADER)
            for logical_path, raw in ordered:
                offset = stream.tell()
                stream.write(raw)
                payload_hash.update(raw)
                _bundle_identity_prefix(bundle_hash, logical_path, len(raw))
                bundle_hash.update(raw)
                entries.append(
                    {
                        "path": logical_path,
                        "offset": offset,
                        "size": len(raw),
                        "crc32": zlib.crc32(raw) & 0xFFFFFFFF,
                    }
                )
            index = {
                "schema_version": 1,
                "bundle_id": bundle_hash.hexdigest(),
                "record_count": len(entries),
                "payload_bytes": sum(entry["size"] for entry in entries),
                "payload_sha256": payload_hash.hexdigest(),
                "entries": entries,
            }
            raw_index = json.dumps(
                index, ensure_ascii=False, separators=(",", ":"), sort_keys=True
            ).encode("utf-8")
            compressed = zlib.compress(raw_index, level=9)
            index_offset = stream.tell()
            stream.write(compressed)
            stream.write(
                PACK_FOOTER.pack(
                    PACK_FOOTER_MAGIC,
                    index_offset,
                    len(compressed),
                    hashlib.sha256(compressed).digest(),
                )
            )
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, output)
        except FileExistsError as exc:
            raise FileExistsError(f"refusing to replace bundle: {output}") from exc
    finally:
        if temporary.exists():
            temporary.unlink()
    directory_fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return {
        "path": str(output),
        "bundle_sha256": _sha256_file(output),
        "bundle_bytes": output.stat().st_size,
        "bundle_id": index["bundle_id"],
        "record_count": index["record_count"],
        "payload_bytes": index["payload_bytes"],
        "payload_sha256": index["payload_sha256"],
        "first_path": entries[0]["path"],
        "last_path": entries[-1]["path"],
    }


def _verify_direct_bundle(
    *, bundle: Path, reference_root: Path, records: Sequence[tuple[str, bytes]]
) -> dict[str, object]:
    # Reuse the existing production-prototype reader for an independent format
    # check.  This import does not mutate the pack implementation.
    from tools.exact_npy_pack import PackReader

    expected = {path: raw for path, raw in records}
    reference = _inventory(reference_root)
    mismatches = []
    with PackReader(bundle, use_mmap=True) as reader:
        paths = reader.paths()
        for logical_path in paths:
            raw = reader.read_raw(logical_path)
            if raw != expected.get(logical_path):
                mismatches.append(
                    {"path": logical_path, "reason": "retained payload differs"}
                )
            source = reference.get(logical_path)
            if source is None or raw != source.read_bytes():
                mismatches.append(
                    {"path": logical_path, "reason": "oracle payload differs"}
                )
        deep = reader.verify(source_root=reference_root, decode=True)
        index = dict(reader.index)
    return {
        "passed": not mismatches and len(paths) == len(reference),
        "path_count": len(paths),
        "reference_count": len(reference),
        "mismatch_count": len(mismatches),
        "mismatch_examples": mismatches[:32],
        "reader_deep_verify": deep,
        "index_payload_sha256": index["payload_sha256"],
        "index_bundle_id": index["bundle_id"],
    }


def _environment_report(args: argparse.Namespace) -> dict[str, object]:
    argv = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            argv[key] = str(value)
        elif isinstance(value, tuple):
            argv[key] = list(value)
        else:
            argv[key] = value
    cuda = {
        "available": torch.cuda.is_available(),
        "visible_device_count": torch.cuda.device_count(),
    }
    if torch.cuda.is_available():
        cuda.update(
            {
                "current_device": torch.cuda.current_device(),
                "device_name": torch.cuda.get_device_name(0),
                "capability": list(torch.cuda.get_device_capability(0)),
            }
        )
    return {
        "argv": argv,
        "pid": os.getpid(),
        "cwd": os.getcwd(),
        "python": os.sys.version,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda": cuda,
        "env": {
            key: os.environ.get(key)
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "SLURM_JOB_ID",
                "SLURM_STEP_ID",
                "SLURM_JOB_GPUS",
                "SLURM_STEP_GPUS",
                "SLURM_CPUS_PER_TASK",
            )
        },
    }


def run(args: argparse.Namespace) -> int:
    output_root = _validate_output_root(args.output_root)
    _validate_families(args.families)
    if not torch.cuda.is_available():
        raise RuntimeError("the init exact lab requires a CUDA allocation")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "run with exactly one visible device; expected CUDA_VISIBLE_DEVICES=1 "
            f"and logical cuda:0, got {torch.cuda.device_count()} devices"
        )
    output_root.mkdir(parents=True, exist_ok=False)
    _write_json_create(output_root / "environment.json", _environment_report(args))
    prod = _import_production()
    base_cfg = _base_cfg(
        scenes=args.scenes,
        workers=args.workers,
        seed=args.seed,
        output_root=output_root,
    )
    report: dict[str, object] = {
        "status": "running",
        "output_root": str(output_root),
        "families": list(args.families),
        "scene_count": args.scenes,
        "semantic_scene_block_size": 10,
        "seed": args.seed,
        "workers": args.workers,
        "gates": {},
        "variants": {},
    }
    try:
        if args.oracle_root is None:
            oracle_root = output_root / "oracle" / "init_data"
            with _variant_telemetry("oracle", output_root) as telemetry:
                oracle_result = _run_oracle(
                    base_cfg=base_cfg,
                    families=args.families,
                    output_root=oracle_root,
                    seed=args.seed,
                    prod=prod,
                )
            telemetry["result"] = oracle_result
            report["variants"]["oracle"] = telemetry
        else:
            oracle_root = args.oracle_root.resolve()
            try:
                oracle_root.relative_to(ALLOWED_OUTPUT_ROOT)
            except ValueError as exc:
                raise ValueError(
                    f"external oracle must stay below {ALLOWED_OUTPUT_ROOT}"
                ) from exc
            if oracle_root.is_symlink() or not oracle_root.is_dir():
                raise ValueError(f"external oracle is not a safe directory: {oracle_root}")
            oracle_inventory = _inventory(oracle_root)
            if not oracle_inventory:
                raise ValueError(f"external oracle is empty: {oracle_root}")
            report["variants"]["oracle"] = {
                "external": True,
                "root": str(oracle_root),
                "record_count": len(oracle_inventory),
                "identity": _aggregate_identity(
                    (path, oracle_inventory[path].read_bytes())
                    for path in sorted(oracle_inventory)
                ),
            }
        expected_oracle_records = (
            int(args.scenes)
            * len(args.families)
            * int(base_cfg.op.filter.general.n_final)
        )
        oracle_snapshot_before = _tree_sha_snapshot(oracle_root)
        if oracle_snapshot_before["record_count"] != expected_oracle_records:
            raise RuntimeError(
                "oracle is incomplete before candidate launch: "
                f"{oracle_snapshot_before['record_count']} != "
                f"{expected_oracle_records}"
            )
        oracle_family_names = {
            PurePosixPath(entry["path"]).parts[0]
            for entry in oracle_snapshot_before["entries"]
        }
        if oracle_family_names != set(args.families):
            raise RuntimeError(
                "oracle family set differs before candidate launch: "
                f"{sorted(oracle_family_names)} != {sorted(args.families)}"
            )
        _write_json_create(
            output_root / "reference_oracle_snapshot_before.json",
            oracle_snapshot_before,
        )
        report["reference_oracle_snapshot_before"] = {
            key: oracle_snapshot_before[key]
            for key in ("root", "record_count", "snapshot_sha256")
        }

        cache_book = StageBook()
        with _variant_telemetry("object_cache_build", output_root) as cache_telemetry:
            blocks, fingerprints_before = _load_object_cache(
                base_cfg, prod, cache_book
            )
        cache_telemetry["stages"] = cache_book.summary()
        cache_telemetry["block_count"] = len(blocks)
        cache_telemetry["fingerprints"] = fingerprints_before
        report["variants"]["object_cache_build"] = cache_telemetry

        if args.cache_scalar_root is None:
            scalar_root = output_root / "cache_scalar" / "init_data"
            with _variant_telemetry("cache_scalar", output_root) as scalar_telemetry:
                scalar_result, _ = _run_cached_scalar(
                    cfg=base_cfg,
                    families=args.families,
                    blocks=blocks,
                    output_root=scalar_root,
                    prod=prod,
                    retain_bytes=False,
                )
            scalar_telemetry["result"] = scalar_result
            fingerprints_after = [
                _object_block_fingerprint(block) for block in blocks
            ]
            scalar_telemetry["object_cache_immutable"] = (
                fingerprints_before == fingerprints_after
            )
        else:
            scalar_root = args.cache_scalar_root.resolve()
            try:
                scalar_root.relative_to(ALLOWED_OUTPUT_ROOT)
            except ValueError as exc:
                raise ValueError(
                    f"external scalar gate must stay below {ALLOWED_OUTPUT_ROOT}"
                ) from exc
            if scalar_root.is_symlink() or not scalar_root.is_dir():
                raise ValueError(
                    f"external scalar gate is not a safe directory: {scalar_root}"
                )
            scalar_snapshot_before = _tree_sha_snapshot(scalar_root)
            if scalar_snapshot_before["record_count"] != expected_oracle_records:
                raise RuntimeError(
                    "external scalar gate is incomplete: "
                    f"{scalar_snapshot_before['record_count']} != "
                    f"{expected_oracle_records}"
                )
            _write_json_create(
                output_root / "reference_cache_scalar_snapshot_before.json",
                scalar_snapshot_before,
            )
            fingerprints_after = [
                _object_block_fingerprint(block) for block in blocks
            ]
            scalar_telemetry = {
                "external": True,
                "root": str(scalar_root),
                "record_count": scalar_snapshot_before["record_count"],
                "snapshot_sha256": scalar_snapshot_before["snapshot_sha256"],
                "object_cache_immutable": fingerprints_before == fingerprints_after,
            }
        scalar_gate = _compare_trees(oracle_root, scalar_root)
        scalar_gate["object_cache_immutable"] = fingerprints_before == fingerprints_after
        scalar_gate["passed"] = bool(
            scalar_gate["passed"] and scalar_gate["object_cache_immutable"]
        )
        report["variants"]["cache_scalar"] = scalar_telemetry
        report["gates"]["cache_scalar_exact"] = scalar_gate
        if not scalar_gate["passed"]:
            report["status"] = "no_go_cache_scalar"
            return 2

        stream2_families = tuple(args.families[:2])
        super2_root = output_root / "stream2" / "init_data"
        with _variant_telemetry("stream2", output_root) as super2_telemetry:
            super2_result, _ = _run_family_streambatch(
                cfg=base_cfg,
                families=stream2_families,
                factor=2,
                blocks=blocks,
                output_root=super2_root,
                prod=prod,
                retain_bytes=False,
            )
        super2_telemetry["result"] = super2_result
        super2_gate = _compare_trees(
            oracle_root, super2_root, families=stream2_families
        )
        super2_cache_immutable = fingerprints_before == [
            _object_block_fingerprint(block) for block in blocks
        ]
        super2_gate["object_cache_immutable"] = super2_cache_immutable
        super2_gate["passed"] = bool(
            super2_gate["passed"] and super2_cache_immutable
        )
        report["variants"]["stream2"] = super2_telemetry
        report["gates"]["stream2_exact"] = super2_gate
        if not super2_gate["passed"]:
            report["status"] = "no_go_stream2"
            return 3

        if args.max_stream_factor == 2:
            oracle_snapshot_after = _tree_sha_snapshot(oracle_root)
            oracle_unchanged = oracle_snapshot_before == oracle_snapshot_after
            report["gates"]["reference_oracle_unchanged"] = {
                "passed": oracle_unchanged,
                "before_sha256": oracle_snapshot_before["snapshot_sha256"],
                "after_sha256": oracle_snapshot_after["snapshot_sha256"],
            }
            if args.cache_scalar_root is not None:
                scalar_snapshot_after = _tree_sha_snapshot(scalar_root)
                scalar_unchanged = scalar_snapshot_before == scalar_snapshot_after
                report["gates"]["reference_cache_scalar_unchanged"] = {
                    "passed": scalar_unchanged,
                    "before_sha256": scalar_snapshot_before["snapshot_sha256"],
                    "after_sha256": scalar_snapshot_after["snapshot_sha256"],
                }
            else:
                scalar_unchanged = True
            if not oracle_unchanged or not scalar_unchanged:
                report["status"] = "no_go_reference_changed_after_stream2"
                return 6
            report["status"] = "go_stream2_exact"
            return 0

        super4_root = output_root / "stream4" / "init_data"
        with _variant_telemetry("stream4", output_root) as super4_telemetry:
            super4_result, super4_sink = _run_family_streambatch(
                cfg=base_cfg,
                families=args.families,
                factor=4,
                blocks=blocks,
                output_root=super4_root,
                prod=prod,
                retain_bytes=True,
            )
        super4_telemetry["result"] = super4_result
        super4_gate = _compare_trees(oracle_root, super4_root)
        super4_cache_immutable = fingerprints_before == [
            _object_block_fingerprint(block) for block in blocks
        ]
        super4_gate["object_cache_immutable"] = super4_cache_immutable
        super4_gate["passed"] = bool(
            super4_gate["passed"] and super4_cache_immutable
        )
        report["variants"]["stream4"] = super4_telemetry
        report["gates"]["stream4_exact"] = super4_gate
        if not super4_gate["passed"]:
            report["status"] = "no_go_stream4"
            return 4

        direct_root = output_root / "direct_bundle"
        with _variant_telemetry("direct_bundle", output_root) as direct_telemetry:
            direct_summary = _create_direct_bundle(
                super4_sink.records, direct_root / "super4-direct.dxnp"
            )
            direct_verify = _verify_direct_bundle(
                bundle=direct_root / "super4-direct.dxnp",
                reference_root=oracle_root,
                records=super4_sink.records,
            )
        direct_telemetry["summary"] = direct_summary
        direct_telemetry["verify"] = direct_verify
        report["variants"]["direct_bundle"] = direct_telemetry
        report["gates"]["direct_bundle_exact"] = direct_verify
        if not direct_verify["passed"]:
            report["status"] = "no_go_direct_bundle"
            return 5

        oracle_snapshot_after = _tree_sha_snapshot(oracle_root)
        oracle_unchanged = oracle_snapshot_before == oracle_snapshot_after
        report["gates"]["reference_oracle_unchanged"] = {
            "passed": oracle_unchanged,
            "before_sha256": oracle_snapshot_before["snapshot_sha256"],
            "after_sha256": oracle_snapshot_after["snapshot_sha256"],
        }
        if not oracle_unchanged:
            report["status"] = "no_go_reference_oracle_changed"
            return 6
        if args.cache_scalar_root is not None:
            scalar_snapshot_after = _tree_sha_snapshot(scalar_root)
            scalar_unchanged = scalar_snapshot_before == scalar_snapshot_after
            report["gates"]["reference_cache_scalar_unchanged"] = {
                "passed": scalar_unchanged,
                "before_sha256": scalar_snapshot_before["snapshot_sha256"],
                "after_sha256": scalar_snapshot_after["snapshot_sha256"],
            }
            if not scalar_unchanged:
                report["status"] = "no_go_reference_cache_scalar_changed"
                return 7

        report["status"] = "go_all_exact"
        return 0
    except BaseException as exc:
        report["status"] = "error"
        report["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        raise
    finally:
        # The root is unique, so a single final report can be created safely.
        _write_json_create(output_root / "report.json", report)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        required=True,
        type=Path,
        help=(
            "fresh output/optimization/crane5_accel_lab/init_* directory; "
            "existing paths are rejected"
        ),
    )
    parser.add_argument("--scenes", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument(
        "--max-stream-factor",
        type=int,
        choices=(2, 4),
        default=4,
        help="stop after the clean stream2 gate or continue to stream4",
    )
    parser.add_argument(
        "--reference-oracle-root",
        dest="oracle_root",
        type=Path,
        help="reuse a completed lab-only oracle init_data tree",
    )
    parser.add_argument(
        "--reference-cache-scalar-root",
        dest="cache_scalar_root",
        type=Path,
        help="reuse a completed exact cache-scalar init_data tree",
    )
    parser.add_argument(
        "--families",
        nargs=4,
        default=DEFAULT_FAMILIES,
        metavar=("F0", "F1", "F2", "F3"),
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.scenes < 1:
        raise ValueError("--scenes must be positive")
    if args.workers < 0 or args.workers > 30:
        raise ValueError("--workers must be between 0 and the allocated 30 CPUs")
    args.output_root = args.output_root.resolve()
    if args.oracle_root is not None:
        args.oracle_root = args.oracle_root.resolve()
    if args.cache_scalar_root is not None:
        args.cache_scalar_root = args.cache_scalar_root.resolve()
    args.families = tuple(args.families)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
