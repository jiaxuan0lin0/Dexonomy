#!/usr/bin/env python3
"""Packed-input, one-H100 A/B/A Sharpa worker saturation gate.

This is an isolated benchmark driver; it does not edit production code, the
original 33 Sharpa templates, or an existing output tree.  One complete real
330-record scene is selected from the same canonical ``PackedDatasetManifest``
used by the v4 epoch runner.  The exact production grasp worker then runs in a
single long-lived private CUDA-MPS-v4 client namespace in this fixed order::

    A1: ``--a-workers`` -> B: ``--b-workers`` -> A2: ``--a-workers``

The benchmark-only scene splitter creates one non-empty chunk per worker.  It
does not drop or reorder the scene's canonical records.  Every mode retains
all 100 ADMM steps, the exact B=2 worker, CPU Clarabel, Warp mesh queries, and
the scene-local MuJoCo cache.  The sole scientific scheduling difference is
the outer worker/chunk count.

Run this executable only through ``tools/run_with_cuda_mps_v4.sh`` in a Slurm
step that owns exactly one H100 and ``--expected-cpus`` CPUs.  It fails closed on the Slurm GPU
TRES, CUDA logical-0 remap, MPS directories, GPU UUID, thread limits, packed
manifest layout, fresh output root, and immutable input/template/source
snapshots.  Timing is accepted only after all generated NPY path sets and raw
bytes are identical for A1/B and A1/A2.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import multiprocessing as mp
import os
import re
import resource
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

import numpy as np
from omegaconf import OmegaConf

from dexonomy.util.packed_dataset import (
    PackedBundleReader,
    PackedDatasetManifest,
    PackedRecordRef,
    logical_input_path,
)
from tools.check_grasp_batch2_full_tree_exact import (
    _compare_grasp_values,
    _write_json_atomic,
)
from tools.check_grasp_scene_local_64_ab_exact import (
    _aggregate_worker_metrics,
    _directory_snapshot,
    _snapshot_comparison,
)
from tools.check_grasp_scene_worker_330_exact import _scene_config_dict
from tools.run_epoch_pipeline import FIXED_GRASP_OVERRIDES, PRODUCTION_GRASP_PROFILE


EXPECTED_INPUTS = 330
EXPECTED_TEMPLATE_COUNT = 33
DEFAULT_EXPECTED_CPUS = 30
GPU_ID = 0
DEFAULT_A_WORKERS = 24
DEFAULT_B_WORKERS = 30
OFFICIAL_NC_MIX = {
    2: 30,
    3: 30,
    4: 50,
    5: 20,
    6: 10,
    7: 40,
    10: 20,
    11: 30,
    12: 20,
    13: 20,
    15: 30,
    16: 30,
}
ALLOWED_OUTPUT_PARENT = (
    REPOSITORY
    / "output"
    / "optimization"
    / "crane5_accel_lab"
    / "grasp_worker_saturation"
)
THREAD_ENVIRONMENT = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

PHASE_TIMING_FIELDS = {
    "packed_input_and_scene_setup": (
        "input_load_seconds",
        "scene_config_seconds",
    ),
    "mesh": (
        "mesh_load_seconds",
        "bvh_build_seconds",
        "mesh_query_init_seconds",
        "mesh_query_host_seconds",
    ),
    "mujoco": (
        "mujoco_init_reset_seconds",
        "mujoco_apply_forces_seconds",
        "mujoco_step_seconds",
        "mujoco_seconds",
    ),
    "qp": (
        "qp_init_seconds",
        "qp_seconds",
        "qp_total_seconds",
        "qp_clarabel_direct_seconds",
        "qp_backward_seconds",
        "qp_cuda_graph_capture_seconds",
        "qp_cuda_graph_preprocess_seconds",
        "qp_cuda_graph_residual_seconds",
        "qp_grasp_matrix_d2h_seconds",
        "qp_solution_h2d_seconds",
        "qp_batch2_graph_capture_seconds",
        "qp_batch2_pair_seconds",
        "qp_batch2_input_wall_seconds",
    ),
    "admm": (
        "admm_tensor_init_seconds",
        "admm_object_step_seconds",
        "admm_hand_step_seconds",
        "admm_dual_update_seconds",
        "admm_total_seconds",
    ),
    "filter_and_output": (
        "grasp_filter_seconds",
        "squeeze_qpos_seconds",
        "pregrasp_seconds",
        "debug_save_seconds",
        "output_io_seconds",
    ),
}

PHASE_COUNT_FIELDS = {
    "packed_input_and_scene_setup": (
        "input_wall_logical_count",
        "grasp_count",
        "cache_hit",
        "cache_miss",
    ),
    "mesh": (
        "wp_mesh_build_count",
        "query_count",
        "cuda_sync_count",
        "h2d_transfer_count",
        "d2h_transfer_count",
    ),
    "mujoco": (
        "mujoco_model_cache_hit_count",
        "mujoco_model_cache_miss_count",
    ),
    "qp": (
        "qp_call_count",
        "qp_batch2_pair_count",
        "qp_batch2_logical_input_count",
        "qp_batch2_graph_cache_hit_count",
        "qp_batch2_graph_cache_miss_count",
        "qp_constraint_cache_hit",
        "qp_constraint_cache_miss",
    ),
    "output": (
        "successful_grasp_count",
        "grasp_filter_failure_count",
        "pregrasp_filter_failure_count",
        "qp_failure_count",
        "terminated_count",
    ),
}

PRIOR_EVIDENCE_PATHS = {
    "crane2_p12": REPOSITORY
    / "output/optimization/crane2_62379/scene_local_64_ab_exact_p12_r1/report.json",
    "crane2_p16": REPOSITORY
    / "output/optimization/crane2_62379/scene_local_64_candidate_p16_exact_r1/report.json",
    "h100_p15_nc12_a": REPOSITORY
    / "output/optimization/crane5_62438/cupiqp_sandbox/b2_thread_parallel/"
    "scene330_p15_nc12_r1/report.json",
    "h100_p15_nc12_b": REPOSITORY
    / "output/optimization/crane5_62438/cupiqp_sandbox/b2_thread_parallel/"
    "scene330_p15_nc12_r2_reverse/report.json",
    "h100_p15_nc6_a": REPOSITORY
    / "output/optimization/crane5_62438/cupiqp_sandbox/b2_thread_parallel/"
    "scene330_p15_nc6_r2_reverse/report.json",
    "h100_p15_nc6_b": REPOSITORY
    / "output/optimization/crane5_62438/cupiqp_sandbox/b2_thread_parallel/"
    "scene330_p15_nc6_r4_reverse/report.json",
}


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normal_uuid(value: object) -> str:
    return str(value).strip().lower().removeprefix("gpu-")


def _fresh_artifact_root(path: Path) -> Path:
    root = path.expanduser().resolve()
    allowed = ALLOWED_OUTPUT_PARENT.resolve()
    if root == allowed or allowed not in root.parents:
        raise ValueError(f"artifact root must be a child of {allowed}: {root}")
    if root.exists() or root.is_symlink():
        raise FileExistsError(f"refusing to overwrite artifact root: {root}")
    allowed.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=False)
    return root


def _split_csv(value: str | None) -> tuple[str, ...]:
    return tuple(item.strip() for item in (value or "").split(",") if item.strip())


def _slurm_and_mps_gate(
    expected_job_id: str, expected_cpus: int
) -> dict[str, object]:
    job_id = os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOBID")
    if str(job_id) != str(expected_job_id):
        raise RuntimeError(f"SLURM job mismatch: {job_id!r} != {expected_job_id!r}")
    step_id = os.environ.get("SLURM_STEP_ID")
    if not step_id or step_id in ("batch", "extern"):
        raise RuntimeError(f"benchmark requires a dedicated srun step: {step_id!r}")

    affinity = sorted(os.sched_getaffinity(0))
    cpus_per_task = int(os.environ.get("SLURM_CPUS_PER_TASK", "0"))
    if cpus_per_task != expected_cpus or len(affinity) != expected_cpus:
        raise RuntimeError(
            f"worker gate requires exactly {expected_cpus} allocated CPUs: "
            f"SLURM_CPUS_PER_TASK={cpus_per_task}, affinity={len(affinity)}"
        )

    step_gpus = _split_csv(os.environ.get("SLURM_STEP_GPUS"))
    if len(step_gpus) != 1:
        raise RuntimeError(
            f"benchmark step must own exactly one GPU, got SLURM_STEP_GPUS={step_gpus}"
        )
    gpus_on_node = os.environ.get("SLURM_GPUS_ON_NODE")
    if gpus_on_node is not None and gpus_on_node != "1":
        raise RuntimeError(f"SLURM_GPUS_ON_NODE must be 1, got {gpus_on_node!r}")

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError(
            "CUDA MPS v4 client must see allocation-local logical GPU 0, got "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    if os.environ.get("GPU_DEVICE_ORDINAL") != "0":
        raise RuntimeError(
            "CUDA MPS v4 must export GPU_DEVICE_ORDINAL=0, got "
            f"{os.environ.get('GPU_DEVICE_ORDINAL')!r}"
        )
    mps_pipe = Path(os.environ.get("CUDA_MPS_PIPE_DIRECTORY", ""))
    mps_log = Path(os.environ.get("CUDA_MPS_LOG_DIRECTORY", ""))
    if not mps_pipe.is_absolute() or not mps_pipe.is_dir():
        raise RuntimeError(f"private CUDA MPS pipe directory is invalid: {mps_pipe}")
    if not mps_log.is_absolute() or not mps_log.is_dir():
        raise RuntimeError(f"private CUDA MPS log directory is invalid: {mps_log}")
    if f"dexonomy-mps-v4-{expected_job_id}." not in str(mps_pipe.parent):
        raise RuntimeError(f"MPS directory is not owned by the v4 wrapper: {mps_pipe}")

    bad_thread_env = {
        name: os.environ.get(name)
        for name in THREAD_ENVIRONMENT
        if os.environ.get(name) != "1"
    }
    if bad_thread_env:
        raise RuntimeError(f"CPU math libraries must be single-threaded: {bad_thread_env}")
    if os.environ.get("PYTHONNOUSERSITE") != "1":
        raise RuntimeError("PYTHONNOUSERSITE=1 is required for the frozen environment")

    step_name = f"{expected_job_id}.{step_id}"
    completed = subprocess.run(
        ["scontrol", "show", "step", "-o", step_name],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    if completed.returncode:
        raise RuntimeError(
            f"cannot audit Slurm step {step_name}: "
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )
    scontrol = completed.stdout.strip()
    tres_match = re.search(r"(?:^|\s)TRES=([^\s]+)", scontrol)
    tres_items = () if tres_match is None else tuple(tres_match.group(1).split(","))
    gpu_tres = tuple(
        item for item in tres_items if item.startswith("gres/gpu=")
    )
    if gpu_tres != ("gres/gpu=1",):
        raise RuntimeError(
            f"Slurm StepTRES does not prove exactly one GPU: "
            f"TRES={tres_items}, GPU entries={gpu_tres}, {scontrol}"
        )

    return {
        "job_id": str(job_id),
        "step_id": str(step_id),
        "step_name": step_name,
        "step_gpus": list(step_gpus),
        "slurm_gpus_on_node": gpus_on_node,
        "cpus_per_task": cpus_per_task,
        "affinity_cpu_count": len(affinity),
        "affinity_cpu_ids": affinity,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_device_ordinal": os.environ.get("GPU_DEVICE_ORDINAL"),
        "mps_pipe_directory": str(mps_pipe),
        "mps_log_directory": str(mps_log),
        "thread_environment": {
            name: os.environ.get(name) for name in THREAD_ENVIRONMENT
        },
        "scontrol_step": scontrol,
    }


def _cuda_client_probe(expected_uuid: str) -> dict[str, object]:
    """Probe the MPS client namespace in a short child, not the benchmark parent."""

    source = r'''
import json
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable")
count = torch.cuda.device_count()
props = torch.cuda.get_device_properties(0)
print("DEXONOMY_CUDA_PROBE=" + json.dumps({
    "device_count": count,
    "current_device": int(torch.cuda.current_device()),
    "name": props.name,
    "uuid": str(props.uuid),
    "total_memory_bytes": int(props.total_memory),
}, sort_keys=True))
'''
    completed = subprocess.run(
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if completed.returncode:
        raise RuntimeError(
            "CUDA MPS client probe failed: "
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )
    prefix = "DEXONOMY_CUDA_PROBE="
    rows = [line[len(prefix) :] for line in completed.stdout.splitlines() if line.startswith(prefix)]
    if len(rows) != 1:
        raise RuntimeError(f"CUDA probe emitted an unexpected payload: {completed.stdout!r}")
    report = json.loads(rows[0])
    if report.get("device_count") != 1 or report.get("current_device") != 0:
        raise RuntimeError(f"CUDA MPS client namespace is not exactly logical 0: {report}")
    if _normal_uuid(report.get("uuid")) != _normal_uuid(expected_uuid):
        raise RuntimeError(
            f"CUDA client UUID mismatch: {report.get('uuid')} != {expected_uuid}"
        )
    report["expected_uuid"] = expected_uuid
    return report


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlSampler:
    """Sample one physical UUID without spawning nvidia-smi child processes."""

    def __init__(self, expected_uuid: str, interval: float = 0.25):
        self.expected_uuid = expected_uuid
        self.interval = float(interval)
        self.samples: list[dict[str, float]] = []
        self.errors: list[str] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._library = None
        self._handle = ctypes.c_void_p()

    @staticmethod
    def _check(code: int, operation: str) -> None:
        if int(code) != 0:
            raise RuntimeError(f"NVML {operation} failed with status {code}")

    def _initialize(self) -> None:
        self._library = ctypes.CDLL("libnvidia-ml.so.1")
        library = self._library
        library.nvmlInit_v2.restype = ctypes.c_int
        library.nvmlShutdown.restype = ctypes.c_int
        library.nvmlDeviceGetHandleByUUID.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        library.nvmlDeviceGetHandleByUUID.restype = ctypes.c_int
        library.nvmlDeviceGetUUID.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        library.nvmlDeviceGetUUID.restype = ctypes.c_int
        library.nvmlDeviceGetUtilizationRates.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_NvmlUtilization),
        ]
        library.nvmlDeviceGetUtilizationRates.restype = ctypes.c_int
        library.nvmlDeviceGetMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_NvmlMemory),
        ]
        library.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
        library.nvmlDeviceGetPowerUsage.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint),
        ]
        library.nvmlDeviceGetPowerUsage.restype = ctypes.c_int
        self._check(library.nvmlInit_v2(), "init")
        self._check(
            library.nvmlDeviceGetHandleByUUID(
                self.expected_uuid.encode("ascii"), ctypes.byref(self._handle)
            ),
            "get-handle-by-uuid",
        )
        actual = ctypes.create_string_buffer(96)
        self._check(
            library.nvmlDeviceGetUUID(self._handle, actual, len(actual)),
            "get-uuid",
        )
        if _normal_uuid(actual.value.decode("ascii")) != _normal_uuid(
            self.expected_uuid
        ):
            raise RuntimeError(
                f"NVML UUID mismatch: {actual.value.decode()} != {self.expected_uuid}"
            )

    def _sample_once(self) -> None:
        if self._library is None:
            raise RuntimeError("NVML sampler is not initialized")
        utilization = _NvmlUtilization()
        memory = _NvmlMemory()
        power_mw = ctypes.c_uint()
        self._check(
            self._library.nvmlDeviceGetUtilizationRates(
                self._handle, ctypes.byref(utilization)
            ),
            "get-utilization",
        )
        self._check(
            self._library.nvmlDeviceGetMemoryInfo(
                self._handle, ctypes.byref(memory)
            ),
            "get-memory",
        )
        self._check(
            self._library.nvmlDeviceGetPowerUsage(
                self._handle, ctypes.byref(power_mw)
            ),
            "get-power",
        )
        self.samples.append(
            {
                "monotonic_seconds": time.monotonic(),
                "gpu_util_percent": float(utilization.gpu),
                "memory_util_percent": float(utilization.memory),
                "memory_used_mib": float(memory.used) / (1024.0 * 1024.0),
                "power_watts": float(power_mw.value) / 1000.0,
            }
        )

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._sample_once()
            except BaseException as error:
                self.errors.append(f"{type(error).__name__}: {error}")
            self._stop.wait(self.interval)

    def start(self) -> None:
        self._initialize()
        self._sample_once()
        self._thread = threading.Thread(
            target=self._run, name="nvml-worker-saturation", daemon=True
        )
        self._thread.start()

    def finish(self) -> dict[str, object]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        try:
            self._sample_once()
        except BaseException as error:
            self.errors.append(f"{type(error).__name__}: {error}")
        if self._library is not None:
            try:
                self._check(self._library.nvmlShutdown(), "shutdown")
            except BaseException as error:
                self.errors.append(f"{type(error).__name__}: {error}")
        summary: dict[str, object] = {
            "expected_uuid": self.expected_uuid,
            "sample_count": len(self.samples),
            "sample_interval_seconds": self.interval,
            "errors": self.errors[:20],
        }
        for field in (
            "gpu_util_percent",
            "memory_util_percent",
            "memory_used_mib",
            "power_watts",
        ):
            values = [float(sample[field]) for sample in self.samples]
            summary[field] = {
                "mean": statistics.fmean(values) if values else None,
                "median": statistics.median(values) if values else None,
                "min": min(values) if values else None,
                "max": max(values) if values else None,
            }
        return summary


@dataclass(frozen=True)
class _SceneInventory:
    scene_key: tuple[str, ...]
    refs: tuple[PackedRecordRef, ...]
    logical_paths: tuple[str, ...]
    relative_paths: tuple[str, ...]
    nc_mix: dict[int, int]
    raw_sha256: dict[str, str]


def _read_selected_raw(
    refs: Iterable[PackedRecordRef],
) -> tuple[dict[str, str], Counter[int]]:
    from dexonomy.op.gen_grasp_admm import _grasp_record_contact_count

    grouped: dict[str, list[PackedRecordRef]] = defaultdict(list)
    for ref in refs:
        grouped[ref.bundle_path].append(ref)
    raw_sha: dict[str, str] = {}
    nc_mix: Counter[int] = Counter()
    for bundle_path, records in sorted(grouped.items()):
        with PackedBundleReader(Path(bundle_path)) as reader:
            for record in records:
                raw = reader.read_raw(record.logical_path)
                if record.logical_path in raw_sha:
                    raise RuntimeError(f"duplicate selected packed path: {record.logical_path}")
                raw_sha[record.logical_path] = _sha256_bytes(raw)
                value = np.load(io.BytesIO(raw), allow_pickle=True).item()
                contact_count = _grasp_record_contact_count(value)
                if contact_count is None:
                    raise RuntimeError(
                        f"packed grasp record has inconsistent NC fields: "
                        f"{record.logical_path}"
                    )
                nc_mix[int(contact_count)] += 1
    return raw_sha, nc_mix


def _packed_inventory(
    manifest_path: Path, logical_init_root: Path
) -> tuple[_SceneInventory, dict[str, object]]:
    packed = PackedDatasetManifest(manifest_path)
    layout = packed.scene_layout(max_templates=128)
    if len(layout.template_names) != EXPECTED_TEMPLATE_COUNT:
        raise RuntimeError(
            f"packed layout has {len(layout.template_names)} templates, expected 33"
        )
    selected = None
    for unit in packed.iter_scene_units(
        max_templates=128, max_records_per_scene=4096
    ):
        if len(unit.input_sources) != EXPECTED_INPUTS:
            continue
        raw_sha, mix = _read_selected_raw(unit.input_sources)
        if dict(sorted(mix.items())) == OFFICIAL_NC_MIX:
            selected = (unit, raw_sha, mix)
            break
    if selected is None:
        raise RuntimeError("packed manifest has no complete official 330-record scene")
    unit, raw_sha, mix = selected
    refs = tuple(unit.input_sources)
    relative_paths = tuple(ref.logical_path for ref in refs)
    logical_paths = tuple(
        logical_input_path(str(logical_init_root), ref) for ref in refs
    )
    if len(set(relative_paths)) != EXPECTED_INPUTS:
        raise RuntimeError("selected packed scene contains duplicate logical paths")
    if tuple(sorted(relative_paths)) == relative_paths:
        # The production merge order is scene/template-relative, not globally
        # template-major.  A sorted result would be suspicious but can happen
        # only for a one-template dataset, already rejected by the 33 gate.
        raise RuntimeError("packed scene order unexpectedly collapsed to global path order")
    dataset_manifest = packed.dataset_manifest_path.resolve()
    manifest_snapshot = {
        "requested_manifest": str(manifest_path.resolve()),
        "requested_manifest_sha256": _sha256_file(manifest_path.resolve()),
        "dataset_manifest": str(dataset_manifest),
        "dataset_manifest_sha256": _sha256_file(dataset_manifest),
        "manifest_kind": packed.manifest_kind,
        "dataset_id": packed.dataset["dataset_id"],
        "dataset_record_count": packed.record_count,
        "dataset_bundle_count": packed.dataset["bundle_count"],
        "scene_layout_bundle_count": layout.bundle_count,
        "scene_layout_reader_cache_size": layout.reader_cache_size,
        "template_count": len(layout.template_names),
        "template_names": list(layout.template_names),
    }
    inventory = _SceneInventory(
        tuple(unit.scene_key),
        refs,
        logical_paths,
        relative_paths,
        dict(sorted(mix.items())),
        dict(sorted(raw_sha.items())),
    )
    return inventory, manifest_snapshot


def _selected_input_snapshot(inventory: _SceneInventory) -> dict[str, object]:
    raw_sha, mix = _read_selected_raw(inventory.refs)
    entries = dict(sorted(raw_sha.items()))
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return {
        "record_count": len(entries),
        "raw_npy_sha256": entries,
        "tree_sha256": _sha256_bytes(payload),
        "official_nc_mix": {str(key): value for key, value in sorted(mix.items())},
        "matches_selection": entries == inventory.raw_sha256,
    }


def _manifest_snapshot(manifest_path: Path) -> dict[str, object]:
    packed = PackedDatasetManifest(manifest_path)
    layout = packed.scene_layout(max_templates=128)
    return {
        "requested_manifest_sha256": _sha256_file(manifest_path.resolve()),
        "dataset_manifest_sha256": _sha256_file(packed.dataset_manifest_path),
        "dataset_id": packed.dataset["dataset_id"],
        "record_count": packed.record_count,
        "bundle_count": packed.dataset["bundle_count"],
        "template_names": list(layout.template_names),
        "reader_cache_size": layout.reader_cache_size,
    }


def _specific_files_snapshot(paths: Iterable[Path]) -> dict[str, object]:
    entries = {}
    for path in sorted(path.resolve() for path in paths):
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"audited production source is not a regular file: {path}")
        entries[str(path.relative_to(REPOSITORY))] = _sha256_file(path)
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return {
        "file_count": len(entries),
        "entries": entries,
        "sha256": _sha256_bytes(payload),
    }


def _specific_snapshot_comparison(*snapshots: dict[str, object]) -> dict[str, object]:
    reference = snapshots[0]
    reference_entries = reference["entries"]
    changed = set()
    for snapshot in snapshots[1:]:
        entries = snapshot["entries"]
        names = set(reference_entries) | set(entries)
        changed.update(
            name
            for name in names
            if reference_entries.get(name) != entries.get(name)
        )
    return {
        "equal": not changed,
        "file_count": reference["file_count"],
        "sha256_snapshots": [snapshot["sha256"] for snapshot in snapshots],
        "changed_paths": sorted(changed),
    }


def _order_sha256(relative_paths: Iterable[str]) -> str:
    return _sha256_bytes("".join(f"{path}\n" for path in relative_paths).encode())


def _mode_config(
    profile: Path,
    logical_input_root: Path,
    packed_manifest: Path,
    output_root: Path,
    scene_key: tuple[str, ...],
    workers: int,
    mesh_cache_size: int,
) -> tuple[object, dict[str, Any]]:
    cfg_dict = _scene_config_dict(
        profile, logical_input_root, output_root, GPU_ID
    )
    cfg_dict.update(
        {
            "n_worker": int(workers),
            "skip_done": True,
            "debug_name": str(scene_key[0]),
            "debug_render": False,
            "debug_view": False,
        }
    )
    grasp = cfg_dict["op"]["grasp"]
    grasp.update(
        {
            "gpus": [GPU_ID],
            "process_per_gpu": int(workers),
            "worker_pool_mode": "isolated_per_gpu",
            "mesh_query_backend": "warp_raw",
            "mesh_task_schedule": "scene_local",
            "scene_schedule_window_scenes": 1,
            "scene_schedule_max_templates": 128,
            "scene_schedule_max_records_per_scene": 4096,
            # Benchmark-only: split this one complete scene into exactly one
            # non-empty task per outer worker.  No record is dropped/reordered.
            "scene_test_target_tasks_per_worker": 1,
            "packed_input_manifest": str(packed_manifest.resolve()),
            "mesh_cache_size": int(mesh_cache_size),
            "mujoco_model_cache_size": 1,
            "worker_stall_timeout_seconds": 1800,
            "step": 100,
        }
    )
    cfg = OmegaConf.create(cfg_dict)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(resolved, dict):
        raise RuntimeError("resolved grasp config is not a mapping")
    return OmegaConf.create(resolved), resolved


def _get_nested(mapping: dict[str, Any], dotted: str) -> Any:
    current: Any = mapping
    for part in dotted.split("."):
        current = current[part]
    return current


def _production_profile_gate(
    cfg_dict: dict[str, Any], packed_manifest: Path, mesh_cache_size: int
) -> dict[str, object]:
    expected_typed: dict[str, object] = {
        "strict_worker_errors": True,
        "legacy_api": False,
        "hand_name": "sharpa",
        "tmpl_upd_mode": "hybrid",
        "op.grasp.device": "cuda",
        "op.grasp.worker_pool_mode": "isolated_per_gpu",
        "op.grasp.mesh_query_backend": "warp_raw",
        "op.grasp.mesh_task_schedule": "scene_local",
        "op.grasp.mujoco_model_backend": "scene_cache",
        "op.grasp.mujoco_model_cache_size": 1,
        "op.grasp.qp_backend": "clarabel_cpu",
        "op.grasp.runtime_backend": "exact_cache",
        "op.grasp.substep": 10,
        "op.grasp.step_obj": 1,
        "op.grasp.step_hand": 1,
        "op.grasp.rho_admm": 1e3,
        "op.grasp.lr_obj": 2e-4,
        "op.grasp.square_res": True,
        "op.grasp.fix_hand_local_cp": False,
        "op.grasp.opt_miu_coef": [0.1, 0.0],
        "op.grasp.step": 100,
        "op.grasp.mesh_cache_size": int(mesh_cache_size),
        "op.grasp.packed_input_manifest": str(packed_manifest.resolve()),
        "op.grasp.scene_test_target_tasks_per_worker": 1,
        "op.grasp.gpus": [GPU_ID],
    }
    actual = {key: _get_nested(cfg_dict, key) for key in expected_typed}
    mismatches = {
        key: {"actual": actual[key], "expected": value}
        for key, value in expected_typed.items()
        if actual[key] != value
    }
    frozen_override_keys = set(FIXED_GRASP_OVERRIDES)
    expected_override_keys = {
        key for key in expected_typed if key in frozen_override_keys
    }
    missing_frozen = sorted(frozen_override_keys - expected_override_keys)
    if mismatches or missing_frozen:
        raise RuntimeError(
            f"production grasp profile mismatch: values={mismatches}, "
            f"unvalidated frozen keys={missing_frozen}"
        )
    return {
        "passed": True,
        "production_profile_name": PRODUCTION_GRASP_PROFILE,
        "fixed_overrides": dict(FIXED_GRASP_OVERRIDES),
        "resolved_values": actual,
        "benchmark_only_difference": {
            "op.grasp.scene_test_target_tasks_per_worker": {
                "production": 0,
                "benchmark": 1,
                "reason": "one complete 330-record scene must engage every outer worker",
            }
        },
    }


def _normalized_config_sha256(
    cfg_dict: dict[str, Any], output_root: Path
) -> str:
    output_prefix = str(output_root.resolve())

    def normalize(value: Any, key: str | None = None) -> Any:
        if isinstance(value, dict):
            return {
                name: normalize(item, name)
                for name, item in sorted(value.items())
            }
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if key in ("n_worker", "process_per_gpu"):
            return "<OUTER_WORKER_COUNT>"
        if isinstance(value, str) and value.startswith(output_prefix):
            return "<MODE_OUTPUT_ROOT>" + value[len(output_prefix) :]
        return value

    payload = json.dumps(
        normalize(cfg_dict), sort_keys=True, separators=(",", ":")
    ).encode()
    return _sha256_bytes(payload)


def _rusage_cpu_seconds(value: resource.struct_rusage) -> float:
    return float(value.ru_utime + value.ru_stime)


def _instrumented_scene_worker(chunk):
    """Call the unmodified default worker and publish CPU-only sidecar facts."""

    from dexonomy.op import gen_grasp_admm as grasp_module

    cfg_dict = chunk.params[0][1]
    cpu_root = Path(str(cfg_dict["save_dir"])) / "cpu_metrics"
    cpu_root.mkdir(parents=True, exist_ok=True)
    before = resource.getrusage(resource.RUSAGE_SELF)
    started = time.perf_counter()
    error_text = None
    returned_count = None
    try:
        returned = grasp_module._isolated_scene_chunk_worker(chunk)
        returned_count = len(returned)
        return returned
    except BaseException as error:
        error_text = f"{type(error).__name__}: {error}"
        raise
    finally:
        wall = time.perf_counter() - started
        after = resource.getrusage(resource.RUSAGE_SELF)
        payload = {
            "schema_version": 1,
            "pid": os.getpid(),
            "scene_key": list(chunk.scene_key),
            "chunk_ordinal": int(chunk.chunk_ordinal),
            "chunk_input_count": len(chunk.params),
            "returned_count": returned_count,
            "error": error_text,
            "task_wall_seconds": wall,
            "task_cpu_seconds": _rusage_cpu_seconds(after)
            - _rusage_cpu_seconds(before),
            "process_cpu_seconds_at_entry": _rusage_cpu_seconds(before),
            "process_cpu_seconds_at_sidecar": _rusage_cpu_seconds(after),
            "maximum_rss_kib": int(after.ru_maxrss),
        }
        _write_json_atomic(cpu_root / f"worker-{os.getpid()}.json", payload)


def _aggregate_cpu_sidecars(root: Path, expected_workers: int) -> dict[str, object]:
    files = sorted(root.glob("worker-*.json")) if root.is_dir() else []
    records = []
    errors = []
    for path in files:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as error:
            errors.append(f"{path.name}: {error}")
            continue
        if value.get("schema_version") != 1:
            errors.append(f"{path.name}: unexpected schema")
        records.append(value)
    pids = [int(value["pid"]) for value in records]
    chunk_sizes = [int(value["chunk_input_count"]) for value in records]
    task_cpu = [float(value["task_cpu_seconds"]) for value in records]
    process_cpu = [float(value["process_cpu_seconds_at_sidecar"]) for value in records]
    task_wall = [float(value["task_wall_seconds"]) for value in records]
    if len(set(pids)) != len(pids):
        errors.append("duplicate worker PIDs in CPU sidecars")
    if any(value.get("error") is not None for value in records):
        errors.append("one or more worker CPU sidecars contain an exception")
    passed = all(
        (
            not errors,
            len(files) == expected_workers,
            len(set(pids)) == expected_workers,
            sum(chunk_sizes) == EXPECTED_INPUTS,
            bool(chunk_sizes) and min(chunk_sizes) > 0,
        )
    )
    return {
        "passed": passed,
        "errors": errors[:20],
        "worker_file_count": len(files),
        "unique_worker_pid_count": len(set(pids)),
        "chunk_input_count": {
            "sum": sum(chunk_sizes),
            "min": min(chunk_sizes) if chunk_sizes else None,
            "max": max(chunk_sizes) if chunk_sizes else None,
            "histogram": {
                str(value): count
                for value, count in sorted(Counter(chunk_sizes).items())
            },
        },
        "task_cpu_seconds_sum": sum(task_cpu),
        "process_cpu_seconds_to_sidecar_sum": sum(process_cpu),
        "task_wall_seconds": {
            "min": min(task_wall) if task_wall else None,
            "max": max(task_wall) if task_wall else None,
            "mean": statistics.fmean(task_wall) if task_wall else None,
        },
        "maximum_worker_rss_kib": max(
            (int(value["maximum_rss_kib"]) for value in records), default=None
        ),
    }


def _validate_path_log(path: Path, expected_paths: tuple[str, ...]) -> dict[str, object]:
    lines = tuple(path.read_text(encoding="utf-8").splitlines()) if path.is_file() else ()
    expected = set(expected_paths)
    observed = set(lines)
    return {
        "passed": (
            len(lines) == EXPECTED_INPUTS
            and len(observed) == EXPECTED_INPUTS
            and observed == expected
        ),
        "line_count": len(lines),
        "unique_count": len(observed),
        "set_exact": observed == expected,
        "sequence_sha256": _sha256_bytes(
            ("\n".join(lines) + ("\n" if lines else "")).encode()
        ),
    }


def _phase_summary(metrics: dict[str, Any]) -> dict[str, object]:
    timings = metrics.get("timings_seconds", {})
    counts = metrics.get("counts", {})
    phases = {}
    for phase, fields in PHASE_TIMING_FIELDS.items():
        present = {name: float(timings[name]) for name in fields if name in timings}
        phases[phase] = {
            "summed_worker_seconds_by_field": present,
            "per_input_seconds_by_field": {
                name: value / EXPECTED_INPUTS for name, value in present.items()
            },
        }
    phase_counts = {}
    for phase, fields in PHASE_COUNT_FIELDS.items():
        phase_counts[phase] = {
            name: int(counts.get(name, 0)) for name in fields
        }
    return {
        "timings": phases,
        "counts": phase_counts,
        "interpretation": (
            "timing fields are sums across worker processes and may overlap; "
            "they are not additive physical wall time"
        ),
    }


def _run_mode(
    label: str,
    workers: int,
    grasp_module,
    cfg,
    cfg_dict: dict[str, Any],
    output_root: Path,
    expected_paths: tuple[str, ...],
    expected_uuid: str,
    allocated_cpus: int,
) -> dict[str, object]:
    original_pools = grasp_module._run_scene_local_gpu_pools

    def instrumented_pools(*args, **kwargs):
        if "worker_fn" in kwargs:
            raise RuntimeError("unexpected preselected scene worker")
        return original_pools(
            *args, worker_fn=_instrumented_scene_worker, **kwargs
        )

    grasp_module._run_scene_local_gpu_pools = instrumented_pools
    gpu_sampler = _NvmlSampler(expected_uuid)
    child_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    self_before = resource.getrusage(resource.RUSAGE_SELF)
    gpu_sampler.start()
    started = time.perf_counter()
    result_count = None
    caught = None
    try:
        result_count = grasp_module._operate_scene_local_grasp(
            cfg, cfg_dict, process_per_gpu=workers
        )
    except BaseException as error:
        caught = error
    finally:
        wall = time.perf_counter() - started
        gpu = gpu_sampler.finish()
        self_after = resource.getrusage(resource.RUSAGE_SELF)
        child_after = resource.getrusage(resource.RUSAGE_CHILDREN)
        grasp_module._run_scene_local_gpu_pools = original_pools
    if caught is not None:
        failure = {
            "mode": label,
            "workers": workers,
            "wall_seconds_before_failure": wall,
            "error": f"{type(caught).__name__}: {caught}",
            "gpu": gpu,
        }
        _write_json_atomic(output_root.parent / f"{label}_run_failed.json", failure)
        raise caught

    path_log = _validate_path_log(Path(str(cfg.log_path)), expected_paths)
    runtime_metrics = _aggregate_worker_metrics(output_root / "runtime_metrics")
    cpu_sidecars = _aggregate_cpu_sidecars(
        output_root / "cpu_metrics", workers
    )
    child_cpu = _rusage_cpu_seconds(child_after) - _rusage_cpu_seconds(child_before)
    parent_cpu = _rusage_cpu_seconds(self_after) - _rusage_cpu_seconds(self_before)
    logical_count = int(
        runtime_metrics.get("counts", {}).get("input_wall_logical_count", 0)
    )
    runtime_gate = all(
        (
            runtime_metrics.get("passed") is True,
            runtime_metrics.get("worker_file_count") == workers,
            runtime_metrics.get("unique_worker_pid_count") == workers,
            logical_count == EXPECTED_INPUTS,
            cpu_sidecars["passed"],
        )
    )
    gpu_gate = (
        not gpu["errors"]
        and int(gpu["sample_count"]) >= 10
        and gpu["gpu_util_percent"]["max"] is not None
    )
    report = {
        "mode": label,
        "workers": workers,
        "result_count": int(result_count),
        "wall_seconds": wall,
        "throughput_inputs_per_second": EXPECTED_INPUTS / wall,
        "child_cpu_seconds_all_spawned_children": child_cpu,
        "child_cpu_utilization_fraction_of_allocated": child_cpu
        / (wall * allocated_cpus),
        "child_cpu_utilization_fraction_per_outer_worker": child_cpu
        / (wall * workers),
        "parent_cpu_seconds": parent_cpu,
        "gpu": gpu,
        "gpu_sampling_gate": gpu_gate,
        "path_log": path_log,
        "runtime_metrics": runtime_metrics,
        "cpu_worker_sidecars": cpu_sidecars,
        "phase_summary": _phase_summary(runtime_metrics),
        "input_accounting_gate": (
            int(result_count) == EXPECTED_INPUTS
            and path_log["passed"]
            and logical_count == EXPECTED_INPUTS
            and runtime_gate
        ),
        "runtime_worker_gate": runtime_gate,
    }
    _write_json_atomic(output_root.parent / f"{label}_run.json", report)
    return report


def _npy_manifest(root: Path) -> dict[str, dict[str, object]]:
    entries: dict[str, dict[str, object]] = {}
    if not root.is_dir():
        return entries
    for path in sorted(root.rglob("*.npy")):
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"scientific output is not a regular NPY: {path}")
        relative = path.relative_to(root).as_posix()
        entries[relative] = {
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
    return entries


def _compare_scientific_outputs(
    reference_root: Path, candidate_root: Path
) -> dict[str, object]:
    reference = _npy_manifest(reference_root)
    candidate = _npy_manifest(candidate_root)
    reference_paths = set(reference)
    candidate_paths = set(candidate)
    path_exact = reference_paths == candidate_paths
    raw_exact = reference == candidate
    nested_differences, final_keys = _compare_grasp_values(
        reference_root / "grasp_data", candidate_root / "grasp_data"
    )
    return {
        "exact": path_exact and raw_exact and not nested_differences,
        "all_npy_path_set_exact": path_exact,
        "all_npy_raw_bytes_exact": raw_exact,
        "recursive_grasp_values_atol0_rtol0": not nested_differences,
        "reference_npy_count": len(reference),
        "candidate_npy_count": len(candidate),
        "missing_paths": sorted(reference_paths - candidate_paths)[:20],
        "extra_paths": sorted(candidate_paths - reference_paths)[:20],
        "first_raw_differences": [
            path
            for path in sorted(reference_paths & candidate_paths)
            if reference[path] != candidate[path]
        ][:20],
        "first_nested_differences": nested_differences[:20],
        "final_value_keys": final_keys,
        "scope": "every .npy recursively under each fresh mode root",
    }


def _prior_evidence() -> dict[str, object]:
    loaded = {}
    for name, path in PRIOR_EVIDENCE_PATHS.items():
        if not path.is_file():
            loaded[name] = {"path": str(path), "missing": True}
            continue
        value = json.loads(path.read_text(encoding="utf-8"))
        if name == "crane2_p12":
            loaded[name] = {
                "path": str(path),
                "all_exact": value.get("all_exact"),
                "hardware": "4x RTX8000 (not H100)",
                "workers_per_gpu": 12,
                "wall_seconds": value["candidate"]["physical_wall_seconds"],
                "inputs_per_second": value["candidate"][
                    "throughput_inputs_per_second"
                ],
            }
        elif name == "crane2_p16":
            loaded[name] = {
                "path": str(path),
                "all_exact": value.get("all_exact"),
                "hardware": "4x RTX8000 (not H100)",
                "workers_per_gpu": 16,
                "wall_seconds": value["physical_wall_seconds"]["candidate"],
                "inputs_per_second": value["throughput_inputs_per_second"][
                    "candidate"
                ],
                "speedup_vs_p12": value["speedup_vs_reference_p12_candidate"],
            }
        else:
            baseline = value["baseline"]
            loaded[name] = {
                "path": str(path),
                "passed": value.get("passed"),
                "hardware": "1x H100",
                "workers": 15,
                "inputs": 330,
                "wall_seconds": baseline["wall_seconds"],
                "inputs_per_second": baseline["throughput_inputs_per_second"],
                "child_cpu_fraction_of_15": baseline[
                    "allocated_cpu_utilization_fraction"
                ],
                "gpu_util_mean_percent": baseline["gpu"]["gpu_util_percent"][
                    "mean"
                ],
                "power_mean_watts": baseline["gpu"]["power_watts"]["mean"],
                "memory_max_mib": baseline["gpu"]["memory_used_mib"]["max"],
            }
    return {
        "reports": loaded,
        "interpretation": (
            "P12->P16 was exact and 1.3326x on four RTX8000 GPUs, proving the "
            "old p12 setting was not saturated but not locating the H100 optimum. "
            "Four stable one-H100 p15 brackets each took about 38.5-39.0 s, "
            "kept child CPUs about 88% busy, and averaged only about 48-49% GPU "
            "utilization at 80-83 W.  Therefore p24->p30 remains plausible and "
            "must be measured directly; historical cross-profile p24 timings are "
            "not treated as controlled evidence."
        ),
        "pre_run_expectation": (
            "ideal extrapolation from stable p15 brackets is roughly 24 s at p24 "
            "and 19 s at p30; contention and startup make these lower bounds, so "
            "the full 330-record scene is the smallest defensible ~20 s gate"
        ),
    }


def _relative_spread(values: Iterable[float]) -> float:
    values = tuple(float(value) for value in values)
    center = statistics.fmean(values)
    return (max(values) - min(values)) / center if center else float("inf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logical_input_root", type=Path)
    parser.add_argument("packed_input_manifest", type=Path)
    parser.add_argument("profile_config", type=Path)
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument("--expected-gpu-uuid", required=True)
    parser.add_argument("--expected-job-id", default="62495")
    parser.add_argument("--mesh-cache-size", type=int, default=32)
    parser.add_argument("--a-workers", type=int, default=DEFAULT_A_WORKERS)
    parser.add_argument("--b-workers", type=int, default=DEFAULT_B_WORKERS)
    parser.add_argument(
        "--expected-cpus", type=int, default=DEFAULT_EXPECTED_CPUS
    )
    return parser.parse_args()


def run(args: argparse.Namespace) -> int:
    if args.mesh_cache_size < 1:
        raise ValueError("--mesh-cache-size must be positive")
    if args.expected_cpus < 1:
        raise ValueError("--expected-cpus must be positive")
    if not (1 <= args.a_workers <= args.expected_cpus):
        raise ValueError("--a-workers must fit the allocated CPUs")
    if not (1 <= args.b_workers <= args.expected_cpus):
        raise ValueError("--b-workers must fit the allocated CPUs")
    if args.a_workers == args.b_workers:
        raise ValueError("A and B worker counts must differ")
    a_before_label = f"a{args.a_workers}_before"
    b_label = f"b{args.b_workers}"
    a_after_label = f"a{args.a_workers}_after"
    mode_specs = (
        (a_before_label, int(args.a_workers)),
        (b_label, int(args.b_workers)),
        (a_after_label, int(args.a_workers)),
    )
    logical_input_root = args.logical_input_root.expanduser().resolve()
    packed_manifest = args.packed_input_manifest.expanduser().resolve()
    profile = args.profile_config.expanduser().resolve()
    if not logical_input_root.is_dir():
        raise FileNotFoundError(f"logical input root does not exist: {logical_input_root}")
    if packed_manifest.is_symlink() or not packed_manifest.is_file():
        raise FileNotFoundError(f"packed manifest is not a regular file: {packed_manifest}")
    if profile.is_symlink() or not profile.is_file():
        raise FileNotFoundError(f"profile is not a regular file: {profile}")
    artifact_root = _fresh_artifact_root(args.artifact_root)

    environment = _slurm_and_mps_gate(
        str(args.expected_job_id), int(args.expected_cpus)
    )
    cuda_probe = _cuda_client_probe(args.expected_gpu_uuid)
    prior_evidence = _prior_evidence()

    inventory, packed_identity = _packed_inventory(
        packed_manifest, logical_input_root
    )
    input_before = _selected_input_snapshot(inventory)
    manifest_before = _manifest_snapshot(packed_manifest)
    if not input_before["matches_selection"]:
        raise RuntimeError("selected packed input bytes changed during inventory")

    mode_cfgs = {}
    config_hashes = {}
    profile_gates = {}
    for label, workers in mode_specs:
        output_root = artifact_root / label
        cfg, cfg_dict = _mode_config(
            profile,
            logical_input_root,
            packed_manifest,
            output_root,
            inventory.scene_key,
            workers,
            args.mesh_cache_size,
        )
        mode_cfgs[label] = (workers, output_root, cfg, cfg_dict)
        config_hashes[label] = _normalized_config_sha256(cfg_dict, output_root)
        profile_gates[label] = _production_profile_gate(
            cfg_dict, packed_manifest, args.mesh_cache_size
        )
    if len(set(config_hashes.values())) != 1:
        raise RuntimeError(
            f"A/B/A configs differ beyond output roots and worker count: {config_hashes}"
        )

    template_root = REPOSITORY / "assets/hand/sharpa/init_tmpl"
    source_root = REPOSITORY / "dexonomy"
    relevant_tool_sources = (
        REPOSITORY / "tools/run_epoch_pipeline.py",
        REPOSITORY / "tools/run_epoch_pipeline_family_shard_v4.py",
        REPOSITORY / "tools/run_with_cuda_mps_v4.sh",
        Path(__file__).resolve(),
    )
    if any(path.is_symlink() for path in template_root.rglob("*")):
        raise RuntimeError("original Sharpa template tree contains a symlink")
    template_snapshots = [_directory_snapshot(template_root, "*.npy")]
    source_snapshots = [_directory_snapshot(source_root, "*.py")]
    tool_source_snapshots = [_specific_files_snapshot(relevant_tool_sources)]
    input_snapshots = [input_before]
    manifest_snapshots = [manifest_before]
    if template_snapshots[0]["file_count"] != EXPECTED_TEMPLATE_COUNT:
        raise RuntimeError(
            f"original Sharpa template count changed: {template_snapshots[0]['file_count']}"
        )

    from dexonomy.op import gen_grasp_admm as grasp_module

    mp.set_start_method("spawn", force=True)
    runs = {}
    for label, _workers in mode_specs:
        workers, output_root, cfg, cfg_dict = mode_cfgs[label]
        runs[label] = _run_mode(
            label,
            workers,
            grasp_module,
            cfg,
            cfg_dict,
            output_root,
            inventory.logical_paths,
            args.expected_gpu_uuid,
            int(args.expected_cpus),
        )
        template_snapshots.append(_directory_snapshot(template_root, "*.npy"))
        source_snapshots.append(_directory_snapshot(source_root, "*.py"))
        tool_source_snapshots.append(
            _specific_files_snapshot(relevant_tool_sources)
        )
        input_snapshots.append(_selected_input_snapshot(inventory))
        manifest_snapshots.append(_manifest_snapshot(packed_manifest))

    comparisons = {
        f"{a_before_label}_vs_{b_label}": _compare_scientific_outputs(
            artifact_root / a_before_label, artifact_root / b_label
        ),
        f"{a_before_label}_vs_{a_after_label}": _compare_scientific_outputs(
            artifact_root / a_before_label, artifact_root / a_after_label
        ),
    }
    template_gate = _snapshot_comparison(*template_snapshots)
    source_gate = _snapshot_comparison(*source_snapshots)
    tool_source_gate = _specific_snapshot_comparison(*tool_source_snapshots)
    input_gate = all(
        snapshot == input_snapshots[0] for snapshot in input_snapshots[1:]
    ) and all(
        snapshot["record_count"] == EXPECTED_INPUTS
        and snapshot["matches_selection"]
        for snapshot in input_snapshots
    )
    manifest_gate = all(
        snapshot == manifest_snapshots[0]
        for snapshot in manifest_snapshots[1:]
    )

    a_walls = (
        float(runs[a_before_label]["wall_seconds"]),
        float(runs[a_after_label]["wall_seconds"]),
    )
    b_wall = float(runs[b_label]["wall_seconds"])
    a_mean = statistics.fmean(a_walls)
    speedup_vs_a_mean = a_mean / b_wall
    speedup_vs_faster_a = min(a_walls) / b_wall
    a_spread = _relative_spread(a_walls)
    all_exact = all(comparison["exact"] for comparison in comparisons.values())
    all_runtime = all(
        run["input_accounting_gate"] and run["gpu_sampling_gate"]
        for run in runs.values()
    )
    immutable = all(
        (
            input_gate,
            manifest_gate,
            template_gate["equal"],
            source_gate["equal"],
            tool_source_gate["equal"],
        )
    )
    gate_passed = all_exact and all_runtime and immutable
    stable_bracket = a_spread <= 0.10
    profitable = (
        gate_passed
        and stable_bracket
        and b_wall < min(a_walls)
        and speedup_vs_faster_a >= 1.02
    )
    decision = (
        f"adopt_p{args.b_workers}"
        if profitable
        else f"retain_p{args.a_workers}"
    )

    report = {
        "schema_version": 1,
        "passed": gate_passed,
        "deployment_profitable": profitable,
        "decision": decision,
        "artifact_root": str(artifact_root),
        "environment": environment,
        "cuda_client_probe": cuda_probe,
        "prior_evidence": prior_evidence,
        "packed_input": {
            **packed_identity,
            "scene_key": list(inventory.scene_key),
            "input_count": len(inventory.refs),
            "official_nc_mix": {
                str(key): value for key, value in inventory.nc_mix.items()
            },
            "canonical_relative_order_sha256": _order_sha256(
                inventory.relative_paths
            ),
            "manifest_immutable": manifest_gate,
            "selected_raw_npy_immutable": input_gate,
        },
        "execution": {
            "mode_order": [label for label, _workers in mode_specs],
            "worker_counts": {
                label: workers for label, workers in mode_specs
            },
            "allocated_cpus": int(args.expected_cpus),
            "gpu_count": 1,
            "logical_gpu": GPU_ID,
            "admm_steps": 100,
            "mps_wrapper": "tools/run_with_cuda_mps_v4.sh",
            "same_mps_daemon_for_all_modes": True,
            "packed_input_backend": True,
            "benchmark_split_target_tasks_per_worker": 1,
            "records_are_not_dropped_or_reordered_by_split": True,
        },
        "same_config_except_output_and_worker_count": len(
            set(config_hashes.values())
        )
        == 1,
        "normalized_config_sha256": next(iter(config_hashes.values())),
        "config_hashes": config_hashes,
        "production_profile_gates": profile_gates,
        "runs": runs,
        "scientific_output_comparisons": comparisons,
        "performance": {
            "a_workers": int(args.a_workers),
            "b_workers": int(args.b_workers),
            "a_wall_seconds": list(a_walls),
            "a_mean_wall_seconds": a_mean,
            "a_relative_spread": a_spread,
            "a_bracket_stable_at_10_percent": stable_bracket,
            "b_wall_seconds": b_wall,
            "b_speedup_vs_a_mean": speedup_vs_a_mean,
            "b_speedup_vs_faster_a": speedup_vs_faster_a,
            "profitability_rule": (
                "all exact/immutable/runtime gates; A relative spread <=10%; "
                "B faster than both A runs and >=2% faster than the faster A"
            ),
        },
        "gates": {
            "all_npy_and_values_exact": all_exact,
            "all_runtime_and_input_accounting": all_runtime,
            "packed_manifest_immutable": manifest_gate,
            "selected_packed_records_immutable": input_gate,
            "original_33_templates_immutable": template_gate,
            "production_sources_immutable": source_gate,
            "production_tool_sources_immutable": tool_source_gate,
        },
    }
    _write_json_atomic(artifact_root / "report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if gate_passed else 3


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
