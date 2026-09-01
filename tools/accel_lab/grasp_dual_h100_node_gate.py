#!/usr/bin/env python3
"""Fresh crane5 1x/2x-H100 p15-per-card node-throughput gate.

The CPU/static commands in this module do not import Torch, Warp, MuJoCo or
Clarabel and cannot start CUDA or Slurm.  They freeze one real 330-record
packed Sharpa scene, prove an exact deterministic two-way split, model 15
workers inside each disjoint 30-CPU GPU lane, and emit the contract for a
later GPU run.

The explicitly selected ``run`` command is a lab benchmark, not a production
entry point.  It must be invoked by the companion dual-MPS launcher from an
already allocated crane5 step with exactly two H100s and 60 CPUs.  It runs:

* A1: one logical H100, p15, all 330 records;
* B: two logical H100s, p15 each, canonical even/odd 165-record shards; and
* A2: the same one-H100 p15 baseline again.

Every mode uses the already-audited CUDA-clean forkserver bootstrap; B starts
both lane pools behind one readiness barrier so sequential pool construction
cannot manufacture a two-GPU slowdown.  Every record retains the production
100 ADMM steps.  B's two output trees are one shared fresh mode root with
disjoint logical paths; promotion accounting compares every mode recursively
and byte-for-byte with the frozen exact p40 output tree as well as both A runs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path, PurePosixPath
import queue
import re
import resource
import statistics
import subprocess
import sys
import time
import traceback
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from dexonomy.util.packed_dataset import (  # noqa: E402
    PackedBundleReader,
    PackedDatasetManifest,
    PackedRecordRef,
    logical_input_path,
)


EXPECTED_INPUTS = 330
EXPECTED_TEMPLATES = 33
ADMM_STEPS = 100
EXPECTED_QP_CALLS = EXPECTED_INPUTS * ADMM_STEPS
EXPECTED_SUCCESS_OUTPUTS = 101
WORKERS_PER_GPU = 15
SINGLE_GPU_COUNT = 1
DUAL_GPU_COUNT = 2
TOTAL_CPUS = 60
CPUS_PER_GPU_LANE = TOTAL_CPUS // DUAL_GPU_COUNT
EXPECTED_JOB_ID = "62495"
MODE_ORDER = ("single_before", "dual", "single_after")
PRELOAD_MODULE = "tools.accel_lab.grasp_worker_safe_preload"

LOGICAL_INPUT_ROOT = (
    REPOSITORY
    / "output/optimization/crane6_62357/"
    "scene_local_init_n64_e1_r1/init_data"
)
PACKED_MANIFEST = (
    REPOSITORY
    / "output/optimization/crane6_62357/"
    "packed_init_n64_template8192_r1/manifest.json"
)
PROFILE_CONFIG = (
    REPOSITORY
    / "output/optimization/crane6_62357/"
    "b2_graph12_p12_c60_3300/log/grasp/.hydra/config.yaml"
)
SAFE_OUTPUT_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_dual_h100_node"
)
RUNTIME_LAUNCHER = (
    REPOSITORY / "tools/accel_lab/run_grasp_dual_h100_node_gate.sh"
)
CPU_LAUNCHER = (
    REPOSITORY / "tools/accel_lab/run_grasp_dual_h100_node_cpu_gate.sh"
)
P15_REFERENCE_REPORT = (
    REPOSITORY
    / "output/optimization/crane5_62438/cupiqp_sandbox/b2_thread_parallel/"
    "scene330_p15_nc12_r2_reverse/report.json"
)
P40_R2_REPORT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_forkserver_real_p40/"
    "job62495_real330_p40_r2/report.json"
)
P40_R3_REPORT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_forkserver_real_p40/"
    "job62495_real330_p40_exact40_r3/report.json"
)
STRICT_REFERENCE_ROOT = P40_R2_REPORT.parent / "b40_forkserver"
P15_REFERENCE_SECONDS = 38.60574621334672
P40_REFERENCE_SECONDS = 76.86692205630243

_WORKER_INITIALIZED_GPU: int | None = None
_WORKER_INIT_ERROR: str | None = None
_WORKER_EXPECTED_UUID: str | None = None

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

THREAD_ENVIRONMENT = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


class GateError(RuntimeError):
    """A static or runtime safety invariant is not satisfied."""


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_fresh(path: Path, value: Any) -> None:
    if path.exists() or path.is_symlink():
        raise GateError(f"refusing to overwrite existing path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def validate_fresh_lab_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    allowed = SAFE_OUTPUT_PARENT.resolve()
    if resolved == allowed or allowed not in resolved.parents:
        raise GateError(f"artifact root must be a fresh child of {allowed}")
    if resolved.exists() or resolved.is_symlink():
        raise GateError(f"refusing to reuse artifact root: {resolved}")
    return resolved


def _contact_count(value: Any) -> int:
    if not isinstance(value, dict):
        raise GateError("packed grasp payload is not a dict")
    aliases = (
        ("hand_cbody", "hand_contact_body_names"),
        ("hand_cpn_w", "hand_worldframe_contacts"),
        ("obj_cpn_w", "obj_worldframe_contacts"),
    )
    shapes = []
    for canonical, legacy in aliases:
        if canonical in value:
            item = value[canonical]
        elif legacy in value:
            item = value[legacy]
        else:
            raise GateError(f"packed grasp payload lacks {canonical}/{legacy}")
        shapes.append(tuple(int(part) for part in np.shape(item)))
    body, hand, obj = shapes
    if len(body) != 1 or body[0] < 1:
        raise GateError(f"invalid body contact shape: {body}")
    nc = body[0]
    if hand != (nc, 6) or obj != (nc, 6):
        raise GateError(
            f"inconsistent contact shapes: body={body}, hand={hand}, obj={obj}"
        )
    return nc


@dataclass(frozen=True)
class SceneInventory:
    scene_key: tuple[str, ...]
    refs: tuple[PackedRecordRef, ...]
    logical_paths: tuple[str, ...]
    relative_paths: tuple[str, ...]
    raw_sha256: Mapping[str, str]
    nc_by_path: Mapping[str, int]
    template_names: tuple[str, ...]
    dataset_id: str
    dataset_manifest: str
    dataset_manifest_sha256: str
    requested_manifest_sha256: str


_INVENTORY_CACHE: SceneInventory | None = None


def load_real_inventory() -> SceneInventory:
    """Read exactly one official real scene without importing CUDA modules."""

    global _INVENTORY_CACHE
    if _INVENTORY_CACHE is not None:
        return _INVENTORY_CACHE
    if PACKED_MANIFEST.is_symlink() or not PACKED_MANIFEST.is_file():
        raise GateError(f"packed manifest is not a regular file: {PACKED_MANIFEST}")
    if not LOGICAL_INPUT_ROOT.is_dir():
        raise GateError(f"logical input root is missing: {LOGICAL_INPUT_ROOT}")
    packed = PackedDatasetManifest(PACKED_MANIFEST)
    layout = packed.scene_layout(max_templates=128)
    if len(layout.template_names) != EXPECTED_TEMPLATES:
        raise GateError(
            f"packed template count {len(layout.template_names)} != {EXPECTED_TEMPLATES}"
        )

    selected = None
    for unit in packed.iter_scene_units(
        max_templates=128, max_records_per_scene=4096
    ):
        if len(unit.input_sources) != EXPECTED_INPUTS:
            continue
        grouped: dict[str, list[PackedRecordRef]] = defaultdict(list)
        for ref in unit.input_sources:
            grouped[ref.bundle_path].append(ref)
        raw_sha: dict[str, str] = {}
        nc_by_path: dict[str, int] = {}
        mix: Counter[int] = Counter()
        for bundle_name, refs in sorted(grouped.items()):
            with PackedBundleReader(Path(bundle_name)) as reader:
                for ref in refs:
                    raw = reader.read_raw(ref.logical_path)
                    if ref.logical_path in raw_sha:
                        raise GateError(
                            f"duplicate packed logical path: {ref.logical_path}"
                        )
                    raw_sha[ref.logical_path] = _sha256_bytes(raw)
                    payload = np.load(io.BytesIO(raw), allow_pickle=True).item()
                    nc = _contact_count(payload)
                    nc_by_path[ref.logical_path] = nc
                    mix[nc] += 1
        if dict(sorted(mix.items())) == OFFICIAL_NC_MIX:
            selected = (unit, raw_sha, nc_by_path)
            break
    if selected is None:
        raise GateError("packed dataset has no official 330-record scene")

    unit, raw_sha, nc_by_path = selected
    relative = tuple(ref.logical_path for ref in unit.input_sources)
    if len(relative) != len(set(relative)):
        raise GateError("selected scene contains duplicate logical paths")
    dataset_manifest = packed.dataset_manifest_path.resolve()
    _INVENTORY_CACHE = SceneInventory(
        scene_key=tuple(unit.scene_key),
        refs=tuple(unit.input_sources),
        logical_paths=tuple(
            logical_input_path(str(LOGICAL_INPUT_ROOT), ref)
            for ref in unit.input_sources
        ),
        relative_paths=relative,
        raw_sha256=dict(sorted(raw_sha.items())),
        nc_by_path=dict(sorted(nc_by_path.items())),
        template_names=tuple(layout.template_names),
        dataset_id=str(packed.dataset["dataset_id"]),
        dataset_manifest=str(dataset_manifest),
        dataset_manifest_sha256=_sha256_file(dataset_manifest),
        requested_manifest_sha256=_sha256_file(PACKED_MANIFEST),
    )
    return _INVENTORY_CACHE


def canonical_stride_shards(
    values: Sequence[Any], lane_count: int = DUAL_GPU_COUNT
) -> tuple[tuple[Any, ...], ...]:
    lane_count = int(lane_count)
    if lane_count < 1:
        raise GateError("lane_count must be positive")
    shards = tuple(tuple(values[lane::lane_count]) for lane in range(lane_count))
    flattened = [item for shard in shards for item in shard]
    if len(flattened) != len(values) or len(set(flattened)) != len(values):
        raise GateError("canonical stride shards are not a disjoint cover")
    return shards


def balanced_chunks(values: Sequence[Any], count: int) -> tuple[tuple[Any, ...], ...]:
    """Return exactly ``count`` non-empty, ordered, size-balanced chunks."""

    count = int(count)
    if count < 1 or len(values) < count:
        raise GateError(f"cannot split {len(values)} values into {count} chunks")
    small, remainder = divmod(len(values), count)
    sizes = [small + (index < remainder) for index in range(count)]
    chunks = []
    offset = 0
    for size in sizes:
        chunks.append(tuple(values[offset : offset + size]))
        offset += size
    if offset != len(values) or tuple(item for chunk in chunks for item in chunk) != tuple(values):
        raise GateError("balanced chunking changed canonical order")
    return tuple(chunks)


def partition_cpu_sibling_groups(
    cpu_ids: Sequence[int],
    topology: Mapping[int, tuple[int, int]],
    lane_count: int = DUAL_GPU_COUNT,
) -> tuple[tuple[int, ...], ...]:
    """Assign whole physical-core sibling groups to equal logical-CPU lanes."""

    canonical = tuple(sorted(int(cpu) for cpu in cpu_ids))
    if len(canonical) != TOTAL_CPUS or len(set(canonical)) != TOTAL_CPUS:
        raise GateError(f"expected {TOTAL_CPUS} distinct allocated CPUs")
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for cpu in canonical:
        if cpu not in topology:
            raise GateError(f"missing CPU topology for logical CPU {cpu}")
        groups[tuple(topology[cpu])].append(cpu)
    target = len(canonical) // int(lane_count)
    lanes: list[list[int]] = [[] for _ in range(int(lane_count))]
    for _key, siblings in sorted(groups.items()):
        siblings = sorted(siblings)
        choices = [
            lane
            for lane in range(len(lanes))
            if len(lanes[lane]) + len(siblings) <= target
        ]
        if not choices:
            raise GateError("whole sibling groups cannot form equal CPU lanes")
        lane = min(choices, key=lambda index: (len(lanes[index]), index))
        lanes[lane].extend(siblings)
    result = tuple(tuple(sorted(lane)) for lane in lanes)
    if any(len(lane) != target for lane in result):
        raise GateError(f"CPU lanes are not equal {target}-CPU sets: {result}")
    if set().union(*(set(lane) for lane in result)) != set(canonical):
        raise GateError("CPU lane sets do not cover the allocation")
    return result


def _system_cpu_topology(cpu_ids: Sequence[int]) -> dict[int, tuple[int, int]]:
    topology = {}
    for cpu in cpu_ids:
        root = Path(f"/sys/devices/system/cpu/cpu{int(cpu)}/topology")
        try:
            package = int((root / "physical_package_id").read_text().strip())
            core = int((root / "core_id").read_text().strip())
        except (OSError, ValueError) as error:
            raise GateError(f"cannot read topology for CPU {cpu}: {error}") from error
        topology[int(cpu)] = (package, core)
    return topology


def _order_sha256(values: Iterable[str]) -> str:
    return _sha256_bytes("".join(f"{value}\n" for value in values).encode())


def real_shard_report(inventory: SceneInventory | None = None) -> dict[str, Any]:
    inventory = inventory or load_real_inventory()
    shards = canonical_stride_shards(inventory.relative_paths)
    reinterleaved = tuple(
        value
        for index in range(max(map(len, shards)))
        for shard in shards
        for value in shard[index : index + 1]
    )
    reports = []
    for lane, shard in enumerate(shards):
        template_mix = Counter(PurePosixPath(path).parts[0] for path in shard)
        nc_mix = Counter(inventory.nc_by_path[path] for path in shard)
        chunks = balanced_chunks(shard, WORKERS_PER_GPU)
        reports.append(
            {
                "lane": lane,
                "record_count": len(shard),
                "order_sha256": _order_sha256(shard),
                "template_count": len(template_mix),
                "records_per_template_histogram": dict(
                    sorted(Counter(template_mix.values()).items())
                ),
                "nc_mix": {str(key): value for key, value in sorted(nc_mix.items())},
                "chunk_count": len(chunks),
                "chunk_size_histogram": {
                    str(key): value
                    for key, value in sorted(Counter(map(len, chunks)).items())
                },
            }
        )
    expected_half = {key: value // 2 for key, value in OFFICIAL_NC_MIX.items()}
    passed = all(
        report["record_count"] == EXPECTED_INPUTS // 2
        and report["template_count"] == EXPECTED_TEMPLATES
        and report["records_per_template_histogram"] == {5: EXPECTED_TEMPLATES}
        and {int(key): value for key, value in report["nc_mix"].items()} == expected_half
        and report["chunk_count"] == WORKERS_PER_GPU
        and report["chunk_size_histogram"] == {"11": WORKERS_PER_GPU}
        for report in reports
    )
    return {
        "algorithm": "canonical_index_mod_2",
        "canonical_order_sha256": _order_sha256(inventory.relative_paths),
        "union_is_exact": set(shards[0]) | set(shards[1]) == set(inventory.relative_paths),
        "intersection_is_empty": not set(shards[0]).intersection(shards[1]),
        "canonical_reinterleave_is_exact": reinterleaved
        == inventory.relative_paths,
        "lanes": reports,
        "passed": passed
        and reinterleaved == inventory.relative_paths
        and set(shards[0]) | set(shards[1]) == set(inventory.relative_paths)
        and not set(shards[0]).intersection(shards[1]),
    }


def cpu_admission_fixture() -> dict[str, Any]:
    cpu_ids = tuple(range(TOTAL_CPUS))
    # Two SMT siblings per synthetic core: (0, 30), ..., (29, 59).
    topology = {cpu: (0, cpu % 30) for cpu in cpu_ids}
    lanes = partition_cpu_sibling_groups(cpu_ids, topology)
    sibling_groups = {
        core: {cpu for cpu in cpu_ids if topology[cpu] == (0, core)}
        for core in range(30)
    }
    whole = all(
        any(group.issubset(set(lane)) for lane in lanes)
        for group in sibling_groups.values()
    )
    return {
        "allocation_cpus": TOTAL_CPUS,
        "workers_per_gpu": WORKERS_PER_GPU,
        "cpus_per_gpu_lane": CPUS_PER_GPU_LANE,
        "single": {
            "gpu_count": 1,
            "outer_workers": WORKERS_PER_GPU,
            "admitted_lane_cpus": CPUS_PER_GPU_LANE,
            "worker_cpu_affinity": list(lanes[0]),
        },
        "dual": {
            "gpu_count": 2,
            "outer_workers": DUAL_GPU_COUNT * WORKERS_PER_GPU,
            "admitted_lane_cpus": DUAL_GPU_COUNT * CPUS_PER_GPU_LANE,
            "worker_cpu_affinities": [list(lane) for lane in lanes],
            "sets_disjoint": not set(lanes[0]).intersection(lanes[1]),
            "sets_cover_all": set(lanes[0]) | set(lanes[1]) == set(cpu_ids),
            "whole_sibling_groups": whole,
        },
        "passed": all(
            (
                len(lanes[0]) == CPUS_PER_GPU_LANE,
                len(lanes[1]) == CPUS_PER_GPU_LANE,
                not set(lanes[0]).intersection(lanes[1]),
                whole,
            )
        ),
    }


def cpu_output_fixture(inventory: SceneInventory | None = None) -> dict[str, Any]:
    inventory = inventory or load_real_inventory()
    baseline = {
        path: _sha256_bytes(
            f"{inventory.raw_sha256[path]}|admm_steps={ADMM_STEPS}".encode()
        )
        for path in inventory.relative_paths
    }
    candidate: dict[str, str] = {}
    for shard in canonical_stride_shards(inventory.relative_paths):
        for path in shard:
            if path in candidate:
                raise GateError(f"dual fixture duplicated output path: {path}")
            candidate[path] = _sha256_bytes(
                f"{inventory.raw_sha256[path]}|admm_steps={ADMM_STEPS}".encode()
            )
    return {
        "baseline_count": len(baseline),
        "dual_aggregate_count": len(candidate),
        "path_set_exact": set(baseline) == set(candidate),
        "raw_map_exact": baseline == candidate,
        "admm_steps_per_record": ADMM_STEPS,
        "passed": baseline == candidate and len(candidate) == EXPECTED_INPUTS,
    }


def _source_entry(path: Path, fragments: Sequence[str]) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    missing = [fragment for fragment in fragments if fragment not in text]
    return {
        "path": str(path),
        "sha256": _sha256_file(path),
        "missing_fragments": missing,
        "passed": not missing,
    }


def source_audit() -> dict[str, Any]:
    entries = {
        "scene_scheduler": _source_entry(
            REPOSITORY / "dexonomy/op/gen_grasp_admm.py",
            (
                "def _run_scene_local_gpu_pools(",
                "def _operate_scene_local_grasp(",
                "step\": 100",
                "pool_factory(processes=process_per_gpu)",
            ),
        ),
        "packed_reader": _source_entry(
            REPOSITORY / "dexonomy/util/packed_dataset.py",
            (
                "class PackedDatasetManifest",
                "def iter_scene_units(",
                "def read_raw(",
            ),
        ),
        "single_h100_authority": _source_entry(
            REPOSITORY / "tools/accel_lab/grasp_worker_saturation_aba.py",
            (
                "class _NvmlSampler",
                "def _compare_scientific_outputs(",
                "EXPECTED_INPUTS = 330",
            ),
        ),
        "safe_forkserver_preload": _source_entry(
            REPOSITORY / "tools/accel_lab/grasp_worker_safe_preload.py",
            (
                "safe grasp forkserver preload requires single-threaded",
                'if "warp" in sys.modules',
                'name.startswith("dexonomy")',
                '"torch_cuda_initialized": torch.cuda.is_initialized()',
            ),
        ),
    }
    return {"entries": entries, "passed": all(item["passed"] for item in entries.values())}


def _read_json_object(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise GateError(f"historical authority is not a regular file: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise GateError(f"cannot read historical authority {path}: {error}") from error
    if not isinstance(value, dict):
        raise GateError(f"historical authority is not a JSON object: {path}")
    return value


def historical_reference_audit() -> dict[str, Any]:
    """Validate the frozen p15 timing and exact p40 scientific authorities."""

    p15 = _read_json_object(P15_REFERENCE_REPORT)
    p40_r2 = _read_json_object(P40_R2_REPORT)
    p40_r3 = _read_json_object(P40_R3_REPORT)
    p15_counts = p15.get("baseline", {}).get("runtime_metrics", {}).get("counts", {})
    p40_counts = p40_r2.get("candidate_run", {}).get("runtime_metrics", {}).get("counts", {})
    p15_tree = p15.get("scientific_output_tree", {})
    p40_tree = p40_r2.get("scientific_output_comparison", {})
    official_mix = {
        int(key): int(value) for key, value in p15.get("official_nc_mix", {}).items()
    }
    checks = {
        "p15_report_passed": p15.get("passed") is True,
        "p15_real_330_scope": p15.get("input_count") == EXPECTED_INPUTS
        and official_mix == OFFICIAL_NC_MIX,
        "p15_timing_frozen": math.isclose(
            float(p15.get("baseline", {}).get("wall_seconds", math.nan)),
            P15_REFERENCE_SECONDS,
            rel_tol=0.0,
            abs_tol=1e-12,
        ),
        "p15_counts_complete": p15.get("baseline", {}).get("result_count")
        == EXPECTED_INPUTS
        and p15_counts.get("input_wall_logical_count") == EXPECTED_INPUTS
        and p15_counts.get("qp_call_count") == EXPECTED_QP_CALLS
        and p15_counts.get("successful_grasp_count") == EXPECTED_SUCCESS_OUTPUTS,
        "p15_scientific_exact_101": p15_tree.get("exact") is True
        and p15_tree.get("file_paths_equal") is True
        and p15_tree.get("raw_file_bytes_equal") is True
        and p15_tree.get("nested_values_atol0_rtol0") is True
        and p15_tree.get("baseline_grasp_files") == EXPECTED_SUCCESS_OUTPUTS
        and p15_tree.get("candidate_grasp_files") == EXPECTED_SUCCESS_OUTPUTS,
        "p15_templates_33_immutable": p15.get("template_hash_gate", {}).get("equal")
        is True
        and p15.get("template_hash_gate", {}).get("file_count")
        == EXPECTED_TEMPLATES,
        "p15_production_sources_immutable": p15.get(
            "production_source_hash_gate", {}
        ).get("equal")
        is True,
        "p40_r2_timing_frozen": math.isclose(
            float(p40_r2.get("candidate_run", {}).get("wall_seconds", math.nan)),
            P40_REFERENCE_SECONDS,
            rel_tol=0.0,
            abs_tol=1e-12,
        ),
        "p40_r2_counts_complete": p40_r2.get("candidate_run", {}).get(
            "result_count"
        )
        == EXPECTED_INPUTS
        and p40_counts.get("input_wall_logical_count") == EXPECTED_INPUTS
        and p40_counts.get("qp_call_count") == EXPECTED_QP_CALLS
        and p40_counts.get("successful_grasp_count") == EXPECTED_SUCCESS_OUTPUTS,
        "p40_r2_scientific_exact_101": p40_tree.get("exact") is True
        and p40_tree.get("all_npy_path_set_exact") is True
        and p40_tree.get("all_npy_raw_bytes_exact") is True
        and p40_tree.get("recursive_grasp_values_atol0_rtol0") is True
        and p40_tree.get("candidate_npy_count") == EXPECTED_SUCCESS_OUTPUTS,
        "p40_r3_rejudges_r2_exact": p40_r3.get("passed") is True
        and p40_r3.get("scientific_checks", {}).get(
            "r2_scientifically_rejudged_exact"
        )
        is True
        and p40_r3.get("r2_scientific_rejudgment", {}).get("passed") is True,
        "strict_reference_tree_present": STRICT_REFERENCE_ROOT.is_dir()
        and not STRICT_REFERENCE_ROOT.is_symlink()
        and len(tuple(STRICT_REFERENCE_ROOT.rglob("*.npy")))
        == EXPECTED_SUCCESS_OUTPUTS,
    }
    return {
        "p15": {
            "report_path": str(P15_REFERENCE_REPORT),
            "report_sha256": _sha256_file(P15_REFERENCE_REPORT),
            "wall_seconds": P15_REFERENCE_SECONDS,
            "workers": 15,
        },
        "p40": {
            "r2_report_path": str(P40_R2_REPORT),
            "r2_report_sha256": _sha256_file(P40_R2_REPORT),
            "r3_report_path": str(P40_R3_REPORT),
            "r3_report_sha256": _sha256_file(P40_R3_REPORT),
            "strict_reference_root": str(STRICT_REFERENCE_ROOT),
            "wall_seconds": P40_REFERENCE_SECONDS,
            "workers": 40,
        },
        "checks": checks,
        "passed": all(checks.values()),
    }


def runtime_contract() -> dict[str, Any]:
    return {
        "authorized_now": False,
        "node": "crane5",
        "allocation": {"job_id": EXPECTED_JOB_ID, "gpus": 2, "cpus": 60},
        "process_start": "CUDA-clean forkserver for every A/B/A pool",
        "modes": [
            {"name": "single_before", "gpus": [0], "workers_per_gpu": 15, "cpu_lane_width": 30, "records": 330},
            {"name": "dual", "gpus": [0, 1], "workers_per_gpu": 15, "cpu_lane_width": 30, "records": 330},
            {"name": "single_after", "gpus": [0], "workers_per_gpu": 15, "cpu_lane_width": 30, "records": 330},
        ],
        "dual_sharding": "canonical_index_mod_2; 165 records/card; 5/template/card",
        "scientific_contract": {
            "admm_steps_each_record": ADMM_STEPS,
            "same_packed_raw_inputs": True,
            "recursive_npy_path_set_and_raw_sha256_exact": True,
            "strict_reference_success_outputs": EXPECTED_SUCCESS_OUTPUTS,
            "production_source_or_template_edits": False,
        },
        "measurement": {
            "aggregate_records_per_second": True,
            "per_gpu_utilization_power_memory": True,
            "aggregate_power_and_memory": True,
            "total_and_per_gpu_cpu_utilization": True,
            "single_bracket_spread": True,
            "dual_scaling_efficiency": "dual throughput / (2 * faster single throughput)",
            "historical_targets_seconds": {
                "p15_single": P15_REFERENCE_SECONDS,
                "p40_exact_forkserver": P40_REFERENCE_SECONDS,
            },
            "per_gpu_feed_check": (
                "each dual GPU mean utilization and power / faster single GPU; "
                "both ratios must retain at least 0.80"
            ),
        },
    }


def static_report() -> dict[str, Any]:
    inventory = load_real_inventory()
    shards = real_shard_report(inventory)
    cpu = cpu_admission_fixture()
    output = cpu_output_fixture(inventory)
    sources = source_audit()
    history = historical_reference_audit()
    return {
        "schema": "dexonomy-dual-h100-node-p15-static-v2",
        "scope": "CPU/static only; no CUDA, Slurm, production, template or old-report writes",
        "packed_input": {
            "requested_manifest": str(PACKED_MANIFEST),
            "requested_manifest_sha256": inventory.requested_manifest_sha256,
            "dataset_manifest": inventory.dataset_manifest,
            "dataset_manifest_sha256": inventory.dataset_manifest_sha256,
            "dataset_id": inventory.dataset_id,
            "scene_key": list(inventory.scene_key),
            "records": len(inventory.refs),
            "templates": len(inventory.template_names),
            "raw_input_tree_sha256": _sha256_bytes(
                json.dumps(
                    inventory.raw_sha256, sort_keys=True, separators=(",", ":")
                ).encode()
            ),
        },
        "deterministic_shards": shards,
        "cpu_admission": cpu,
        "raw_output_fixture": output,
        "source_audit": sources,
        "historical_reference_audit": history,
        "runtime_contract": runtime_contract(),
        "passed": bool(
            shards["passed"]
            and cpu["passed"]
            and output["passed"]
            and sources["passed"]
            and history["passed"]
        ),
    }


# -------------------------- Explicit future GPU path -----------------------


def _normal_uuid(value: object) -> str:
    return str(value).strip().lower().removeprefix("gpu-")


def _split_csv(value: str | None) -> tuple[str, ...]:
    return tuple(part.strip() for part in (value or "").split(",") if part.strip())


def _runtime_environment_gate(expected_job_id: str, expected_uuids: Sequence[str]) -> dict[str, Any]:
    if str(expected_job_id) != EXPECTED_JOB_ID:
        raise GateError(
            f"this gate is locked to Slurm job {EXPECTED_JOB_ID}, got {expected_job_id}"
        )
    job_id = os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOBID")
    if str(job_id) != str(expected_job_id):
        raise GateError(f"Slurm job mismatch: {job_id!r} != {expected_job_id!r}")
    step_id = os.environ.get("SLURM_STEP_ID")
    if not step_id or step_id in {"batch", "extern"}:
        raise GateError(f"dedicated Slurm step required, got {step_id!r}")
    affinity = tuple(sorted(os.sched_getaffinity(0)))
    if len(affinity) != TOTAL_CPUS:
        raise GateError(f"expected {TOTAL_CPUS} allocated CPUs, got {len(affinity)}")
    if int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) != TOTAL_CPUS:
        raise GateError("SLURM_CPUS_PER_TASK must be 60")
    if len(_split_csv(os.environ.get("SLURM_STEP_GPUS"))) != DUAL_GPU_COUNT:
        raise GateError("Slurm step must own exactly two GPUs")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1":
        raise GateError("dual MPS client namespace must be CUDA_VISIBLE_DEVICES=0,1")
    if os.environ.get("GPU_DEVICE_ORDINAL") != "0,1":
        raise GateError("dual MPS client namespace must be GPU_DEVICE_ORDINAL=0,1")
    if len(expected_uuids) != DUAL_GPU_COUNT or len(set(map(_normal_uuid, expected_uuids))) != 2:
        raise GateError("launcher must provide two distinct physical GPU UUIDs")
    bad_threads = {
        name: os.environ.get(name)
        for name in THREAD_ENVIRONMENT
        if os.environ.get(name) != "1"
    }
    if bad_threads:
        raise GateError(f"math threads must be one: {bad_threads}")
    if os.environ.get("PYTHONNOUSERSITE") != "1":
        raise GateError("PYTHONNOUSERSITE=1 is required")
    mps_pipe = Path(os.environ.get("CUDA_MPS_PIPE_DIRECTORY", ""))
    mps_log = Path(os.environ.get("CUDA_MPS_LOG_DIRECTORY", ""))
    if not mps_pipe.is_absolute() or not mps_pipe.is_dir():
        raise GateError(f"invalid private MPS pipe: {mps_pipe}")
    if not mps_log.is_absolute() or not mps_log.is_dir():
        raise GateError(f"invalid private MPS log: {mps_log}")
    if f"dexonomy-mps-dual-lab-{expected_job_id}." not in str(mps_pipe.parent):
        raise GateError(f"MPS path is not from the dual lab launcher: {mps_pipe}")

    step_name = f"{expected_job_id}.{step_id}"
    completed = subprocess.run(
        ["scontrol", "show", "step", "-o", step_name],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    if completed.returncode:
        raise GateError(f"cannot audit Slurm step {step_name}: {completed.stderr.strip()}")
    scontrol = completed.stdout.strip()
    if not re.search(r"(?:^|\s)NodeList=crane5(?:\s|$)", scontrol):
        raise GateError(f"gate is crane5-only: {scontrol}")
    if not re.search(r"(?:^|\s)State=RUNNING(?:\s|$)", scontrol):
        raise GateError(f"Slurm step is not RUNNING: {scontrol}")
    tres_match = re.search(r"(?:^|\s)TRES=([^\s]+)", scontrol)
    tres = () if tres_match is None else tuple(tres_match.group(1).split(","))
    if tuple(item for item in tres if item.startswith("gres/gpu=")) != ("gres/gpu=2",):
        raise GateError(f"Slurm StepTRES does not prove two GPUs: {tres}")
    return {
        "job_id": str(job_id),
        "step_id": str(step_id),
        "step_name": step_name,
        "node": "crane5",
        "allocated_cpu_ids": list(affinity),
        "expected_gpu_uuids": list(expected_uuids),
        "mps_pipe": str(mps_pipe),
        "mps_log": str(mps_log),
        "scontrol": scontrol,
    }


def _cuda_client_probe(expected_uuids: Sequence[str]) -> dict[str, Any]:
    source = r'''
import json
import torch
rows=[]
for index in range(torch.cuda.device_count()):
    props=torch.cuda.get_device_properties(index)
    rows.append({"index": index, "name": props.name, "uuid": str(props.uuid),
                 "total_memory_bytes": int(props.total_memory)})
print("DEXONOMY_DUAL_CUDA_PROBE=" + json.dumps(rows, sort_keys=True))
'''
    completed = subprocess.run(
        [sys.executable, "-c", source], capture_output=True, text=True,
        check=False, timeout=60,
    )
    if completed.returncode:
        raise GateError(f"CUDA client probe failed: {completed.stderr.strip()}")
    prefix = "DEXONOMY_DUAL_CUDA_PROBE="
    rows = [line[len(prefix):] for line in completed.stdout.splitlines() if line.startswith(prefix)]
    if len(rows) != 1:
        raise GateError(f"unexpected CUDA probe output: {completed.stdout!r}")
    devices = json.loads(rows[0])
    if len(devices) != 2 or [row["index"] for row in devices] != [0, 1]:
        raise GateError(f"CUDA client does not see logical devices 0,1: {devices}")
    if any("H100" not in str(row.get("name", "")).upper() for row in devices):
        raise GateError(f"crane5 gate requires two H100 devices: {devices}")
    actual = [_normal_uuid(row["uuid"]) for row in devices]
    expected = [_normal_uuid(uuid) for uuid in expected_uuids]
    if actual != expected:
        raise GateError(f"CUDA UUID order mismatch: {actual} != {expected}")
    return {"devices": devices, "passed": True}


def _pin_worker_cpu_set(cpu_ids: Sequence[int]) -> None:
    os.sched_setaffinity(0, {int(cpu) for cpu in cpu_ids})


def _namespace_snapshot() -> dict[str, str | None]:
    return {
        name: os.environ.get(name)
        for name in (
            "CUDA_VISIBLE_DEVICES",
            "GPU_DEVICE_ORDINAL",
            "CUDA_MPS_PIPE_DIRECTORY",
            "CUDA_MPS_LOG_DIRECTORY",
            "SLURM_JOB_ID",
            "SLURM_STEP_ID",
        )
    }


def _proc_io() -> dict[str, int]:
    values: dict[str, int] = {}
    try:
        for line in Path("/proc/self/io").read_text(encoding="utf-8").splitlines():
            name, value = line.split(":", 1)
            values[name.strip()] = int(value.strip())
    except (OSError, ValueError):
        pass
    return values


def _forkserver_worker_initializer(
    ready_queue,
    release_event,
    gpu_id: int,
    expected_uuid: str,
    expected_namespace: Mapping[str, str | None],
    cpu_ids: Sequence[int],
    release_timeout_seconds: float,
) -> None:
    """Audit one CUDA-clean forkserver child before any real task dispatch."""

    global _WORKER_INITIALIZED_GPU, _WORKER_INIT_ERROR, _WORKER_EXPECTED_UUID
    pid = os.getpid()
    started = time.perf_counter()
    io_before = _proc_io()
    report: dict[str, Any] = {
        "schema_version": 1,
        "pid": pid,
        "gpu_id": int(gpu_id),
        "namespace": _namespace_snapshot(),
        "namespace_exact": _namespace_snapshot() == dict(expected_namespace),
    }
    try:
        _pin_worker_cpu_set(cpu_ids)
        expected_affinity = sorted(int(cpu) for cpu in cpu_ids)
        if sorted(os.sched_getaffinity(0)) != expected_affinity:
            raise GateError("forkserver worker CPU affinity did not stick")
        if len(expected_affinity) != CPUS_PER_GPU_LANE:
            raise GateError(
                f"forkserver worker requires a {CPUS_PER_GPU_LANE}-CPU lane"
            )

        preload = sys.modules.get(PRELOAD_MODULE)
        if preload is None:
            raise GateError("worker did not inherit the safe preload attestation")
        attestation = dict(preload.ATTESTATION)
        report["forkserver_attestation"] = attestation
        if int(attestation.get("server_pid", -1)) == pid:
            raise GateError("worker PID unexpectedly equals forkserver PID")
        if attestation.get("thread_count") != 1:
            raise GateError("forkserver was not single-threaded")
        if attestation.get("torch_cuda_initialized") is not False:
            raise GateError("forkserver initialized Torch CUDA")
        if attestation.get("warp_imported") is not False:
            raise GateError("forkserver imported Warp")
        if attestation.get("dexonomy_imported") is not False:
            raise GateError("forkserver imported Dexonomy")
        if attestation.get("namespace_environment") != dict(expected_namespace):
            raise GateError("forkserver MPS/Slurm namespace changed")
        if report["namespace_exact"] is not True:
            raise GateError("worker MPS/Slurm namespace changed")

        import torch

        report["torch_cuda_initialized_before_dexonomy"] = torch.cuda.is_initialized()
        if torch.cuda.is_initialized():
            raise GateError("worker inherited initialized Torch CUDA")
        import_started = time.perf_counter()
        from dexonomy.op import gen_grasp_admm as grasp

        report["dexonomy_warp_import_seconds"] = time.perf_counter() - import_started
        report["warp_imported_in_worker"] = "warp" in sys.modules
        if not report["warp_imported_in_worker"]:
            raise GateError("real grasp worker did not import Warp")
        cuda_started = time.perf_counter()
        grasp.init_worker(int(gpu_id), True)
        report["cuda_worker_init_seconds"] = time.perf_counter() - cuda_started
        if not torch.cuda.is_initialized():
            raise GateError("real worker did not initialize Torch CUDA")
        if torch.cuda.device_count() != DUAL_GPU_COUNT:
            raise GateError("dual-MPS worker must see exactly logical GPUs 0 and 1")
        if torch.cuda.current_device() != int(gpu_id):
            raise GateError(f"worker did not pin logical GPU {gpu_id}")
        props = torch.cuda.get_device_properties(int(gpu_id))
        actual_uuid = str(props.uuid)
        if _normal_uuid(actual_uuid) != _normal_uuid(expected_uuid):
            raise GateError(f"worker UUID mismatch: {actual_uuid} != {expected_uuid}")
        if grasp._ISOLATED_WORKER_GPU_ID != int(gpu_id):
            raise GateError("production worker GPU pin did not persist")
        if grasp._MUJOCO_MODEL_CACHE:
            raise GateError("worker MuJoCo cache was not empty after reset")
        mesh_runtime = grasp.mesh_query_runtime()
        if mesh_runtime.cache or mesh_runtime.counts or mesh_runtime.timings:
            raise GateError("worker mesh runtime was not empty after reset")

        after = resource.getrusage(resource.RUSAGE_SELF)
        io_after = _proc_io()
        report.update(
            {
                "passed": True,
                "ready_seconds": time.perf_counter() - started,
                "logical_device": int(torch.cuda.current_device()),
                "device_count": int(torch.cuda.device_count()),
                "gpu_name": props.name,
                "gpu_uuid": actual_uuid,
                "cpu_affinity": sorted(os.sched_getaffinity(0)),
                "torch_cuda_initialized_after_worker_init": True,
                "isolated_worker_gpu_id": grasp._ISOLATED_WORKER_GPU_ID,
                "mujoco_cache_empty": not bool(grasp._MUJOCO_MODEL_CACHE),
                "mesh_cache_empty": not bool(mesh_runtime.cache),
                "maximum_rss_kib": int(after.ru_maxrss),
                "major_page_faults": int(after.ru_majflt),
                "minor_page_faults": int(after.ru_minflt),
                "proc_io_delta": {
                    name: int(io_after.get(name, 0) - io_before.get(name, 0))
                    for name in sorted(set(io_before) | set(io_after))
                },
                "source_hashes": {
                    "dexonomy/op/gen_grasp_admm.py": _sha256_file(
                        REPOSITORY / "dexonomy/op/gen_grasp_admm.py"
                    ),
                    "tools/accel_lab/grasp_worker_safe_preload.py": _sha256_file(
                        REPOSITORY / "tools/accel_lab/grasp_worker_safe_preload.py"
                    ),
                    "tools/accel_lab/grasp_dual_h100_node_gate.py": _sha256_file(
                        Path(__file__).resolve()
                    ),
                },
            }
        )
        _WORKER_INITIALIZED_GPU = int(gpu_id)
        _WORKER_INIT_ERROR = None
        _WORKER_EXPECTED_UUID = str(expected_uuid)
    except BaseException as error:
        _WORKER_INITIALIZED_GPU = None
        _WORKER_INIT_ERROR = f"{type(error).__name__}: {error}"
        _WORKER_EXPECTED_UUID = None
        report.update(
            {
                "passed": False,
                "ready_seconds": time.perf_counter() - started,
                "error": _WORKER_INIT_ERROR,
                "traceback": traceback.format_exc(),
            }
        )
    ready_queue.put(report)
    if not release_event.wait(timeout=float(release_timeout_seconds)):
        _WORKER_INITIALIZED_GPU = None
        _WORKER_INIT_ERROR = "parent did not release the startup barrier"


class _ReadyForkserverLanePoolFactory:
    """Build every mode lane concurrently, then release one audited barrier."""

    def __init__(
        self,
        *,
        context,
        gpu_ids: Sequence[int],
        expected_uuids: Sequence[str],
        cpu_sets: Sequence[Sequence[int]],
        expected_namespace: Mapping[str, str | None],
        startup_root: Path,
        timeout_seconds: float,
    ) -> None:
        self.context = context
        self.gpu_ids = tuple(int(value) for value in gpu_ids)
        self.expected_uuids = tuple(str(value) for value in expected_uuids)
        self.cpu_sets = tuple(tuple(int(cpu) for cpu in lane) for lane in cpu_sets)
        self.expected_namespace = dict(expected_namespace)
        self.startup_root = startup_root
        self.timeout_seconds = float(timeout_seconds)
        self.call_count = 0
        self.report: dict[str, Any] | None = None
        self._pools: list[Any] = []
        if not (
            len(self.gpu_ids)
            == len(self.expected_uuids)
            == len(self.cpu_sets)
            in {1, 2}
        ):
            raise GateError("forkserver lanes/UUIDs/CPU sets must have width 1 or 2")
        if any(len(lane) != CPUS_PER_GPU_LANE for lane in self.cpu_sets):
            raise GateError("each forkserver lane must retain all 30 admitted CPUs")
        if self.timeout_seconds <= 0:
            raise GateError("forkserver startup timeout must be positive")

    def _build_all(self, processes: int) -> None:
        queues = []
        events = []
        constructor_seconds = []
        lane_records: list[list[dict[str, Any]]] = []
        started = time.perf_counter()
        try:
            # Construct every B lane before waiting on either.  Both imports and
            # CUDA initialization therefore overlap; production dispatch starts
            # only after the aggregate readiness audit releases both events.
            for gpu_id, expected_uuid, cpu_set in zip(
                self.gpu_ids, self.expected_uuids, self.cpu_sets
            ):
                ready_queue = self.context.Queue()
                release_event = self.context.Event()
                lane_started = time.perf_counter()
                pool = self.context.Pool(
                    processes=processes,
                    initializer=_forkserver_worker_initializer,
                    initargs=(
                        ready_queue,
                        release_event,
                        gpu_id,
                        expected_uuid,
                        self.expected_namespace,
                        cpu_set,
                        self.timeout_seconds,
                    ),
                )
                constructor_seconds.append(time.perf_counter() - lane_started)
                queues.append(ready_queue)
                events.append(release_event)
                self._pools.append(pool)
            for ready_queue in queues:
                records = []
                for _ in range(processes):
                    try:
                        records.append(ready_queue.get(timeout=self.timeout_seconds))
                    except queue.Empty as error:
                        raise TimeoutError(
                            f"only {len(records)}/{processes} lane workers became ready"
                        ) from error
                lane_records.append(records)

            all_records = [record for records in lane_records for record in records]
            worker_pids = {int(record["pid"]) for record in all_records}
            server_pids = {
                int(record["forkserver_attestation"]["server_pid"])
                for record in all_records
                if isinstance(record.get("forkserver_attestation"), dict)
            }
            source_sets = {
                json.dumps(record.get("source_hashes"), sort_keys=True)
                for record in all_records
            }
            lane_reports = []
            for lane, (gpu_id, expected_uuid, cpu_set, records) in enumerate(
                zip(self.gpu_ids, self.expected_uuids, self.cpu_sets, lane_records)
            ):
                pids = {int(record["pid"]) for record in records}
                checks = {
                    "all_worker_records": len(records) == WORKERS_PER_GPU,
                    "all_unique_worker_pids": len(pids) == WORKERS_PER_GPU,
                    "all_workers_passed": all(
                        record.get("passed") is True for record in records
                    ),
                    "namespace_exact": all(
                        record.get("namespace_exact") is True for record in records
                    ),
                    "uuid_exact": all(
                        _normal_uuid(record.get("gpu_uuid"))
                        == _normal_uuid(expected_uuid)
                        for record in records
                    ),
                    "logical_gpu_exact": all(
                        record.get("device_count") == DUAL_GPU_COUNT
                        and record.get("logical_device") == gpu_id
                        and record.get("isolated_worker_gpu_id") == gpu_id
                        for record in records
                    ),
                    "full_30_cpu_affinity": all(
                        record.get("cpu_affinity") == sorted(cpu_set)
                        for record in records
                    ),
                    "server_cuda_warp_dexonomy_clean": all(
                        record.get("forkserver_attestation", {}).get(
                            "torch_cuda_initialized"
                        )
                        is False
                        and record.get("forkserver_attestation", {}).get(
                            "warp_imported"
                        )
                        is False
                        and record.get("forkserver_attestation", {}).get(
                            "dexonomy_imported"
                        )
                        is False
                        for record in records
                    ),
                }
                lane_reports.append(
                    {
                        "lane": lane,
                        "gpu_id": gpu_id,
                        "expected_uuid": expected_uuid,
                        "worker_pid_count": len(pids),
                        "worker_pids": sorted(pids),
                        "constructor_seconds": constructor_seconds[lane],
                        "worker_ready_seconds": {
                            "min": min(float(record["ready_seconds"]) for record in records),
                            "mean": statistics.fmean(
                                float(record["ready_seconds"]) for record in records
                            ),
                            "max": max(float(record["ready_seconds"]) for record in records),
                        },
                        "checks": checks,
                        "passed": all(checks.values()),
                        "records": sorted(records, key=lambda item: int(item["pid"])),
                    }
                )
            aggregate_checks = {
                "all_lanes_passed": all(lane["passed"] for lane in lane_reports),
                "all_worker_pids_unique_across_lanes": len(worker_pids)
                == len(all_records),
                "one_cuda_clean_forkserver": len(server_pids) == 1
                and not bool(server_pids.intersection(worker_pids)),
                "one_source_hash_set": len(source_sets) == 1,
                "lane_cpu_sets_disjoint": len(self.cpu_sets) == 1
                or not set(self.cpu_sets[0]).intersection(self.cpu_sets[1]),
            }
            self.report = {
                "schema_version": 1,
                "start_method": "forkserver",
                "preload_module": PRELOAD_MODULE,
                "all_lanes_ready_seconds": time.perf_counter() - started,
                "workers_per_gpu": WORKERS_PER_GPU,
                "total_workers": len(all_records),
                "forkserver_pids": sorted(server_pids),
                "aggregate_checks": aggregate_checks,
                "lanes": lane_reports,
                "passed": all(aggregate_checks.values()),
            }
            self.startup_root.mkdir(parents=True, exist_ok=False)
            for lane in lane_reports:
                lane_root = self.startup_root / f"gpu{lane['gpu_id']}"
                lane_root.mkdir()
                for record in lane["records"]:
                    _write_json_fresh(
                        lane_root / f"worker-{record['pid']}.json", record
                    )
            _write_json_fresh(self.startup_root / "summary.json", self.report)
            if not self.report["passed"]:
                failures = [
                    record.get("error")
                    for record in all_records
                    if record.get("passed") is not True
                ]
                raise GateError(
                    f"forkserver readiness gate failed: {aggregate_checks}; "
                    f"{failures[:3]}"
                )
            for event in events:
                event.set()
        except BaseException:
            for event in events:
                event.set()
            for pool in self._pools:
                try:
                    pool.terminate()
                    pool.join()
                except BaseException:
                    pass
            raise
        finally:
            for ready_queue in queues:
                ready_queue.close()
                ready_queue.join_thread()

    def __call__(self, *, processes: int):
        if int(processes) != WORKERS_PER_GPU:
            raise GateError(f"each GPU forkserver pool must be p{WORKERS_PER_GPU}")
        if self.call_count >= len(self.gpu_ids):
            raise GateError("scheduler requested more GPU pools than admitted lanes")
        if not self._pools:
            self._build_all(int(processes))
        pool = self._pools[self.call_count]
        self.call_count += 1
        return pool


def _rusage_cpu_seconds(value: resource.struct_rusage) -> float:
    return float(value.ru_utime + value.ru_stime)


def _instrumented_scene_worker(chunk):
    """Production worker plus one fresh CPU-affinity sidecar per outer PID."""

    global _WORKER_INITIALIZED_GPU, _WORKER_INIT_ERROR, _WORKER_EXPECTED_UUID
    from dexonomy.op import gen_grasp_admm as grasp_module
    from tools.accel_lab.grasp_worker_saturation_aba import _write_json_atomic
    import torch

    cfg_dict = chunk.params[0][1]
    gpu_ids = {int(param[2]) for param in chunk.params}
    if len(gpu_ids) != 1:
        raise GateError(f"chunk crosses GPUs: {gpu_ids}")
    gpu_id = next(iter(gpu_ids))
    if _WORKER_INIT_ERROR is not None or _WORKER_INITIALIZED_GPU != gpu_id:
        raise GateError(
            "forkserver worker was not safely initialized for this lane: "
            f"{_WORKER_INIT_ERROR or _WORKER_INITIALIZED_GPU}"
        )
    if grasp_module._ISOLATED_WORKER_GPU_ID != gpu_id:
        raise GateError("production worker lost its isolated GPU pin")
    actual_uuid = str(torch.cuda.get_device_properties(gpu_id).uuid)
    if _normal_uuid(actual_uuid) != _normal_uuid(_WORKER_EXPECTED_UUID):
        raise GateError("forkserver worker GPU UUID changed before real work")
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
        after = resource.getrusage(resource.RUSAGE_SELF)
        payload = {
            # Keep the authority aggregator's v1 envelope; the affinity/GPU
            # fields below are additive lab-only fields.
            "schema_version": 1,
            "pid": os.getpid(),
            "gpu_id": gpu_id,
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "scene_key": list(chunk.scene_key),
            "chunk_ordinal": int(chunk.chunk_ordinal),
            "chunk_input_count": len(chunk.params),
            "returned_count": returned_count,
            "error": error_text,
            "task_wall_seconds": time.perf_counter() - started,
            "task_cpu_seconds": _rusage_cpu_seconds(after) - _rusage_cpu_seconds(before),
            "process_cpu_seconds_at_entry": _rusage_cpu_seconds(before),
            "process_cpu_seconds_at_sidecar": _rusage_cpu_seconds(after),
            "maximum_rss_kib": int(after.ru_maxrss),
        }
        _write_json_atomic(cpu_root / f"worker-{os.getpid()}.json", payload)


def _exact_assignment_iterator(
    scene_units: Iterable[Any],
    *,
    cfg_dict: dict[str, Any],
    gpu_ids: Iterable[int],
    process_per_gpu: int,
    **_ignored: Any,
):
    from dexonomy.op.gen_grasp_admm import SceneTaskChunk

    units = list(scene_units)
    gpu_ids = tuple(int(gpu) for gpu in gpu_ids)
    if len(units) != 1 or len(units[0].input_sources) != EXPECTED_INPUTS:
        raise GateError("runtime gate requires exactly the frozen 330-record scene")
    if int(process_per_gpu) != WORKERS_PER_GPU or len(gpu_ids) not in {1, 2}:
        raise GateError("runtime topology must be 1x/2x H100 at p15")
    unit = units[0]
    source_shards = canonical_stride_shards(unit.input_sources, len(gpu_ids))
    window = []
    for lane, (gpu_id, sources) in enumerate(zip(gpu_ids, source_shards)):
        chunks = []
        for ordinal, source_chunk in enumerate(
            balanced_chunks(sources, WORKERS_PER_GPU)
        ):
            params = tuple((source, cfg_dict, gpu_id) for source in source_chunk)
            chunks.append(
                SceneTaskChunk(unit.scene_key, lane * WORKERS_PER_GPU + ordinal, params)
            )
        window.append(tuple(chunks))
    yield tuple(window)


def _aggregate_affinity_sidecars(
    root: Path,
    gpu_ids: Sequence[int],
    cpu_sets: Sequence[Sequence[int]],
) -> dict[str, Any]:
    records = []
    errors = []
    for path in sorted(root.glob("worker-*.json")) if root.is_dir() else []:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            errors.append(f"{path.name}: {error}")
            continue
        records.append(value)
    by_gpu: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for value in records:
        by_gpu[int(value.get("gpu_id", -1))].append(value)
    per_gpu = {}
    for lane, gpu_id in enumerate(gpu_ids):
        values = by_gpu.get(int(gpu_id), [])
        expected_affinity = sorted(int(cpu) for cpu in cpu_sets[lane])
        if len(values) != WORKERS_PER_GPU:
            errors.append(f"GPU {gpu_id} sidecars={len(values)} != {WORKERS_PER_GPU}")
        if any(value.get("cpu_affinity") != expected_affinity for value in values):
            errors.append(f"GPU {gpu_id} worker affinity mismatch")
        cpu_seconds = sum(float(value.get("task_cpu_seconds", 0)) for value in values)
        per_gpu[str(gpu_id)] = {
            "worker_count": len(values),
            "expected_cpu_affinity": expected_affinity,
            "input_count": sum(int(value.get("chunk_input_count", 0)) for value in values),
            "task_cpu_seconds": cpu_seconds,
            "chunk_size_histogram": {
                str(key): count
                for key, count in sorted(
                    Counter(int(value.get("chunk_input_count", 0)) for value in values).items()
                )
            },
        }
    unexpected = sorted(set(by_gpu).difference(gpu_ids))
    if unexpected:
        errors.append(f"unexpected sidecar GPU ids: {unexpected}")
    return {"passed": not errors, "errors": errors, "per_gpu": per_gpu}


def _normalized_semantic_config(cfg_dict: Mapping[str, Any], output_root: Path) -> str:
    output_prefix = str(output_root.resolve())

    def normalize(value: Any, key: str | None = None) -> Any:
        if key in {"n_worker", "gpus"}:
            return "<NODE_TOPOLOGY>"
        if isinstance(value, Mapping):
            return {name: normalize(item, name) for name, item in sorted(value.items())}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, str) and value.startswith(output_prefix):
            return "<MODE_OUTPUT_ROOT>" + value[len(output_prefix):]
        return value

    payload = json.dumps(normalize(cfg_dict), sort_keys=True, separators=(",", ":")).encode()
    return _sha256_bytes(payload)


def _compact_scientific_comparison(value: Mapping[str, Any]) -> dict[str, Any]:
    """Keep exact verdicts/differences without duplicating 101 key maps five times."""

    compact = dict(value)
    final_keys = compact.pop("final_value_keys", {})
    compact["final_value_key_count"] = len(final_keys)
    compact["final_value_key_audit_sha256"] = _sha256_bytes(
        json.dumps(final_keys, sort_keys=True, separators=(",", ":")).encode()
    )
    compact["all_final_value_keys_exact"] = all(
        isinstance(checks, Mapping)
        and checks.get("all_nested_values") is True
        for checks in final_keys.values()
    )
    return compact


def _make_mode_config(
    label: str,
    artifact_root: Path,
    gpu_ids: Sequence[int],
):
    from omegaconf import OmegaConf
    from tools.accel_lab import grasp_worker_saturation_aba as authority

    output_root = artifact_root / label
    cfg, cfg_dict = authority._mode_config(
        PROFILE_CONFIG,
        LOGICAL_INPUT_ROOT,
        PACKED_MANIFEST,
        output_root,
        load_real_inventory().scene_key,
        WORKERS_PER_GPU,
        32,
    )
    cfg_dict["n_worker"] = len(gpu_ids) * WORKERS_PER_GPU
    grasp = cfg_dict["op"]["grasp"]
    grasp["gpus"] = list(gpu_ids)
    grasp["process_per_gpu"] = WORKERS_PER_GPU
    grasp["step"] = ADMM_STEPS
    cfg = OmegaConf.create(cfg_dict)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(resolved, dict):
        raise GateError("resolved mode config is not a mapping")

    # Reuse the frozen production-profile audit after removing only the
    # benchmark's explicit multi-GPU scheduling dimension.
    audit_copy = json.loads(json.dumps(resolved))
    audit_copy["op"]["grasp"]["gpus"] = [0]
    production_gate = authority._production_profile_gate(
        audit_copy, PACKED_MANIFEST, 32
    )
    return OmegaConf.create(resolved), resolved, output_root, production_gate


def _run_mode(
    *,
    label: str,
    gpu_ids: Sequence[int],
    expected_uuids: Sequence[str],
    cpu_sets: Sequence[Sequence[int]],
    cfg: Any,
    cfg_dict: dict[str, Any],
    output_root: Path,
    expected_paths: tuple[str, ...],
    forkserver_context: Any,
    expected_namespace: Mapping[str, str | None],
    startup_timeout_seconds: float,
) -> dict[str, Any]:
    from dexonomy.op import gen_grasp_admm as grasp_module
    from tools.accel_lab import grasp_worker_saturation_aba as authority

    original_iterator = grasp_module._iter_scene_gpu_windows
    original_pools = grasp_module._run_scene_local_gpu_pools
    pool_factory = _ReadyForkserverLanePoolFactory(
        context=forkserver_context,
        gpu_ids=gpu_ids,
        expected_uuids=expected_uuids,
        cpu_sets=cpu_sets,
        expected_namespace=expected_namespace,
        startup_root=output_root.parent / f"{label}_startup_metrics",
        timeout_seconds=startup_timeout_seconds,
    )

    def instrumented_pools(*args, **kwargs):
        if "worker_fn" in kwargs or "pool_factory" in kwargs:
            raise GateError("unexpected preselected scene worker/pool")
        return original_pools(
            *args,
            worker_fn=_instrumented_scene_worker,
            pool_factory=pool_factory,
            **kwargs,
        )

    grasp_module._iter_scene_gpu_windows = _exact_assignment_iterator
    grasp_module._run_scene_local_gpu_pools = instrumented_pools
    samplers = [authority._NvmlSampler(uuid) for uuid in expected_uuids]
    child_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    self_before = resource.getrusage(resource.RUSAGE_SELF)
    caught = None
    result_count = None
    for sampler in samplers:
        sampler.start()
    started = time.perf_counter()
    try:
        result_count = grasp_module._operate_scene_local_grasp(
            cfg, cfg_dict, process_per_gpu=WORKERS_PER_GPU
        )
    except BaseException as error:
        caught = error
    finally:
        wall = time.perf_counter() - started
        gpu_reports = [sampler.finish() for sampler in samplers]
        self_after = resource.getrusage(resource.RUSAGE_SELF)
        child_after = resource.getrusage(resource.RUSAGE_CHILDREN)
        grasp_module._iter_scene_gpu_windows = original_iterator
        grasp_module._run_scene_local_gpu_pools = original_pools
    if caught is not None:
        authority._write_json_atomic(
            output_root.parent / f"{label}_failed.json",
            {
                "label": label,
                "error": f"{type(caught).__name__}: {caught}",
                "wall_seconds": wall,
                "gpus": gpu_reports,
            },
        )
        raise caught
    if pool_factory.report is None or pool_factory.call_count != len(gpu_ids):
        raise GateError("forkserver readiness report/call count is incomplete")

    expected_workers = len(gpu_ids) * WORKERS_PER_GPU
    runtime = authority._aggregate_worker_metrics(output_root / "runtime_metrics")
    cpu = authority._aggregate_cpu_sidecars(output_root / "cpu_metrics", expected_workers)
    affinity = _aggregate_affinity_sidecars(output_root / "cpu_metrics", gpu_ids, cpu_sets)
    path_log = authority._validate_path_log(Path(str(cfg.log_path)), expected_paths)
    child_cpu = _rusage_cpu_seconds(child_after) - _rusage_cpu_seconds(child_before)
    parent_cpu = _rusage_cpu_seconds(self_after) - _rusage_cpu_seconds(self_before)
    logical_count = int(runtime.get("counts", {}).get("input_wall_logical_count", 0))
    qp_count = int(runtime.get("counts", {}).get("qp_call_count", 0))
    successful_count = int(
        runtime.get("counts", {}).get("successful_grasp_count", 0)
    )
    gpu_sampling = all(
        not report["errors"]
        and int(report["sample_count"]) >= 10
        and report["gpu_util_percent"]["max"] is not None
        for report in gpu_reports
    )
    per_gpu_cpu = affinity["per_gpu"]
    for gpu_id in gpu_ids:
        per_gpu_cpu[str(gpu_id)]["task_cpu_utilization_fraction_of_15_workers"] = (
            float(per_gpu_cpu[str(gpu_id)]["task_cpu_seconds"])
            / (wall * WORKERS_PER_GPU)
        )
        per_gpu_cpu[str(gpu_id)]["task_cpu_utilization_fraction_of_30_cpu_lane"] = (
            float(per_gpu_cpu[str(gpu_id)]["task_cpu_seconds"])
            / (wall * CPUS_PER_GPU_LANE)
        )
    admitted_lane_cpus = len(gpu_ids) * CPUS_PER_GPU_LANE
    report = {
        "mode": label,
        "gpu_ids": list(gpu_ids),
        "workers_per_gpu": WORKERS_PER_GPU,
        "cpus_per_gpu_lane": CPUS_PER_GPU_LANE,
        "outer_workers": expected_workers,
        "admitted_lane_cpus": admitted_lane_cpus,
        "result_count": int(result_count),
        "wall_seconds": wall,
        "aggregate_records_per_second": EXPECTED_INPUTS / wall,
        "child_cpu_seconds": child_cpu,
        "parent_cpu_seconds": parent_cpu,
        "child_cpu_utilization_fraction_of_outer_workers": child_cpu
        / (wall * expected_workers),
        "child_cpu_utilization_fraction_of_admitted_lane_cpus": child_cpu
        / (wall * admitted_lane_cpus),
        "cpu_affinity_sidecars": affinity,
        "forkserver_startup": pool_factory.report,
        "gpus": {str(gpu): value for gpu, value in zip(gpu_ids, gpu_reports)},
        "aggregate_gpu_power_mean_watts": sum(float(value["power_watts"]["mean"]) for value in gpu_reports),
        "aggregate_gpu_memory_max_mib": sum(float(value["memory_used_mib"]["max"]) for value in gpu_reports),
        "path_log": path_log,
        "runtime_metrics": runtime,
        "cpu_worker_sidecars": cpu,
        "phase_summary": authority._phase_summary(runtime),
        "gates": {
            "result_count_330": int(result_count) == EXPECTED_INPUTS,
            "path_set_330": path_log["passed"],
            "runtime_worker_count": runtime.get("worker_file_count") == expected_workers,
            "cpu_worker_count_and_affinity": bool(cpu["passed"] and affinity["passed"]),
            "logical_input_count_330": logical_count == EXPECTED_INPUTS,
            "qp_call_count_33000": qp_count == EXPECTED_INPUTS * ADMM_STEPS,
            "successful_grasp_count_101": successful_count
            == EXPECTED_SUCCESS_OUTPUTS,
            "forkserver_startup_exact": pool_factory.report["passed"] is True,
            "gpu_sampling": gpu_sampling,
        },
    }
    report["passed"] = all(report["gates"].values())
    authority._write_json_atomic(output_root.parent / f"{label}_run.json", report)
    return report


def run_runtime(args: argparse.Namespace) -> int:
    expected_uuids = _split_csv(args.expected_gpu_uuids)
    artifact_root = validate_fresh_lab_root(args.artifact_root)
    environment = _runtime_environment_gate(args.expected_job_id, expected_uuids)
    cuda_probe = _cuda_client_probe(expected_uuids)
    static = static_report()
    if not static["passed"]:
        raise GateError("CPU/static admission report failed")
    artifact_root.mkdir(parents=True, exist_ok=False)
    _write_json_fresh(artifact_root / "static_gate.json", static)

    allocated_cpus = tuple(environment["allocated_cpu_ids"])
    cpu_sets = partition_cpu_sibling_groups(
        allocated_cpus, _system_cpu_topology(allocated_cpus)
    )
    inventory = load_real_inventory()
    mode_specs = (
        ("single_before", (0,), (expected_uuids[0],), (cpu_sets[0],)),
        ("dual", (0, 1), tuple(expected_uuids), cpu_sets),
        ("single_after", (0,), (expected_uuids[0],), (cpu_sets[0],)),
    )
    mode_cfgs = {}
    config_hashes = {}
    production_gates = {}
    for label, gpu_ids, _uuids, _cpus in mode_specs:
        cfg, cfg_dict, output_root, production_gate = _make_mode_config(
            label, artifact_root, gpu_ids
        )
        mode_cfgs[label] = (cfg, cfg_dict, output_root)
        config_hashes[label] = _normalized_semantic_config(cfg_dict, output_root)
        production_gates[label] = production_gate
    if len(set(config_hashes.values())) != 1:
        raise GateError(f"mode configs differ beyond node topology/output: {config_hashes}")

    from tools.accel_lab import grasp_worker_saturation_aba as authority

    template_root = REPOSITORY / "assets/hand/sharpa/init_tmpl"
    source_root = REPOSITORY / "dexonomy"
    template_snapshots = [authority._directory_snapshot(template_root, "*.npy")]
    source_snapshots = [authority._directory_snapshot(source_root, "*.py")]
    reference_snapshots = [
        authority._directory_snapshot(STRICT_REFERENCE_ROOT, "*.npy")
    ]
    if reference_snapshots[0].get("file_count") != EXPECTED_SUCCESS_OUTPUTS:
        raise GateError("strict scientific reference is not the frozen 101-NPY tree")
    input_tree_before = static["packed_input"]["raw_input_tree_sha256"]
    mp.set_forkserver_preload([PRELOAD_MODULE])
    forkserver_context = mp.get_context("forkserver")
    expected_namespace = _namespace_snapshot()
    runs = {}
    for label, gpu_ids, uuids, cpus in mode_specs:
        cfg, cfg_dict, output_root = mode_cfgs[label]
        runs[label] = _run_mode(
            label=label,
            gpu_ids=gpu_ids,
            expected_uuids=uuids,
            cpu_sets=cpus,
            cfg=cfg,
            cfg_dict=cfg_dict,
            output_root=output_root,
            expected_paths=inventory.logical_paths,
            forkserver_context=forkserver_context,
            expected_namespace=expected_namespace,
            startup_timeout_seconds=float(args.startup_timeout),
        )
        template_snapshots.append(authority._directory_snapshot(template_root, "*.npy"))
        source_snapshots.append(authority._directory_snapshot(source_root, "*.py"))

    comparisons = {
        "strict_reference_vs_single_before": _compact_scientific_comparison(
            authority._compare_scientific_outputs(
                STRICT_REFERENCE_ROOT, artifact_root / "single_before"
            )
        ),
        "strict_reference_vs_dual": _compact_scientific_comparison(
            authority._compare_scientific_outputs(
                STRICT_REFERENCE_ROOT, artifact_root / "dual"
            )
        ),
        "strict_reference_vs_single_after": _compact_scientific_comparison(
            authority._compare_scientific_outputs(
                STRICT_REFERENCE_ROOT, artifact_root / "single_after"
            )
        ),
        "single_before_vs_dual": _compact_scientific_comparison(
            authority._compare_scientific_outputs(
                artifact_root / "single_before", artifact_root / "dual"
            )
        ),
        "single_before_vs_single_after": _compact_scientific_comparison(
            authority._compare_scientific_outputs(
                artifact_root / "single_before", artifact_root / "single_after"
            )
        ),
    }
    template_gate = authority._snapshot_comparison(*template_snapshots)
    source_gate = authority._snapshot_comparison(*source_snapshots)
    reference_snapshots.append(
        authority._directory_snapshot(STRICT_REFERENCE_ROOT, "*.npy")
    )
    reference_gate = authority._snapshot_comparison(*reference_snapshots)
    # Re-read the fixed real selection only through a new object/cache reset.
    global _INVENTORY_CACHE
    _INVENTORY_CACHE = None
    input_tree_after = static_report()["packed_input"]["raw_input_tree_sha256"]

    single_walls = [
        float(runs["single_before"]["wall_seconds"]),
        float(runs["single_after"]["wall_seconds"]),
    ]
    dual_wall = float(runs["dual"]["wall_seconds"])
    faster_single_wall = min(single_walls)
    faster_single_label = (
        "single_before"
        if single_walls[0] <= single_walls[1]
        else "single_after"
    )
    speedup = faster_single_wall / dual_wall
    scaling_efficiency = speedup / 2.0
    dual_cpu_util = float(
        runs["dual"]["child_cpu_utilization_fraction_of_admitted_lane_cpus"]
    )
    reference_gpu = runs[faster_single_label]["gpus"]["0"]
    reference_util = float(reference_gpu["gpu_util_percent"]["mean"])
    reference_power = float(reference_gpu["power_watts"]["mean"])
    dual_util_ratios = {
        gpu_id: (
            float(report["gpu_util_percent"]["mean"]) / reference_util
            if reference_util > 0
            else 0.0
        )
        for gpu_id, report in runs["dual"]["gpus"].items()
    }
    dual_power_ratios = {
        gpu_id: (
            float(report["power_watts"]["mean"]) / reference_power
            if reference_power > 0
            else 0.0
        )
        for gpu_id, report in runs["dual"]["gpus"].items()
    }
    per_gpu_activity_retained = bool(
        min(dual_util_ratios.values()) >= 0.80
        and min(dual_power_ratios.values()) >= 0.80
    )
    cpu_assessment = {
        "dual_child_cpu_utilization_fraction_of_60": dual_cpu_util,
        "headroom_fraction": 1.0 - dual_cpu_util,
        "not_cpu_capacity_saturated_at_95_percent": dual_cpu_util < 0.95,
        "dual_scaling_efficiency": scaling_efficiency,
        "faster_single_reference_mode": faster_single_label,
        "dual_per_gpu_utilization_ratio_vs_faster_single": dual_util_ratios,
        "dual_per_gpu_power_ratio_vs_faster_single": dual_power_ratios,
        "both_dual_gpus_retain_at_least_80_percent_single_activity": per_gpu_activity_retained,
        "observed_60_cpu_sufficient": (
            dual_cpu_util < 0.95
            and scaling_efficiency >= 0.80
            and per_gpu_activity_retained
        ),
        "interpretation": (
            "true requires CPU headroom, >=80% two-GPU scaling, and each H100 "
            "retaining >=80% of the faster single-mode mean utilization and "
            "power; false is inconclusive/insufficient, never permission to "
            "alter scientific work"
        ),
    }
    exact = all(value["exact"] for value in comparisons.values())
    forkserver_pids = {
        int(pid)
        for run in runs.values()
        for pid in run["forkserver_startup"].get("forkserver_pids", [])
    }
    one_forkserver_semantics = len(forkserver_pids) == 1 and all(
        run["forkserver_startup"].get("start_method") == "forkserver"
        and run["forkserver_startup"].get("passed") is True
        for run in runs.values()
    )
    immutable = bool(
        template_gate["equal"]
        and source_gate["equal"]
        and reference_gate["equal"]
        and input_tree_before == input_tree_after
    )
    valid = bool(
        static["passed"]
        and all(run["passed"] for run in runs.values())
        and exact
        and immutable
        and one_forkserver_semantics
    )
    historical_performance = {
        "p15_single_reference_seconds": P15_REFERENCE_SECONDS,
        "p40_exact_forkserver_reference_seconds": P40_REFERENCE_SECONDS,
        "mode_wall_seconds": {
            label: float(run["wall_seconds"]) for label, run in runs.items()
        },
        "mode_speedup_vs_p15_single_reference": {
            label: P15_REFERENCE_SECONDS / float(run["wall_seconds"])
            for label, run in runs.items()
        },
        "mode_speedup_vs_p40_exact_forkserver_reference": {
            label: P40_REFERENCE_SECONDS / float(run["wall_seconds"])
            for label, run in runs.items()
        },
        "dual_speedup_vs_p15_single_reference": P15_REFERENCE_SECONDS
        / dual_wall,
        "dual_speedup_vs_p40_exact_forkserver_reference": P40_REFERENCE_SECONDS
        / dual_wall,
        "dual_wall_target_for_2x_vs_p40_seconds": P40_REFERENCE_SECONDS / 2.0,
        "dual_wall_target_for_2x_vs_p15_seconds": P15_REFERENCE_SECONDS / 2.0,
        "two_card_ideal_p15_wall_seconds": P15_REFERENCE_SECONDS / 2.0,
        "two_card_80pct_efficiency_p15_wall_seconds": P15_REFERENCE_SECONDS
        / (2.0 * 0.80),
        "beats_2x_p40_target": P40_REFERENCE_SECONDS / dual_wall >= 2.0,
    }
    report = {
        "schema": "dexonomy-dual-h100-node-p15-forkserver-runtime-v2",
        "passed": valid,
        "artifact_root": str(artifact_root),
        "environment": environment,
        "cuda_probe": cuda_probe,
        "runtime_contract": runtime_contract(),
        "cpu_lane_sets": [list(lane) for lane in cpu_sets],
        "config_hashes": config_hashes,
        "same_semantic_config_except_topology_and_output": len(set(config_hashes.values())) == 1,
        "production_profile_gates": production_gates,
        "runs": runs,
        "scientific_output_comparisons": comparisons,
        "forkserver": {
            "forkserver_pids": sorted(forkserver_pids),
            "one_server_for_all_aba_modes": one_forkserver_semantics,
            "preload_module": PRELOAD_MODULE,
        },
        "immutability": {
            "templates": template_gate,
            "sources": source_gate,
            "strict_reference": reference_gate,
            "packed_raw_input_tree_before": input_tree_before,
            "packed_raw_input_tree_after": input_tree_after,
            "passed": immutable,
        },
        "throughput": {
            "single_walls_seconds": single_walls,
            "single_bracket_relative_spread": (
                max(single_walls) - min(single_walls)
            ) / statistics.fmean(single_walls),
            "faster_single_records_per_second": EXPECTED_INPUTS / faster_single_wall,
            "dual_records_per_second": EXPECTED_INPUTS / dual_wall,
            "dual_speedup_vs_faster_single": speedup,
            "dual_scaling_efficiency": scaling_efficiency,
            "historical": historical_performance,
        },
        "cpu_sufficiency": cpu_assessment,
        "gates": {
            "all_modes_runtime_valid": all(run["passed"] for run in runs.values()),
            "all_recursive_npy_raw_exact": exact,
            "strict_reference_101_outputs_exact_in_every_mode": all(
                comparisons[name]["exact"]
                and comparisons[name]["reference_npy_count"]
                == EXPECTED_SUCCESS_OUTPUTS
                and comparisons[name]["candidate_npy_count"]
                == EXPECTED_SUCCESS_OUTPUTS
                for name in (
                    "strict_reference_vs_single_before",
                    "strict_reference_vs_dual",
                    "strict_reference_vs_single_after",
                )
            ),
            "one_cuda_clean_forkserver_for_aba": one_forkserver_semantics,
            "immutable_inputs_templates_sources": immutable,
        },
    }
    authority._write_json_atomic(artifact_root / "report.json", report)
    print(json.dumps({
        "passed": valid,
        "artifact_root": str(artifact_root),
        "dual_speedup": speedup,
        "dual_speedup_vs_p15_38_606s": historical_performance[
            "dual_speedup_vs_p15_single_reference"
        ],
        "dual_speedup_vs_p40_76_867s": historical_performance[
            "dual_speedup_vs_p40_exact_forkserver_reference"
        ],
        "scaling_efficiency": scaling_efficiency,
        "observed_60_cpu_sufficient": cpu_assessment["observed_60_cpu_sufficient"],
    }, indent=2, sort_keys=True))
    return 0 if valid else 1


def cpu_fixture_command(artifact_root: Path) -> int:
    root = validate_fresh_lab_root(artifact_root)
    report = static_report()
    root.mkdir(parents=True, exist_ok=False)
    _write_json_fresh(root / "static_gate.json", report)
    summary = {
        "schema": "dexonomy-dual-h100-node-p15-cpu-fixture-v2",
        "passed": report["passed"],
        "artifact_root": str(root),
        "runtime_authorized": False,
        "records": report["packed_input"]["records"],
        "dual_shards": [
            lane["record_count"] for lane in report["deterministic_shards"]["lanes"]
        ],
    }
    _write_json_fresh(root / "report.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["passed"] else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("static-audit")
    cpu = subparsers.add_parser("cpu-fixture")
    cpu.add_argument("artifact_root", type=Path)
    subparsers.add_parser("runtime-plan")
    runtime = subparsers.add_parser("run")
    runtime.add_argument("artifact_root", type=Path)
    runtime.add_argument("--expected-job-id", required=True)
    runtime.add_argument("--expected-gpu-uuids", required=True)
    runtime.add_argument("--startup-timeout", type=float, default=180.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "static-audit":
        report = static_report()
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["passed"] else 1
    if args.command == "cpu-fixture":
        return cpu_fixture_command(args.artifact_root)
    if args.command == "runtime-plan":
        print(json.dumps(runtime_contract(), indent=2, sort_keys=True))
        return 0
    if args.command == "run":
        return run_runtime(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
