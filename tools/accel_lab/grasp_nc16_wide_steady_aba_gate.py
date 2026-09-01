#!/usr/bin/env python3
"""Full-100-step, lab-only NC16 wide-owner steady A/B/A gate.

This is the follow-up to ``grasp_nc16_gpu_island_width_gate.py``.  The older
gate deliberately used only three dynamic ADMM steps and therefore remains an
exactness/capacity screen, not a steady performance authority.  This gate
uses two disjoint sets of unique, real ``15_Fixed_Hook`` packed records:

* every fresh mode process first runs one complete 100-step *cold* wave;
* the same process then runs one complete 100-step *steady* wave;
* A1 and A2 are the current scalar exact-CUDA path in 15 independent MPS
  worker processes, scheduled as scene-local chunks;
* B is one exact wide owner with a bounded Clarabel thread pool.

Nothing is hidden as an unmeasured primer.  Python/CUDA process startup,
worker-pool or owner construction, state construction and graph capture all
belong to the cold accounting.  Only the second wave is used for the steady
speed ratio.  The ratio is deliberately ``min(A1, A2) / B`` and is eligible
only when the A bracket relative spread is at most ten percent.

Every lane in both waves records all four scientific boundaries for all 100
steps.  Per-lane JSON hashes must be identical across A1/B/A2.  Any fallback,
early stop, QP failure, CUDA OOM, missing graph hit, changed input/source/
template, or existing artifact fails closed.  GPU utilization, power and
memory are sampled separately for cold and steady.

Widths are staged: one invocation accepts exactly one of B32/B64/B128/B256.
B32 is the default certification stage, B64 is the next certification stage,
and B128/B256 are explicit capacity probes.  This keeps each invocation
bounded and prevents a speculative upper-limit probe from invalidating a
smaller passing result.  The tool never starts Slurm or MPS itself; use the
companion one-GPU crane5 launcher.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path, PurePosixPath
import statistics
import subprocess
import sys
import time
import traceback
from typing import Any, Mapping, Sequence


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from dexonomy.util.packed_dataset import PackedBundleReader, PackedRecordRef
from tools.accel_lab import grasp_dual_h100_homogeneous_nc16_aba_gate as inventory_gate
from tools.accel_lab import grasp_nc16_gpu_island_width_gate as screen_gate
from tools.accel_lab import grasp_persistent_owner_breakdown_gate as breakdown_gate
from tools.accel_lab import grasp_persistent_owner_gate as owner_gate


WIDTHS = (32, 64, 128, 256)
ADMM_STEPS = 100
BASELINE_WORKERS = 15
NC = 16
TEMPLATE_NAME = "15_Fixed_Hook"
EXPECTED_JOB_ID = "62495"
EXPECTED_GPU_UUID = "GPU-72c40760-0a8c-35d5-450a-de42413b0031"
ALLOWED_OUTPUT_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_nc16_wide_steady_aba"
)
THREE_STEP_REPORT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_nc16_gpu_island_width/"
    "job62495_diverse_r1/report.json"
)
LAUNCHER = REPOSITORY / "tools/accel_lab/run_grasp_nc16_wide_steady_aba_gate.sh"
ORIGINAL_TEMPLATES = REPOSITORY / "assets/hand/sharpa/init_tmpl"
PRODUCTION_SOURCES = tuple(dict.fromkeys((*screen_gate.PRODUCTION_SOURCES,
                                         *owner_gate.PRODUCTION_DEPENDENCIES)))
TRACE_PHASES = ("backward", "hand_dual_commit", "object_commit", "projection")
MODE_ORDER = ("scalar_before", "wide_owner", "scalar_after")


class GateError(RuntimeError):
    """A fail-closed scientific or runtime contract violation."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GateError(message)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    _require(isinstance(value, dict), f"expected JSON object: {path}")
    return value


def _write_json_fresh(path: Path, value: Any) -> None:
    _require(not path.exists() and not path.is_symlink(),
             f"refusing existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def fresh_artifact_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    allowed = ALLOWED_OUTPUT_PARENT.resolve()
    _require(resolved != allowed and allowed in resolved.parents,
             f"artifact must be a fresh child of {allowed}")
    _require(not resolved.exists() and not resolved.is_symlink(),
             f"artifact already exists: {resolved}")
    return resolved


def _source_snapshot() -> dict[str, str]:
    return {
        str(path.relative_to(REPOSITORY)): _sha256_file(path)
        for path in PRODUCTION_SOURCES
    }


def _template_snapshot() -> dict[str, Any]:
    paths = sorted(ORIGINAL_TEMPLATES.glob("*.npy"))
    _require(len(paths) == 33, f"expected original 33 templates, got {len(paths)}")
    files = {path.name: _sha256_file(path) for path in paths}
    return {
        "count": len(files),
        "files": files,
        "sha256": _sha256_bytes(
            json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
        ),
    }


def _coordinate_inventory() -> tuple[tuple[int, int], ...]:
    """All 600 real records in nested, scene-spread order."""

    values = tuple(
        (scene_index, record_index)
        for record_index in range(screen_gate.RECORDS_PER_SCENE)
        for scene_index in screen_gate.SCENE_SPREAD_ORDER
    )
    _require(len(values) == 600 and len(set(values)) == 600,
             "frozen NC16 coordinate inventory is not 600 unique records")
    return values


COORDINATES = _coordinate_inventory()


def lane_coordinates(width: int, wave: str) -> tuple[tuple[int, int], ...]:
    """Return disjoint real lanes for the cold or steady 100-step wave."""

    width = int(width)
    _require(width in WIDTHS, f"unsupported staged width: {width}")
    _require(wave in ("cold", "steady"), f"unknown wave: {wave}")
    offset = width if wave == "cold" else 0
    result = COORDINATES[offset : offset + width]
    _require(len(result) == width and len(set(result)) == width,
             f"{wave} B{width} is not a unique real lane set")
    return result


def width_plan(
    inventory: inventory_gate.HomogeneousInventory,
    width: int,
    wave: str,
) -> dict[str, Any]:
    lanes = []
    for lane, (scene_index, record_index) in enumerate(
        lane_coordinates(width, wave)
    ):
        scene = inventory.scenes[scene_index]
        ref = scene.refs[record_index]
        lanes.append(
            {
                "lane": lane,
                "scene_index": int(scene_index),
                "record_index": int(record_index),
                "scene_key": list(scene.scene_key),
                "bundle_path": str(ref.bundle_path),
                "logical_path": str(ref.logical_path),
                "logical_input_path": str(scene.logical_paths[record_index]),
                "raw_sha256": str(inventory.raw_sha256[ref.logical_path]),
            }
        )
    groups: list[dict[str, Any]] = []
    group_index: dict[tuple[str, ...], int] = {}
    for item in lanes:
        key = tuple(item["scene_key"])
        if key not in group_index:
            group_index[key] = len(groups)
            groups.append({"scene_key": list(key), "lanes": []})
        groups[group_index[key]]["lanes"].append(int(item["lane"]))
    scene_counts = Counter(tuple(item["scene_key"]) for item in lanes)
    return {
        "wave": wave,
        "width": int(width),
        "contact_count": NC,
        "unique_lane_count": len({item["logical_path"] for item in lanes}),
        "unique_scene_count": len(scene_counts),
        "maximum_lanes_per_scene": max(scene_counts.values()),
        "geometry_groups": groups,
        "lanes": lanes,
    }


def _selected_input_snapshot(*plans: Mapping[str, Any]) -> dict[str, str]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for plan in plans:
        for lane in plan["lanes"]:
            grouped[str(lane["bundle_path"])].append(lane)
    result: dict[str, str] = {}
    for bundle, lanes in sorted(grouped.items()):
        with PackedBundleReader(Path(bundle)) as reader:
            for lane in lanes:
                raw = reader.read_raw(str(lane["logical_path"]))
                digest = _sha256_bytes(raw)
                _require(digest == lane["raw_sha256"],
                         f"packed record changed: {lane['logical_path']}")
                result[str(lane["logical_path"])] = digest
    return dict(sorted(result.items()))


def interpret_three_step_report() -> dict[str, Any]:
    """Read-only explanation of what the old three-step screen established."""

    report = _load_json(THREE_STEP_REPORT)
    rows = []
    for record in report["reports"]:
        modes = record["mode_reports"]
        a1 = float(
            modes["scalar_before"]["stage_host_seconds"][
                "scalar_object_host_seconds"
            ]
        )
        a2 = float(
            modes["scalar_after"]["stage_host_seconds"][
                "scalar_object_host_seconds"
            ]
        )
        candidate = float(
            modes["wide_island"]["stage_host_seconds"][
                "wide_object_host_seconds"
            ]
        )
        a_gpu = [
            sum(float(value) for value in modes[name]["gpu_phases"][
                "cuda_milliseconds"
            ].values())
            for name in ("scalar_before", "scalar_after")
        ]
        b_gpu = sum(
            float(value)
            for value in modes["wide_island"]["gpu_phases"][
                "cuda_milliseconds"
            ].values()
        )
        a_mean = statistics.fmean((a1, a2))
        rows.append(
            {
                "width": int(record["width"]),
                "three_steps_only": True,
                "raw_trace_a1_b_a2_exact": bool(
                    record["raw_trace_a1_b_a2_exact"]
                ),
                "scalar_object_a1_seconds": a1,
                "scalar_object_a2_seconds": a2,
                "wide_object_seconds": candidate,
                "a_relative_spread": abs(a1 - a2) / a_mean,
                "a_stable_at_10_percent": abs(a1 - a2) / a_mean <= 0.10,
                "conservative_object_speedup": min(a1, a2) / candidate,
                "conservative_gpu_component_speedup": min(a_gpu) / b_gpu,
                "candidate_gpu_memory_peak_mib": modes["wide_island"][
                    "gpu_telemetry"
                ]["memory_used_mib"]["max"],
                "candidate_gpu_util_peak_percent": modes["wide_island"][
                    "gpu_telemetry"
                ]["gpu_util_percent"]["max"],
                "candidate_power_peak_watts": modes["wide_island"][
                    "gpu_telemetry"
                ]["power_watts"]["max"],
            }
        )
    _require(
        bool(report["passed"])
        and int(report["scope"]["dynamic_steps"]) == 3
        and all(item["raw_trace_a1_b_a2_exact"] for item in rows),
        "three-step exactness authority is absent or changed",
    )
    return {
        "path": str(THREE_STEP_REPORT),
        "sha256": _sha256_file(THREE_STEP_REPORT),
        "conclusion": (
            "The screen proves three-step raw exactness and component capacity. "
            "Its A brackets all drift beyond ten percent, so neither its median "
            "speedups nor its cold-capture-inflated B8 result is steady evidence."
        ),
        "rows": rows,
    }


def static_audit() -> dict[str, Any]:
    inventory = inventory_gate.load_homogeneous_inventory()
    plans = {
        f"b{width}": {
            wave: width_plan(inventory, width, wave)
            for wave in ("cold", "steady")
        }
        for width in WIDTHS
    }
    old = interpret_three_step_report()
    checks = {
        "inventory_is_600_unique_fixed_hook_records": (
            len(inventory.relative_paths) == 600
            and len(set(inventory.relative_paths)) == 600
            and all(
                PurePosixPath(path).parts[0] == TEMPLATE_NAME
                for path in inventory.relative_paths
            )
        ),
        "all_staged_waves_are_unique": all(
            plan[wave]["unique_lane_count"] == width
            for width, plan in (
                (int(key[1:]), value) for key, value in plans.items()
            )
            for wave in ("cold", "steady")
        ),
        "cold_and_steady_are_disjoint": all(
            not (
                {item["logical_path"] for item in plan["cold"]["lanes"]}
                & {item["logical_path"] for item in plan["steady"]["lanes"]}
            )
            for plan in plans.values()
        ),
        "largest_stage_fits_frozen_inventory": 2 * max(WIDTHS) <= 600,
        "baseline_is_current_scalar_exact_mps_p15": BASELINE_WORKERS == 15,
        "full_admm_steps_are_100": ADMM_STEPS == owner_gate.ADMM_STEPS == 100,
        "old_screen_is_three_step_exact_but_unstable": (
            all(item["raw_trace_a1_b_a2_exact"] for item in old["rows"])
            and all(not item["a_stable_at_10_percent"] for item in old["rows"])
        ),
        "launcher_exists": LAUNCHER.is_file(),
        "original_template_count_is_33": _template_snapshot()["count"] == 33,
    }
    return {
        "schema": "dexonomy-sharpa-nc16-wide-steady-aba-static-v1",
        "passed": all(checks.values()),
        "checks": checks,
        "scope": {
            "widths": list(WIDTHS),
            "one_width_per_invocation": True,
            "admm_steps_per_lane_per_wave": ADMM_STEPS,
            "waves_per_mode": ["cold_trace", "steady_trace", "steady_timing"],
            "mode_order": list(MODE_ORDER),
            "baseline_mps_processes": BASELINE_WORKERS,
            "early_stop_allowed": False,
            "fallback_allowed": False,
            "oom_allowed": False,
            "steady_speedup_formula": "min(A1, A2) / B",
            "maximum_a_relative_spread": 0.10,
            "advisory_stage_budget_seconds": 570,
        },
        "scientific_contract": {
            "trace": (
                "every lane has projection/backward/object_commit/hand_dual_commit "
                "raw dtype/shape/byte hashes for every one of 100 steps in both "
                "the cold and graph-warm steady scientific waves"
            ),
            "exactness": (
                "cold_trace A1 == B == A2 and steady_trace A1 == B == A2"
            ),
            "cold_accounting": (
                "fresh mode process startup, MPS client contexts, worker pool or "
                "owner construction, state preparation and graph capture are never "
                "subtracted; controller also reports outer non-steady time"
            ),
            "steady_accounting": (
                "a third untraced replay of the graph-warm real steady records, "
                "with zero new graph captures, alone enters the performance ratio; "
                "the traced steady wave is excluded so hashing cannot favor MPS"
            ),
        },
        "plans": plans,
        "three_step_screen_interpretation": old,
        "immutability": {
            "production_sources": _source_snapshot(),
            "original_templates": _template_snapshot(),
        },
    }


def _normal_uuid(value: str) -> str:
    return str(value).lower().removeprefix("gpu-").replace("-", "")


def _validate_child_environment(spec: Mapping[str, Any]) -> dict[str, Any]:
    mps_pipe = Path(os.environ.get("CUDA_MPS_PIPE_DIRECTORY", ""))
    _require(mps_pipe.is_absolute() and mps_pipe.is_dir(),
             "runtime requires a private allocation-local MPS pipe")
    _require(
        f"dexonomy-mps-wide-lab-{EXPECTED_JOB_ID}." in str(mps_pipe.parent),
        f"unexpected MPS namespace: {mps_pipe}",
    )
    _require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0",
             "child MPS namespace must be CUDA_VISIBLE_DEVICES=0")
    _require(os.environ.get("GPU_DEVICE_ORDINAL") == "0",
             "child MPS namespace must be GPU_DEVICE_ORDINAL=0")
    threads = {
        name: os.environ.get(name)
        for name in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    }
    _require(all(value == "1" for value in threads.values()),
             f"native thread counts are not pinned: {threads}")
    expected = str(spec["expected_gpu_uuid"])
    completed = subprocess.run(
        [
            "nvidia-smi",
            f"--id={expected}",
            "--query-gpu=uuid",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    rows = [row.strip() for row in completed.stdout.splitlines() if row.strip()]
    _require(len(rows) == 1, f"UUID-scoped nvidia-smi returned {rows}")
    actual = rows[0]
    _require(_normal_uuid(actual) == _normal_uuid(expected),
             f"GPU UUID mismatch: expected {expected}, observed {actual}")
    return {
        "gpu_uuid": actual,
        "mps_pipe": str(mps_pipe),
        "native_thread_environment": threads,
    }


def _wave_config(output_root: Path, gpu: int, process_per_gpu: int) -> dict[str, Any]:
    spec = {
        "output_root": str(output_root),
        "steps": ADMM_STEPS,
        "gpu": int(gpu),
    }
    config = screen_gate._mode_config(spec)
    config["n_worker"] = int(process_per_gpu)
    config["skip_done"] = False
    grasp = config["op"]["grasp"]
    grasp.update(
        {
            "gpus": [int(gpu)],
            "process_per_gpu": int(process_per_gpu),
            "worker_pool_mode": "isolated_per_gpu",
            "mesh_task_schedule": "scene_local",
            "mesh_cache_size": 64,
            "mujoco_model_cache_size": 64,
            "step": ADMM_STEPS,
        }
    )
    return config


def _refs_from_plan(plan: Mapping[str, Any]) -> tuple[PackedRecordRef, ...]:
    return tuple(
        PackedRecordRef(str(item["bundle_path"]), str(item["logical_path"]))
        for item in plan["lanes"]
    )


def _trace_contract(payload: Sequence[Mapping[str, Any]], width: int) -> None:
    expected = {
        (lane, step, phase)
        for lane in range(int(width))
        for step in range(ADMM_STEPS)
        for phase in TRACE_PHASES
    }
    observed = {
        (int(row["lane"]), int(row["iteration"]), str(row["phase"]))
        for row in payload
    }
    _require(len(payload) == len(expected),
             f"trace row count {len(payload)} != {len(expected)}")
    _require(observed == expected, "trace is not a complete 100-step lane cover")
    _require(all(isinstance(row.get("fields"), dict) and row["fields"]
                 for row in payload), "trace has an empty scientific boundary")


def _write_lane_trace(
    trace_root: Path,
    lane: int,
    payload: Sequence[Mapping[str, Any]],
    *,
    source_lane: int | None = None,
) -> dict[str, Any]:
    lane = int(lane)
    source = lane if source_lane is None else int(source_lane)
    rows = []
    for record in payload:
        if int(record["lane"]) != source:
            continue
        copied = dict(record)
        copied["lane"] = lane
        rows.append(copied)
    # _trace_contract expects a local zero-based lane cover.  Preserve the
    # global lane on disk but normalize a copy for structural validation.
    normalized = [{**row, "lane": 0} for row in rows]
    _trace_contract(normalized, 1)
    path = trace_root / f"lane-{lane:04d}.json"
    _write_json_fresh(path, rows)
    return {
        "lane": lane,
        "path": str(path),
        "sha256": _sha256_file(path),
        "rows": len(rows),
    }


def _write_trace_lanes(
    trace_root: Path,
    payload: Sequence[Mapping[str, Any]],
    width: int,
) -> list[dict[str, Any]]:
    """Validate once and split a wide trace without an O(width^2) scan."""

    _trace_contract(payload, width)
    grouped: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in payload:
        grouped[int(row["lane"])].append(row)
    reports = []
    for lane in range(int(width)):
        rows = grouped[lane]
        normalized = [{**row, "lane": 0} for row in rows]
        _trace_contract(normalized, 1)
        path = trace_root / f"lane-{lane:04d}.json"
        _write_json_fresh(path, rows)
        reports.append(
            {
                "lane": lane,
                "path": str(path),
                "sha256": _sha256_file(path),
                "rows": len(rows),
            }
        )
    return reports


def _trace_manifest(lanes: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    return {
        f"lane-{int(item['lane']):04d}.json": str(item["sha256"])
        for item in sorted(lanes, key=lambda value: int(value["lane"]))
    }


def _counter_values(delta: Mapping[str, Any]) -> dict[str, int]:
    counts = delta.get("counts", {})
    return {str(key): int(value) for key, value in counts.items()}


class _NoCudaEvents:
    """Preserve call boundaries without adding event or synchronization cost."""

    @staticmethod
    def cuda(_name: str, operation):
        return operation()

    @staticmethod
    def finish() -> dict[str, Any]:
        return {
            "cuda_milliseconds": {},
            "call_counts": {},
            "note": "No per-subphase events in the steady wall authority.",
        }


class _WallOwner(owner_gate._PersistentNcOwner):
    """The exact owner with no-op timing wrappers required by the grouped gate."""

    def begin_wave(self) -> None:
        self._wall_calls: Counter[str] = Counter()

    def _host(self, name: str, operation):
        self._wall_calls[f"host:{name}"] += 1
        return operation()

    def _cuda(self, name: str, operation):
        self._wall_calls[f"cuda:{name}"] += 1
        return operation()

    def finish_wave(self) -> dict[str, Any]:
        import torch

        torch.cuda.synchronize()
        return {
            "call_counts": dict(sorted(self._wall_calls.items())),
            "note": "One wave-boundary synchronize; no per-subphase event overhead.",
        }


def _owner_counter_snapshot(owner: owner_gate._PersistentNcOwner) -> dict[str, Any]:
    diagnostics = owner.diagnostics
    return {
        "wide_wave_attempt_count": int(diagnostics["wide_wave_attempt_count"]),
        "wide_wave_commit_count": int(diagnostics["wide_wave_commit_count"]),
        "wide_wave_rollback_count": int(diagnostics["wide_wave_rollback_count"]),
        "ordered_scalar_fallback_lane_count": int(
            diagnostics["ordered_scalar_fallback_lane_count"]
        ),
        "parallel_clarabel_call_count": int(
            diagnostics["parallel_clarabel_call_count"]
        ),
        "sequential_shadow_call_count": int(
            diagnostics["sequential_shadow_call_count"]
        ),
        "graph_capture_by_nc": {
            str(key): int(value)
            for key, value in diagnostics["graph_capture_by_nc"].items()
        },
    }


def _owner_counter_delta(
    current: Mapping[str, Any], previous: Mapping[str, Any] | None
) -> dict[str, Any]:
    previous = previous or {}
    scalar = (
        "wide_wave_attempt_count",
        "wide_wave_commit_count",
        "wide_wave_rollback_count",
        "ordered_scalar_fallback_lane_count",
        "parallel_clarabel_call_count",
        "sequential_shadow_call_count",
    )
    result = {
        key: int(current.get(key, 0)) - int(previous.get(key, 0))
        for key in scalar
    }
    current_graphs = current.get("graph_capture_by_nc", {})
    previous_graphs = previous.get("graph_capture_by_nc", {})
    result["graph_capture_by_nc"] = {
        key: int(current_graphs.get(key, 0)) - int(previous_graphs.get(key, 0))
        for key in set(current_graphs).union(previous_graphs)
        if int(current_graphs.get(key, 0)) - int(previous_graphs.get(key, 0))
    }
    _require(all(value >= 0 for key, value in result.items()
                 if key != "graph_capture_by_nc"),
             f"owner counters moved backwards: {result}")
    return result


_SCALAR_BARRIER = None
_SCALAR_EXPECTED_UUID: str | None = None


def _scalar_pool_initializer(barrier, expected_uuid: str) -> None:
    global _SCALAR_BARRIER, _SCALAR_EXPECTED_UUID
    _SCALAR_BARRIER = barrier
    _SCALAR_EXPECTED_UUID = str(expected_uuid)


def _scalar_chunk_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """Run one current scalar-exact, scene-local chunk in one MPS process."""

    import torch
    from dexonomy.op import gen_grasp_admm as grasp

    _require(_SCALAR_EXPECTED_UUID is not None,
             "scalar MPS worker was not initialized")
    records = list(task["records"])
    _require(records, "scalar scene chunk is empty")
    first = records[0]
    first_ref = PackedRecordRef(first["bundle_path"], first["logical_path"])
    first_param = (first_ref, task["config"], int(task["gpu"]))
    grasp._ensure_isolated_grasp_worker(first_param)
    owner_gate._assert_current_torch_uuid(_SCALAR_EXPECTED_UUID)
    barrier_index = None
    if bool(task["barrier"]):
        _require(_SCALAR_BARRIER is not None, "cold worker barrier is absent")
        barrier_index = int(_SCALAR_BARRIER.wait(timeout=1800.0))

    lane_reports = []
    for item in records:
        ref = PackedRecordRef(item["bundle_path"], item["logical_path"])
        state = grasp._prepare_batch2_grasp_state(
            (ref, task["config"], int(task["gpu"]))
        )
        owner_gate._assert_state_contract((state,), 1, NC)
        runtime_before = screen_gate._runtime_snapshot((state,))
        trace = owner_gate._TraceBook(enabled=bool(task["trace_enabled"]))
        timer: dict[str, float] = defaultdict(float)
        events = _NoCudaEvents()
        started = time.perf_counter()
        for step in range(ADMM_STEPS):
            screen_gate._scalar_step((state,), step, trace, timer, events)
        torch.cuda.synchronize()
        algorithm_wall = time.perf_counter() - started
        _require(not state.terminated and state.iteration == ADMM_STEPS,
                 f"scalar lane {item['lane']} did not complete 100 steps")
        runtime_after = screen_gate._runtime_snapshot((state,))
        delta = screen_gate._runtime_delta(runtime_before, runtime_after)
        counts = _counter_values(delta)
        _require(counts.get("qp_call_count", 0) == ADMM_STEPS,
                 f"scalar QP count drift: {counts}")
        _require(counts.get("qp_failure_count", 0) == 0,
                 f"scalar QP failure: {counts}")
        _require(counts.get("qp_cuda_graph_fallback_count", 0) == 0,
                 f"scalar graph fallback: {counts}")
        trace_report = None
        if bool(task["trace_enabled"]):
            trace_report = _write_lane_trace(
                Path(task["trace_root"]),
                int(item["lane"]),
                trace.payload(),
                source_lane=0,
            )
        lane_reports.append(
            {
                "lane": int(item["lane"]),
                "scene_key": list(item["scene_key"]),
                "logical_path": str(item["logical_path"]),
                "algorithm_wall_seconds": algorithm_wall,
                "runtime_delta": delta,
                "trace": trace_report,
                "completed_steps": ADMM_STEPS,
                "terminated": False,
                "fallback_count": 0,
                "oom_count": 0,
            }
        )
        del state, trace
        gc.collect()
    return {
        "pid": os.getpid(),
        "barrier_index": barrier_index,
        "scene_key": list(task["scene_key"]),
        "lanes": lane_reports,
    }


WAVE_DEFINITIONS = (
    {
        "name": "cold_trace",
        "plan_wave": "cold",
        "trace_enabled": True,
        "included_in_performance": False,
    },
    {
        "name": "steady_trace",
        "plan_wave": "steady",
        "trace_enabled": True,
        "included_in_performance": False,
    },
    {
        "name": "steady_timing",
        "plan_wave": "steady",
        "trace_enabled": False,
        "included_in_performance": True,
    },
)


def _plan_scene_tasks(
    plan: Mapping[str, Any],
    config: Mapping[str, Any],
    wave_root: Path,
    *,
    gpu: int,
    trace_enabled: bool,
    cold_barrier: bool,
) -> list[dict[str, Any]]:
    by_lane = {int(item["lane"]): item for item in plan["lanes"]}
    tasks = []
    for ordinal, group in enumerate(plan["geometry_groups"]):
        records = [by_lane[int(lane)] for lane in group["lanes"]]
        tasks.append(
            {
                "scene_key": list(group["scene_key"]),
                "records": records,
                "config": config,
                "gpu": int(gpu),
                "trace_enabled": bool(trace_enabled),
                "trace_root": str(wave_root / "trace_lanes"),
                "barrier": bool(cold_barrier and ordinal < BASELINE_WORKERS),
            }
        )
    _require(len(tasks) >= BASELINE_WORKERS,
             "scalar cold barrier needs at least 15 real scene chunks")
    return tasks


def _aggregate_scalar_wave(
    task_reports: Sequence[Mapping[str, Any]],
    *,
    width: int,
    trace_enabled: bool,
    expected_graph_misses: int,
) -> dict[str, Any]:
    lanes = [lane for task in task_reports for lane in task["lanes"]]
    lanes.sort(key=lambda item: int(item["lane"]))
    _require([int(item["lane"]) for item in lanes] == list(range(width)),
             "scalar wave did not return every lane exactly once")
    counts: Counter[str] = Counter()
    for lane in lanes:
        counts.update(_counter_values(lane["runtime_delta"]))
    expected_calls = int(width) * ADMM_STEPS
    graph_misses = int(counts.get("qp_cuda_graph_cache_miss_count", 0))
    fast_path = all(
        (
            counts.get("qp_call_count", 0) == expected_calls,
            counts.get("qp_cuda_graph_preprocess_count", 0) == expected_calls,
            counts.get("qp_cuda_graph_residual_count", 0) == expected_calls,
            counts.get("qp_cuda_graph_fallback_count", 0) == 0,
            counts.get("qp_failure_count", 0) == 0,
            counts.get("terminated_count", 0) == 0,
            graph_misses == int(expected_graph_misses),
            all(item["completed_steps"] == ADMM_STEPS for item in lanes),
            all(not item["terminated"] for item in lanes),
            all(item["fallback_count"] == 0 for item in lanes),
            all(item["oom_count"] == 0 for item in lanes),
        )
    )
    _require(fast_path,
             f"scalar wave violated exact fast path: counts={dict(counts)}")
    traces = [item["trace"] for item in lanes if item["trace"] is not None]
    if trace_enabled:
        _require(len(traces) == width, "scalar traced wave lost a lane trace")
    else:
        _require(not traces, "untraced timing wave unexpectedly wrote traces")
    return {
        "lane_count": len(lanes),
        "dynamic_lane_steps": expected_calls,
        "completed_steps_per_lane": ADMM_STEPS,
        "fast_path_contract_passed": fast_path,
        "runtime_counts": dict(sorted(counts.items())),
        "graph_capture_miss_count": graph_misses,
        "fallback_count": 0,
        "early_stop_count": 0,
        "oom_count": 0,
        "worker_pids": sorted({int(item["pid"]) for item in task_reports}),
        "trace_lanes": traces,
        "trace_manifest": _trace_manifest(traces) if trace_enabled else None,
    }


def _baseline_child(spec: Mapping[str, Any]) -> dict[str, Any]:
    """A current p15 scalar-exact MPS pool retained across all three waves."""

    width = int(spec["width"])
    gpu = int(spec["gpu"])
    context = mp.get_context("spawn")
    barrier = context.Barrier(BASELINE_WORKERS)
    child_started = time.perf_counter()
    cold_sampler = owner_gate._GpuSampler(str(spec["expected_gpu_uuid"]), 0.10)
    cold_sampler.start()
    pool = context.Pool(
        processes=BASELINE_WORKERS,
        initializer=_scalar_pool_initializer,
        initargs=(barrier, str(spec["expected_gpu_uuid"])),
    )
    wave_reports = []
    warm_pid_set: set[int] = set()
    try:
        for definition in WAVE_DEFINITIONS:
            name = str(definition["name"])
            wave_root = Path(spec["mode_root"]) / name
            config = _wave_config(wave_root, gpu, BASELINE_WORKERS)
            plan = spec["plans"][str(definition["plan_wave"])]
            tasks = _plan_scene_tasks(
                plan,
                config,
                wave_root,
                gpu=gpu,
                trace_enabled=bool(definition["trace_enabled"]),
                cold_barrier=name == "cold_trace",
            )
            sampler = cold_sampler if name == "cold_trace" else owner_gate._GpuSampler(
                str(spec["expected_gpu_uuid"]), 0.10
            )
            if name != "cold_trace":
                sampler.start()
            started = child_started if name == "cold_trace" else time.perf_counter()
            if name == "cold_trace":
                # Submit exactly one barrier chunk per PID first.  No process
                # can claim a second chunk until all 15 MPS workers are alive.
                first = list(pool.map(_scalar_chunk_task,
                                      tasks[:BASELINE_WORKERS], chunksize=1))
                remaining = list(pool.map(_scalar_chunk_task,
                                          tasks[BASELINE_WORKERS:], chunksize=1))
                task_reports = first + remaining
                barrier_indices = sorted(
                    int(item["barrier_index"]) for item in first
                )
                _require(barrier_indices == list(range(BASELINE_WORKERS)),
                         f"cold p15 barrier incomplete: {barrier_indices}")
                warm_pid_set = {int(item["pid"]) for item in first}
                _require(len(warm_pid_set) == BASELINE_WORKERS,
                         f"cold wave warmed only {len(warm_pid_set)}/15 PIDs")
            else:
                task_reports = list(
                    pool.map(_scalar_chunk_task, tasks, chunksize=1)
                )
            wall = time.perf_counter() - started
            telemetry = sampler.finish()
            _require(not telemetry["errors"] and telemetry["sample_count"] >= 1,
                     f"GPU telemetry failed for scalar/{name}: {telemetry}")
            expected_misses = BASELINE_WORKERS if name == "cold_trace" else 0
            summary = _aggregate_scalar_wave(
                task_reports,
                width=width,
                trace_enabled=bool(definition["trace_enabled"]),
                expected_graph_misses=expected_misses,
            )
            _require(set(summary["worker_pids"]).issubset(warm_pid_set),
                     f"scalar pool PID set changed after cold: {summary['worker_pids']}")
            _require(len(summary["worker_pids"]) == BASELINE_WORKERS,
                     f"scalar {name} used only {len(summary['worker_pids'])}/15 PIDs")
            wave_reports.append(
                {
                    **definition,
                    **summary,
                    "wall_seconds": wall,
                    "gpu_telemetry": telemetry,
                }
            )
    finally:
        pool.close()
        pool.join()
    return {
        "mode": str(spec["mode"]),
        "topology": (
            "15 persistent spawn workers, one independent exact-CUDA/MPS context "
            "per PID, scalar B1 ADMM, scene-local chunks"
        ),
        "baseline_workers": BASELINE_WORKERS,
        "warm_worker_pids": sorted(warm_pid_set),
        "waves": wave_reports,
        "child_total_seconds": time.perf_counter() - child_started,
    }


def _candidate_wave(
    spec: Mapping[str, Any],
    definition: Mapping[str, Any],
    owner: _WallOwner | None,
    previous_owner: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], _WallOwner, dict[str, Any]]:
    import torch
    from dexonomy.op import gen_grasp_admm as grasp

    name = str(definition["name"])
    width = int(spec["width"])
    wave_root = Path(spec["mode_root"]) / name
    config = _wave_config(wave_root, int(spec["gpu"]), 1)
    plan = spec["plans"][str(definition["plan_wave"])]
    refs = _refs_from_plan(plan)
    sampler = owner_gate._GpuSampler(str(spec["expected_gpu_uuid"]), 0.10)
    sampler.start()
    started = time.perf_counter()
    states = tuple(
        grasp._prepare_batch2_grasp_state((ref, config, int(spec["gpu"])))
        for ref in refs
    )
    owner_gate._assert_state_contract(states, width, NC)
    if owner is None:
        owner = _WallOwner(
            width=width,
            device=states[0].device,
            cpu_workers=int(spec["cpu_solver_workers"]),
            sequential_clarabel_shadow=False,
            fault_stage="none",
            fault_step=-1,
        )
    runtime_before = screen_gate._runtime_snapshot(states)
    trace = owner_gate._TraceBook(enabled=bool(definition["trace_enabled"]))
    timer: dict[str, float] = defaultdict(float)
    groups = screen_gate.geometry_group_lanes(plan)
    owner.begin_wave()
    for step in range(ADMM_STEPS):
        screen_gate._wide_step(states, owner, step, trace, groups, timer)
    phase = owner.finish_wave()
    wall = time.perf_counter() - started
    telemetry = sampler.finish()
    _require(not telemetry["errors"] and telemetry["sample_count"] >= 1,
             f"GPU telemetry failed for wide/{name}: {telemetry}")
    _require(all(not state.terminated and state.iteration == ADMM_STEPS
                 for state in states),
             f"wide {name} did not complete all 100 steps")
    runtime_after = screen_gate._runtime_snapshot(states)
    runtime_delta = screen_gate._runtime_delta(runtime_before, runtime_after)
    current_owner = _owner_counter_snapshot(owner)
    owner_delta = _owner_counter_delta(current_owner, previous_owner)
    expected_graphs = {str(NC): 1} if name == "cold_trace" else {}
    fast_path = all(
        (
            owner_delta["wide_wave_attempt_count"] == ADMM_STEPS,
            owner_delta["wide_wave_commit_count"] == ADMM_STEPS,
            owner_delta["wide_wave_rollback_count"] == 0,
            owner_delta["ordered_scalar_fallback_lane_count"] == 0,
            owner_delta["parallel_clarabel_call_count"] == width * ADMM_STEPS,
            owner_delta["sequential_shadow_call_count"] == 0,
            owner_delta["graph_capture_by_nc"] == expected_graphs,
        )
    )
    _require(fast_path, f"wide {name} violated exact fast path: {owner_delta}")
    trace_lanes = []
    if bool(definition["trace_enabled"]):
        trace_lanes = _write_trace_lanes(
            wave_root / "trace_lanes", trace.payload(), width
        )
    else:
        _require(not trace.payload(), "untraced wide timing wave emitted trace rows")
    report = {
        **definition,
        "wall_seconds": wall,
        "lane_count": width,
        "dynamic_lane_steps": width * ADMM_STEPS,
        "completed_steps_per_lane": ADMM_STEPS,
        "fast_path_contract_passed": fast_path,
        "owner_diagnostics_delta": owner_delta,
        "runtime_delta": runtime_delta,
        "phase_calls": phase,
        "stage_host_seconds": dict(sorted(timer.items())),
        "graph_capture_miss_count": 1 if name == "cold_trace" else 0,
        "fallback_count": 0,
        "early_stop_count": 0,
        "oom_count": 0,
        "trace_lanes": trace_lanes,
        "trace_manifest": _trace_manifest(trace_lanes) if trace_lanes else None,
        "gpu_telemetry": telemetry,
    }
    del states, trace
    gc.collect()
    return report, owner, current_owner


def _candidate_child(spec: Mapping[str, Any]) -> dict[str, Any]:
    from dexonomy.op import gen_grasp_admm as grasp

    child_started = time.perf_counter()
    grasp.init_worker(int(spec["gpu"]), True)
    owner_gate._assert_current_torch_uuid(str(spec["expected_gpu_uuid"]))
    owner = None
    previous = None
    waves = []
    try:
        for definition in WAVE_DEFINITIONS:
            wave, owner, previous = _candidate_wave(
                spec, definition, owner, previous
            )
            if definition["name"] == "cold_trace":
                wave["wave_local_wall_seconds"] = wave["wall_seconds"]
                # Includes init_worker, the wide-owner constructor and graph
                # capture.  Nothing before this boundary is treated as steady.
                wave["wall_seconds"] = time.perf_counter() - child_started
            waves.append(wave)
    finally:
        if owner is not None:
            owner.close()
    return {
        "mode": str(spec["mode"]),
        "topology": (
            "one persistent exact wide GPU owner, one retained BxNC16 graph pair, "
            "scene-exact grouped Warp queries, bounded Clarabel thread pool"
        ),
        "cpu_solver_workers": min(int(spec["cpu_solver_workers"]), int(spec["width"])),
        "waves": waves,
        "child_total_seconds": time.perf_counter() - child_started,
    }


def _child(spec_path: Path) -> int:
    spec = _load_json(spec_path)
    environment = _validate_child_environment(spec)
    if spec["mode"] in ("scalar_before", "scalar_after"):
        report = _baseline_child(spec)
    elif spec["mode"] == "wide_owner":
        report = _candidate_child(spec)
    else:
        raise GateError(f"unknown mode: {spec['mode']}")
    report["environment"] = environment
    _write_json_fresh(Path(spec["mode_root"]) / "child_report.json", report)
    print(json.dumps({"mode": spec["mode"], "completed": True}, sort_keys=True))
    return 0


def _run_child(spec_path: Path) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    started = time.perf_counter()
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "child", str(spec_path)],
        cwd=str(REPOSITORY),
        text=True,
        capture_output=True,
        check=False,
    )
    execution = {
        "returncode": int(completed.returncode),
        "outer_wall_seconds": time.perf_counter() - started,
        "stdout_tail": completed.stdout[-4000:],
        "stderr_tail": completed.stderr[-16000:],
        "cuda_oom_detected": "out of memory" in (
            completed.stdout + completed.stderr
        ).lower(),
    }
    if completed.returncode:
        return None, execution
    spec = _load_json(spec_path)
    report = _load_json(Path(spec["mode_root"]) / "child_report.json")
    return report, execution


def _wave(report: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    matches = [item for item in report["waves"] if item["name"] == name]
    _require(len(matches) == 1, f"mode report lost wave {name}")
    return matches[0]


def summarize_performance(a1: float, candidate: float, a2: float) -> dict[str, Any]:
    """Pure conservative A/B/A statistic used by runtime and CPU tests."""

    values = tuple(float(value) for value in (a1, candidate, a2))
    _require(all(value > 0.0 for value in values),
             f"timing values must be positive: {values}")
    a_mean = statistics.fmean((values[0], values[2]))
    a_spread = abs(values[0] - values[2]) / a_mean
    return {
        "scalar_a1_steady_timing_seconds": values[0],
        "scalar_a2_steady_timing_seconds": values[2],
        "wide_owner_steady_timing_seconds": values[1],
        "a_relative_spread": a_spread,
        "a_stable_at_10_percent": a_spread <= 0.10,
        "conservative_speedup_min_a_over_b": min(values[0], values[2]) / values[1],
        "formula": "min(A1, A2) / B",
        "trace_or_hash_overhead_included": False,
        "all_graph_capture_and_owner_build_excluded_from_steady": True,
    }


def _run_controller(args: argparse.Namespace) -> int:
    artifact = fresh_artifact_root(args.artifact_root)
    width = int(args.width)
    _require(width in WIDTHS, f"unsupported width: {width}")
    _require(int(args.baseline_workers) == BASELINE_WORKERS,
             "current scalar baseline is fixed at production p15")
    _require(1 <= int(args.cpu_solver_workers) <= 60,
             "Clarabel owner workers must stay in [1,60]")
    _require(os.environ.get("SLURM_JOB_ID", os.environ.get("SLURM_JOBID"))
             == EXPECTED_JOB_ID, f"runtime is pinned to job {EXPECTED_JOB_ID}")
    _require(int(os.environ.get("SLURM_CPUS_PER_TASK", "0") or 0) == 60,
             "runtime requires exactly 60 allocated CPUs")
    environment = _validate_child_environment(
        {"expected_gpu_uuid": str(args.expected_gpu_uuid)}
    )
    artifact.mkdir(parents=True)
    controller_started = time.perf_counter()
    static = static_audit()
    _require(static["passed"], f"static audit failed: {static['checks']}")
    _write_json_fresh(artifact / "static_audit.json", static)
    inventory = inventory_gate.load_homogeneous_inventory()
    plans = {
        wave: width_plan(inventory, width, wave)
        for wave in ("cold", "steady")
    }
    input_before = _selected_input_snapshot(plans["cold"], plans["steady"])
    source_before = _source_snapshot()
    templates_before = _template_snapshot()
    old_report_before = _sha256_file(THREE_STEP_REPORT)

    mode_reports: dict[str, Any] = {}
    executions: dict[str, Any] = {}
    failure = None
    for mode in MODE_ORDER:
        mode_root = artifact / mode
        spec = {
            "mode": mode,
            "mode_root": str(mode_root),
            "width": width,
            "gpu": int(args.gpu),
            "expected_gpu_uuid": str(args.expected_gpu_uuid),
            "cpu_solver_workers": min(int(args.cpu_solver_workers), width),
            "plans": plans,
        }
        spec_path = artifact / f"{mode}_spec.json"
        _write_json_fresh(spec_path, spec)
        child, execution = _run_child(spec_path)
        executions[mode] = execution
        if child is None:
            failure = {"mode": mode, "execution": execution}
            break
        mode_reports[mode] = child
        _require(_selected_input_snapshot(plans["cold"], plans["steady"])
                 == input_before, "selected packed records changed during runtime")
        _require(_source_snapshot() == source_before,
                 "production source changed during runtime")
        _require(_template_snapshot() == templates_before,
                 "original 33 templates changed during runtime")
        _require(_sha256_file(THREE_STEP_REPORT) == old_report_before,
                 "old three-step output report changed during runtime")

    exact_by_wave: dict[str, bool] = {}
    bracket_stable = False
    performance = None
    fast_path = False
    if failure is None and len(mode_reports) == 3:
        for name in ("cold_trace", "steady_trace"):
            manifests = [
                _wave(mode_reports[mode], name)["trace_manifest"]
                for mode in MODE_ORDER
            ]
            exact_by_wave[name] = bool(
                manifests[0] == manifests[1] == manifests[2]
                and len(manifests[0]) == width
            )
        fast_path = all(
            bool(wave["fast_path_contract_passed"])
            and int(wave["fallback_count"]) == 0
            and int(wave["early_stop_count"]) == 0
            and int(wave["oom_count"]) == 0
            for mode in MODE_ORDER
            for wave in mode_reports[mode]["waves"]
        )
        a1 = float(_wave(mode_reports["scalar_before"], "steady_timing")[
            "wall_seconds"
        ])
        a2 = float(_wave(mode_reports["scalar_after"], "steady_timing")[
            "wall_seconds"
        ])
        candidate = float(_wave(mode_reports["wide_owner"], "steady_timing")[
            "wall_seconds"
        ])
        performance = summarize_performance(a1, candidate, a2)
        bracket_stable = bool(performance["a_stable_at_10_percent"])

    controller_wall = time.perf_counter() - controller_started
    immutability = {
        "selected_inputs_unchanged": (
            _selected_input_snapshot(plans["cold"], plans["steady"])
            == input_before
        ),
        "production_sources_unchanged": _source_snapshot() == source_before,
        "original_33_templates_unchanged": _template_snapshot() == templates_before,
        "old_three_step_report_unchanged": (
            _sha256_file(THREE_STEP_REPORT) == old_report_before
        ),
    }
    exact = bool(exact_by_wave) and all(exact_by_wave.values())
    scientific_passed = bool(
        failure is None
        and exact
        and fast_path
        and bracket_stable
        and all(immutability.values())
    )
    within_budget = controller_wall <= float(args.advisory_budget_seconds)
    profitable = bool(
        scientific_passed
        and performance is not None
        and performance["conservative_speedup_min_a_over_b"] > 1.0
    )
    report = {
        "schema": "dexonomy-sharpa-nc16-wide-steady-aba-v1",
        "passed": scientific_passed,
        "artifact_root": str(artifact),
        "failure": failure,
        "scope": {
            "width": width,
            "stage": "certification" if width in (32, 64) else "capacity_probe",
            "admm_steps": ADMM_STEPS,
            "baseline_workers": BASELINE_WORKERS,
            "cpu_solver_workers": min(int(args.cpu_solver_workers), width),
            "mode_order": list(MODE_ORDER),
            "waves": [dict(item) for item in WAVE_DEFINITIONS],
            "unique_real_records_per_set": width,
            "cold_and_steady_record_sets_disjoint": True,
        },
        "environment": environment,
        "mode_reports": mode_reports,
        "executions": executions,
        "exactness": {
            "per_lane_full_100_step_raw_trace": exact_by_wave,
            "passed": exact,
        },
        "fast_path": {
            "passed": fast_path,
            "zero_fallback": fast_path,
            "zero_early_stop": fast_path,
            "zero_oom": fast_path,
            "cold_scalar_graph_captures": BASELINE_WORKERS,
            "cold_wide_graph_captures": 1,
            "steady_new_graph_captures": 0,
        },
        "performance": performance,
        "cold_accounting": {
            mode: {
                "child_cold_trace_seconds": _wave(child, "cold_trace")[
                    "wall_seconds"
                ],
                "outer_non_timing_seconds": max(
                    0.0,
                    float(executions[mode]["outer_wall_seconds"])
                    - float(_wave(child, "steady_timing")["wall_seconds"]),
                ),
            }
            for mode, child in mode_reports.items()
        },
        "immutability": immutability,
        "budget": {
            "controller_wall_seconds": controller_wall,
            "advisory_budget_seconds": float(args.advisory_budget_seconds),
            "completed_within_advisory_budget": within_budget,
            "one_width_per_invocation": True,
        },
        "three_step_screen_interpretation": interpret_three_step_report(),
        "decision": (
            "wide_owner_steady_profitable"
            if profitable
            else "wide_owner_steady_not_profitable"
            if scientific_passed
            else "inconclusive_unstable_a_bracket"
            if exact and fast_path and not bracket_stable
            else "reject_failed_exactness_or_fast_path"
        ),
    }
    _write_json_fresh(artifact / "report.json", report)
    print(json.dumps({"passed": report["passed"],
                      "decision": report["decision"],
                      "report": str(artifact / "report.json")}, sort_keys=True))
    return 0 if report["passed"] else 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    static = subparsers.add_parser("static-audit")
    static.add_argument("--output", type=Path)
    run = subparsers.add_parser("run")
    run.add_argument("artifact_root", type=Path)
    run.add_argument("--width", type=int, choices=WIDTHS, default=32)
    run.add_argument("--gpu", type=int, default=0)
    run.add_argument("--expected-gpu-uuid", default=EXPECTED_GPU_UUID)
    run.add_argument("--baseline-workers", type=int, default=BASELINE_WORKERS)
    run.add_argument("--cpu-solver-workers", type=int, default=60)
    run.add_argument("--advisory-budget-seconds", type=float, default=570.0)
    child = subparsers.add_parser("child", help=argparse.SUPPRESS)
    child.add_argument("spec", type=Path)
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        if args.command == "static-audit":
            report = static_audit()
            if args.output is not None:
                _write_json_fresh(args.output.resolve(), report)
            print(json.dumps({"passed": report["passed"],
                              "checks": report["checks"]}, sort_keys=True))
            return 0 if report["passed"] else 2
        if args.command == "child":
            return _child(args.spec.resolve())
        return _run_controller(args)
    except Exception as error:
        traceback.print_exc()
        print(f"GATE_ERROR {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
