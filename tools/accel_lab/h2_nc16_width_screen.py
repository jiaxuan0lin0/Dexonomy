#!/usr/bin/env python3
"""Bounded B8/B16/B32 screen for the aligned NC16 H2 QP island.

This is a lab-only throughput and recurrent-numerics screen.  It alternates
the two already frozen, distinct, real Sharpa NC16 lanes to fill each requested
width.  Repetition is transparent and is useful only for measuring batch
capacity; it is not evidence about input diversity.  Every logical lane owns
an independent CPU and H2 recurrent state and is checked against its matching
fresh Python Clarabel result.

The screen deliberately runs only one to three fixed-plane ADMM steps.  It is
not a replacement for the completed two-input full gen_grasp_admm gate: Warp
mesh queries, changing projection, MuJoCo, filters, and output serialization
are outside this width screen.  No template is read or written.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import dataclasses
import hashlib
import json
import math
import os
import platform
import re
import socket
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import scipy
import scipy.sparse
import torch


REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.accel_lab import h2_trajectory_gate as base  # noqa: E402


SANDBOX = REPO / "output/optimization/crane5_62438/cupiqp_sandbox"
BRIDGE = SANDBOX / "h2_runtime_bridge"
ALLOWED_OUTPUT_PARENT = REPO / "output/optimization/crane5_accel_lab"
ALIGNED_SERVER = REPO / "tools/accel_lab/h2_sidecar_server_python_aligned.jl"
FULL_R4 = (
    ALLOWED_OUTPUT_PARENT
    / "h2_full_grasp_gate/full_nc16_pair_s100_aligned_r4/report.json"
)
FROZEN_WIDTHS = (8, 16, 32)
NC = 16
BROKER_METRICS = {
    "broker_effective_batch",
    "broker_request_count",
    "broker_padding_lanes",
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--socket", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--width", type=int, action="append", dest="widths")
    parser.add_argument("--cpu-workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--expected-uuid", default=os.environ.get("H2_WIDTH_EXPECTED_UUID"))
    parser.add_argument("--nvml-interval", type=float, default=0.02)
    parser.add_argument("--static-only", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if dataclasses.is_dataclass(value):
        return json_ready(dataclasses.asdict(value))
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(json_ready(value), indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def output_boundary(path: Path) -> Path:
    path = path.resolve()
    allowed = ALLOWED_OUTPUT_PARENT.resolve()
    if path == allowed or allowed not in path.parents:
        raise ValueError(f"output must be a child of {allowed}: {path}")
    return path


def normalize_uuid(value: str) -> str:
    return str(value).strip().lower().removeprefix("gpu-")


def summary(values: Iterable[float]) -> dict[str, float] | None:
    data = [float(value) for value in values]
    if not data:
        return None
    return {
        "count": len(data),
        "sum": float(sum(data)),
        "mean": float(statistics.fmean(data)),
        "median": float(statistics.median(data)),
        "min": float(min(data)),
        "max": float(max(data)),
    }


def parse_julia_constant(path: Path, name: str) -> int:
    matches = re.findall(
        rf"^const\s+{re.escape(name)}\s*=\s*(\d+)\s*$",
        path.read_text(),
        flags=re.MULTILINE,
    )
    if len(matches) != 1:
        raise RuntimeError(f"expected one Julia {name} constant in {path}")
    return int(matches[0])


def static_gate(widths: tuple[int, ...], steps: int, cpu_workers: int) -> dict[str, Any]:
    from h2_sidecar_client import MAX_BATCH as CLIENT_MAX_BATCH

    trajectory = base.static_gate((NC,))
    full = json.loads(FULL_R4.read_text())
    server = BRIDGE / "h2_sidecar_server.jl"
    julia_manifest = SANDBOX / "cuclarabel_project/Manifest.toml"
    clarabel_block = re.search(
        r"\[\[deps\.Clarabel\]\](.*?)(?=\n\[\[|\Z)",
        julia_manifest.read_text(),
        flags=re.DOTALL,
    )
    julia_clarabel_version = None
    if clarabel_block is not None:
        version_match = re.search(
            r'^version\s*=\s*"([^"]+)"\s*$',
            clarabel_block.group(1),
            flags=re.MULTILINE,
        )
        julia_clarabel_version = (
            version_match.group(1) if version_match is not None else None
        )
    aligned_text = ALIGNED_SERVER.read_text()
    server_max_batch = parse_julia_constant(server, "MAX_BATCH")
    frozen_lanes = trajectory["records"][0]["lanes"]
    source_paths = [item["source_path"] for item in frozen_lanes]
    source_hashes = [item["source_sha256"] for item in frozen_lanes]
    checks = {
        "trajectory_nc16_static_passed": bool(trajectory["passed"]),
        "exactly_two_distinct_real_lanes": (
            len(source_paths) == 2 and len(set(source_paths)) == 2
        ),
        "distinct_source_payloads": len(set(source_hashes)) == 2,
        "client_max_batch_32": int(CLIENT_MAX_BATCH) == 32,
        "server_max_batch_32": server_max_batch == 32,
        "python_clarabel_0_11_1": base.clarabel.__version__ == "0.11.1",
        "julia_clarabel_0_11_0_frozen": julia_clarabel_version == "0.11.0",
        "aligned_ir_reltol_1e_13": "iterative_refinement_reltol=1e-13"
        in aligned_text,
        "aligned_min_switch_0_1": "min_switch_step_length=0.1" in aligned_text,
        "widths_frozen_subset": bool(widths)
        and set(widths).issubset(FROZEN_WIDTHS)
        and tuple(sorted(set(widths))) == widths,
        "steps_bounded_1_to_3": 1 <= steps <= 3,
        "cpu_workers_positive": cpu_workers >= 1,
        "full_r4_numerical_contract_passed": bool(
            full["numerical_execution_contract"]["passed"]
        ),
        "full_r4_success_decisions_equal": bool(full["success_decisions_equal"]),
        "full_r4_was_100_steps": int(full["requested_steps"]) == 100,
        "full_r4_was_not_raw_exact": not bool(
            full["raw_complete_output_trees_exact"]
        ),
    }
    plans = []
    for width in widths:
        source_indices = [index % 2 for index in range(width)]
        plans.append(
            {
                "width": width,
                "unique_real_lanes": 2,
                "source_indices": source_indices,
                "copies_per_source": {
                    str(index): source_indices.count(index) for index in (0, 1)
                },
                "logical_qp_lanes_per_backend": width * steps,
                "cpu_and_h2_lane_work_equal": True,
            }
        )
    result = {
        "schema": "dexonomy-h2-nc16-width-static-v1",
        "passed": all(checks.values()),
        "checks": checks,
        "requested_widths": widths,
        "steps": steps,
        "cpu_workers": cpu_workers,
        "contact_count": NC,
        "lane_repetition_contract": (
            "Two distinct frozen real Sharpa NC16 lanes alternate to fill each "
            "width. Repetition is throughput-only; every copy has independent "
            "CPU/H2 recurrent state and an individual accuracy comparison."
        ),
        "plans": plans,
        "scope": {
            "included": (
                "fixed-real-plane production FP32 grasp/residual/backward plus "
                "FP64 recurrent contact/dual update and fresh CPU/H2 QP"
            ),
            "excluded": (
                "changing Warp mesh query, Sharpa projection, MuJoCo, filters, "
                "serialization, template IO, and any production integration"
            ),
            "full_semantic_prerequisite": str(FULL_R4),
            "full_prerequisite_raw_exact": False,
        },
        "longer_gate_rule_frozen_before_runtime": (
            "Do not auto-run a longer trajectory. A width is only eligible for "
            "human review if all recurrent numeric gates pass and its steady "
            "equal-work H2 QP roundtrip (steps after step 0, including per-call "
            "setup/H2D/D2H+response/IPC) is below the CPU parallel fresh-solve "
            "wall. Cold-inclusive throughput remains separately reported."
        ),
        "sources": {
            "driver": sha256(Path(__file__).resolve()),
            "trajectory_gate": sha256(REPO / "tools/accel_lab/h2_trajectory_gate.py"),
            "launcher": sha256(REPO / "tools/accel_lab/run_h2_nc16_width_screen.sh"),
            "client": sha256(BRIDGE / "h2_sidecar_client.py"),
            "server": sha256(server),
            "aligned_server": sha256(ALIGNED_SERVER),
            "julia_manifest": sha256(julia_manifest),
            "full_r4_report": sha256(FULL_R4),
        },
        "frozen_nc16_static": trajectory,
    }
    return result


class NvmlUtilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class NvmlSampler:
    """Low-overhead sampler bound to the allocated GPU UUID."""

    def __init__(self, expected_uuid: str, interval: float):
        self.expected_uuid = expected_uuid
        self.interval = float(interval)
        self.samples: list[dict[str, float]] = []
        self.errors: list[str] = []
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.library: Any = None
        self.handle = ctypes.c_void_p()

    @staticmethod
    def check(code: int, operation: str) -> None:
        if int(code) != 0:
            raise RuntimeError(f"NVML {operation} failed with status {code}")

    def initialize(self) -> None:
        library = ctypes.CDLL("libnvidia-ml.so.1")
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
            ctypes.POINTER(NvmlUtilization),
        ]
        library.nvmlDeviceGetUtilizationRates.restype = ctypes.c_int
        library.nvmlDeviceGetMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(NvmlMemory),
        ]
        library.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
        library.nvmlDeviceGetPowerUsage.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint),
        ]
        library.nvmlDeviceGetPowerUsage.restype = ctypes.c_int
        self.check(library.nvmlInit_v2(), "init")
        self.check(
            library.nvmlDeviceGetHandleByUUID(
                self.expected_uuid.encode("ascii"), ctypes.byref(self.handle)
            ),
            "get-handle-by-uuid",
        )
        actual = ctypes.create_string_buffer(96)
        self.check(
            library.nvmlDeviceGetUUID(self.handle, actual, len(actual)),
            "get-uuid",
        )
        if normalize_uuid(actual.value.decode("ascii")) != normalize_uuid(
            self.expected_uuid
        ):
            raise RuntimeError(
                f"NVML UUID mismatch: {actual.value.decode()} != {self.expected_uuid}"
            )
        self.library = library

    def sample_once(self) -> None:
        utilization = NvmlUtilization()
        memory = NvmlMemory()
        power_mw = ctypes.c_uint()
        self.check(
            self.library.nvmlDeviceGetUtilizationRates(
                self.handle, ctypes.byref(utilization)
            ),
            "get-utilization",
        )
        self.check(
            self.library.nvmlDeviceGetMemoryInfo(
                self.handle, ctypes.byref(memory)
            ),
            "get-memory",
        )
        self.check(
            self.library.nvmlDeviceGetPowerUsage(
                self.handle, ctypes.byref(power_mw)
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

    def loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                self.sample_once()
            except BaseException as error:
                self.errors.append(f"{type(error).__name__}: {error}")
            self.stop_event.wait(self.interval)

    def start(self) -> None:
        self.initialize()
        self.sample_once()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def finish(self) -> dict[str, Any]:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=10)
        try:
            self.sample_once()
        except BaseException as error:
            self.errors.append(f"{type(error).__name__}: {error}")
        if self.library is not None:
            try:
                self.check(self.library.nvmlShutdown(), "shutdown")
            except BaseException as error:
                self.errors.append(f"{type(error).__name__}: {error}")
        result: dict[str, Any] = {
            "expected_uuid": self.expected_uuid,
            "interval_seconds": self.interval,
            "sample_count": len(self.samples),
            "errors": self.errors,
            "raw_samples": self.samples,
        }
        for field in (
            "gpu_util_percent",
            "memory_util_percent",
            "memory_used_mib",
            "power_watts",
        ):
            result[field] = summary(sample[field] for sample in self.samples)
        if self.samples:
            memory = [sample["memory_used_mib"] for sample in self.samples]
            power = [sample["power_watts"] for sample in self.samples]
            result["derived"] = {
                "memory_first_mib": float(memory[0]),
                "memory_peak_delta_from_first_mib": float(max(memory) - memory[0]),
                "memory_peak_delta_from_min_mib": float(max(memory) - min(memory)),
                "power_first_watts": float(power[0]),
                "power_peak_delta_from_first_watts": float(max(power) - power[0]),
            }
        return result


def clone_lanes(
    lanes: list[base.StaticLane], width: int
) -> tuple[list[base.StaticLane], list[base.State], list[int]]:
    source_indices = [index % len(lanes) for index in range(width)]
    logical_lanes = [lanes[index] for index in source_indices]
    states = [base.clone_state(lane.initial) for lane in logical_lanes]
    return logical_lanes, states, source_indices


def fresh_cpu_batch(
    prepared: list[dict[str, Any]],
    G_sparse: Any,
    h: np.ndarray,
    pool: concurrent.futures.ThreadPoolExecutor,
) -> tuple[list[dict[str, Any]], float]:
    started = time.perf_counter_ns()
    futures = [
        pool.submit(base.cpu_solve, item["P"], item["q"], G_sparse, h)
        for item in prepared
    ]
    results = [future.result() for future in futures]
    elapsed_ms = (time.perf_counter_ns() - started) / 1.0e6
    if not all(item["solved"] for item in results):
        raise RuntimeError(
            "CPU Clarabel did not solve every lane: "
            + repr([item["status"] for item in results])
        )
    return results, elapsed_ms


def duplicate_consistency(values: list[np.ndarray], sources: list[int]) -> dict[str, Any]:
    result = {}
    for source in sorted(set(sources)):
        selected = [np.asarray(value) for value, item in zip(values, sources) if item == source]
        first = selected[0]
        result[str(source)] = {
            "copies": len(selected),
            "bitwise": all(
                value.dtype == first.dtype
                and value.shape == first.shape
                and value.tobytes() == first.tobytes()
                for value in selected[1:]
            ),
            "max_abs": max(
                (
                    float(
                        np.max(
                            np.abs(
                                value.astype(np.float64, copy=False)
                                - first.astype(np.float64, copy=False)
                            ),
                            initial=0.0,
                        )
                    )
                    for value in selected[1:]
                ),
                default=0.0,
            ),
        }
    return result


def comparison_record(
    lane: base.StaticLane,
    cpu_prepared: dict[str, Any],
    h2_prepared: dict[str, Any],
    cpu_solution: dict[str, Any],
    h2_result: Any,
    index: int,
    cpu_downstream: dict[str, Any],
    h2_downstream: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    comparisons = {
        "P": base.difference(cpu_prepared["P"], h2_prepared["P"]),
        "q": base.difference(cpu_prepared["q"], h2_prepared["q"]),
        "grasp": base.difference(
            cpu_prepared["grasp_np"], h2_prepared["grasp_np"]
        ),
        "x": base.difference(cpu_solution["x"], h2_result.x[index]),
        "z": base.difference(cpu_solution["z"], h2_result.z[index]),
        "wrench": base.difference(
            cpu_downstream["wrench"], h2_downstream["wrench"]
        ),
        "position_gradient": base.difference(
            cpu_downstream["position_gradient"],
            h2_downstream["position_gradient"],
        ),
        "normal_gradient": base.difference(
            cpu_downstream["normal_gradient"],
            h2_downstream["normal_gradient"],
        ),
        "total_position_gradient": base.difference(
            cpu_downstream["total_position_gradient"],
            h2_downstream["total_position_gradient"],
        ),
        "cp_o": base.difference(
            cpu_downstream["cp_o"],
            h2_downstream["state"].cp_o.detach().cpu().numpy(),
        ),
        "cp_h": base.difference(
            cpu_downstream["cp_h"],
            h2_downstream["state"].cp_h.detach().cpu().numpy(),
        ),
        "lam": base.difference(
            cpu_downstream["lam"],
            h2_downstream["state"].lam.detach().cpu().numpy(),
        ),
    }
    status_exact = bool(cpu_solution["solved"] == h2_result.solved[index])
    iterations_exact = bool(
        cpu_solution["iterations"] == int(h2_result.iterations[index])
    )
    passed, failed = base.lane_gate(comparisons, status_exact, iterations_exact)
    record = {
        "logical_lane": index,
        "source_lane": int(lane.lane),
        "source_path": str(lane.source_path),
        "cpu_status": cpu_solution["status"],
        "h2_status_code": int(h2_result.statuses[index]),
        "status_exact": status_exact,
        "cpu_iterations": int(cpu_solution["iterations"]),
        "h2_iterations": int(h2_result.iterations[index]),
        "iterations_exact": iterations_exact,
        "gate_passed": passed,
        "failed_gates": failed,
        "comparisons": comparisons,
    }
    return record, passed


def split_metrics(record: dict[str, float]) -> dict[str, dict[str, float]]:
    return {
        "timing_ms": {
            name: float(value)
            for name, value in sorted(record.items())
            if name not in BROKER_METRICS
        },
        "broker_counts": {
            name: float(value)
            for name, value in sorted(record.items())
            if name in BROKER_METRICS
        },
    }


def metric_summaries(records: list[dict[str, float]]) -> dict[str, Any]:
    names = sorted({name for record in records for name in record})
    return {
        "timing_ms": {
            name: summary(record[name] for record in records if name in record)
            for name in names
            if name not in BROKER_METRICS
        },
        "broker_counts": {
            name: summary(record[name] for record in records if name in record)
            for name in names
            if name in BROKER_METRICS
        },
    }


def compact_prepared(item: dict[str, Any]) -> dict[str, np.ndarray]:
    """Drop the completed Torch graph before the H2/NVML phase."""

    return {
        "P": np.asarray(item["P"]).copy(),
        "q": np.asarray(item["q"]).copy(),
        "grasp_np": np.asarray(item["grasp_np"]).copy(),
    }


def compact_solution(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "solved": bool(item["solved"]),
        "status": str(item["status"]),
        "iterations": int(item["iterations"]),
        "x": np.asarray(item["x"]).copy(),
        "z": np.asarray(item["z"]).copy(),
        "elapsed_seconds": float(item["elapsed_seconds"]),
    }


def compact_downstream(item: dict[str, Any]) -> dict[str, np.ndarray]:
    state = item["state"]
    return {
        "wrench": np.asarray(item["wrench"]).copy(),
        "position_gradient": np.asarray(item["position_gradient"]).copy(),
        "normal_gradient": np.asarray(item["normal_gradient"]).copy(),
        "total_position_gradient": np.asarray(
            item["total_position_gradient"]
        ).copy(),
        "cp_o": state.cp_o.detach().cpu().numpy().copy(),
        "cp_h": state.cp_h.detach().cpu().numpy().copy(),
        "lam": state.lam.detach().cpu().numpy().copy(),
    }


def throughput(width: int, durations_ms: list[float]) -> dict[str, Any]:
    total_ms = float(sum(durations_ms))
    all_rate = (1000.0 * width * len(durations_ms) / total_ms) if total_ms else None
    steady = durations_ms[1:]
    steady_total = float(sum(steady))
    steady_rate = (
        1000.0 * width * len(steady) / steady_total
        if steady and steady_total
        else None
    )
    return {
        "calls": len(durations_ms),
        "logical_lanes": width * len(durations_ms),
        "durations_ms": durations_ms,
        "duration_summary_ms": summary(durations_ms),
        "cold_inclusive_total_ms": total_ms,
        "cold_inclusive_qp_per_second": all_rate,
        "steady_excludes_step0": bool(steady),
        "steady_call_count": len(steady),
        "steady_total_ms": steady_total if steady else None,
        "steady_qp_per_second": steady_rate,
    }


def derived_stage_summaries(
    metric_records: list[dict[str, float]], h2_steps: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "h2d_pack_total_ms": summary(
            record["pack_problem_h2d_ms"]
            + record["pack_sparse_products_h2d_ms"]
            for record in metric_records
        ),
        "kkt_analyze_plus_initial_factor_ms": summary(
            record["kkt_analyze_ms"] + record["kkt_initial_factor_ms"]
            for record in metric_records
        ),
        "d2h_plus_response_build_ms_inclusive": summary(
            record["response_build_ms"] for record in metric_records
        ),
        "ipc_client_overhead_ms": summary(
            step["ipc_client_overhead_ms"] for step in h2_steps
        ),
        "d2h_scope": (
            "The frozen sidecar times host x/z materialization inside "
            "response_build_ms; it does not expose pure D2H separately. This "
            "inclusive boundary is reported without pretending it is pure D2H."
        ),
    }


def run_width(
    width: int,
    steps: int,
    cpu_workers: int,
    device: torch.device,
    expected_uuid: str,
    nvml_interval: float,
    client: Any,
) -> dict[str, Any]:
    lanes, G, h = base.load_lanes(NC, device)
    logical_lanes, cpu_states, source_indices = clone_lanes(lanes, width)
    _, h2_states, _ = clone_lanes(lanes, width)
    G_sparse = scipy.sparse.csc_matrix(G)
    module = base.ReferenceGraspMatrixModule().to(device)

    cpu_steps: list[dict[str, Any]] = []
    cpu_batch_ms: list[float] = []
    cpu_phase_started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=cpu_workers) as pool:
        # Create the persistent worker threads without adding numerical samples.
        list(pool.map(lambda value: value, range(cpu_workers)))
        for step in range(steps):
            prepared = [
                base.prepare_problem(state, lane, module)
                for state, lane in zip(cpu_states, logical_lanes)
            ]
            solutions, elapsed_ms = fresh_cpu_batch(prepared, G_sparse, h, pool)
            downstream = [
                base.residual_and_advance(state, lane, item, solution["x"])
                for state, lane, item, solution in zip(
                    cpu_states, logical_lanes, prepared, solutions
                )
            ]
            cpu_batch_ms.append(elapsed_ms)
            cpu_steps.append(
                {
                    "step": step,
                    "prepared": [compact_prepared(item) for item in prepared],
                    "solutions": [compact_solution(item) for item in solutions],
                    "downstream": [
                        compact_downstream(item) for item in downstream
                    ],
                    "batch_wall_ms": elapsed_ms,
                }
            )
            cpu_states = [item["state"] for item in downstream]
    torch.cuda.synchronize(device)
    cpu_phase_seconds = time.perf_counter() - cpu_phase_started
    del cpu_states, prepared, solutions, downstream
    torch.cuda.empty_cache()

    sampler = NvmlSampler(expected_uuid, nvml_interval)
    h2_steps: list[dict[str, Any]] = []
    h2_roundtrip_ms: list[float] = []
    h2_dynamic_ms: list[float] = []
    h2_metric_records: list[dict[str, float]] = []
    strict_passed = True
    first_divergence = None
    sampler.start()
    h2_phase_started = time.perf_counter()
    try:
        for step in range(steps):
            prepared = [
                base.prepare_problem(state, lane, module)
                for state, lane in zip(h2_states, logical_lanes)
            ]
            result = client.solve(
                np.stack([item["P"] for item in prepared]),
                np.stack([item["q"] for item in prepared]),
                G,
                h,
            )
            if not bool(np.asarray(result.solved).all()):
                raise RuntimeError(
                    f"H2 width={width} step={step} unsolved statuses="
                    f"{np.asarray(result.statuses).tolist()}"
                )
            downstream = [
                base.residual_and_advance(
                    state, lane, item, result.x[index]
                )
                for index, (state, lane, item) in enumerate(
                    zip(h2_states, logical_lanes, prepared)
                )
            ]
            lane_records = []
            for index, lane in enumerate(logical_lanes):
                record, passed = comparison_record(
                    lane,
                    cpu_steps[step]["prepared"][index],
                    prepared[index],
                    cpu_steps[step]["solutions"][index],
                    result,
                    index,
                    cpu_steps[step]["downstream"][index],
                    downstream[index],
                )
                lane_records.append(record)
                if not passed and first_divergence is None:
                    first_divergence = {
                        "width": width,
                        "step": step,
                        "logical_lane": index,
                        "source_lane": int(lane.lane),
                        "failed_gates": record["failed_gates"],
                    }
                strict_passed = strict_passed and passed
            h2_roundtrip_ms.append(float(result.round_trip_ms))
            h2_dynamic_ms.append(
                float(result.metrics_ms["dynamic_batch_total_ms"])
            )
            h2_metric_records.append(
                {name: float(value) for name, value in result.metrics_ms.items()}
            )
            h2_steps.append(
                {
                    "step": step,
                    "round_trip_ms": float(result.round_trip_ms),
                    "server_total_ms": float(result.server_total_ms),
                    "ipc_client_overhead_ms": float(result.ipc_client_overhead_ms),
                    "server_metrics": split_metrics(result.metrics_ms),
                    "statuses": np.asarray(result.statuses).astype(int).tolist(),
                    "iterations": np.asarray(result.iterations).astype(int).tolist(),
                    "lane_accuracy": lane_records,
                    "duplicate_consistency": {
                        "h2_x": duplicate_consistency(
                            [row for row in result.x], source_indices
                        ),
                        "h2_z": duplicate_consistency(
                            [row for row in result.z], source_indices
                        ),
                        "h2_cp_o": duplicate_consistency(
                            [
                                item["state"].cp_o.detach().cpu().numpy()
                                for item in downstream
                            ],
                            source_indices,
                        ),
                    },
                }
            )
            h2_states = [item["state"] for item in downstream]
            print(
                f"width={width} step={step + 1}/{steps} "
                f"accuracy={'PASS' if all(item['gate_passed'] for item in lane_records) else 'FAIL'} "
                f"roundtrip_ms={result.round_trip_ms:.3f}",
                flush=True,
            )
        torch.cuda.synchronize(device)
        h2_phase_seconds = time.perf_counter() - h2_phase_started
    finally:
        telemetry = sampler.finish()

    cpu_rate = throughput(width, cpu_batch_ms)
    h2_rate = throughput(width, h2_roundtrip_ms)
    cold_net_faster = bool(
        h2_rate["cold_inclusive_total_ms"]
        < cpu_rate["cold_inclusive_total_ms"]
    )
    steady_net_faster = (
        bool(h2_rate["steady_qp_per_second"] > cpu_rate["steady_qp_per_second"])
        if h2_rate["steady_qp_per_second"] is not None
        and cpu_rate["steady_qp_per_second"] is not None
        else None
    )
    return {
        "width": width,
        "contact_count": NC,
        "steps": steps,
        "unique_real_lanes": 2,
        "source_indices": source_indices,
        "source_paths": [str(lane.source_path) for lane in lanes],
        "cpu": {
            "workers": cpu_workers,
            "fresh_solver_per_lane": True,
            "equal_logical_lane_work": width * steps,
            "qp_batch_wall": cpu_rate,
            "complete_fixed_plane_phase_seconds": cpu_phase_seconds,
            "per_lane_solver_elapsed_ms": [
                [float(item["elapsed_seconds"] * 1000.0) for item in step["solutions"]]
                for step in cpu_steps
            ],
            "duplicate_consistency": [
                {
                    "step": step["step"],
                    "x": duplicate_consistency(
                        [item["x"] for item in step["solutions"]], source_indices
                    ),
                    "z": duplicate_consistency(
                        [item["z"] for item in step["solutions"]], source_indices
                    ),
                }
                for step in cpu_steps
            ],
        },
        "h2": {
            "equal_logical_lane_work": width * steps,
            "roundtrip": h2_rate,
            "dynamic_server": throughput(width, h2_dynamic_ms),
            "complete_fixed_plane_phase_seconds": h2_phase_seconds,
            "server_metric_summaries": metric_summaries(
                h2_metric_records
            ),
            "derived_stage_summaries": derived_stage_summaries(
                h2_metric_records, h2_steps
            ),
            "metric_scope_warning": (
                "Server metrics are hierarchical and overlapping; do not sum "
                "setup/pack/analyze/factor/IPM/IR/sync fields."
            ),
            "steps": h2_steps,
        },
        "gpu_telemetry_h2_phase": telemetry,
        "strict_accuracy_passed": strict_passed,
        "first_divergence": first_divergence,
        "performance": {
            "cold_inclusive_h2_net_faster_than_cpu_parallel": cold_net_faster,
            "steady_excluding_step0_h2_net_faster_than_cpu_parallel": steady_net_faster,
            "cold_inclusive_cpu_time_over_h2_time": (
                cpu_rate["cold_inclusive_total_ms"]
                / h2_rate["cold_inclusive_total_ms"]
            ),
            "eligibility_basis": (
                "steady_excluding_step0" if steady_net_faster is not None
                else "cold_inclusive_single_step"
            ),
            "longer_gate_eligible": strict_passed
            and (
                bool(steady_net_faster)
                if steady_net_faster is not None
                else cold_net_faster
            ),
            "longer_gate_was_launched": False,
        },
    }


def runtime_environment(device: torch.device, expected_uuid: str) -> dict[str, Any]:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("runtime width screen requires CUDA")
    torch.cuda.set_device(device)
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            f"runtime width screen requires exactly one visible GPU, got "
            f"{torch.cuda.device_count()}"
        )
    actual_uuid = f"GPU-{torch.cuda.get_device_properties(device).uuid}"
    if normalize_uuid(actual_uuid) != normalize_uuid(expected_uuid):
        raise RuntimeError(f"Torch GPU UUID mismatch: {actual_uuid} != {expected_uuid}")
    return {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(device),
        "gpu_uuid": actual_uuid,
        "expected_uuid": expected_uuid,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "unset"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "slurm_step_gpus": os.environ.get("SLURM_STEP_GPUS"),
    }


def main() -> None:
    args = arguments()
    widths = tuple(sorted(set(args.widths or FROZEN_WIDTHS)))
    output = output_boundary(args.output_dir)
    existing = set(output.iterdir()) if output.exists() else set()
    allowed_existing = {output / "sidecar.log"} if not args.static_only else set()
    unexpected = existing - allowed_existing
    if unexpected:
        raise SystemExit(
            f"refusing output directory with existing results: "
            f"{sorted(str(path) for path in unexpected)}"
        )
    output.mkdir(parents=True, exist_ok=True)
    static = static_gate(widths, args.steps, args.cpu_workers)
    write_json_atomic(output / "static_gate.json", static)
    print(
        json.dumps(
            {
                "static_passed": static["passed"],
                "path": str(output / "static_gate.json"),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if not static["passed"]:
        raise SystemExit("width static gate failed")
    if args.static_only:
        return
    if args.socket is None:
        raise SystemExit("--socket is required unless --static-only")
    if not args.expected_uuid:
        raise SystemExit("--expected-uuid or H2_WIDTH_EXPECTED_UUID is required")
    if not (0.005 <= args.nvml_interval <= 1.0):
        raise SystemExit("--nvml-interval must be in [0.005,1.0]")
    allocated_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "0"))
    if allocated_cpus and args.cpu_workers > allocated_cpus:
        raise SystemExit(
            f"cpu-workers {args.cpu_workers} exceeds Slurm CPUs {allocated_cpus}"
        )

    device = torch.device(args.device)
    environment = runtime_environment(device, args.expected_uuid)
    from h2_sidecar_client import H2SidecarClient

    client = H2SidecarClient(args.socket, timeout_s=args.timeout)
    ping_ms = [client.ping() for _ in range(2)]
    reports = []
    for width in widths:
        report = run_width(
            width,
            args.steps,
            args.cpu_workers,
            device,
            args.expected_uuid,
            args.nvml_interval,
            client,
        )
        reports.append(report)
        write_json_atomic(
            output / f"partial_B{width}.json",
            {
                "schema": "dexonomy-h2-nc16-width-partial-v1",
                "static_gate_sha256": sha256(output / "static_gate.json"),
                "report": report,
            },
        )

    result = {
        "schema": "dexonomy-h2-nc16-width-screen-v1",
        "scope": static["scope"],
        "lane_repetition_contract": static["lane_repetition_contract"],
        "steps": args.steps,
        "widths": widths,
        "cpu_workers": args.cpu_workers,
        "environment": environment,
        "ping_ms": ping_ms,
        "static_gate": {
            "path": str(output / "static_gate.json"),
            "sha256": sha256(output / "static_gate.json"),
            "passed": static["passed"],
        },
        "reports": reports,
        "all_accuracy_passed": all(
            item["strict_accuracy_passed"] for item in reports
        ),
        "longer_gate_eligible_widths": [
            item["width"]
            for item in reports
            if item["performance"]["longer_gate_eligible"]
        ],
        "longer_gate_launched": False,
    }
    write_json_atomic(output / "report.json", result)
    print(
        json.dumps(
            {
                "report": str(output / "report.json"),
                "all_accuracy_passed": result["all_accuracy_passed"],
                "longer_gate_eligible_widths": result[
                    "longer_gate_eligible_widths"
                ],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    if not result["all_accuracy_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
