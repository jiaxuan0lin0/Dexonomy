#!/usr/bin/env python3
"""CPU-only discrete-event upper-bound model for exact Sharpa ADMM lanes.

This module does not import torch, Warp, MuJoCo, or Clarabel and never opens a
CUDA context.  It reads existing lab reports, represents every lane as the
same ordered scalar stage chain, and asks how much wall time can be removed by
overlapping *independent* lanes.  No operation is batched across samples and
no within-sample reduction order is changed.

The result is an upper-bound/audit aid, not a performance promotion gate:
CUDA event time is not the same as exclusive device occupancy, and the
existing MPS production runner already performs part of this overlap.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import heapq
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BREAKDOWN = (
    REPO_ROOT
    / "output/optimization/crane5_accel_lab/"
    "persistent_owner_breakdown_nc16_w8_job62495_r1/report.json"
)
DEFAULT_P16 = (
    REPO_ROOT
    / "output/optimization/crane2_62379/"
    "scene_local_64_candidate_p16_exact_r1/report.json"
)
DEFAULT_H100_P15 = (
    REPO_ROOT
    / "output/optimization/crane5_62438/cupiqp_sandbox/"
    "b2_thread_parallel/scene330_p15_nc12_r1/report.json"
)


class ModelError(RuntimeError):
    """The input report or modeled schedule is internally inconsistent."""


@dataclass(frozen=True)
class Stage:
    name: str
    resource: str
    duration_ms: float

    def __post_init__(self) -> None:
        if self.resource not in {"gpu", "cpu"}:
            raise ModelError(f"unknown resource {self.resource!r}")
        if self.duration_ms <= 0:
            raise ModelError(f"non-positive duration for {self.name!r}")


@dataclass(frozen=True)
class Task:
    lane: int
    step: int
    stage_index: int


@dataclass(frozen=True)
class Interval:
    task: Task
    stage: Stage
    start_ms: float
    end_ms: float


@dataclass(frozen=True)
class Simulation:
    intervals: tuple[Interval, ...]
    makespan_ms: float
    lane_count: int
    step_count: int
    cpu_workers: int
    gpu_slots: int

    @property
    def samples_per_second(self) -> float:
        return self.lane_count * 1000.0 / self.makespan_ms


def _next_task(task: Task, stage_count: int, step_count: int) -> Task | None:
    if task.stage_index + 1 < stage_count:
        return Task(task.lane, task.step, task.stage_index + 1)
    if task.step + 1 < step_count:
        return Task(task.lane, task.step + 1, 0)
    return None


def simulate(
    stages: Sequence[Stage],
    *,
    lane_count: int,
    step_count: int,
    cpu_workers: int,
    gpu_slots: int = 1,
) -> Simulation:
    """Run a deterministic, non-preemptive resource simulation.

    Each lane has its own immutable dependency chain.  Ready work is FIFO;
    different lanes may overlap only when their resource tokens permit it.
    """

    if not stages:
        raise ModelError("at least one stage is required")
    if lane_count <= 0 or step_count <= 0:
        raise ModelError("lane_count and step_count must be positive")
    if cpu_workers <= 0 or gpu_slots <= 0:
        raise ModelError("cpu_workers and gpu_slots must be positive")

    capacities = {"cpu": cpu_workers, "gpu": gpu_slots}
    in_use = {"cpu": 0, "gpu": 0}
    ready: list[tuple[int, Task]] = []
    sequence = 0
    for lane in range(lane_count):
        ready.append((sequence, Task(lane, 0, 0)))
        sequence += 1

    # (end_ms, dispatch_sequence, task, stage)
    running: list[tuple[float, int, Task, Stage]] = []
    intervals: list[Interval] = []
    now = 0.0
    dispatch_sequence = 0

    while ready or running:
        made_progress = True
        while made_progress:
            made_progress = False
            ready.sort(key=lambda item: item[0])
            for index, (_, task) in enumerate(ready):
                stage = stages[task.stage_index]
                if in_use[stage.resource] >= capacities[stage.resource]:
                    continue
                ready.pop(index)
                in_use[stage.resource] += 1
                end = now + stage.duration_ms
                interval = Interval(task, stage, now, end)
                intervals.append(interval)
                heapq.heappush(
                    running,
                    (end, dispatch_sequence, task, stage),
                )
                dispatch_sequence += 1
                made_progress = True
                break

        if not running:
            raise ModelError("scheduler deadlocked with ready work")

        event_time = running[0][0]
        completed: list[tuple[float, int, Task, Stage]] = []
        while running and abs(running[0][0] - event_time) <= 1e-12:
            completed.append(heapq.heappop(running))
        # Durations derived from decimal report values can differ at the last
        # binary digit.  Release all co-completing tokens at the latest such
        # endpoint so a successor never starts an epsilon before its peer.
        now = max(item[0] for item in completed)
        for _, _, task, stage in completed:
            in_use[stage.resource] -= 1
            successor = _next_task(task, len(stages), step_count)
            if successor is not None:
                ready.append((sequence, successor))
                sequence += 1

    result = Simulation(
        intervals=tuple(intervals),
        makespan_ms=now,
        lane_count=lane_count,
        step_count=step_count,
        cpu_workers=cpu_workers,
        gpu_slots=gpu_slots,
    )
    validate(result, stages)
    return result


def _peak(intervals: Sequence[Interval], resource: str) -> int:
    events: list[tuple[float, int, int]] = []
    for interval in intervals:
        if interval.stage.resource != resource:
            continue
        # End before start at equal timestamps: intervals are half-open.
        events.append((interval.end_ms, 0, -1))
        events.append((interval.start_ms, 1, 1))
    current = 0
    maximum = 0
    for _, _, delta in sorted(events):
        current += delta
        maximum = max(maximum, current)
    return maximum


def validate(simulation: Simulation, stages: Sequence[Stage]) -> None:
    expected_count = (
        simulation.lane_count * simulation.step_count * len(stages)
    )
    if len(simulation.intervals) != expected_count:
        raise ModelError(
            f"scheduled {len(simulation.intervals)} tasks, expected {expected_count}"
        )
    expected_signature = tuple(
        (step, index, stage.name)
        for step in range(simulation.step_count)
        for index, stage in enumerate(stages)
    )
    for lane in range(simulation.lane_count):
        lane_intervals = sorted(
            (item for item in simulation.intervals if item.task.lane == lane),
            key=lambda item: (item.task.step, item.task.stage_index),
        )
        signature = tuple(
            (item.task.step, item.task.stage_index, item.stage.name)
            for item in lane_intervals
        )
        if signature != expected_signature:
            raise ModelError(f"lane {lane} operation signature changed")
        for left, right in zip(lane_intervals, lane_intervals[1:]):
            if right.start_ms + 1e-12 < left.end_ms:
                raise ModelError(f"lane {lane} dependency overlap")
    if _peak(simulation.intervals, "cpu") > simulation.cpu_workers:
        raise ModelError("CPU token capacity exceeded")
    if _peak(simulation.intervals, "gpu") > simulation.gpu_slots:
        raise ModelError("GPU slot capacity exceeded")


def load_json(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ModelError(f"expected a JSON object: {path}")
    return value


def extract_stage_envelopes(
    breakdown: Mapping[str, Any],
) -> dict[str, tuple[Stage, ...]]:
    """Extract optimistic and conservative attribution envelopes.

    ``optimistic`` treats the owner report's whole hand/MuJoCo/dual wall as a
    CPU lane task.  ``conservative`` charges the production dual-update proxy
    as an additional serialized GPU stage.  The true value must be measured
    with per-lane CUDA events; it should not be inferred from either envelope.
    """

    scope = breakdown["scope"]
    width = int(scope["width"])
    steps = int(scope["admm_steps"])
    operations = width * steps
    wave = next(
        item
        for item in breakdown["waves"]
        if item.get("name") == "serial_measured"
    )
    cuda_ms = wave["wide_subphases"]["cuda_milliseconds"]
    host_s = wave["wide_subphases"]["host_seconds"]
    front_ms = (
        float(cuda_ms["warp_projection"])
        + float(cuda_ms["torch_preprocess"])
    ) / operations
    tail_ms = (
        float(cuda_ms["torch_residual"])
        + float(cuda_ms["torch_backward"])
        + float(cuda_ms["warp_commit"])
    ) / operations
    clarabel_ms = (
        float(host_s["cpu_clarabel_parallel"]) * 1000.0 / operations
    )
    owner_hand_ms = (
        float(wave["hand_mujoco_dual_100step_wall_seconds"])
        * 1000.0
        / operations
    )

    proxy = breakdown["production_r1_reference"]["measured_metric_medians"]
    hand_proxy_ms = (
        float(proxy["admm_hand_step_seconds"]["balanced_width8_proxy_seconds"])
        * 1000.0
        / steps
    )
    dual_proxy_ms = (
        float(proxy["admm_dual_update_seconds"]["balanced_width8_proxy_seconds"])
        * 1000.0
        / steps
    )
    hand_without_dual_ms = hand_proxy_ms - dual_proxy_ms
    if hand_without_dual_ms <= 0:
        raise ModelError("invalid hand/dual attribution in breakdown report")

    return {
        "optimistic_no_separate_dual_device_charge": (
            Stage("warp_query1_projection_and_qp_preprocess", "gpu", front_ms),
            Stage("fresh_cpu_clarabel", "cpu", clarabel_ms),
            Stage("residual_backward_and_warp_commit", "gpu", tail_ms),
            Stage("sharpa_projection_mujoco_and_dual_host_wall", "cpu", owner_hand_ms),
        ),
        "conservative_full_dual_proxy_device_charge": (
            Stage("warp_query1_projection_and_qp_preprocess", "gpu", front_ms),
            Stage("fresh_cpu_clarabel", "cpu", clarabel_ms),
            Stage("residual_backward_and_warp_commit", "gpu", tail_ms),
            Stage("sharpa_projection_and_mujoco", "cpu", hand_without_dual_ms),
            Stage("dual_update_proxy", "gpu", dual_proxy_ms),
        ),
    }


def observed_p16_samples_per_second_per_gpu(
    report: Mapping[str, Any],
) -> float:
    throughput = float(report["throughput_inputs_per_second"]["candidate"])
    gpu_count = len(report["execution_profile"]["gpus"])
    if gpu_count <= 0:
        raise ModelError("p16 report contains no GPUs")
    return throughput / gpu_count


def h100_p15_reference(report: Mapping[str, Any]) -> dict[str, float]:
    baseline = report["baseline"]
    utilization = float(baseline["allocated_cpu_utilization_fraction"])
    if not 0 < utilization <= 1:
        raise ModelError("invalid H100 p15 CPU utilization fraction")
    return {
        "samples_per_second": float(baseline["throughput_inputs_per_second"]),
        "allocated_cpu_utilization_fraction": utilization,
        # If scheduling changes no CPU work, conservation of CPU-seconds gives
        # this hard wall-speed ceiling independently of GPU idle time.
        "unchanged_cpu_work_speedup_ceiling": 1.0 / utilization,
        "gpu_utilization_mean_percent": float(
            baseline["gpu"]["gpu_util_percent"]["mean"]
        ),
    }


def resource_bound_samples_per_second(
    stages: Sequence[Stage],
    *,
    step_count: int,
    cpu_workers: int,
    gpu_slots: int,
) -> float:
    gpu_ms = sum(stage.duration_ms for stage in stages if stage.resource == "gpu")
    cpu_ms = sum(stage.duration_ms for stage in stages if stage.resource == "cpu")
    step_rate = min(
        gpu_slots * 1000.0 / gpu_ms,
        cpu_workers * 1000.0 / cpu_ms,
    )
    return step_rate / step_count


def amdahl_epoch_hours(
    stage_hours: Mapping[str, float], grasp_speedup: float
) -> tuple[float, float]:
    if grasp_speedup <= 0:
        raise ModelError("grasp_speedup must be positive")
    original = sum(float(value) for value in stage_hours.values())
    candidate = original - float(stage_hours["grasp"]) + (
        float(stage_hours["grasp"]) / grasp_speedup
    )
    return candidate, original / candidate


def audit(
    *,
    breakdown_path: Path = DEFAULT_BREAKDOWN,
    p16_path: Path = DEFAULT_P16,
    h100_p15_path: Path = DEFAULT_H100_P15,
    lane_counts: Sequence[int] = (1, 2, 4, 8, 16, 32),
    step_count: int = 100,
    cpu_workers: int = 15,
    gpu_slots: int = 1,
) -> dict[str, Any]:
    breakdown = load_json(breakdown_path)
    p16 = load_json(p16_path)
    h100_p15 = load_json(h100_p15_path)
    rtx8000_p16_rate = observed_p16_samples_per_second_per_gpu(p16)
    h100_p15_values = h100_p15_reference(h100_p15)
    same_nc_h100_width8_rate = (
        float(breakdown["scope"]["width"])
        / float(breakdown["production_r1_reference"]["wall_median_seconds"])
    )
    envelopes = extract_stage_envelopes(breakdown)
    output: dict[str, Any] = {
        "schema": 1,
        "scope": "CPU-only static/discrete-event upper-bound; no CUDA or Slurm",
        "sources": {
            "breakdown": str(breakdown_path.resolve()),
            "p16_exact": str(p16_path.resolve()),
            "h100_p15_official_mix": str(h100_p15_path.resolve()),
        },
        "observed_references": {
            "h100_nc16_width8_same_nc_as_stage_envelope": {
                "samples_per_second": same_nc_h100_width8_rate,
                "warning": "same NC/device, but only width 8",
            },
            "h100_p15_official_nc_mix": h100_p15_values,
            "rtx8000_p16_official_nc_mix_cross_hardware_only": {
                "samples_per_second_per_gpu": rtx8000_p16_rate,
                "warning": "never compare H100 phase times to this as a scheduling speedup",
            },
        },
        "cpu_workers_per_gpu": cpu_workers,
        "gpu_slots": gpu_slots,
        "step_count": step_count,
        "envelopes": {},
    }
    for name, stages in envelopes.items():
        rows = []
        for lane_count in lane_counts:
            simulation = simulate(
                stages,
                lane_count=lane_count,
                step_count=step_count,
                cpu_workers=cpu_workers,
                gpu_slots=gpu_slots,
            )
            rows.append(
                {
                    "lanes": lane_count,
                    "makespan_ms": simulation.makespan_ms,
                    "samples_per_second": simulation.samples_per_second,
                    "speedup_vs_same_nc_h100_width8": (
                        simulation.samples_per_second / same_nc_h100_width8_rate
                    ),
                }
            )
        serial_ms = sum(stage.duration_ms for stage in stages)
        resource_bound = resource_bound_samples_per_second(
            stages,
            step_count=step_count,
            cpu_workers=cpu_workers,
            gpu_slots=gpu_slots,
        )
        output["envelopes"][name] = {
            "stages": [
                {
                    "name": stage.name,
                    "resource": stage.resource,
                    "duration_ms_per_lane_step": stage.duration_ms,
                }
                for stage in stages
            ],
            "single_lane_serial_ms_per_step": serial_ms,
            "single_lane_serial_samples_per_second": 1000.0
            / (serial_ms * step_count),
            "asymptotic_resource_bound_samples_per_second": resource_bound,
            "asymptotic_speedup_vs_same_nc_h100_width8": (
                resource_bound / same_nc_h100_width8_rate
            ),
            "queue_depth_sweep": rows,
        }
    return output


def _parse_ints(value: str) -> tuple[int, ...]:
    result = tuple(int(item) for item in value.split(",") if item.strip())
    if not result or any(item <= 0 for item in result):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--breakdown", type=Path, default=DEFAULT_BREAKDOWN)
    parser.add_argument("--p16", type=Path, default=DEFAULT_P16)
    parser.add_argument("--h100-p15", type=Path, default=DEFAULT_H100_P15)
    parser.add_argument("--lanes", type=_parse_ints, default=(1, 2, 4, 8, 16, 32))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--cpu-workers", type=int, default=15)
    parser.add_argument("--gpu-slots", type=int, default=1)
    args = parser.parse_args()
    result = audit(
        breakdown_path=args.breakdown,
        p16_path=args.p16,
        h100_p15_path=args.h100_p15,
        lane_counts=args.lanes,
        step_count=args.steps,
        cpu_workers=args.cpu_workers,
        gpu_slots=args.gpu_slots,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
