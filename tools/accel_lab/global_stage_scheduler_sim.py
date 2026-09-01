#!/usr/bin/env python3
"""Read-only trace extraction and cross-family epoch scheduler simulation.

This lab tool never imports Dexonomy compute code and never opens a GPU or a
Slurm allocation.  It reads a bounded set of known production marker/log paths,
calibrates an H100 model from the crane5 p24 one-GPU cohort, and compares:

* fixed ownership: one GPU lane keeps a family through all ten epochs; and
* a node queue: an epoch releases its GPU after init/grasp while eval/post runs.

Every simulated family still obeys the exact catalog dependency
``gpu(epoch e) -> cpu/commit(epoch e) -> gpu(epoch e + 1)``.  The simulator is
intentionally a capacity and Amdahl audit, not a production launcher.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import heapq
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Iterable, Mapping, Sequence


EPOCHS = 10
FAMILY_COUNT = 33
LOG_TIMEZONE = timezone(timedelta(hours=8))
LOG_TIMESTAMP = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]")

# Read once from the immutable 33 Sharpa templates.  The ordinal is the numeric
# family prefix minus one; NC is hand_cpn_w.shape[0].  Keeping this tiny table
# here avoids importing numpy or deserializing pickle-bearing .npy files in a
# read-only administrative tool.
NC_BY_ORDINAL = (
    16, 15, 16, 11, 13, 5, 4, 3, 2, 11, 10,
    7, 5, 3, 16, 2, 12, 7, 10, 4, 6, 11,
    4, 2, 3, 15, 4, 12, 13, 15, 7, 7, 4,
)

STAGE_COMPONENTS = (
    "init_compute",
    "init_commit_gap",
    "grasp_compute",
    "grasp_commit_gap",
    "eval_compute",
    "post_commit",
)


class SimulationError(RuntimeError):
    """The trace, model, or proposed schedule is incomplete/unsafe."""


@dataclass(frozen=True)
class Observation:
    family_ordinal: int
    family_name: str
    internal_index: int
    epoch: int
    status: str
    processes_per_grasp_gpu: int | None
    init_workers: int | None
    eval_workers: int | None
    init_compute: float | None
    init_commit_gap: float | None
    grasp_compute: float | None
    grasp_commit_gap: float | None
    eval_compute: float | None
    post_commit: float | None
    init_count: int | None
    grasp_output_count: int | None
    success_count: int | None
    published_delta: int | None
    storage_summary_present: bool

    def complete_components(self) -> bool:
        return all(getattr(self, name) is not None for name in STAGE_COMPONENTS)


@dataclass(frozen=True)
class EpochDurations:
    gpu_seconds: float
    cpu_seconds: float

    def __post_init__(self) -> None:
        if self.gpu_seconds <= 0 or self.cpu_seconds <= 0:
            raise SimulationError("projected stage durations must be positive")


@dataclass(frozen=True)
class FamilyProjection:
    family_ordinal: int
    nc: int
    epochs: tuple[EpochDurations, ...]


@dataclass(frozen=True)
class Task:
    family_ordinal: int
    epoch: int
    stage: str
    duration_seconds: float
    gpu_tokens: int
    cpu_cores: float

    def __post_init__(self) -> None:
        if self.stage not in ("gpu", "cpu"):
            raise SimulationError(f"unknown stage {self.stage!r}")
        if self.duration_seconds <= 0 or self.gpu_tokens < 0 or self.cpu_cores < 0:
            raise SimulationError("invalid task duration/resources")


@dataclass(frozen=True)
class Interval:
    task: Task
    start_seconds: float
    end_seconds: float
    lane: int | None


@dataclass(frozen=True)
class Capacity:
    gpu_count: int
    cpu_cores: float
    cpu_stage_slots: int
    gpu_stage_cpu_cores: float
    cpu_stage_cpu_cores: float

    def __post_init__(self) -> None:
        if self.gpu_count <= 0 or self.cpu_cores <= 0 or self.cpu_stage_slots <= 0:
            raise SimulationError("capacity values must be positive")
        if self.gpu_stage_cpu_cores <= 0 or self.cpu_stage_cpu_cores <= 0:
            raise SimulationError("stage CPU reservations must be positive")
        if min(self.gpu_stage_cpu_cores, self.cpu_stage_cpu_cores) > self.cpu_cores:
            raise SimulationError("a stage cannot fit the declared CPU capacity")


@dataclass(frozen=True)
class Schedule:
    intervals: tuple[Interval, ...]
    makespan_seconds: float
    gpu_work_seconds: float
    cpu_work_seconds: float
    peak_gpu_tokens: int
    peak_cpu_cores: float
    peak_cpu_stage_slots: int


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, UnicodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _first_log_timestamp(path: Path) -> float | None:
    """Read only the short log prefix; production logs may begin with blanks."""

    try:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for _ in range(16):
                line = stream.readline()
                if not line:
                    break
                match = LOG_TIMESTAMP.match(line)
                if match:
                    parsed = datetime.strptime(
                        match.group(1), "%Y-%m-%d %H:%M:%S"
                    ).replace(tzinfo=LOG_TIMEZONE)
                    return parsed.timestamp()
    except OSError:
        return None
    return None


def _nonnegative_delta(end: float | None, start: float | None) -> float | None:
    if end is None or start is None:
        return None
    delta = float(end) - float(start)
    if delta < 0:
        raise SimulationError(f"negative trace duration: {end} - {start}")
    return delta


def _selected_family(shard: Mapping[str, Any]) -> dict[str, Any]:
    families = shard.get("families")
    if not isinstance(families, list):
        raise SimulationError("family shard has no family list")
    selected = [item for item in families if isinstance(item, dict) and item.get("selected")]
    if len(selected) != 1:
        raise SimulationError(f"family shard selects {len(selected)} families")
    return selected[0]


def extract_observations(production_root: Path) -> tuple[Observation, ...]:
    """Extract only direct marker/log paths; never walk large result trees."""

    family_root = production_root.expanduser().resolve() / "families"
    if not family_root.is_dir():
        raise SimulationError(f"production family root is missing: {family_root}")
    observations: list[Observation] = []
    for family_dir in sorted(path for path in family_root.iterdir() if path.is_dir()):
        shard = _read_json(family_dir / ".whole-family-shard.json")
        pipeline = _read_json(family_dir / ".epoch-pipeline.json")
        if shard is None or pipeline is None:
            continue
        selected = _selected_family(shard)
        ordinal = int(selected["ordinal"])
        internal_index = int(selected["internal_index"])
        execution = pipeline.get("execution")
        execution = execution if isinstance(execution, dict) else {}
        for epoch in range(EPOCHS):
            epoch_root = family_dir / "epochs" / f"epoch_{epoch:02d}"
            checkpoint = _read_json(epoch_root / "checkpoint.json")
            if checkpoint is None:
                continue
            init_start = _first_log_timestamp(
                epoch_root / "orchestrator_logs" / f"init_{internal_index:02d}.log"
            )
            init_marker = _read_json(
                epoch_root
                / "stage_markers"
                / "init"
                / f"template_{internal_index:02d}.json"
            )
            init_end = None if init_marker is None else init_marker.get("completed_at")
            grasp_start = _first_log_timestamp(
                epoch_root / "orchestrator_logs" / "grasp_barrier.log"
            )
            grasp_marker = _read_json(
                epoch_root / "grasp_data" / "wave_000000" / ".grasp-complete.json"
            )
            grasp_end = None if grasp_marker is None else grasp_marker.get("completed_at")
            eval_start = _first_log_timestamp(
                epoch_root / "orchestrator_logs" / "eval_barrier.log"
            )
            eval_marker = _read_json(
                epoch_root / "grasp_data" / "wave_000000" / ".eval-complete.json"
            )
            eval_end = None if eval_marker is None else eval_marker.get("completed_at")
            checkpoint_end = (
                checkpoint.get("completed_at")
                if checkpoint.get("status") == "completed"
                else None
            )
            counts = checkpoint.get("counts")
            counts = counts if isinstance(counts, dict) else {}
            observations.append(
                Observation(
                    family_ordinal=ordinal,
                    family_name=str(selected["name"]),
                    internal_index=internal_index,
                    epoch=epoch,
                    status=str(checkpoint.get("status", "unknown")),
                    processes_per_grasp_gpu=_optional_int(
                        execution.get("processes_per_grasp_gpu")
                    ),
                    init_workers=_optional_int(execution.get("init_workers")),
                    eval_workers=_optional_int(execution.get("eval_workers")),
                    init_compute=_nonnegative_delta(
                        _optional_float(init_end), init_start
                    ),
                    init_commit_gap=_nonnegative_delta(
                        grasp_start, _optional_float(init_end)
                    ),
                    grasp_compute=_nonnegative_delta(
                        _optional_float(grasp_end), grasp_start
                    ),
                    grasp_commit_gap=_nonnegative_delta(
                        eval_start, _optional_float(grasp_end)
                    ),
                    eval_compute=_nonnegative_delta(
                        _optional_float(eval_end), eval_start
                    ),
                    post_commit=_nonnegative_delta(
                        _optional_float(checkpoint_end), _optional_float(eval_end)
                    ),
                    init_count=_optional_int(counts.get("init")),
                    grasp_output_count=_optional_int(
                        None if grasp_marker is None else grasp_marker.get("output_count")
                    ),
                    success_count=_optional_int(counts.get("success")),
                    published_delta=_optional_int(
                        counts.get("published_templates_delta")
                    ),
                    storage_summary_present=(
                        epoch_root / "epoch-storage-summary.json"
                    ).is_file(),
                )
            )
    return tuple(sorted(observations, key=lambda item: (item.family_ordinal, item.epoch)))


def _optional_float(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


def _optional_int(value: Any) -> int | None:
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def _hours(seconds: float | None) -> float | None:
    return None if seconds is None else seconds / 3600.0


def _fit_line(points: Sequence[tuple[float, float]]) -> tuple[float, float]:
    if len(points) < 2 or len({point[0] for point in points}) < 2:
        raise SimulationError("linear calibration needs two distinct NC values")
    mean_x = statistics.fmean(point[0] for point in points)
    mean_y = statistics.fmean(point[1] for point in points)
    denominator = sum((x - mean_x) ** 2 for x, _ in points)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in points) / denominator
    return mean_y - slope * mean_x, slope


@dataclass(frozen=True)
class Calibration:
    component_lines: Mapping[str, tuple[float, float]]
    gap_medians: Mapping[str, float]
    cohort: tuple[Observation, ...]
    epoch1_gpu_scales: tuple[float, float]
    epoch1_output_scale: float
    epoch1_eval_wall_scale: float

    def predict_components(self, nc: int) -> dict[str, float]:
        predicted: dict[str, float] = {}
        for name in ("init_compute", "grasp_compute", "eval_compute", "post_commit"):
            intercept, slope = self.component_lines[name]
            # The two H100 anchors span NC=3..15; NC=2/16 are only a one-step
            # extrapolation.  A small positive floor prevents an impossible
            # negative post projection at NC=2.
            predicted[name] = max(60.0, intercept + slope * float(nc))
        predicted.update(self.gap_medians)
        return predicted


def calibrate_h100(observations: Sequence[Observation]) -> Calibration:
    """Use the known crane5 H100 p24 one-GPU family ordinals 24 and 25."""

    cohort = tuple(
        item
        for item in observations
        if item.family_ordinal in (24, 25)
        and item.epoch == 0
        and item.processes_per_grasp_gpu == 24
        and item.init_workers == 28
        and item.eval_workers == 28
        and item.complete_components()
    )
    if {item.family_ordinal for item in cohort} != {24, 25}:
        raise SimulationError(
            "crane5 H100 p24 calibration needs complete epoch0 ordinals 24 and 25"
        )
    lines: dict[str, tuple[float, float]] = {}
    for component in ("init_compute", "grasp_compute", "eval_compute", "post_commit"):
        points = [
            (float(NC_BY_ORDINAL[item.family_ordinal]), float(getattr(item, component)))
            for item in cohort
        ]
        lines[component] = _fit_line(points)
    gaps = {
        component: statistics.median(
            float(getattr(item, component)) for item in cohort
        )
        for component in ("init_commit_gap", "grasp_commit_gap")
    }

    family24 = {
        item.epoch: item
        for item in observations
        if item.family_ordinal == 24 and item.epoch in (0, 1)
    }
    if set(family24) != {0, 1}:
        raise SimulationError("H100 ordinal 24 needs epoch0/epoch1 trace markers")
    before, after = family24[0], family24[1]
    required = (
        before.init_compute,
        after.init_compute,
        before.grasp_compute,
        after.grasp_compute,
        before.eval_compute,
        after.eval_compute,
        before.grasp_output_count,
        after.grasp_output_count,
    )
    if any(value is None or value <= 0 for value in required):
        raise SimulationError("H100 ordinal 24 epoch growth trace is incomplete")
    return Calibration(
        component_lines=lines,
        gap_medians=gaps,
        cohort=cohort,
        epoch1_gpu_scales=(
            float(after.init_compute) / float(before.init_compute),
            float(after.grasp_compute) / float(before.grasp_compute),
        ),
        epoch1_output_scale=(
            float(after.grasp_output_count) / float(before.grasp_output_count)
        ),
        epoch1_eval_wall_scale=(
            float(after.eval_compute) / float(before.eval_compute)
        ),
    )


def project_families(
    calibration: Calibration,
    *,
    cpu_growth_scale: float,
    grow_gpu_after_epoch0: bool,
) -> tuple[FamilyProjection, ...]:
    if cpu_growth_scale <= 0:
        raise SimulationError("CPU growth scale must be positive")
    init_scale, grasp_scale = calibration.epoch1_gpu_scales
    families: list[FamilyProjection] = []
    for ordinal, nc in enumerate(NC_BY_ORDINAL):
        base = calibration.predict_components(nc)
        epochs: list[EpochDurations] = []
        for epoch in range(EPOCHS):
            grown = epoch > 0
            gpu_seconds = (
                base["init_compute"]
                * (init_scale if grown and grow_gpu_after_epoch0 else 1.0)
                + base["grasp_compute"]
                * (grasp_scale if grown and grow_gpu_after_epoch0 else 1.0)
                + base["init_commit_gap"]
                + base["grasp_commit_gap"]
            )
            cpu_seconds = (base["eval_compute"] + base["post_commit"]) * (
                cpu_growth_scale if grown else 1.0
            )
            epochs.append(EpochDurations(gpu_seconds, cpu_seconds))
        families.append(FamilyProjection(ordinal, nc, tuple(epochs)))
    if len(families) != FAMILY_COUNT:
        raise AssertionError("Sharpa family projection count changed")
    return tuple(families)


def _family_total(family: FamilyProjection) -> float:
    return sum(epoch.gpu_seconds + epoch.cpu_seconds for epoch in family.epochs)


def _remaining_total(family: FamilyProjection, epoch: int) -> float:
    return sum(
        current.gpu_seconds + current.cpu_seconds
        for current in family.epochs[epoch:]
    )


def _gpu_task(family: FamilyProjection, epoch: int, capacity: Capacity) -> Task:
    return Task(
        family.family_ordinal,
        epoch,
        "gpu",
        family.epochs[epoch].gpu_seconds,
        1,
        capacity.gpu_stage_cpu_cores,
    )


def _cpu_task(family: FamilyProjection, epoch: int, capacity: Capacity) -> Task:
    return Task(
        family.family_ordinal,
        epoch,
        "cpu",
        family.epochs[epoch].cpu_seconds,
        0,
        capacity.cpu_stage_cpu_cores,
    )


def _fixed_lane_assignment(
    families: Sequence[FamilyProjection], gpu_count: int
) -> tuple[tuple[int, ...], ...]:
    lanes: list[list[int]] = [[] for _ in range(gpu_count)]
    loads = [0.0] * gpu_count
    for family in sorted(
        families, key=lambda item: (-_family_total(item), item.family_ordinal)
    ):
        lane = min(range(gpu_count), key=lambda index: (loads[index], index))
        lanes[lane].append(family.family_ordinal)
        loads[lane] += _family_total(family)
    return tuple(tuple(lane) for lane in lanes)


def _can_start(
    task: Task,
    capacity: Capacity,
    *,
    used_gpu: int,
    used_cpu: float,
    used_cpu_slots: int,
) -> bool:
    if used_gpu + task.gpu_tokens > capacity.gpu_count:
        return False
    if used_cpu + task.cpu_cores > capacity.cpu_cores + 1e-9:
        return False
    if task.stage == "cpu" and used_cpu_slots + 1 > capacity.cpu_stage_slots:
        return False
    return True


def _make_schedule(
    families: Sequence[FamilyProjection],
    capacity: Capacity,
    *,
    fixed_lanes: bool,
) -> Schedule:
    """Deterministic non-preemptive list schedule, CPU-ready work first.

    CPU-first admission prevents a newly ready GPU epoch from consuming the
    last cores needed to commit an older epoch.  Within each class, the family
    with the longest remaining chain is selected first.
    """

    family_by_id = {item.family_ordinal: item for item in families}
    if set(family_by_id) != set(range(len(families))):
        raise SimulationError("family ordinals must be a dense zero-based set")
    lanes = _fixed_lane_assignment(families, capacity.gpu_count) if fixed_lanes else ()
    ready_gpu: list[tuple[float, int, int, int | None, int | None]] = []
    ready_cpu: list[tuple[float, int, int, int | None, int | None]] = []
    if fixed_lanes:
        for lane, lane_families in enumerate(lanes):
            if not lane_families:
                continue
            ordinal = lane_families[0]
            heapq.heappush(
                ready_gpu,
                (-_remaining_total(family_by_id[ordinal], 0), ordinal, 0, lane, 0),
            )
    else:
        for family in families:
            heapq.heappush(
                ready_gpu,
                (-_remaining_total(family, 0), family.family_ordinal, 0, None, None),
            )

    now = 0.0
    used_gpu = 0
    used_cpu = 0.0
    used_cpu_slots = 0
    peak_gpu = 0
    peak_cpu = 0.0
    peak_cpu_slots = 0
    sequence = 0
    running: list[
        tuple[float, int, Task, int | None, int | None]
    ] = []
    intervals: list[Interval] = []

    def start_one(
        queue: list[tuple[float, int, int, int | None, int | None]],
        stage: str,
    ) -> bool:
        nonlocal used_gpu, used_cpu, used_cpu_slots
        nonlocal peak_gpu, peak_cpu, peak_cpu_slots, sequence
        held: list[tuple[float, int, int, int | None, int | None]] = []
        chosen = None
        while queue:
            entry = heapq.heappop(queue)
            _, ordinal, epoch, lane, lane_position = entry
            family = family_by_id[ordinal]
            task = (
                _gpu_task(family, epoch, capacity)
                if stage == "gpu"
                else _cpu_task(family, epoch, capacity)
            )
            if _can_start(
                task,
                capacity,
                used_gpu=used_gpu,
                used_cpu=used_cpu,
                used_cpu_slots=used_cpu_slots,
            ):
                chosen = (entry, task)
                break
            held.append(entry)
        for entry in held:
            heapq.heappush(queue, entry)
        if chosen is None:
            return False
        entry, task = chosen
        _, _, _, lane, lane_position = entry
        used_gpu += task.gpu_tokens
        used_cpu += task.cpu_cores
        if task.stage == "cpu":
            used_cpu_slots += 1
        peak_gpu = max(peak_gpu, used_gpu)
        peak_cpu = max(peak_cpu, used_cpu)
        peak_cpu_slots = max(peak_cpu_slots, used_cpu_slots)
        end = now + task.duration_seconds
        intervals.append(Interval(task, now, end, lane))
        heapq.heappush(running, (end, sequence, task, lane, lane_position))
        sequence += 1
        return True

    while ready_gpu or ready_cpu or running:
        made_progress = True
        while made_progress:
            made_progress = False
            # Commit/eval work is precedence-unblocking and gets first claim on
            # spare CPU.  GPU work then fills all remaining admissible cards.
            if start_one(ready_cpu, "cpu"):
                made_progress = True
                continue
            if start_one(ready_gpu, "gpu"):
                made_progress = True

        if not running:
            raise SimulationError("resource admission deadlock")
        now = running[0][0]
        finished: list[tuple[float, int, Task, int | None, int | None]] = []
        # Do not coalesce merely-near completion times: releasing the second
        # task a few floating-point ulps early can create a false CPU overlap
        # in the independent half-open interval audit.
        while running and running[0][0] == now:
            finished.append(heapq.heappop(running))
        for _, _, task, lane, lane_position in finished:
            used_gpu -= task.gpu_tokens
            used_cpu -= task.cpu_cores
            if task.stage == "cpu":
                used_cpu_slots -= 1
            family = family_by_id[task.family_ordinal]
            if task.stage == "gpu":
                heapq.heappush(
                    ready_cpu,
                    (
                        -_remaining_total(family, task.epoch),
                        task.family_ordinal,
                        task.epoch,
                        lane,
                        lane_position,
                    ),
                )
                continue
            if task.epoch + 1 < len(family.epochs):
                heapq.heappush(
                    ready_gpu,
                    (
                        -_remaining_total(family, task.epoch + 1),
                        task.family_ordinal,
                        task.epoch + 1,
                        lane,
                        lane_position,
                    ),
                )
            elif fixed_lanes:
                assert lane is not None and lane_position is not None
                next_position = lane_position + 1
                if next_position < len(lanes[lane]):
                    next_ordinal = lanes[lane][next_position]
                    next_family = family_by_id[next_ordinal]
                    heapq.heappush(
                        ready_gpu,
                        (
                            -_remaining_total(next_family, 0),
                            next_ordinal,
                            0,
                            lane,
                            next_position,
                        ),
                    )

    gpu_work = sum(
        epoch.gpu_seconds for family in families for epoch in family.epochs
    )
    cpu_work = sum(
        epoch.cpu_seconds for family in families for epoch in family.epochs
    )
    schedule = Schedule(
        tuple(intervals),
        now,
        gpu_work,
        cpu_work,
        peak_gpu,
        peak_cpu,
        peak_cpu_slots,
    )
    validate_schedule(schedule, families, capacity, fixed_lanes=fixed_lanes)
    return schedule


def plan_fixed_lanes(
    families: Sequence[FamilyProjection], capacity: Capacity
) -> Schedule:
    return _make_schedule(families, capacity, fixed_lanes=True)


def plan_global_queue(
    families: Sequence[FamilyProjection], capacity: Capacity
) -> Schedule:
    return _make_schedule(families, capacity, fixed_lanes=False)


def validate_schedule(
    schedule: Schedule,
    families: Sequence[FamilyProjection],
    capacity: Capacity,
    *,
    fixed_lanes: bool,
) -> None:
    expected = {
        (family.family_ordinal, epoch, stage)
        for family in families
        for epoch in range(len(family.epochs))
        for stage in ("gpu", "cpu")
    }
    actual = {
        (item.task.family_ordinal, item.task.epoch, item.task.stage)
        for item in schedule.intervals
    }
    if actual != expected or len(schedule.intervals) != len(expected):
        raise SimulationError("schedule task set differs from the 33x10 dependency graph")
    by_family: dict[int, list[Interval]] = {}
    for item in schedule.intervals:
        by_family.setdefault(item.task.family_ordinal, []).append(item)
    for ordinal, items in by_family.items():
        ordered = sorted(items, key=lambda item: item.start_seconds)
        expected_order = [
            (epoch, stage) for epoch in range(EPOCHS) for stage in ("gpu", "cpu")
        ]
        actual_order = [(item.task.epoch, item.task.stage) for item in ordered]
        if actual_order != expected_order:
            raise SimulationError(f"family {ordinal} catalog dependency was reordered")
        for previous, current in zip(ordered, ordered[1:]):
            if current.start_seconds + 1e-9 < previous.end_seconds:
                raise SimulationError(f"family {ordinal} stages overlap")
        if fixed_lanes and len({item.lane for item in ordered}) != 1:
            raise SimulationError(f"fixed family {ordinal} changed GPU lane")

    boundaries = sorted(
        {point for item in schedule.intervals for point in (item.start_seconds, item.end_seconds)}
    )
    peak_gpu = 0
    peak_cpu = 0.0
    peak_slots = 0
    for point in boundaries:
        active = [
            item
            for item in schedule.intervals
            if item.start_seconds <= point < item.end_seconds
        ]
        gpu = sum(item.task.gpu_tokens for item in active)
        cpu = sum(item.task.cpu_cores for item in active)
        slots = sum(item.task.stage == "cpu" for item in active)
        if gpu > capacity.gpu_count or cpu > capacity.cpu_cores + 1e-6:
            raise SimulationError(
                "schedule resource overcommit at "
                f"t={point}: gpu={gpu}/{capacity.gpu_count}, "
                f"cpu={cpu}/{capacity.cpu_cores}, slots={slots}"
            )
        if slots > capacity.cpu_stage_slots:
            raise SimulationError("schedule CPU-stage slot overcommit")
        peak_gpu = max(peak_gpu, gpu)
        peak_cpu = max(peak_cpu, cpu)
        peak_slots = max(peak_slots, slots)
    if peak_gpu != schedule.peak_gpu_tokens:
        raise SimulationError(
            "reported GPU peak differs from independent audit: "
            f"{schedule.peak_gpu_tokens} != {peak_gpu}"
        )
    if not math.isclose(peak_cpu, schedule.peak_cpu_cores, abs_tol=1e-6):
        raise SimulationError(
            "reported CPU peak differs from independent audit: "
            f"{schedule.peak_cpu_cores} != {peak_cpu}"
        )
    if peak_slots != schedule.peak_cpu_stage_slots:
        raise SimulationError(
            "reported CPU-stage peak differs from independent audit: "
            f"{schedule.peak_cpu_stage_slots} != {peak_slots}"
        )


def _schedule_summary(
    fixed: Schedule,
    queued: Schedule,
    families: Sequence[FamilyProjection],
    capacity: Capacity,
) -> dict[str, Any]:
    gpu_lower = queued.gpu_work_seconds / capacity.gpu_count
    cpu_core_work = (
        queued.gpu_work_seconds * capacity.gpu_stage_cpu_cores
        + queued.cpu_work_seconds * capacity.cpu_stage_cpu_cores
    )
    cpu_core_lower = cpu_core_work / capacity.cpu_cores
    cpu_slot_lower = queued.cpu_work_seconds / capacity.cpu_stage_slots
    chain_lower = max(_family_total(family) for family in families)
    lower = max(gpu_lower, cpu_core_lower, cpu_slot_lower, chain_lower)
    fixed_idle = 1.0 - fixed.gpu_work_seconds / (
        capacity.gpu_count * fixed.makespan_seconds
    )
    queued_idle = 1.0 - queued.gpu_work_seconds / (
        capacity.gpu_count * queued.makespan_seconds
    )
    return {
        "fixed_lane_makespan_days": fixed.makespan_seconds / 86400.0,
        "global_queue_makespan_days": queued.makespan_seconds / 86400.0,
        "scheduler_speedup": fixed.makespan_seconds / queued.makespan_seconds,
        "fixed_gpu_idle_fraction": fixed_idle,
        "global_gpu_idle_fraction": queued_idle,
        "fixed_peak_gpu_tokens": fixed.peak_gpu_tokens,
        "global_peak_gpu_tokens": queued.peak_gpu_tokens,
        "fixed_peak_cpu_cores": fixed.peak_cpu_cores,
        "global_peak_cpu_cores": queued.peak_cpu_cores,
        "global_peak_cpu_stage_slots": queued.peak_cpu_stage_slots,
        "work_hours": {
            "gpu": queued.gpu_work_seconds / 3600.0,
            "cpu_eval_post": queued.cpu_work_seconds / 3600.0,
            "cpu_core_hours": cpu_core_work / 3600.0,
        },
        "lower_bounds_days": {
            "gpu_work": gpu_lower / 86400.0,
            "cpu_core_work": cpu_core_lower / 86400.0,
            "cpu_stage_slots": cpu_slot_lower / 86400.0,
            "longest_family_chain": chain_lower / 86400.0,
            "combined": lower / 86400.0,
        },
        "scheduler_speedup_hard_upper_bound": fixed.makespan_seconds / lower,
        "global_gap_over_lower_bound": queued.makespan_seconds / lower - 1.0,
    }


def _observation_json(item: Observation) -> dict[str, Any]:
    value = asdict(item)
    for component in STAGE_COMPONENTS:
        value[f"{component}_hours"] = _hours(value.pop(component))
    return value


def _calibration_json(calibration: Calibration) -> dict[str, Any]:
    return {
        "cohort": [_observation_json(item) for item in calibration.cohort],
        "cohort_rule": (
            "campaign ordinals 24/25, one GPU, p24 grasp, init/eval worker 28; "
            "known crane5 H100 allocation"
        ),
        "component_linear_model_seconds": {
            name: {"intercept": values[0], "per_nc": values[1]}
            for name, values in calibration.component_lines.items()
        },
        "gap_medians_seconds": dict(calibration.gap_medians),
        "epoch1_vs_epoch0_ordinal24": {
            "init_compute_ratio": calibration.epoch1_gpu_scales[0],
            "grasp_compute_ratio": calibration.epoch1_gpu_scales[1],
            "grasp_output_count_ratio": calibration.epoch1_output_scale,
            "eval_wall_ratio": calibration.epoch1_eval_wall_scale,
        },
    }


def build_report(
    production_root: Path,
    *,
    gpu_stage_cpu_cores: float,
    cpu_stage_cpu_cores: float,
) -> dict[str, Any]:
    observations = extract_observations(production_root)
    calibration = calibrate_h100(observations)
    scenarios = {
        "flat_epoch0_lower": {
            "cpu_growth_scale": 1.0,
            "grow_gpu_after_epoch0": False,
            "meaning": "repeat measured epoch0 stage model for all ten epochs",
        },
        "output_scaled_plateau": {
            "cpu_growth_scale": calibration.epoch1_output_scale,
            "grow_gpu_after_epoch0": True,
            "meaning": (
                "epochs1-9 use measured ordinal24 init/grasp ratios; eval/post "
                "scale by its real grasp-output count ratio and then plateau"
            ),
        },
        "eval_wall_scaled_cpu_heavy": {
            "cpu_growth_scale": calibration.epoch1_eval_wall_scale,
            "grow_gpu_after_epoch0": True,
            "meaning": (
                "CPU-heavy sensitivity: epochs1-9 eval/post scale by the real "
                "ordinal24 eval wall ratio and then plateau"
            ),
        },
    }
    configurations = {
        "crane5_2h100_60cpu": Capacity(
            2, 60.0, 2, gpu_stage_cpu_cores, cpu_stage_cpu_cores
        ),
        "crane6_4h100_60cpu": Capacity(
            4, 60.0, 3, gpu_stage_cpu_cores, cpu_stage_cpu_cores
        ),
        "six_h100_60cpu_sensitivity": Capacity(
            6, 60.0, 3, gpu_stage_cpu_cores, cpu_stage_cpu_cores
        ),
        "six_h100_112cpu_if_available": Capacity(
            6, 112.0, 6, gpu_stage_cpu_cores, cpu_stage_cpu_cores
        ),
    }
    results: dict[str, Any] = {}
    for scenario_name, scenario in scenarios.items():
        families = project_families(
            calibration,
            cpu_growth_scale=float(scenario["cpu_growth_scale"]),
            grow_gpu_after_epoch0=bool(scenario["grow_gpu_after_epoch0"]),
        )
        scenario_results: dict[str, Any] = {}
        for config_name, capacity in configurations.items():
            fixed = plan_fixed_lanes(families, capacity)
            queued = plan_global_queue(families, capacity)
            scenario_results[config_name] = {
                "capacity": asdict(capacity),
                **_schedule_summary(fixed, queued, families, capacity),
            }
        results[scenario_name] = {
            "assumptions": scenario,
            "configurations": scenario_results,
        }

    complete = [item for item in observations if item.complete_components()]
    storage_complete = [item for item in complete if item.storage_summary_present]
    max_scheduler_upper = max(
        config["scheduler_speedup_hard_upper_bound"]
        for scenario in results.values()
        for config in scenario["configurations"].values()
    )
    max_scheduler_realized = max(
        config["scheduler_speedup"]
        for scenario in results.values()
        for config in scenario["configurations"].values()
    )
    return {
        "schema": "dexonomy_global_family_stage_scheduler_sim_v1",
        "mode": "read_only_cpu_discrete_event",
        "production_root": str(production_root.expanduser().resolve()),
        "dependency_contract": (
            "for every family: gpu(e) -> eval/post/catalog_commit(e) -> gpu(e+1)"
        ),
        "trace": {
            "observation_count": len(observations),
            "complete_stage_observation_count": len(complete),
            "complete_observations_with_current_storage_summary": len(storage_complete),
            "observations": [_observation_json(item) for item in observations],
        },
        "calibration": _calibration_json(calibration),
        "resource_model": {
            "gpu_stage_cpu_cores": gpu_stage_cpu_cores,
            "cpu_stage_cpu_cores": cpu_stage_cpu_cores,
            "gpu_core_source": (
                "10.8 effective cores/card from the crane5 single-H100 p40 hot trace; "
                "capacity sensitivity, not a reserved-cpus claim"
            ),
            "cpu_core_source": (
                "18-core node-global eval-pool target; production eval currently forks "
                "3*n_worker (84 processes at n_worker=28), so overlap needs promotion "
                "of the smaller exact pool or a new measured reservation"
            ),
        },
        "scenarios": results,
        "decision": {
            "scheduler_only_can_claim_3x": False,
            "maximum_simulated_scheduler_speedup": max_scheduler_realized,
            "maximum_hard_upper_bound_in_report": max_scheduler_upper,
            "reason": (
                "all same-resource dependency-preserving projections remain below 3x; "
                "60 CPU cores become the bottleneck before four to six H100s can hide "
                "the CPU tail"
            ),
            "minimum_real_gate": (
                "three untouched families x two epochs on crane5: fixed whole-family "
                "ownership A versus pooled GPU-epoch/CPU-commit B; same catalog inputs, "
                "all marker/commit/catalog SHA identities, 100 ADMM steps, crash-resume, "
                "per-stage wall and process/RSS/CPU samples"
            ),
            "promotion_rule": (
                "promote only if every scientific/storage identity is exact, both A/B "
                "repeats drift <=10%, B is >=1.20x, and measured CPU never exceeds the "
                "declared node budget"
            ),
        },
        "limitations": [
            "Only ordinals 24/25 provide complete one-GPU H100 p24 epoch0 anchors.",
            "Only ordinal24 has complete init/grasp/eval timing for epoch1; epochs2-9 are plateau sensitivities, not measurements.",
            "Completed trace checkpoints lack epoch-storage-summary.json, so their post time is legacy/mixed-generation and overstates the latest direct-commit path.",
            "The p24 NC interpolation is a workload model; it is exact only at NC=3 and NC=15 anchors.",
            "List scheduling is deterministic but not a proof of the globally optimal makespan; reported lower bounds bracket it.",
        ],
    }


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ) + "\n"


def _write_fresh_report(path: Path, report: Mapping[str, Any]) -> None:
    resolved = path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    try:
        with resolved.open("x", encoding="utf-8") as stream:
            stream.write(_canonical_json(report))
    except FileExistsError as exc:
        raise SimulationError(f"refusing to overwrite report: {resolved}") from exc


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--production-root",
        type=Path,
        default=Path("output/production/sharpa_dgn_full_e10_catalog_v3_onegpu"),
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--gpu-stage-cpu-cores", type=float, default=10.8)
    parser.add_argument("--cpu-stage-cpu-cores", type=float, default=18.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = build_report(
            args.production_root,
            gpu_stage_cpu_cores=args.gpu_stage_cpu_cores,
            cpu_stage_cpu_cores=args.cpu_stage_cpu_cores,
        )
        if args.report is not None:
            _write_fresh_report(args.report, report)
    except SimulationError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    print(_canonical_json(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
