#!/usr/bin/env python3
"""CPU-only exactness gate for a node-level family stage queue.

This is deliberately a lab simulator, not a production launcher.  It models
two independent families sharing node GPU/CPU tokens and proves three things:

* each family keeps the immutable ``init -> grasp -> eval -> publish`` order;
* eval admission charges the real ``3 * n_worker`` process count;
* changing only inter-family stage interleaving leaves every family output and
  checkpoint byte identical, including after a crash/retry window.

No Dexonomy operation, CUDA context, Slurm command, or production path is
opened by this module.  Durations are discrete-event inputs, so a multi-hour
production trace can be audited in milliseconds on a CPU login shell.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence


STAGE_ORDER = ("init", "grasp", "eval", "publish")
SCHEMA_VERSION = 1
SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[2]
SAFE_REPO_OUTPUT = REPO_ROOT / "output/optimization/crane5_accel_lab/node_stage_queue"


class GateError(RuntimeError):
    """The proposed schedule or fixture state is unsafe/ambiguous."""


class InjectedCrash(RuntimeError):
    """One-shot fixture crash used only by the recovery gate."""


@dataclass(frozen=True)
class StageSpec:
    name: str
    duration_seconds: float
    gpu_tokens: int
    cpu_tokens: int

    def __post_init__(self) -> None:
        if self.name not in STAGE_ORDER:
            raise GateError(f"unknown stage: {self.name!r}")
        if self.duration_seconds <= 0:
            raise GateError(f"stage duration must be positive: {self.name}")
        if self.gpu_tokens < 0 or self.cpu_tokens < 0:
            raise GateError(f"stage resources cannot be negative: {self.name}")


@dataclass(frozen=True)
class FamilySpec:
    family_id: str
    stages: tuple[StageSpec, ...]

    def __post_init__(self) -> None:
        names = tuple(stage.name for stage in self.stages)
        if names != STAGE_ORDER:
            raise GateError(
                f"{self.family_id} stage order is {names}, expected {STAGE_ORDER}"
            )


@dataclass(frozen=True)
class Capacity:
    gpu_tokens: int
    cpu_tokens: int

    def __post_init__(self) -> None:
        if self.gpu_tokens <= 0 or self.cpu_tokens <= 0:
            raise GateError("node GPU and CPU token capacities must be positive")


@dataclass(frozen=True)
class StageInterval:
    family_id: str
    stage_index: int
    stage: StageSpec
    start_seconds: float
    end_seconds: float

    def as_json(self) -> dict[str, Any]:
        return {
            "family_id": self.family_id,
            "stage": self.stage.name,
            "start_hours": self.start_seconds / 3600.0,
            "end_hours": self.end_seconds / 3600.0,
            "duration_hours": self.stage.duration_seconds / 3600.0,
            "gpu_tokens": self.stage.gpu_tokens,
            "cpu_tokens": self.stage.cpu_tokens,
        }


@dataclass(frozen=True)
class Schedule:
    intervals: tuple[StageInterval, ...]
    makespan_seconds: float
    max_gpu_tokens: int
    max_cpu_tokens: int


def eval_cpu_tokens(n_worker: int, *, debug_view: bool = False) -> int:
    """Mirror eval's direct and ``Pool(3 * n_worker)`` branches exactly."""

    if n_worker <= 0:
        raise GateError("eval n_worker must be positive")
    if n_worker == 1 or debug_view:
        return 1
    return 3 * n_worker


def make_family_specs(
    *,
    family_count: int,
    init_hours: float,
    grasp_hours: float,
    eval_hours: float,
    publish_hours: float,
    gpu_stage_cpu_tokens: int,
    eval_n_worker: int,
    publish_cpu_tokens: int,
) -> tuple[FamilySpec, ...]:
    if family_count <= 0:
        raise GateError("family_count must be positive")
    eval_cpus = eval_cpu_tokens(eval_n_worker)
    stage_specs = (
        StageSpec("init", init_hours * 3600.0, 1, gpu_stage_cpu_tokens),
        StageSpec("grasp", grasp_hours * 3600.0, 1, gpu_stage_cpu_tokens),
        StageSpec("eval", eval_hours * 3600.0, 0, eval_cpus),
        StageSpec("publish", publish_hours * 3600.0, 0, publish_cpu_tokens),
    )
    return tuple(
        FamilySpec(f"family_{index:02d}", stage_specs)
        for index in range(family_count)
    )


def _validate_requirements(families: Sequence[FamilySpec], capacity: Capacity) -> None:
    for family in families:
        for stage in family.stages:
            if stage.gpu_tokens > capacity.gpu_tokens:
                raise GateError(
                    f"{family.family_id}/{stage.name} requests {stage.gpu_tokens} GPU "
                    f"tokens, node has {capacity.gpu_tokens}"
                )
            if stage.cpu_tokens > capacity.cpu_tokens:
                raise GateError(
                    f"{family.family_id}/{stage.name} requests {stage.cpu_tokens} CPU "
                    f"tokens, node has {capacity.cpu_tokens}"
                )


def _resource_peaks(intervals: Sequence[StageInterval]) -> tuple[int, int]:
    points = sorted(
        {point for interval in intervals for point in (interval.start_seconds, interval.end_seconds)}
    )
    max_gpu = 0
    max_cpu = 0
    for point in points:
        # Half-open intervals make a finishing stage release before a new stage
        # starts at the same timestamp.
        active = [
            interval
            for interval in intervals
            if interval.start_seconds <= point < interval.end_seconds
        ]
        max_gpu = max(max_gpu, sum(item.stage.gpu_tokens for item in active))
        max_cpu = max(max_cpu, sum(item.stage.cpu_tokens for item in active))
    return max_gpu, max_cpu


def plan_serial(
    families: Sequence[FamilySpec],
    *,
    completed_counts: Mapping[str, int] | None = None,
) -> Schedule:
    """Whole-family serial baseline used by the current fixed-lane comparison."""

    completed = dict(completed_counts or {})
    intervals: list[StageInterval] = []
    cursor = 0.0
    for family in families:
        start_index = completed.get(family.family_id, 0)
        if not 0 <= start_index <= len(family.stages):
            raise GateError(f"invalid completed count for {family.family_id}: {start_index}")
        for stage_index in range(start_index, len(family.stages)):
            stage = family.stages[stage_index]
            end = cursor + stage.duration_seconds
            intervals.append(
                StageInterval(
                    family.family_id,
                    stage_index,
                    stage,
                    cursor,
                    end,
                )
            )
            cursor = end
    max_gpu, max_cpu = _resource_peaks(intervals)
    return Schedule(tuple(intervals), cursor, max_gpu, max_cpu)


def plan_stage_queue(
    families: Sequence[FamilySpec],
    capacity: Capacity,
    *,
    completed_counts: Mapping[str, int] | None = None,
) -> Schedule:
    """Deterministic non-preemptive node queue with strict family dependencies.

    Ready work is ordered by family ordinal and then stage ordinal.  This means
    a family's GPU phase is not displaced by a later family, while its eval can
    release the GPU immediately for that later family if both CPU charges fit.
    """

    _validate_requirements(families, capacity)
    completed = dict(completed_counts or {})
    next_stage: dict[str, int] = {}
    running_family: set[str] = set()
    for family in families:
        count = completed.get(family.family_id, 0)
        if not 0 <= count <= len(family.stages):
            raise GateError(f"invalid completed count for {family.family_id}: {count}")
        next_stage[family.family_id] = count

    now = 0.0
    used_gpu = 0
    used_cpu = 0
    max_gpu = 0
    max_cpu = 0
    running: list[StageInterval] = []
    intervals: list[StageInterval] = []

    while True:
        made_progress = True
        while made_progress:
            made_progress = False
            for family in families:
                family_id = family.family_id
                stage_index = next_stage[family_id]
                if family_id in running_family or stage_index >= len(family.stages):
                    continue
                stage = family.stages[stage_index]
                if used_gpu + stage.gpu_tokens > capacity.gpu_tokens:
                    continue
                if used_cpu + stage.cpu_tokens > capacity.cpu_tokens:
                    continue
                interval = StageInterval(
                    family_id=family_id,
                    stage_index=stage_index,
                    stage=stage,
                    start_seconds=now,
                    end_seconds=now + stage.duration_seconds,
                )
                intervals.append(interval)
                running.append(interval)
                running_family.add(family_id)
                used_gpu += stage.gpu_tokens
                used_cpu += stage.cpu_tokens
                max_gpu = max(max_gpu, used_gpu)
                max_cpu = max(max_cpu, used_cpu)
                made_progress = True

        if not running:
            unfinished = [
                family.family_id
                for family in families
                if next_stage[family.family_id] < len(family.stages)
            ]
            if unfinished:
                raise GateError(f"resource admission deadlock: {unfinished}")
            break

        now = min(interval.end_seconds for interval in running)
        finishing = sorted(
            (interval for interval in running if interval.end_seconds == now),
            key=lambda item: (item.family_id, item.stage_index),
        )
        for interval in finishing:
            running.remove(interval)
            running_family.remove(interval.family_id)
            used_gpu -= interval.stage.gpu_tokens
            used_cpu -= interval.stage.cpu_tokens
            expected = next_stage[interval.family_id]
            if expected != interval.stage_index:
                raise AssertionError("internal family dependency corruption")
            next_stage[interval.family_id] += 1

    return Schedule(tuple(intervals), now, max_gpu, max_cpu)


def validate_schedule(
    schedule: Schedule,
    families: Sequence[FamilySpec],
    capacity: Capacity,
) -> None:
    """Re-audit order and every interval boundary independently of the planner."""

    expected_ids = {family.family_id for family in families}
    seen_ids = {interval.family_id for interval in schedule.intervals}
    if seen_ids != expected_ids:
        raise GateError(f"scheduled families differ: {seen_ids} != {expected_ids}")
    for family in families:
        items = sorted(
            (item for item in schedule.intervals if item.family_id == family.family_id),
            key=lambda item: item.stage_index,
        )
        if tuple(item.stage.name for item in items) != STAGE_ORDER:
            raise GateError(f"stage order changed for {family.family_id}")
        for previous, current in zip(items, items[1:]):
            if current.start_seconds < previous.end_seconds:
                raise GateError(f"intra-family overlap at {family.family_id}/{current.stage.name}")
    peak_gpu, peak_cpu = _resource_peaks(schedule.intervals)
    if peak_gpu > capacity.gpu_tokens or peak_cpu > capacity.cpu_tokens:
        raise GateError(
            f"resource overcommit: gpu={peak_gpu}/{capacity.gpu_tokens}, "
            f"cpu={peak_cpu}/{capacity.cpu_tokens}"
        )
    if (peak_gpu, peak_cpu) != (schedule.max_gpu_tokens, schedule.max_cpu_tokens):
        raise GateError("reported resource peaks do not match independent audit")


def _canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except FileNotFoundError as exc:
        raise GateError(f"missing fixture file: {path}") from exc


def _write_once_exact(path: Path, payload: bytes) -> None:
    """Publish once; a retry may only accept an already byte-identical file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        if not path.is_file() or path.is_symlink() or path.read_bytes() != payload:
            raise GateError(f"refusing to overwrite non-exact fixture output: {path}")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise GateError(f"racing fixture output differs: {path}")
        temporary.unlink()
    finally:
        if temporary.exists():
            temporary.unlink()


def _stage_paths(root: Path, family: FamilySpec, stage_index: int) -> tuple[Path, Path]:
    stage = family.stages[stage_index]
    family_root = root / "families" / family.family_id
    stem = f"{stage_index:02d}_{stage.name}"
    return (
        family_root / "stages" / f"{stem}.bin",
        family_root / ".stage_commits" / f"{stem}.json",
    )


def _payload_for_stage(
    family: FamilySpec,
    stage_index: int,
    previous_payload_sha256: str | None,
) -> bytes:
    # Timing, node, GPU, and inter-family order are intentionally absent.
    return _canonical_json_bytes(
        {
            "schema": "dexonomy_node_stage_queue_scientific_fixture_v1",
            "family_id": family.family_id,
            "stage_index": stage_index,
            "stage": family.stages[stage_index].name,
            "previous_payload_sha256": previous_payload_sha256,
            "deterministic_seed": 12,
        }
    )


def _commit_for_stage(
    family: FamilySpec,
    stage_index: int,
    previous_payload_sha256: str | None,
    payload_sha256: str,
) -> bytes:
    return _canonical_json_bytes(
        {
            "schema": "dexonomy_node_stage_queue_stage_commit_v1",
            "family_id": family.family_id,
            "stage_index": stage_index,
            "stage": family.stages[stage_index].name,
            "previous_payload_sha256": previous_payload_sha256,
            "payload_sha256": payload_sha256,
        }
    )


def _checkpoint_bytes(family: FamilySpec, payload_hashes: Sequence[str]) -> bytes:
    return _canonical_json_bytes(
        {
            "schema": "dexonomy_node_stage_queue_checkpoint_v1",
            "family_id": family.family_id,
            "status": "complete",
            "stages": list(STAGE_ORDER),
            "payload_sha256": list(payload_hashes),
        }
    )


def inspect_fixture(
    root: Path, families: Sequence[FamilySpec]
) -> tuple[dict[str, int], dict[str, list[str]]]:
    """Validate a prefix-only commit chain and return resumable stage counts."""

    completed: dict[str, int] = {}
    payload_hashes: dict[str, list[str]] = {}
    for family in families:
        count = 0
        hashes: list[str] = []
        previous: str | None = None
        saw_gap = False
        for stage_index in range(len(family.stages)):
            output_path, commit_path = _stage_paths(root, family, stage_index)
            commit_exists = commit_path.exists() or commit_path.is_symlink()
            if not commit_exists:
                saw_gap = True
                continue
            if saw_gap:
                raise GateError(f"non-prefix commit chain at {commit_path}")
            if commit_path.is_symlink() or not commit_path.is_file():
                raise GateError(f"invalid stage commit: {commit_path}")
            try:
                commit = json.loads(commit_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise GateError(f"invalid stage commit JSON: {commit_path}") from exc
            payload = _read_bytes(output_path)
            payload_sha = _sha256(payload)
            expected = json.loads(
                _commit_for_stage(family, stage_index, previous, payload_sha)
            )
            if commit != expected:
                raise GateError(f"stage commit/payload mismatch: {commit_path}")
            expected_payload = _payload_for_stage(family, stage_index, previous)
            if payload != expected_payload:
                raise GateError(f"scientific payload mismatch: {output_path}")
            hashes.append(payload_sha)
            previous = payload_sha
            count += 1

        checkpoint = root / "families" / family.family_id / "checkpoint.json"
        if count == len(family.stages):
            expected_checkpoint = _checkpoint_bytes(family, hashes)
            if checkpoint.exists() or checkpoint.is_symlink():
                if checkpoint.is_symlink() or checkpoint.read_bytes() != expected_checkpoint:
                    raise GateError(f"family checkpoint mismatch: {checkpoint}")
        elif checkpoint.exists() or checkpoint.is_symlink():
            raise GateError(f"checkpoint exists before all stages committed: {checkpoint}")
        completed[family.family_id] = count
        payload_hashes[family.family_id] = hashes
    return completed, payload_hashes


def execute_fixture(
    root: Path,
    families: Sequence[FamilySpec],
    schedule: Schedule,
    *,
    crash_point: str | None = None,
) -> None:
    """Materialize deterministic outputs in simulated completion order."""

    family_by_id = {family.family_id: family for family in families}
    completed, hashes = inspect_fixture(root, families)

    # A crash after the final stage commit but before checkpoint publication is
    # repaired before any new work is admitted.
    for family in families:
        if completed[family.family_id] == len(family.stages):
            checkpoint = root / "families" / family.family_id / "checkpoint.json"
            _write_once_exact(checkpoint, _checkpoint_bytes(family, hashes[family.family_id]))

    expected_indices = {
        family.family_id: completed[family.family_id] for family in families
    }
    completion_order = sorted(
        schedule.intervals,
        key=lambda item: (item.end_seconds, item.family_id, item.stage_index),
    )
    for interval in completion_order:
        family = family_by_id[interval.family_id]
        stage_index = interval.stage_index
        if stage_index != expected_indices[family.family_id]:
            raise GateError(
                f"fixture completion violates {family.family_id} dependency: "
                f"got {stage_index}, expected {expected_indices[family.family_id]}"
            )
        previous = hashes[family.family_id][-1] if hashes[family.family_id] else None
        payload = _payload_for_stage(family, stage_index, previous)
        payload_hash = _sha256(payload)
        output_path, commit_path = _stage_paths(root, family, stage_index)
        _write_once_exact(output_path, payload)
        point = f"{family.family_id}:{interval.stage.name}:after_output_before_commit"
        if crash_point == point:
            raise InjectedCrash(point)
        _write_once_exact(
            commit_path,
            _commit_for_stage(family, stage_index, previous, payload_hash),
        )
        hashes[family.family_id].append(payload_hash)
        expected_indices[family.family_id] += 1

        if stage_index == len(family.stages) - 1:
            point = f"{family.family_id}:publish:after_commit_before_checkpoint"
            if crash_point == point:
                raise InjectedCrash(point)
            checkpoint = root / "families" / family.family_id / "checkpoint.json"
            _write_once_exact(
                checkpoint,
                _checkpoint_bytes(family, hashes[family.family_id]),
            )

    final_completed, _ = inspect_fixture(root, families)
    expected_complete = {family.family_id: len(family.stages) for family in families}
    if final_completed != expected_complete:
        raise GateError(f"fixture did not complete: {final_completed}")


def resume_fixture(
    root: Path,
    families: Sequence[FamilySpec],
    capacity: Capacity,
) -> Schedule:
    completed, _ = inspect_fixture(root, families)
    schedule = plan_stage_queue(families, capacity, completed_counts=completed)
    execute_fixture(root, families, schedule)
    return schedule


def _tree_snapshot(root: Path) -> dict[str, bytes]:
    if not root.is_dir():
        raise GateError(f"fixture tree missing: {root}")
    snapshot: dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise GateError(f"fixture tree unexpectedly contains symlink: {path}")
        if path.is_file():
            snapshot[path.relative_to(root).as_posix()] = path.read_bytes()
    return snapshot


def _snapshot_digest(snapshot: Mapping[str, bytes]) -> str:
    digest = hashlib.sha256()
    for relative, payload in sorted(snapshot.items()):
        encoded = relative.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
    return digest.hexdigest()


def interval_overlap_seconds(left: StageInterval, right: StageInterval) -> float:
    return max(
        0.0,
        min(left.end_seconds, right.end_seconds)
        - max(left.start_seconds, right.start_seconds),
    )


def _family_cross_stage_overlap(schedule: Schedule) -> float:
    """GPU/CPU-only cross-family overlap for the two-family fixture."""

    total = 0.0
    items = schedule.intervals
    for left_index, left in enumerate(items):
        for right in items[left_index + 1 :]:
            if left.family_id == right.family_id:
                continue
            if bool(left.stage.gpu_tokens) == bool(right.stage.gpu_tokens):
                continue
            total += interval_overlap_seconds(left, right)
    return total


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def validate_fresh_lab_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    allowed = _is_relative_to(resolved, Path("/tmp")) or _is_relative_to(
        resolved, SAFE_REPO_OUTPUT.resolve()
    )
    if not allowed:
        raise GateError(
            f"lab output must be fresh under /tmp or {SAFE_REPO_OUTPUT}: {resolved}"
        )
    if resolved.exists() or resolved.is_symlink():
        raise GateError(f"refusing to reuse/overwrite lab output: {resolved}")
    return resolved


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)


def run_gate(args: argparse.Namespace) -> dict[str, Any]:
    output_root = validate_fresh_lab_root(Path(args.output_root))
    output_root.mkdir(parents=True)
    families = make_family_specs(
        family_count=args.family_count,
        init_hours=args.init_hours,
        grasp_hours=args.grasp_hours,
        eval_hours=args.eval_hours,
        publish_hours=args.publish_hours,
        gpu_stage_cpu_tokens=args.gpu_stage_cpu_tokens,
        eval_n_worker=args.eval_n_worker,
        publish_cpu_tokens=args.publish_cpu_tokens,
    )
    capacity = Capacity(args.gpu_tokens, args.cpu_tokens)

    serial = plan_serial(families)
    queued = plan_stage_queue(families, capacity)
    validate_schedule(queued, families, capacity)

    serial_root = output_root / "serial"
    queued_root = output_root / "queued"
    recovered_root = output_root / "recovered"
    execute_fixture(serial_root, families, serial)
    execute_fixture(queued_root, families, queued)

    crash_point = "family_00:eval:after_output_before_commit"
    crashed = False
    try:
        execute_fixture(recovered_root, families, queued, crash_point=crash_point)
    except InjectedCrash as exc:
        if str(exc) != crash_point:
            raise
        crashed = True
    if not crashed:
        raise GateError("recovery fixture did not hit its requested crash point")
    resumed = resume_fixture(recovered_root, families, capacity)

    serial_snapshot = _tree_snapshot(serial_root / "families")
    queued_snapshot = _tree_snapshot(queued_root / "families")
    recovered_snapshot = _tree_snapshot(recovered_root / "families")
    exact_queued = queued_snapshot == serial_snapshot
    exact_recovered = recovered_snapshot == serial_snapshot
    if not exact_queued or not exact_recovered:
        raise GateError("family outputs/checkpoints changed under queue or retry")

    one_family_total = sum(stage.duration_seconds for stage in families[0].stages)
    one_family_gpu = sum(
        stage.duration_seconds for stage in families[0].stages if stage.gpu_tokens
    )
    one_family_cpu = one_family_total - one_family_gpu
    overlap = _family_cross_stage_overlap(queued)
    constant_ten_epoch_projection: dict[str, Any]
    can_hide_cpu_tail = (
        len(families) >= 2
        and capacity.gpu_tokens == 1
        and one_family_cpu <= one_family_gpu
        and eval_cpu_tokens(args.eval_n_worker) + args.gpu_stage_cpu_tokens
        <= capacity.cpu_tokens
    )
    if can_hide_cpu_tail:
        serial_ten = len(families) * 10 * one_family_total
        queued_ten = len(families) * 10 * one_family_gpu + one_family_cpu
        constant_ten_epoch_projection = {
            "eligible": True,
            "serial_hours": serial_ten / 3600.0,
            "ideal_queue_hours": queued_ten / 3600.0,
            "ideal_speedup": serial_ten / queued_ten,
            "ideal_wall_hours_saved": (serial_ten - queued_ten) / 3600.0,
            "warning": (
                "constant steady-p12 stage model only; real epoch/catalog growth "
                "must be measured and can change every stage duration"
            ),
        }
    else:
        constant_ten_epoch_projection = {
            "eligible": False,
            "reason": (
                "one-GPU backlog, CPU-phase<=GPU-phase, and eval+GPU CPU admission "
                "are required for the ideal tail-only model"
            ),
        }
    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "cpu_only_discrete_event_lab_gate",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "resources": {
            "gpu_tokens": capacity.gpu_tokens,
            "cpu_tokens": capacity.cpu_tokens,
            "gpu_stage_cpu_tokens": args.gpu_stage_cpu_tokens,
            "eval_n_worker": args.eval_n_worker,
            "eval_actual_pool_processes": eval_cpu_tokens(args.eval_n_worker),
            "publish_cpu_tokens": args.publish_cpu_tokens,
            "queued_peak_gpu_tokens": queued.max_gpu_tokens,
            "queued_peak_cpu_tokens": queued.max_cpu_tokens,
        },
        "stage_hours_per_family": {
            stage.name: stage.duration_seconds / 3600.0 for stage in families[0].stages
        },
        "wall_model": {
            "whole_family_serial_hours": serial.makespan_seconds / 3600.0,
            "node_stage_queue_hours": queued.makespan_seconds / 3600.0,
            "two_family_speedup": serial.makespan_seconds / queued.makespan_seconds,
            "wall_hours_saved":
                (serial.makespan_seconds - queued.makespan_seconds) / 3600.0,
            "cross_family_gpu_cpu_overlap_hours": overlap / 3600.0,
            "steady_state_gpu_bottleneck_upper_bound": one_family_total / one_family_gpu,
            "gpu_owned_fraction": one_family_gpu / one_family_total,
            "cpu_only_fraction": 1.0 - one_family_gpu / one_family_total,
            "constant_ten_epoch_two_family_projection": constant_ten_epoch_projection,
        },
        "exactness": {
            "serial_vs_queue_all_family_bytes_equal": exact_queued,
            "serial_vs_crash_resume_all_family_bytes_equal": exact_recovered,
            "family_tree_file_count": len(serial_snapshot),
            "family_tree_sha256": _snapshot_digest(serial_snapshot),
            "compared_scope": "stage payloads + stage commits + family checkpoints",
        },
        "recovery": {
            "injected_crash_point": crash_point,
            "resume_remaining_intervals": len(resumed.intervals),
            "completed": True,
        },
        "queue_timeline": [item.as_json() for item in queued.intervals],
        "measurement_plan": {
            "status": "not_run_requires_parent_approval_and_fresh_allocation",
            "fixture": "two untouched families from one immutable catalog snapshot",
            "baseline": "whole-family serial on one GPU token",
            "candidate": "node queue on the same one GPU token and declared CPU budget",
            "required_checks": [
                "same family CLI and resume marker bytes",
                "same per-stage payload SHA256 and final checkpoint bytes",
                "sample CPU RSS/process count while eval proves 3*n_worker admission",
                "record stage begin/end monotonic timestamps and GPU idle intervals",
                "report every epoch separately because template/catalog growth changes wall",
                "inject one SIGTERM only in a disposable copy, then resume and re-hash",
            ],
        },
    }
    _write_new(output_root / "gate_report.json", _canonical_json_bytes(report))
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--family-count", type=int, default=2)
    parser.add_argument("--gpu-tokens", type=int, default=1)
    parser.add_argument("--cpu-tokens", type=int, default=60)
    parser.add_argument("--gpu-stage-cpu-tokens", type=int, default=15)
    parser.add_argument("--eval-n-worker", type=int, default=14)
    parser.add_argument("--publish-cpu-tokens", type=int, default=1)
    # Steady p12 medians from completed production stage markers/logs.
    parser.add_argument("--init-hours", type=float, default=3.266)
    parser.add_argument("--grasp-hours", type=float, default=13.572)
    parser.add_argument("--eval-hours", type=float, default=3.242)
    parser.add_argument("--publish-hours", type=float, default=1.950)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        report = run_gate(parse_args(argv))
    except GateError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
