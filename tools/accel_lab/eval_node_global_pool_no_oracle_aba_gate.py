#!/usr/bin/env python3
"""No-future-oracle A/B/A gate for the node-global scene-first eval pool.

This lab-only gate closes the only non-deployable assumption in
``eval_node_global_pool_gate.py``: B's task order is frozen *before A1 starts*
and uses only immutable selection metadata.  In particular, it never reads an
evaluation duration from A1, B, or A2 when constructing or ordering tasks.

The three measured phases are:

``A1`` and ``A2``
    Four concurrent current-topology coordinators, each with the production
    ``Pool(3 * n_worker)`` fresh-model behavior.

``B``
    One node-global pool.  Records are grouped by resolved scene, sorted by
    their frozen identity, split into chunks of five, then scheduled by static
    chunk width (largest first) with deterministic path tie-breakers.  A unit
    work estimate per record is used; no timing oracle exists.

The fixed fixture is 4 completed epoch-0 families x 32 real records = 128
records.  Every source ``.npy``, scene JSON and completed checkpoint is
SHA-256 frozen before planning and revalidated between all three phases and at
the end.  A1/B/A2 must be raw-byte exact for success, returned state/control,
and every observed qpos/qvel/ctrl value after each evaluator reset/step
boundary.  Performance uses the faster A bracket as the conservative
denominator, and excessive A1/A2 drift fails the gate.

The script writes only to a fresh child of
``output/optimization/crane5_accel_lab/eval_node_global_pool_no_oracle_aba``.
It does not submit Slurm work, touch production code/output, or use a GPU.
"""

from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import sys
import time
from typing import Any, Mapping, Sequence


SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.accel_lab import eval_node_global_pool_gate as base


SCHEMA_VERSION = 1
RECORDS_PER_FAMILY = 32
EXPECTED_RECORD_COUNT = 128
STATIC_CHUNK_SIZE = 5
SAFE_OUTPUT_ROOT = (
    REPO_ROOT
    / "output/optimization/crane5_accel_lab/eval_node_global_pool_no_oracle_aba"
)

GateError = base.GateError
FamilyInput = base.FamilyInput
TopologyContract = base.TopologyContract


def validate_fresh_run_root(run_root: Path) -> Path:
    """Require a new, non-symlinked child of this gate's lab output root."""

    root = run_root.expanduser().resolve()
    safe = SAFE_OUTPUT_ROOT.resolve()
    try:
        root.relative_to(safe)
    except ValueError as exc:
        raise GateError(f"run root must be fresh under {safe}: {root}") from exc
    if root == safe:
        raise GateError("run root must be a child of the safe lab output root")
    if root.exists() or root.is_symlink():
        raise GateError(f"refusing to reuse or overwrite run root: {root}")
    return root


def build_static_scene_first_plan(
    records: Sequence[Mapping[str, Any]],
) -> tuple[list[tuple[list[dict[str, Any]], float]], dict[str, Any]]:
    """Freeze a scene-first plan using selection metadata and unit costs only.

    The returned order is LPT under a deliberately static cost model:
    ``estimated_work_units = number of records in the chunk``.  Because this
    function accepts records but no result/timing object, it cannot consume a
    same-run oracle.  It is called and serialized before A1.
    """

    identities = [str(record["input_relative"]) for record in records]
    if len(identities) != EXPECTED_RECORD_COUNT:
        raise GateError(
            f"static gate requires {EXPECTED_RECORD_COUNT} records, got {len(identities)}"
        )
    if len(set(identities)) != len(identities):
        raise GateError("static planner input contains duplicate record identities")

    by_scene: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for record in records:
        by_scene[str(record["scene_path"])].append(dict(record))

    tasks: list[tuple[list[dict[str, Any]], float]] = []
    for scene_path in sorted(by_scene):
        scene_records = sorted(
            by_scene[scene_path], key=lambda record: str(record["input_relative"])
        )
        for offset in range(0, len(scene_records), STATIC_CHUNK_SIZE):
            chunk = scene_records[offset : offset + STATIC_CHUNK_SIZE]
            tasks.append((chunk, float(len(chunk))))
    tasks.sort(
        key=lambda item: (
            -len(item[0]),
            str(item[0][0]["scene_path"]),
            str(item[0][0]["input_relative"]),
        )
    )
    audit = validate_static_scene_first_plan(tasks, records)
    plan_document = {
        "schema_version": SCHEMA_VERSION,
        "kind": "dexonomy-static-scene-first-eval-plan",
        "information_cutoff": "frozen-selection-before-a1",
        "cost_model": "one-static-work-unit-per-record",
        "uses_same_run_measurements": False,
        "uses_future_oracle": False,
        "chunk_size": STATIC_CHUNK_SIZE,
        "record_count": len(records),
        "task_count": len(tasks),
        "audit": audit,
        "tasks": [
            {
                "sequence": sequence,
                "scene_path": str(chunk[0]["scene_path"]),
                "static_estimated_work_units": estimated,
                "input_relatives": [
                    str(record["input_relative"]) for record in chunk
                ],
            }
            for sequence, (chunk, estimated) in enumerate(tasks)
        ],
    }
    return tasks, plan_document


def validate_static_scene_first_plan(
    tasks: Sequence[tuple[Sequence[Mapping[str, Any]], float]],
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Audit coverage, scene locality, static estimates and deterministic order."""

    base_audit = base.validate_global_cache_task_plan(tasks, records, {})
    expected_order = sorted(
        tasks,
        key=lambda item: (
            -len(item[0]),
            str(item[0][0]["scene_path"]),
            str(item[0][0]["input_relative"]),
        ),
    )
    actual_keys = [
        (
            tuple(str(record["input_relative"]) for record in chunk),
            float(estimated),
        )
        for chunk, estimated in tasks
    ]
    expected_keys = [
        (
            tuple(str(record["input_relative"]) for record in chunk),
            float(estimated),
        )
        for chunk, estimated in expected_order
    ]
    if actual_keys != expected_keys:
        raise GateError("static task plan is not in deterministic width-first order")
    for chunk, estimated in tasks:
        if estimated != float(len(chunk)):
            raise GateError(
                "static task estimate must be exactly one work unit per record"
            )
    return {
        **base_audit,
        "deterministic_width_first": True,
        "unit_cost_per_record": True,
        "information_cutoff": "frozen-selection-before-a1",
        "uses_same_run_measurements": False,
        "uses_future_oracle": False,
    }


def _run_static_global_topology(
    tasks: Sequence[tuple[list[dict[str, Any]], float]],
    records: Sequence[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    workers: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Execute the already-frozen plan without consulting any A result."""

    eval_lab = base._eval_lab()
    audit = validate_static_scene_first_plan(tasks, records)
    context = mp.get_context("spawn")
    sampler = base.ProcessTreePeakSampler(root_pid=os.getpid())
    sampler.start()
    started = time.perf_counter()
    worker_pids: list[int] = []
    group_metrics: list[dict[str, Any]] = []
    try:
        with context.Pool(
            processes=workers,
            initializer=eval_lab._worker_init,
            initargs=(str(REPO_ROOT),),
        ) as pool:
            worker_pids = [int(process.pid) for process in pool._pool if process.pid]
            payloads = [(chunk, cfg, estimated) for chunk, estimated in tasks]
            outputs = list(
                pool.imap_unordered(
                    base._cache_trace_group_task, payloads, chunksize=1
                )
            )
        results: list[dict[str, Any]] = []
        for output in outputs:
            results.extend(output.pop("results"))
            group_metrics.append(output)
    except BaseException:
        sampler.stop()
        raise
    wall_seconds = time.perf_counter() - started
    process_peak = sampler.stop()
    results.sort(key=lambda result: str(result["input_relative"]))
    return results, {
        "mode": "node_global_scene_cache",
        "workers": workers,
        "configured_pool_workers": workers,
        "pool_worker_pid_count": len(worker_pids),
        "pool_worker_pids": worker_pids,
        "record_count": len(records),
        "scene_count": len({str(record["scene_path"]) for record in records}),
        "task_count": len(tasks),
        "wall_seconds": wall_seconds,
        "throughput_records_per_second": len(records) / wall_seconds,
        "group_metrics": group_metrics,
        "task_plan_audit": audit,
        "cache_chunk_size": STATIC_CHUNK_SIZE,
        "cache_schedule": "pre-a1-static-scene-width-lpt",
        "schedule_information_cutoff": "frozen-selection-before-a1",
        "uses_same_run_measurements": False,
        "uses_future_oracle": False,
        "process_peak": process_peak,
    }


def compare_aba_raw_exact(
    a1: Sequence[Mapping[str, Any]],
    candidate: Sequence[Mapping[str, Any]],
    a2: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    comparisons = {
        "a1_vs_b": base.compare_results_raw_exact(a1, candidate),
        "a2_vs_b": base.compare_results_raw_exact(a2, candidate),
        "a1_vs_a2": base.compare_results_raw_exact(a1, a2),
    }
    return {
        "all_exact": all(node["exact"] for node in comparisons.values()),
        "required_record_count": EXPECTED_RECORD_COUNT,
        "all_comparisons_cover_128": all(
            node["compared_record_count"] == EXPECTED_RECORD_COUNT
            for node in comparisons.values()
        ),
        "comparisons": comparisons,
    }


def performance_audit(
    a1_seconds: float,
    b_seconds: float,
    a2_seconds: float,
    *,
    minimum_speedup: float,
    maximum_a_drift: float,
) -> dict[str, Any]:
    if min(a1_seconds, b_seconds, a2_seconds) <= 0:
        raise GateError("all measured wall times must be positive")
    faster_a = min(a1_seconds, a2_seconds)
    slower_a = max(a1_seconds, a2_seconds)
    drift = slower_a / faster_a - 1.0
    conservative_speedup = faster_a / b_seconds
    return {
        "a1_wall_seconds": a1_seconds,
        "b_wall_seconds": b_seconds,
        "a2_wall_seconds": a2_seconds,
        "conservative_a_over_b_speedup": conservative_speedup,
        "conservative_denominator": "min(a1_wall_seconds,a2_wall_seconds)",
        "a_bracket_drift_fraction": drift,
        "minimum_speedup": minimum_speedup,
        "maximum_a_drift_fraction": maximum_a_drift,
        "speedup_passed": conservative_speedup >= minimum_speedup,
        "drift_passed": drift <= maximum_a_drift,
        "passed": (
            conservative_speedup >= minimum_speedup
            and drift <= maximum_a_drift
        ),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--family",
        type=base.parse_family_input,
        action="append",
        help=(
            "repeat exactly four times as FAMILY_ID=GRASP_ROOT; defaults to "
            "the same four completed epoch-0 roots as the prior gate"
        ),
    )
    parser.add_argument("--per-family-n-worker", type=int, default=14)
    parser.add_argument("--node-cpu-budget", type=int, default=60)
    parser.add_argument("--global-workers", type=int, default=8)
    parser.add_argument("--min-speedup", type=float, default=1.20)
    parser.add_argument("--max-a-drift", type=float, default=0.20)
    parser.add_argument("--expected-slurm-job-id", required=True)
    parser.add_argument("--expected-host", default="crane5")
    parser.add_argument("--output-root", type=Path, default=SAFE_OUTPUT_ROOT)
    parser.add_argument(
        "--hand-xml", type=Path, default=REPO_ROOT / "assets/hand/sharpa/right.xml"
    )
    parser.add_argument("--obj-mass", type=float, default=0.1)
    parser.add_argument("--miu-coef", type=float, nargs=2, default=(0.6, 0.02))
    parser.add_argument("--trans-thre", type=float, default=0.05)
    parser.add_argument("--rot-thre", type=float, default=15.0)
    parser.add_argument("--hard", action="store_true")
    parser.add_argument("--skip-pregrasp", action="store_true")
    return parser


def _validate_launch(
    args: argparse.Namespace,
) -> tuple[tuple[FamilyInput, ...], TopologyContract, Path, Path]:
    if os.environ.get("SLURM_JOB_ID") != str(args.expected_slurm_job_id):
        raise GateError(
            f"must run inside requested Slurm job {args.expected_slurm_job_id}, "
            f"got {os.environ.get('SLURM_JOB_ID')!r}"
        )
    host = socket.gethostname().split(".", 1)[0]
    if host != args.expected_host:
        raise GateError(f"expected host {args.expected_host}, got {host}")
    family_inputs = tuple(
        args.family
        if args.family is not None
        else [
            FamilyInput(family_id, root)
            for family_id, root in base.DEFAULT_FAMILY_ROOTS
        ]
    )
    families = base.validate_family_inputs(family_inputs)
    contract = base.make_topology_contract(
        family_count=len(families),
        per_family_n_worker=args.per_family_n_worker,
        node_cpu_budget=args.node_cpu_budget,
        global_pool_workers=args.global_workers,
        cache_chunk_size=STATIC_CHUNK_SIZE,
    )
    if args.min_speedup <= 0:
        raise GateError("minimum speedup must be positive")
    if not 0 <= args.max_a_drift <= 1:
        raise GateError("maximum A drift must be in [0, 1]")
    try:
        affinity_count = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity_count = os.cpu_count() or 0
    if affinity_count < contract.node_cpu_budget:
        raise GateError(
            f"CPU affinity has {affinity_count} CPUs, gate requires {contract.node_cpu_budget}"
        )
    run_root = validate_fresh_run_root(args.output_root / args.run_id)
    hand_xml = args.hand_xml.expanduser().resolve()
    if hand_xml.is_symlink() or not hand_xml.is_file():
        raise GateError(f"hand XML is not a normal file: {hand_xml}")
    return families, contract, run_root, hand_xml


def _write_signatures(path: Path, results: Sequence[Mapping[str, Any]]) -> None:
    base._eval_lab()._atomic_json(
        path,
        {
            "record_count": len(results),
            "records": [base.result_signature(result) for result in results],
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    families, contract, run_root, hand_xml = _validate_launch(args)

    cuda_visible_devices_at_launch = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"
    eval_lab = base._eval_lab()
    os.chdir(REPO_ROOT)
    run_root.mkdir(parents=True, exist_ok=False)

    selection = base._freeze_selection(
        families, records_per_family=RECORDS_PER_FAMILY
    )
    base._validate_frozen_selection(selection)
    if selection["record_count"] != EXPECTED_RECORD_COUNT:
        raise GateError(
            f"selection has {selection['record_count']} records, expected 128"
        )
    selection_path = run_root / "selection.json"
    eval_lab._atomic_json(selection_path, selection)
    selection_sha256 = eval_lab._sha256_file(selection_path)
    hand_xml_sha256 = eval_lab._sha256_file(hand_xml)
    records = list(selection["records"])

    # This is deliberately before A1.  The exact serialized bytes are frozen
    # and checked again before and after B, proving that same-run durations
    # cannot alter B's schedule.
    static_tasks, plan_document = build_static_scene_first_plan(records)
    plan_path = run_root / "static-task-plan.json"
    eval_lab._atomic_json(plan_path, plan_document)
    plan_sha256 = eval_lab._sha256_file(plan_path)

    cfg = {
        "hand_xml": str(hand_xml),
        "obj_mass": args.obj_mass,
        "miu_coef": list(args.miu_coef),
        "trans_thre": args.trans_thre,
        "rot_thre": args.rot_thre,
        "hard": args.hard,
        "skip_pregrasp": args.skip_pregrasp,
    }
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "dexonomy-node-global-eval-no-oracle-aba-gate",
        "status": "running",
        "run_root": str(run_root),
        "script": str(SCRIPT_PATH),
        "script_sha256": eval_lab._sha256_file(SCRIPT_PATH),
        "base_gate_script": str(Path(base.__file__).resolve()),
        "base_gate_script_sha256": eval_lab._sha256_file(Path(base.__file__)),
        "selection": str(selection_path),
        "selection_sha256": selection_sha256,
        "static_task_plan": str(plan_path),
        "static_task_plan_sha256": plan_sha256,
        "plan_frozen_before_a1": True,
        "schedule_uses_same_run_measurements": False,
        "schedule_uses_future_oracle": False,
        "hardware": base._hardware_snapshot(),
        "cuda_visible_devices_at_launch": cuda_visible_devices_at_launch,
        "gpu_hidden_for_gate": True,
        "hand_xml_sha256": hand_xml_sha256,
        "topology_contract": {
            "family_count": contract.family_count,
            "records_per_family": RECORDS_PER_FAMILY,
            "record_count": EXPECTED_RECORD_COUNT,
            "per_family_n_worker": contract.per_family_n_worker,
            "independent_pool_workers": contract.independent_pool_workers,
            "node_cpu_budget": contract.node_cpu_budget,
            "independent_oversubscription": contract.independent_oversubscription,
            "global_pool_workers": contract.global_pool_workers,
            "cache_chunk_size": contract.cache_chunk_size,
            "cache_schedule": "pre-a1-static-scene-width-lpt",
        },
        "eval_config": cfg,
        "source_revalidations": ["before_plan"],
    }
    eval_lab._atomic_json(run_root / "report.partial.json", report)

    a1, a1_summary = base._run_independent_topology(
        records,
        cfg,
        workers_per_family=3 * contract.per_family_n_worker,
    )
    _write_signatures(run_root / "a1-result-signatures.json", a1)
    report["a1_independent_fresh"] = a1_summary
    report["a1_error_count"] = sum(result["error"] is not None for result in a1)
    base._validate_frozen_selection(selection)
    if eval_lab._sha256_file(hand_xml) != hand_xml_sha256:
        raise GateError(f"hand XML changed while A1 was running: {hand_xml}")
    if eval_lab._sha256_file(plan_path) != plan_sha256:
        raise GateError("pre-A1 static task plan changed before B")
    report["source_revalidations"].append("after_a1_before_b")
    eval_lab._atomic_json(run_root / "report.partial.json", report)

    candidate, b_summary = _run_static_global_topology(
        static_tasks,
        records,
        cfg,
        workers=contract.global_pool_workers,
    )
    _write_signatures(run_root / "b-result-signatures.json", candidate)
    report["b_node_global_scene_cache"] = b_summary
    report["b_error_count"] = sum(
        result["error"] is not None for result in candidate
    )
    base._validate_frozen_selection(selection)
    if eval_lab._sha256_file(hand_xml) != hand_xml_sha256:
        raise GateError(f"hand XML changed while B was running: {hand_xml}")
    if eval_lab._sha256_file(plan_path) != plan_sha256:
        raise GateError("pre-A1 static task plan changed while B was running")
    report["source_revalidations"].append("after_b_before_a2")
    eval_lab._atomic_json(run_root / "report.partial.json", report)

    a2, a2_summary = base._run_independent_topology(
        records,
        cfg,
        workers_per_family=3 * contract.per_family_n_worker,
    )
    _write_signatures(run_root / "a2-result-signatures.json", a2)
    report["a2_independent_fresh"] = a2_summary
    report["a2_error_count"] = sum(result["error"] is not None for result in a2)
    base._validate_frozen_selection(selection)
    if eval_lab._sha256_file(hand_xml) != hand_xml_sha256:
        raise GateError(f"hand XML changed while A2 was running: {hand_xml}")
    if eval_lab._sha256_file(plan_path) != plan_sha256:
        raise GateError("pre-A1 static task plan changed after A2")
    report["source_revalidations"].append("after_a2_final")

    exactness = compare_aba_raw_exact(a1, candidate, a2)
    performance = performance_audit(
        float(a1_summary["wall_seconds"]),
        float(b_summary["wall_seconds"]),
        float(a2_summary["wall_seconds"]),
        minimum_speedup=args.min_speedup,
        maximum_a_drift=args.max_a_drift,
    )
    report["exactness"] = exactness
    report["performance"] = performance
    report["all_inputs_revalidated"] = True
    report["static_task_plan_unchanged"] = True
    report["selection_manifest_unchanged"] = (
        eval_lab._sha256_file(selection_path) == selection_sha256
    )
    errors_zero = all(
        report[name] == 0
        for name in ("a1_error_count", "b_error_count", "a2_error_count")
    )
    report["status"] = (
        "passed"
        if exactness["all_exact"]
        and exactness["all_comparisons_cover_128"]
        and performance["passed"]
        and errors_zero
        and report["selection_manifest_unchanged"]
        else "failed"
    )
    report["finished_unix_seconds"] = time.time()
    eval_lab._atomic_json(run_root / "report.json", report)
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
