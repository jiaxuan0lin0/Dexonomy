#!/usr/bin/env python3
"""Stable no-oracle node-global eval gate with symmetric full warm-up.

R1 proved three-way raw exactness and a conservative 2.59x speedup, but its
first current-topology bracket was 58.7% slower than its final bracket.  The
process peaks were identical (342), while per-record diagnostics localized the
change to first-use model construction and asset loading.  This R2 gate keeps
the 20% drift limit and removes that uncontrolled thermal-regime transition
from the performance interval.

Before measuring, R2 runs one complete 128-record current-topology pass (A0)
and one complete 128-record static scene-cache pass (B0).  Both are explicitly
excluded from the speedup/drift calculation, but their timings, process peaks,
errors, full trajectory signatures, and raw-exact comparison are retained as
``first_use_warmup`` evidence.  Only after both implementations have processed
the identical frozen selection does it measure steady A1/B1/A2.

The static B plan is still serialized and SHA-frozen before A0.  It uses only
scene grouping, frozen record identity, chunk width five and one unit per
record; no same-run duration influences scheduling.  Inputs, scenes,
checkpoints, hand XML, selection manifest and task plan are revalidated between
all five passes.  The 20% A1/A2 drift gate is not configurable upward.

Dropping the host page cache would require privileged, system-wide mutation
and would disturb other users, so R2 does not pretend that serial A0 and B0 can
both start from an identical empty OS cache.  They are reported as first-use
diagnostics only.  A1/B1/A2 are the symmetric steady-state performance gate.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Mapping, Sequence


SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.accel_lab import eval_node_global_pool_no_oracle_aba_gate as r1


SCHEMA_VERSION = 1
MAXIMUM_A_DRIFT = 0.20
SAFE_OUTPUT_ROOT = (
    REPO_ROOT
    / "output/optimization/crane5_accel_lab/"
    "eval_node_global_pool_no_oracle_steady_aba"
)

GateError = r1.GateError
FamilyInput = r1.FamilyInput
TopologyContract = r1.TopologyContract


def validate_fresh_run_root(run_root: Path) -> Path:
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


def summarize_result_timings(
    results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize observer timings without using them for task scheduling."""

    fields = sorted(
        {
            str(field)
            for result in results
            for field in result.get("timings", {}).keys()
        }
    )
    summaries: dict[str, Any] = {}
    for field in fields:
        values = [
            float(result["timings"][field])
            for result in results
            if field in result.get("timings", {})
        ]
        if not values:
            continue
        ordered = sorted(values)
        p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
        summaries[field] = {
            "count": len(values),
            "sum": sum(values),
            "mean": statistics.fmean(values),
            "median": statistics.median(values),
            "p95": ordered[p95_index],
            "maximum": ordered[-1],
        }
    return {"record_count": len(results), "fields": summaries}


def first_use_and_steady_audit(
    a0: Sequence[Mapping[str, Any]],
    b0: Sequence[Mapping[str, Any]],
    a1: Sequence[Mapping[str, Any]],
    b1: Sequence[Mapping[str, Any]],
    a2: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Require raw identity through both unmeasured and measured regimes."""

    comparisons = {
        "warmup_a0_vs_b0": r1.base.compare_results_raw_exact(a0, b0),
        "warmup_a0_vs_steady_a1": r1.base.compare_results_raw_exact(a0, a1),
        "steady_a1_vs_b1": r1.base.compare_results_raw_exact(a1, b1),
        "steady_a2_vs_b1": r1.base.compare_results_raw_exact(a2, b1),
        "steady_a1_vs_a2": r1.base.compare_results_raw_exact(a1, a2),
    }
    return {
        "all_exact": all(node["exact"] for node in comparisons.values()),
        "all_comparisons_cover_128": all(
            node["compared_record_count"] == r1.EXPECTED_RECORD_COUNT
            for node in comparisons.values()
        ),
        "comparisons": comparisons,
    }


def regime_timing_report(
    *,
    a0_summary: Mapping[str, Any],
    b0_summary: Mapping[str, Any],
    a1_summary: Mapping[str, Any],
    b1_summary: Mapping[str, Any],
    a2_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Keep first-use timing visible while excluding it from the speed claim."""

    a0 = float(a0_summary["wall_seconds"])
    b0 = float(b0_summary["wall_seconds"])
    a1 = float(a1_summary["wall_seconds"])
    b1 = float(b1_summary["wall_seconds"])
    a2 = float(a2_summary["wall_seconds"])
    return {
        "first_use_warmup": {
            "included_in_performance_gate": False,
            "a0_wall_seconds": a0,
            "b0_wall_seconds": b0,
            "order": ["a0_current_topology", "b0_static_scene_cache"],
            "identical_frozen_records_per_topology": r1.EXPECTED_RECORD_COUNT,
            "note": (
                "serial first-use timings are diagnostic, not a cold speedup; "
                "B0 necessarily follows A0 because system cache flush is forbidden"
            ),
        },
        "steady_measured": {
            "included_in_performance_gate": True,
            "a1_wall_seconds": a1,
            "b1_wall_seconds": b1,
            "a2_wall_seconds": a2,
        },
        "cold_to_steady": {
            "a0_over_faster_steady_a": a0 / min(a1, a2),
            "b0_over_steady_b1": b0 / b1,
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--family", type=r1.base.parse_family_input, action="append"
    )
    parser.add_argument("--per-family-n-worker", type=int, default=14)
    parser.add_argument("--node-cpu-budget", type=int, default=60)
    parser.add_argument("--global-workers", type=int, default=8)
    parser.add_argument("--min-speedup", type=float, default=1.20)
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
    host = os.uname().nodename.split(".", 1)[0]
    if host != args.expected_host:
        raise GateError(f"expected host {args.expected_host}, got {host}")
    family_inputs = tuple(
        args.family
        if args.family is not None
        else [
            FamilyInput(family_id, root)
            for family_id, root in r1.base.DEFAULT_FAMILY_ROOTS
        ]
    )
    families = r1.base.validate_family_inputs(family_inputs)
    contract = r1.base.make_topology_contract(
        family_count=len(families),
        per_family_n_worker=args.per_family_n_worker,
        node_cpu_budget=args.node_cpu_budget,
        global_pool_workers=args.global_workers,
        cache_chunk_size=r1.STATIC_CHUNK_SIZE,
    )
    if args.min_speedup <= 0:
        raise GateError("minimum speedup must be positive")
    affinity_count = len(os.sched_getaffinity(0))
    if affinity_count < contract.node_cpu_budget:
        raise GateError(
            f"CPU affinity has {affinity_count} CPUs, gate requires {contract.node_cpu_budget}"
        )
    run_root = validate_fresh_run_root(args.output_root / args.run_id)
    hand_xml = args.hand_xml.expanduser().resolve()
    if hand_xml.is_symlink() or not hand_xml.is_file():
        raise GateError(f"hand XML is not a normal file: {hand_xml}")
    return families, contract, run_root, hand_xml


def _validate_sources(
    *,
    selection: Mapping[str, Any],
    selection_path: Path,
    selection_sha256: str,
    plan_path: Path,
    plan_sha256: str,
    hand_xml: Path,
    hand_xml_sha256: str,
    stage: str,
) -> str:
    eval_lab = r1.base._eval_lab()
    r1.base._validate_frozen_selection(selection)
    if eval_lab._sha256_file(selection_path) != selection_sha256:
        raise GateError(f"selection manifest changed at {stage}")
    if eval_lab._sha256_file(plan_path) != plan_sha256:
        raise GateError(f"pre-A0 static task plan changed at {stage}")
    if eval_lab._sha256_file(hand_xml) != hand_xml_sha256:
        raise GateError(f"hand XML changed at {stage}: {hand_xml}")
    return stage


def _write_signatures(
    run_root: Path,
    label: str,
    results: Sequence[Mapping[str, Any]],
) -> None:
    r1._write_signatures(run_root / f"{label}-result-signatures.json", results)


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
    eval_lab = r1.base._eval_lab()
    os.chdir(REPO_ROOT)
    run_root.mkdir(parents=True, exist_ok=False)

    selection = r1.base._freeze_selection(
        families, records_per_family=r1.RECORDS_PER_FAMILY
    )
    r1.base._validate_frozen_selection(selection)
    if selection["record_count"] != r1.EXPECTED_RECORD_COUNT:
        raise GateError("R2 selection must contain exactly 128 records")
    selection_path = run_root / "selection.json"
    eval_lab._atomic_json(selection_path, selection)
    selection_sha256 = eval_lab._sha256_file(selection_path)
    records = list(selection["records"])
    static_tasks, plan_document = r1.build_static_scene_first_plan(records)
    plan_path = run_root / "static-task-plan.json"
    eval_lab._atomic_json(plan_path, plan_document)
    plan_sha256 = eval_lab._sha256_file(plan_path)
    hand_xml_sha256 = eval_lab._sha256_file(hand_xml)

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
        "kind": "dexonomy-node-global-eval-no-oracle-steady-aba-gate",
        "status": "running",
        "run_root": str(run_root),
        "script": str(SCRIPT_PATH),
        "script_sha256": eval_lab._sha256_file(SCRIPT_PATH),
        "r1_gate_script": str(Path(r1.__file__).resolve()),
        "r1_gate_script_sha256": eval_lab._sha256_file(Path(r1.__file__)),
        "selection": str(selection_path),
        "selection_sha256": selection_sha256,
        "static_task_plan": str(plan_path),
        "static_task_plan_sha256": plan_sha256,
        "plan_frozen_before_a0": True,
        "schedule_uses_same_run_measurements": False,
        "schedule_uses_future_oracle": False,
        "hardware": r1.base._hardware_snapshot(),
        "cuda_visible_devices_at_launch": cuda_visible_devices_at_launch,
        "gpu_hidden_for_gate": True,
        "hand_xml_sha256": hand_xml_sha256,
        "maximum_a_drift_fraction": MAXIMUM_A_DRIFT,
        "warmup_contract": {
            "passes": ["a0_current_topology", "b0_static_scene_cache"],
            "records_per_pass": r1.EXPECTED_RECORD_COUNT,
            "included_in_performance_gate": False,
            "outputs_still_raw_exact_audited": True,
        },
        "steady_performance_contract": {
            "passes": ["a1_current", "b1_static_scene_cache", "a2_current"],
            "maximum_a_drift_fraction": MAXIMUM_A_DRIFT,
            "minimum_speedup": args.min_speedup,
            "conservative_denominator": "min(a1,a2)",
        },
        "topology_contract": {
            "family_count": contract.family_count,
            "records_per_family": r1.RECORDS_PER_FAMILY,
            "record_count": r1.EXPECTED_RECORD_COUNT,
            "independent_pool_workers": contract.independent_pool_workers,
            "node_cpu_budget": contract.node_cpu_budget,
            "global_pool_workers": contract.global_pool_workers,
            "cache_chunk_size": contract.cache_chunk_size,
            "cache_schedule": "pre-a0-static-scene-width-lpt",
        },
        "eval_config": cfg,
        "source_revalidations": ["before_a0"],
    }
    partial_path = run_root / "report.partial.json"
    eval_lab._atomic_json(partial_path, report)

    def independent() -> tuple[list[dict[str, Any]], dict[str, Any]]:
        return r1.base._run_independent_topology(
            records,
            cfg,
            workers_per_family=3 * contract.per_family_n_worker,
        )

    def candidate() -> tuple[list[dict[str, Any]], dict[str, Any]]:
        return r1._run_static_global_topology(
            static_tasks,
            records,
            cfg,
            workers=contract.global_pool_workers,
        )

    # Full, symmetric implementation warm-up.  Timings remain observable but
    # are never passed to the static planner or performance_audit.
    a0, a0_summary = independent()
    _write_signatures(run_root, "warmup-a0", a0)
    report["warmup_a0"] = a0_summary
    report["warmup_a0_timing_breakdown"] = summarize_result_timings(a0)
    report["source_revalidations"].append(
        _validate_sources(
            selection=selection,
            selection_path=selection_path,
            selection_sha256=selection_sha256,
            plan_path=plan_path,
            plan_sha256=plan_sha256,
            hand_xml=hand_xml,
            hand_xml_sha256=hand_xml_sha256,
            stage="after_a0_before_b0",
        )
    )
    eval_lab._atomic_json(partial_path, report)

    b0, b0_summary = candidate()
    _write_signatures(run_root, "warmup-b0", b0)
    report["warmup_b0"] = b0_summary
    report["warmup_b0_timing_breakdown"] = summarize_result_timings(b0)
    report["warmup_exactness"] = r1.base.compare_results_raw_exact(a0, b0)
    report["source_revalidations"].append(
        _validate_sources(
            selection=selection,
            selection_path=selection_path,
            selection_sha256=selection_sha256,
            plan_path=plan_path,
            plan_sha256=plan_sha256,
            hand_xml=hand_xml,
            hand_xml_sha256=hand_xml_sha256,
            stage="after_b0_before_steady_a1",
        )
    )
    eval_lab._atomic_json(partial_path, report)

    a1, a1_summary = independent()
    _write_signatures(run_root, "steady-a1", a1)
    report["steady_a1"] = a1_summary
    report["steady_a1_timing_breakdown"] = summarize_result_timings(a1)
    report["source_revalidations"].append(
        _validate_sources(
            selection=selection,
            selection_path=selection_path,
            selection_sha256=selection_sha256,
            plan_path=plan_path,
            plan_sha256=plan_sha256,
            hand_xml=hand_xml,
            hand_xml_sha256=hand_xml_sha256,
            stage="after_steady_a1_before_b1",
        )
    )
    eval_lab._atomic_json(partial_path, report)

    b1, b1_summary = candidate()
    _write_signatures(run_root, "steady-b1", b1)
    report["steady_b1"] = b1_summary
    report["steady_b1_timing_breakdown"] = summarize_result_timings(b1)
    report["source_revalidations"].append(
        _validate_sources(
            selection=selection,
            selection_path=selection_path,
            selection_sha256=selection_sha256,
            plan_path=plan_path,
            plan_sha256=plan_sha256,
            hand_xml=hand_xml,
            hand_xml_sha256=hand_xml_sha256,
            stage="after_steady_b1_before_a2",
        )
    )
    eval_lab._atomic_json(partial_path, report)

    a2, a2_summary = independent()
    _write_signatures(run_root, "steady-a2", a2)
    report["steady_a2"] = a2_summary
    report["steady_a2_timing_breakdown"] = summarize_result_timings(a2)
    report["source_revalidations"].append(
        _validate_sources(
            selection=selection,
            selection_path=selection_path,
            selection_sha256=selection_sha256,
            plan_path=plan_path,
            plan_sha256=plan_sha256,
            hand_xml=hand_xml,
            hand_xml_sha256=hand_xml_sha256,
            stage="after_steady_a2_final",
        )
    )

    exactness = first_use_and_steady_audit(a0, b0, a1, b1, a2)
    performance = r1.performance_audit(
        float(a1_summary["wall_seconds"]),
        float(b1_summary["wall_seconds"]),
        float(a2_summary["wall_seconds"]),
        minimum_speedup=args.min_speedup,
        maximum_a_drift=MAXIMUM_A_DRIFT,
    )
    report["regimes"] = regime_timing_report(
        a0_summary=a0_summary,
        b0_summary=b0_summary,
        a1_summary=a1_summary,
        b1_summary=b1_summary,
        a2_summary=a2_summary,
    )
    report["exactness"] = exactness
    report["performance"] = performance
    error_counts = {
        label: sum(result["error"] is not None for result in results)
        for label, results in (
            ("warmup_a0", a0),
            ("warmup_b0", b0),
            ("steady_a1", a1),
            ("steady_b1", b1),
            ("steady_a2", a2),
        )
    }
    report["error_counts"] = error_counts
    report["all_inputs_revalidated"] = True
    report["static_task_plan_unchanged"] = True
    report["status"] = (
        "passed"
        if exactness["all_exact"]
        and exactness["all_comparisons_cover_128"]
        and performance["passed"]
        and not any(error_counts.values())
        else "failed"
    )
    report["finished_unix_seconds"] = time.time()
    eval_lab._atomic_json(run_root / "report.json", report)
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
