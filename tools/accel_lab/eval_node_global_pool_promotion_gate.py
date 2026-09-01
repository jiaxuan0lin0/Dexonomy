#!/usr/bin/env python3
"""Offline promotion decision for the node-global evaluation pool.

The existing no-oracle gates establish raw-byte equivalence, but neither is a
stable performance bracket: the old 4 x 42-worker endpoint drifted by 58.7% in
R1 and 30.2% in R3.  R3 also shows that warming that endpoint by launching all
168 workers merely creates an NFS ``rpc_wait`` storm.  This file therefore
does *not* reinterpret either failed gate as a pass and never relaxes the 20%
drift ceiling.

It provides the decision rules for the smallest useful follow-up experiment:

* one parent keeps both execution endpoints alive for the complete bracket;
* A retains four concurrent family coordinators, four 42-worker pools, and a
  fresh MuJoCo model for each record;
* B retains one eight-worker, static scene-first/chunk-five pool;
* pool construction is staged and reported separately, while measured passes
  use the symmetric ``A B B A | B A A B`` order;
* the static record selection and schedule are frozen before either executor;
* all eight passes are raw-byte compared and both A and B must drift <= 20%;
* performance is the fastest A divided by the slowest B, so cache or temporal
  luck cannot make B pass.

Excluding staged pool startup deliberately favours A: production A creates far
more Python processes and is the endpoint known to trigger the NFS storm.  The
steady-state comparison must pass before separately adding measured startup
costs at the real production wave size.

If persistent A still cannot meet 20%, a separate dominance decision is
available.  It does not waive or relabel the failed A stability check.  It
requires at least three independent same-node brackets, a stable B in every
bracket, objective baseline-I/O-instability evidence, raw exactness, zero
errors, and the slowest B to beat the fastest A by at least 20% in *every*
bracket.  This is intentionally stricter than averaging noisy runtimes.

The command-line entry point only reads immutable JSON reports and prints an
audit.  It does not launch Slurm, import the production evaluator, use a GPU,
or write production/lab output.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[2]

MAXIMUM_DRIFT_FRACTION = 0.20
MINIMUM_SPEEDUP = 1.20
MINIMUM_DOMINANCE_BRACKETS = 3
DEFAULT_EVAL_EPOCH_FRACTION = 0.136
PERSISTENT_PASS_ORDER = ("a1", "b1", "b2", "a2", "b3", "a3", "a4", "b4")

DEFAULT_R1_REPORT = (
    REPO_ROOT
    / "output/optimization/crane5_accel_lab/eval_node_global_pool_no_oracle_aba"
    / "job62495_static_nooracle_aba_r1/report.json"
)
DEFAULT_R3_REPORT = (
    REPO_ROOT
    / "output/optimization/crane5_accel_lab/eval_node_global_pool_static_prefetch_aba"
    / "job62495_static_prefetch_aba_r3/report.json"
)


class GateError(RuntimeError):
    """An evidence document is malformed or violates the audit contract."""


def _positive_finite(values: Sequence[float], *, label: str) -> tuple[float, ...]:
    converted = tuple(float(value) for value in values)
    if not converted or any(not math.isfinite(value) or value <= 0 for value in converted):
        raise GateError(f"{label} times must be non-empty, positive and finite")
    return converted


def drift_fraction(values: Sequence[float]) -> float:
    """Return max/min - 1 for repeated measurements of one endpoint."""

    measured = _positive_finite(values, label="drift")
    return max(measured) / min(measured) - 1.0


def persistent_abba_performance_audit(
    a_seconds: Sequence[float],
    b_seconds: Sequence[float],
    *,
    raw_exact: bool,
    error_count: int,
    maximum_drift: float = MAXIMUM_DRIFT_FRACTION,
    minimum_speedup: float = MINIMUM_SPEEDUP,
) -> dict[str, Any]:
    """Audit a persistent symmetric bracket without averaging away outliers."""

    if len(a_seconds) != 4 or len(b_seconds) != 4:
        raise GateError("persistent promotion requires four A and four B passes")
    if not 0 <= maximum_drift <= MAXIMUM_DRIFT_FRACTION:
        raise GateError("the promotion gate cannot relax the 20% drift ceiling")
    if minimum_speedup < MINIMUM_SPEEDUP:
        raise GateError("the promotion gate cannot lower the 1.20x speedup floor")
    if not isinstance(error_count, int) or error_count < 0:
        raise GateError("error_count must be a non-negative integer")

    a = _positive_finite(a_seconds, label="A")
    b = _positive_finite(b_seconds, label="B")
    a_drift = drift_fraction(a)
    b_drift = drift_fraction(b)
    conservative_speedup = min(a) / max(b)
    stability_passed = a_drift <= maximum_drift and b_drift <= maximum_drift
    passed = (
        raw_exact
        and error_count == 0
        and stability_passed
        and conservative_speedup >= minimum_speedup
    )
    return {
        "pass_order": list(PERSISTENT_PASS_ORDER),
        "a_seconds": list(a),
        "b_seconds": list(b),
        "a_drift_fraction": a_drift,
        "b_drift_fraction": b_drift,
        "maximum_drift_fraction": maximum_drift,
        "conservative_speedup": conservative_speedup,
        "conservative_numerator": "min(all four A passes)",
        "conservative_denominator": "max(all four B passes)",
        "minimum_speedup": minimum_speedup,
        "raw_exact": bool(raw_exact),
        "error_count": error_count,
        "stability_passed": stability_passed,
        "speedup_passed": conservative_speedup >= minimum_speedup,
        "passed": passed,
    }


def dominance_evidence_audit(
    brackets: Sequence[Mapping[str, Any]],
    *,
    maximum_drift: float = MAXIMUM_DRIFT_FRACTION,
    minimum_speedup: float = MINIMUM_SPEEDUP,
    minimum_brackets: int = MINIMUM_DOMINANCE_BRACKETS,
) -> dict[str, Any]:
    """Strict fallback when the legacy endpoint is objectively non-stationary.

    Each bracket needs two A times and at least two B times.  A may exceed the
    drift ceiling only when the report carries independent NFS/I/O instability
    evidence; B never receives that exemption.  No mean or median is used.
    """

    if not 0 <= maximum_drift <= MAXIMUM_DRIFT_FRACTION:
        raise GateError("dominance cannot relax the 20% candidate drift ceiling")
    if minimum_speedup < MINIMUM_SPEEDUP:
        raise GateError("dominance cannot lower the 1.20x speedup floor")
    if minimum_brackets < MINIMUM_DOMINANCE_BRACKETS:
        raise GateError("dominance requires at least three independent brackets")

    audits: list[dict[str, Any]] = []
    for index, bracket in enumerate(brackets):
        a = _positive_finite(bracket.get("a_seconds", ()), label=f"bracket {index} A")
        b = _positive_finite(bracket.get("b_seconds", ()), label=f"bracket {index} B")
        if len(a) < 2 or len(b) < 2:
            audits.append(
                {
                    "bracket_id": str(bracket.get("bracket_id", index)),
                    "complete": False,
                    "reason": "requires at least two A and two B measurements",
                }
            )
            continue
        a_drift = drift_fraction(a)
        b_drift = drift_fraction(b)
        speedup = min(a) / max(b)
        exact = bool(bracket.get("raw_exact", False))
        errors = bracket.get("error_count")
        no_oracle = bool(bracket.get("schedule_no_oracle", False))
        same_node = bool(bracket.get("same_node", False))
        io_evidence = bool(bracket.get("baseline_io_instability_evidence", False))
        passed = (
            exact
            and errors == 0
            and no_oracle
            and same_node
            and b_drift <= maximum_drift
            and speedup >= minimum_speedup
            and (a_drift <= maximum_drift or io_evidence)
        )
        audits.append(
            {
                "bracket_id": str(bracket.get("bracket_id", index)),
                "complete": True,
                "a_drift_fraction": a_drift,
                "a_drift_passed": a_drift <= maximum_drift,
                "baseline_io_instability_evidence": io_evidence,
                "b_drift_fraction": b_drift,
                "b_drift_passed": b_drift <= maximum_drift,
                "conservative_speedup": speedup,
                "speedup_passed": speedup >= minimum_speedup,
                "raw_exact": exact,
                "error_count": errors,
                "schedule_no_oracle": no_oracle,
                "same_node": same_node,
                "passed": passed,
            }
        )

    complete = [audit for audit in audits if audit.get("complete")]
    all_complete_pass = bool(complete) and all(audit["passed"] for audit in complete)
    enough = len(complete) >= minimum_brackets
    return {
        "kind": "strict-paired-dominance-not-a-drift-waiver",
        "bracket_count": len(brackets),
        "complete_bracket_count": len(complete),
        "minimum_brackets": minimum_brackets,
        "maximum_candidate_drift_fraction": maximum_drift,
        "minimum_speedup": minimum_speedup,
        "uses_means_or_medians": False,
        "brackets": audits,
        "passed": enough and all_complete_pass,
    }


def amdahl_audit(
    stage_speedup: float,
    *,
    eval_epoch_fraction: float = DEFAULT_EVAL_EPOCH_FRACTION,
) -> dict[str, float]:
    speedup = float(stage_speedup)
    fraction = float(eval_epoch_fraction)
    if not math.isfinite(speedup) or speedup <= 0:
        raise GateError("stage speedup must be positive and finite")
    if not math.isfinite(fraction) or not 0 < fraction < 1:
        raise GateError("eval epoch fraction must be strictly between zero and one")
    full_epoch_speedup = 1.0 / ((1.0 - fraction) + fraction / speedup)
    return {
        "eval_epoch_fraction": fraction,
        "eval_stage_speedup": speedup,
        "eval_stage_time_reduction_fraction": 1.0 - 1.0 / speedup,
        "full_epoch_speedup": full_epoch_speedup,
        "full_epoch_time_reduction_fraction": 1.0 - 1.0 / full_epoch_speedup,
        "full_epoch_infinite_eval_upper_bound": 1.0 / (1.0 - fraction),
    }


def _load_report(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if resolved.is_symlink() or not resolved.is_file():
        raise GateError(f"report is not a normal file: {resolved}")
    with resolved.open("r", encoding="utf-8") as stream:
        node = json.load(stream)
    if not isinstance(node, dict):
        raise GateError(f"report is not a JSON object: {resolved}")
    return node


def _extract_historical_bracket(
    report: Mapping[str, Any], *, bracket_id: str
) -> dict[str, Any]:
    performance = report.get("performance", {})
    exactness = report.get("exactness", {})
    a = (
        float(performance["a1_wall_seconds"]),
        float(performance["a2_wall_seconds"]),
    )
    b = (float(performance["b_wall_seconds"]),)
    group_metrics = report.get("b_node_global_scene_cache", {}).get(
        "group_metrics", ()
    )
    group_seconds = tuple(float(group["group_seconds"]) for group in group_metrics)
    if not group_seconds:
        raise GateError(f"historical bracket {bracket_id} has no B group metrics")
    errors = sum(
        int(report.get(name, -1))
        for name in ("a1_error_count", "b_error_count", "a2_error_count")
    )
    speedup = min(a) / b[0]
    return {
        "bracket_id": bracket_id,
        "a_seconds": list(a),
        "b_seconds": list(b),
        "a_drift_fraction": drift_fraction(a),
        "candidate_repeat_count": 1,
        "candidate_stability_auditable": False,
        "candidate_group_task_count": len(group_seconds),
        "candidate_group_work_sum_seconds": sum(group_seconds),
        "candidate_group_work_max_seconds": max(group_seconds),
        "conservative_same_run_speedup": speedup,
        "raw_exact": bool(exactness.get("all_exact", False)),
        "all_comparisons_cover_128": bool(
            exactness.get("all_comparisons_cover_128", False)
        ),
        "error_count": errors,
        "schedule_no_oracle": (
            report.get("schedule_uses_future_oracle") is False
            and report.get("schedule_uses_same_run_measurements") is False
        ),
    }


def historical_decision(
    r1_report: Mapping[str, Any],
    r3_report: Mapping[str, Any],
    *,
    eval_epoch_fraction: float = DEFAULT_EVAL_EPOCH_FRACTION,
) -> dict[str, Any]:
    brackets = [
        _extract_historical_bracket(r1_report, bracket_id="r1"),
        _extract_historical_bracket(r3_report, bracket_id="r3"),
    ]
    all_a = [value for bracket in brackets for value in bracket["a_seconds"]]
    all_b = [value for bracket in brackets for value in bracket["b_seconds"]]
    b_group_work = [
        bracket["candidate_group_work_sum_seconds"] for bracket in brackets
    ]
    paired_speedups = [
        bracket["conservative_same_run_speedup"] for bracket in brackets
    ]
    reasons: list[str] = []
    if any(bracket["a_drift_fraction"] > MAXIMUM_DRIFT_FRACTION for bracket in brackets):
        reasons.append("both historical A brackets violate the fixed 20% drift ceiling")
    if any(not bracket["candidate_stability_auditable"] for bracket in brackets):
        reasons.append("each historical bracket has only one B pass")
    if len(brackets) < MINIMUM_DOMINANCE_BRACKETS:
        reasons.append("strict dominance requires at least three independent brackets")
    if min(all_a) / max(all_b) < MINIMUM_SPEEDUP:
        reasons.append("cross-run fastest-A/slowest-B envelope does not dominate")

    min_paired = min(paired_speedups)
    max_paired = max(paired_speedups)
    return {
        "kind": "dexonomy-node-global-eval-offline-promotion-decision",
        "promotion_ready": not reasons,
        "decision": "do_not_promote_yet" if reasons else "eligible_for_integration",
        "reasons": reasons,
        "fixed_contract": {
            "maximum_drift_fraction": MAXIMUM_DRIFT_FRACTION,
            "minimum_speedup": MINIMUM_SPEEDUP,
            "persistent_pass_order": list(PERSISTENT_PASS_ORDER),
            "baseline_topology": "four concurrent coordinators x 42 persistent workers; fresh model per record",
            "candidate_topology": "one persistent 8-worker static scene-first chunk-5 pool",
            "pool_startup": "staged, measured separately, excluded from steady bracket (conservatively favours A)",
            "selection_and_schedule": "frozen before either executor; no timing oracle",
            "science": "all eight passes raw-byte exact; zero evaluator errors",
        },
        "historical_brackets": brackets,
        "historical_envelope": {
            "a_min_seconds": min(all_a),
            "a_max_seconds": max(all_a),
            "a_cross_run_drift_fraction": drift_fraction(all_a),
            "b_min_seconds": min(all_b),
            "b_max_seconds": max(all_b),
            "b_cross_run_drift_fraction": drift_fraction(all_b),
            "b_group_work_sum_seconds_by_run": b_group_work,
            "b_group_work_cross_run_drift_fraction": drift_fraction(b_group_work),
            "fastest_a_over_slowest_b": min(all_a) / max(all_b),
            "minimum_same_run_conservative_speedup": min_paired,
            "maximum_same_run_conservative_speedup": max_paired,
        },
        "amdahl_at_minimum_observed_paired_speedup": amdahl_audit(
            min_paired, eval_epoch_fraction=eval_epoch_fraction
        ),
        "amdahl_at_maximum_observed_paired_speedup": amdahl_audit(
            max_paired, eval_epoch_fraction=eval_epoch_fraction
        ),
        "amdahl_eval_only_upper_bound": amdahl_audit(
            1.0e300, eval_epoch_fraction=eval_epoch_fraction
        )["full_epoch_infinite_eval_upper_bound"],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r1-report", type=Path, default=DEFAULT_R1_REPORT)
    parser.add_argument("--r3-report", type=Path, default=DEFAULT_R3_REPORT)
    parser.add_argument(
        "--eval-epoch-fraction", type=float, default=DEFAULT_EVAL_EPOCH_FRACTION
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    decision = historical_decision(
        _load_report(args.r1_report),
        _load_report(args.r3_report),
        eval_epoch_fraction=args.eval_epoch_fraction,
    )
    print(json.dumps(decision, indent=2, sort_keys=True))
    return 0 if decision["promotion_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
