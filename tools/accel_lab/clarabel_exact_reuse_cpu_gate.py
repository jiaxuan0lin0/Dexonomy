#!/usr/bin/env python3
"""Small real-data CPU gate for exact Clarabel structural reuse.

This is deliberately a lab-only gate.  It never imports Torch or Warp, never
uses CUDA, and never writes into production/template trees.  It answers four
separate questions without conflating them:

* which QP fields change along the real Sharpa ADMM call chain;
* which sparse objects can be reused while still constructing a *fresh*
  Clarabel solver for every QP;
* whether stock ``DefaultSolver.update`` is a valid fresh-solver oracle; and
* how much independent-QP scheduling can help inside one Python process.

Only two saved real QPs per official NC are solved.  Timing repeats reuse those
same inputs; they do not enlarge the scientific sample set.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import clarabel
import numpy as np
import scipy
import scipy.sparse


REPOSITORY = Path(__file__).resolve().parents[2]
SAFE_OUTPUT_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/clarabel_exact_reuse_cpu"
)
ARTIFACT_ROOT = (
    REPOSITORY
    / "output/optimization/crane5_62438/cupiqp_sandbox/"
    "clarabel_direct_sweep"
)
AGGREGATE_REPORT = ARTIFACT_ROOT / "clarabel_b32_final_aggregate.json"
P15_REPORT = (
    REPOSITORY
    / "output/optimization/crane5_62438/cupiqp_sandbox/"
    "b2_thread_parallel/scene330_p15_nc12_r1/report.json"
)
PRODUCTION_SOURCES = (
    REPOSITORY / "dexonomy/qp/qp_single.py",
    REPOSITORY / "dexonomy/op/gen_grasp_admm.py",
)
OFFICIAL_NCS = (2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 15, 16)
UNIQUE_SOLVES_PER_NC = 2
TIMING_REPEATS = 4
PIPELINE_NCS = (7, 16)
PIPELINE_LANES = 4
PIPELINE_REPEATS = 4


class GateError(RuntimeError):
    """A correctness or scope contract failed."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot(paths: Iterable[Path]) -> dict[str, str]:
    return {str(path.resolve()): sha256(path) for path in paths}


def output_boundary(path: Path) -> Path:
    path = path.resolve()
    allowed = SAFE_OUTPUT_PARENT.resolve()
    if path == allowed or allowed not in path.parents:
        raise GateError(f"output must be a child of {allowed}: {path}")
    if path.exists() and any(path.iterdir()):
        raise GateError(f"refusing nonempty output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def median(values: Iterable[float]) -> float:
    return float(statistics.median(float(value) for value in values))


def fresh_settings() -> Any:
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    return settings


@dataclasses.dataclass(frozen=True)
class RealFamily:
    nc: int
    path: Path
    P: np.ndarray
    q: np.ndarray
    G_dense: np.ndarray
    h: np.ndarray
    G_sparse: Any
    selected_paths: np.ndarray


def load_family(nc: int) -> RealFamily:
    path = ARTIFACT_ROOT / f"clarabel_b32_final_nc{nc}_matrices.npz"
    with np.load(path) as artifact:
        family = RealFamily(
            nc=nc,
            path=path,
            P=np.asarray(artifact["P"]),
            q=np.asarray(artifact["q"]),
            G_dense=np.asarray(artifact["G"]),
            h=np.asarray(artifact["h"]),
            G_sparse=scipy.sparse.csc_matrix(artifact["G"]),
            selected_paths=np.asarray(artifact["selected_paths"]),
        )
    expected_n = 6 * nc
    expected_m = 7 * nc + 1
    if family.P.shape != (64, expected_n, expected_n):
        raise GateError(f"unexpected P shape for NC{nc}: {family.P.shape}")
    if family.q.shape != (64, expected_n):
        raise GateError(f"unexpected q shape for NC{nc}: {family.q.shape}")
    if family.G_dense.shape != (expected_m, expected_n):
        raise GateError(f"unexpected G shape for NC{nc}: {family.G_dense.shape}")
    if family.h.shape != (expected_m,):
        raise GateError(f"unexpected h shape for NC{nc}: {family.h.shape}")
    return family


@dataclasses.dataclass(frozen=True)
class Outcome:
    status: str
    iterations: int
    x: np.ndarray
    z: np.ndarray
    s: np.ndarray
    obj_val: np.ndarray
    obj_val_dual: np.ndarray
    r_prim: np.ndarray
    r_dual: np.ndarray
    linear_solver: str
    linear_solver_threads: int


def outcome(result: Any, solver: Any) -> Outcome:
    info = solver.get_info()
    linear = info.linsolver
    return Outcome(
        status=str(result.status),
        iterations=int(result.iterations),
        x=np.asarray(result.x, dtype=np.float64),
        z=np.asarray(result.z, dtype=np.float64),
        s=np.asarray(result.s, dtype=np.float64),
        obj_val=np.asarray(result.obj_val, dtype=np.float64),
        obj_val_dual=np.asarray(result.obj_val_dual, dtype=np.float64),
        r_prim=np.asarray(result.r_prim, dtype=np.float64),
        r_dual=np.asarray(result.r_dual, dtype=np.float64),
        linear_solver=str(linear.name),
        linear_solver_threads=int(linear.threads),
    )


NUMERIC_OUTCOME_FIELDS = (
    "x",
    "z",
    "s",
    "obj_val",
    "obj_val_dual",
    "r_prim",
    "r_dual",
)


def compare_outcomes(reference: Outcome, candidate: Outcome) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    raw_exact = True
    max_abs = 0.0
    for name in NUMERIC_OUTCOME_FIELDS:
        left = np.asarray(getattr(reference, name))
        right = np.asarray(getattr(candidate, name))
        shape_equal = left.shape == right.shape
        dtype_equal = left.dtype == right.dtype
        bytes_equal = bool(
            shape_equal
            and dtype_equal
            and left.tobytes(order="C") == right.tobytes(order="C")
        )
        if shape_equal and left.size:
            error = float(np.max(np.abs(left - right)))
        elif shape_equal:
            error = 0.0
        else:
            error = float("inf")
        fields[name] = {
            "shape_equal": shape_equal,
            "dtype_equal": dtype_equal,
            "raw_bytes_equal": bytes_equal,
            "max_abs": error,
        }
        raw_exact = raw_exact and bytes_equal
        max_abs = max(max_abs, error)
    metadata_equal = all(
        (
            reference.status == candidate.status,
            reference.iterations == candidate.iterations,
            reference.linear_solver == candidate.linear_solver,
            reference.linear_solver_threads == candidate.linear_solver_threads,
        )
    )
    return {
        "raw_numeric_exact": raw_exact,
        "metadata_exact": metadata_equal,
        "all_exact": raw_exact and metadata_equal,
        "max_abs": max_abs,
        "reference_status": reference.status,
        "candidate_status": candidate.status,
        "reference_iterations": reference.iterations,
        "candidate_iterations": candidate.iterations,
        "fields": fields,
    }


def baseline_upper(P: np.ndarray) -> Any:
    # Literal production operation from qp_single._solve_qp_clarabel_fresh.
    return scipy.sparse.triu(
        scipy.sparse.csc_matrix(P), format="csc"
    )


def solve_with_objects(
    P_upper: Any,
    q: np.ndarray,
    family: RealFamily,
    cones: list[Any],
    settings: Any,
) -> Outcome:
    solver = clarabel.DefaultSolver(
        P_upper,
        q,
        family.G_sparse,
        family.h,
        cones,
        settings,
    )
    result = solver.solve()
    return outcome(result, solver)


def solve_baseline(P: np.ndarray, q: np.ndarray, family: RealFamily) -> Outcome:
    return solve_with_objects(
        baseline_upper(P),
        q,
        family,
        [clarabel.NonnegativeConeT(family.h.shape[0])],
        fresh_settings(),
    )


@dataclasses.dataclass
class ExactUpperWorkspace:
    """Mutable upper-CSC values with immutable per-NC index storage.

    The production P is generically dense in its upper triangle.  The gate
    nevertheless checks every call and fails closed to ``baseline_upper`` if
    an exact zero appears, because a zero changes the literal sparse input.
    One workspace belongs to one sequential lane and is never shared between
    concurrent solves.
    """

    n: int
    rows: np.ndarray
    cols: np.ndarray
    flat_offsets: np.ndarray
    indptr: np.ndarray
    data: np.ndarray
    matrix: Any
    hit_count: int = 0
    fallback_count: int = 0

    @classmethod
    def create(cls, n: int) -> "ExactUpperWorkspace":
        rows = np.concatenate(
            [np.arange(column + 1, dtype=np.int32) for column in range(n)]
        )
        cols = np.repeat(
            np.arange(n, dtype=np.int32), np.arange(1, n + 1)
        )
        flat_offsets = rows.astype(np.int64) * n + cols.astype(np.int64)
        indptr = np.concatenate(
            (
                np.asarray([0], dtype=np.int32),
                np.cumsum(np.arange(1, n + 1), dtype=np.int32),
            )
        )
        data = np.empty(rows.shape[0], dtype=np.float64)
        matrix = scipy.sparse.csc_matrix(
            (data, rows, indptr), shape=(n, n), copy=False
        )
        return cls(n, rows, cols, flat_offsets, indptr, data, matrix)

    def fill(self, P: np.ndarray) -> tuple[Any, bool]:
        if P.shape != (self.n, self.n) or P.dtype != np.float64:
            self.fallback_count += 1
            return baseline_upper(P), False
        np.take(P, self.flat_offsets, out=self.data)
        if not bool(np.all(self.data != 0.0)):
            self.fallback_count += 1
            return baseline_upper(P), False
        self.hit_count += 1
        return self.matrix, True


@dataclasses.dataclass
class ExactLane:
    family: RealFamily
    settings: Any
    cones: list[Any]
    workspace: ExactUpperWorkspace

    @classmethod
    def create(cls, family: RealFamily) -> "ExactLane":
        return cls(
            family=family,
            settings=fresh_settings(),
            cones=[clarabel.NonnegativeConeT(family.h.shape[0])],
            workspace=ExactUpperWorkspace.create(6 * family.nc),
        )

    def solve_a(self, P: np.ndarray, q: np.ndarray) -> Outcome:
        # Candidate A: settings/cones only; sparse conversion stays literal.
        return solve_with_objects(
            baseline_upper(P), q, self.family, self.cones, self.settings
        )

    def solve_b(self, P: np.ndarray, q: np.ndarray) -> tuple[Outcome, bool]:
        # Candidate B is cumulative: A plus exact upper-CSC storage reuse.
        P_upper, hit = self.workspace.fill(P)
        return (
            solve_with_objects(
                P_upper, q, self.family, self.cones, self.settings
            ),
            hit,
        )


def timed(call: Callable[[], Any]) -> tuple[Any, float]:
    started = time.perf_counter()
    value = call()
    return value, time.perf_counter() - started


def structural_audit(families: dict[int, RealFamily]) -> dict[str, Any]:
    per_nc: dict[str, Any] = {}
    for nc, family in families.items():
        n = 6 * nc
        upper = np.triu(family.P) != 0.0
        patterns = {item.tobytes(order="C") for item in upper}
        ranks = [int(np.linalg.matrix_rank(P)) for P in family.P]
        p_pair_changes = [
            not np.array_equal(family.P[index - 1], family.P[index])
            for index in range(1, len(family.P))
        ]
        q_pair_changes = [
            not np.array_equal(family.q[index - 1], family.q[index])
            for index in range(1, len(family.q))
        ]
        per_nc[str(nc)] = {
            "real_saved_qps_scanned": int(len(family.P)),
            "variables": n,
            "constraints": int(family.h.shape[0]),
            "upper_entries": n * (n + 1) // 2,
            "upper_nnz_min": int(upper.reshape(len(upper), -1).sum(axis=1).min()),
            "upper_nnz_max": int(upper.reshape(len(upper), -1).sum(axis=1).max()),
            "unique_upper_patterns": len(patterns),
            "all_upper_entries_nonzero": bool(np.all(upper)),
            "rank_min": min(ranks),
            "rank_max": max(ranks),
            "rank_formula_bound": 6,
            "all_adjacent_P_differ": all(p_pair_changes),
            "all_adjacent_q_differ": all(q_pair_changes),
            "G_sha256": hashlib.sha256(
                family.G_dense.tobytes(order="C")
            ).hexdigest(),
            "h_sha256": hashlib.sha256(
                family.h.tobytes(order="C")
            ).hexdigest(),
        }
    return {
        "per_nc": per_nc,
        "interpretation": {
            "fixed_within_nc": [
                "dimensions",
                "G/A constraint matrix",
                "h/b bound vector",
                "E friction-pyramid matrix",
                "NonnegativeCone type and dimension",
                "observed upper-CSC P index pattern",
            ],
            "changes_each_real_qp": [
                "contact positions and normals",
                "grasp/param2force matrix F",
                "P = F.T @ F values",
                "q = gravity @ F values",
                "fresh Clarabel equilibration, numeric factorization and IPM state",
            ],
            "grouping_key": "NC plus exact P/G sparse-pattern fingerprints",
            "low_rank_limit": (
                "P is a Gram matrix of a 6-by-(6*NC) F, so rank(P)<=6; "
                "exploiting Woodbury/low-rank algebra changes factorization "
                "order and is not a raw-exact Clarabel optimization."
            ),
        },
    }


def cumulative_exact_gate(
    families: dict[int, RealFamily], weights: dict[int, int]
) -> dict[str, Any]:
    exact_a: list[dict[str, Any]] = []
    exact_b: list[dict[str, Any]] = []
    times: dict[int, dict[str, list[float]]] = {
        nc: {
            "baseline_before": [],
            "candidate_a_before": [],
            "candidate_b": [],
            "candidate_a_after": [],
            "baseline_after": [],
        }
        for nc in OFFICIAL_NCS
    }
    workspace_hits: dict[int, int] = {}
    workspace_fallbacks: dict[int, int] = {}

    for nc in OFFICIAL_NCS:
        family = families[nc]
        lane = ExactLane.create(family)
        for repeat in range(TIMING_REPEATS):
            for index in range(UNIQUE_SOLVES_PER_NC):
                P = family.P[index]
                q = family.q[index]
                reference, elapsed = timed(lambda: solve_baseline(P, q, family))
                times[nc]["baseline_before"].append(elapsed)

                candidate_a_1, elapsed = timed(lambda: lane.solve_a(P, q))
                times[nc]["candidate_a_before"].append(elapsed)

                (candidate_b, hit), elapsed = timed(lambda: lane.solve_b(P, q))
                times[nc]["candidate_b"].append(elapsed)

                candidate_a_2, elapsed = timed(lambda: lane.solve_a(P, q))
                times[nc]["candidate_a_after"].append(elapsed)

                reference_after, elapsed = timed(
                    lambda: solve_baseline(P, q, family)
                )
                times[nc]["baseline_after"].append(elapsed)

                for label, value, destination in (
                    ("A-before", candidate_a_1, exact_a),
                    ("A-after", candidate_a_2, exact_a),
                    ("B", candidate_b, exact_b),
                    ("baseline-after", reference_after, exact_a),
                ):
                    comparison = compare_outcomes(reference, value)
                    destination.append(
                        {
                            "nc": nc,
                            "sample": index,
                            "repeat": repeat,
                            "label": label,
                            "workspace_hit": hit if label == "B" else None,
                            **comparison,
                        }
                    )
        workspace_hits[nc] = lane.workspace.hit_count
        workspace_fallbacks[nc] = lane.workspace.fallback_count

    per_nc: dict[str, Any] = {}
    weighted_baseline = 0.0
    weighted_a = 0.0
    weighted_b = 0.0
    total_weight = 0
    for nc in OFFICIAL_NCS:
        values = times[nc]
        baseline_seconds = median(
            [
                (before + after) / 2.0
                for before, after in zip(
                    values["baseline_before"], values["baseline_after"]
                )
            ]
        )
        candidate_a_seconds = median(
            [
                (before + after) / 2.0
                for before, after in zip(
                    values["candidate_a_before"],
                    values["candidate_a_after"],
                )
            ]
        )
        candidate_b_seconds = median(values["candidate_b"])
        per_nc[str(nc)] = {
            "unique_real_qps": UNIQUE_SOLVES_PER_NC,
            "timing_repeats": TIMING_REPEATS,
            "baseline_bracket_median_seconds": baseline_seconds,
            "candidate_a_median_seconds": candidate_a_seconds,
            "candidate_b_median_seconds": candidate_b_seconds,
            "candidate_a_speedup": baseline_seconds / candidate_a_seconds,
            "candidate_b_cumulative_speedup": baseline_seconds
            / candidate_b_seconds,
            "workspace_hits": workspace_hits[nc],
            "workspace_fallbacks": workspace_fallbacks[nc],
            "official_weight": weights[nc],
        }
        weighted_baseline += weights[nc] * baseline_seconds
        weighted_a += weights[nc] * candidate_a_seconds
        weighted_b += weights[nc] * candidate_b_seconds
        total_weight += weights[nc]

    all_a_exact = all(item["all_exact"] for item in exact_a)
    all_b_exact = all(item["all_exact"] for item in exact_b)
    no_fallback = all(value == 0 for value in workspace_fallbacks.values())
    return {
        "candidate_a": {
            "name": "reuse_read_only_settings_and_cone_objects",
            "fresh_solver_each_qp": True,
            "fresh_equilibration_each_qp": True,
            "all_full_Clarabel_outcomes_raw_exact": all_a_exact,
        },
        "candidate_b": {
            "name": "A_plus_lane_local_exact_upper_CSC_workspace",
            "fresh_solver_each_qp": True,
            "fresh_equilibration_each_qp": True,
            "fallback_on_nonfull_pattern": True,
            "all_full_Clarabel_outcomes_raw_exact": all_b_exact,
            "all_observed_calls_used_workspace": no_fallback,
        },
        "per_nc": per_nc,
        "official_weighted": {
            "baseline_seconds_per_weighted_qp": weighted_baseline / total_weight,
            "candidate_a_seconds_per_weighted_qp": weighted_a / total_weight,
            "candidate_b_seconds_per_weighted_qp": weighted_b / total_weight,
            "candidate_a_component_speedup": weighted_baseline / weighted_a,
            "candidate_b_cumulative_component_speedup": weighted_baseline
            / weighted_b,
        },
        "correctness": {
            "candidate_a_comparisons": len(exact_a),
            "candidate_b_comparisons": len(exact_b),
            "candidate_a_all_exact": all_a_exact,
            "candidate_b_all_exact": all_b_exact,
            "candidate_a_max_abs": max(item["max_abs"] for item in exact_a),
            "candidate_b_max_abs": max(item["max_abs"] for item in exact_b),
            "workspace_fallbacks": {
                str(key): value for key, value in workspace_fallbacks.items()
            },
        },
    }


def phase_breakdown(
    families: dict[int, RealFamily], weights: dict[int, int]
) -> dict[str, Any]:
    """Bound structural upside without pretending constructor == symbolic work."""

    per_nc: dict[str, Any] = {}
    weighted: dict[str, float] = {
        "baseline_upper_CSC": 0.0,
        "baseline_settings_cone": 0.0,
        "baseline_constructor": 0.0,
        "baseline_solve": 0.0,
        "candidate_fill_check": 0.0,
        "candidate_constructor": 0.0,
        "candidate_solve": 0.0,
    }
    total_weight = 0
    comparisons: list[dict[str, Any]] = []
    for nc in OFFICIAL_NCS:
        family = families[nc]
        lane = ExactLane.create(family)
        samples: dict[str, list[float]] = {name: [] for name in weighted}
        for _ in range(TIMING_REPEATS):
            for index in range(UNIQUE_SOLVES_PER_NC):
                P, q = family.P[index], family.q[index]

                started = time.perf_counter()
                P_upper = baseline_upper(P)
                after_upper = time.perf_counter()
                settings = fresh_settings()
                cones = [clarabel.NonnegativeConeT(family.h.shape[0])]
                after_scaffold = time.perf_counter()
                solver = clarabel.DefaultSolver(
                    P_upper,
                    q,
                    family.G_sparse,
                    family.h,
                    cones,
                    settings,
                )
                after_constructor = time.perf_counter()
                reference = outcome(solver.solve(), solver)
                after_solve = time.perf_counter()
                samples["baseline_upper_CSC"].append(after_upper - started)
                samples["baseline_settings_cone"].append(
                    after_scaffold - after_upper
                )
                samples["baseline_constructor"].append(
                    after_constructor - after_scaffold
                )
                samples["baseline_solve"].append(after_solve - after_constructor)

                started = time.perf_counter()
                candidate_upper, hit = lane.workspace.fill(P)
                after_fill = time.perf_counter()
                if not hit:
                    raise GateError(f"phase gate workspace fallback NC{nc}")
                candidate_solver = clarabel.DefaultSolver(
                    candidate_upper,
                    q,
                    family.G_sparse,
                    family.h,
                    lane.cones,
                    lane.settings,
                )
                after_constructor = time.perf_counter()
                candidate = outcome(candidate_solver.solve(), candidate_solver)
                after_solve = time.perf_counter()
                samples["candidate_fill_check"].append(after_fill - started)
                samples["candidate_constructor"].append(
                    after_constructor - after_fill
                )
                samples["candidate_solve"].append(
                    after_solve - after_constructor
                )
                comparisons.append(compare_outcomes(reference, candidate))

        medians = {name: median(values) for name, values in samples.items()}
        baseline_total = sum(
            medians[name]
            for name in (
                "baseline_upper_CSC",
                "baseline_settings_cone",
                "baseline_constructor",
                "baseline_solve",
            )
        )
        candidate_total = sum(
            medians[name]
            for name in (
                "candidate_fill_check",
                "candidate_constructor",
                "candidate_solve",
            )
        )
        per_nc[str(nc)] = {
            "median_seconds": medians,
            "baseline_sum_of_phase_medians": baseline_total,
            "candidate_sum_of_phase_medians": candidate_total,
            "candidate_component_speedup": baseline_total / candidate_total,
            "baseline_constructor_fraction": medians[
                "baseline_constructor"
            ]
            / baseline_total,
            "baseline_solve_fraction": medians["baseline_solve"]
            / baseline_total,
            "impossible_zero_entire_constructor_upper_bound": baseline_total
            / medians["candidate_solve"],
        }
        weight = weights[nc]
        total_weight += weight
        for name, value in medians.items():
            weighted[name] += weight * value

    weighted = {name: value / total_weight for name, value in weighted.items()}
    baseline_total = sum(
        weighted[name]
        for name in (
            "baseline_upper_CSC",
            "baseline_settings_cone",
            "baseline_constructor",
            "baseline_solve",
        )
    )
    candidate_total = sum(
        weighted[name]
        for name in (
            "candidate_fill_check",
            "candidate_constructor",
            "candidate_solve",
        )
    )
    return {
        "per_nc": per_nc,
        "official_weighted_median_phase_seconds": weighted,
        "official_weighted": {
            "baseline_sum_of_phase_medians": baseline_total,
            "candidate_sum_of_phase_medians": candidate_total,
            "candidate_component_speedup": baseline_total / candidate_total,
            "baseline_upper_CSC_fraction": weighted["baseline_upper_CSC"]
            / baseline_total,
            "baseline_settings_cone_fraction": weighted[
                "baseline_settings_cone"
            ]
            / baseline_total,
            "baseline_constructor_fraction": weighted[
                "baseline_constructor"
            ]
            / baseline_total,
            "baseline_solve_fraction": weighted["baseline_solve"]
            / baseline_total,
            "impossible_zero_entire_constructor_upper_bound": baseline_total
            / weighted["candidate_solve"],
        },
        "all_full_Clarabel_outcomes_raw_exact": all(
            item["all_exact"] for item in comparisons
        ),
        "comparison_count": len(comparisons),
        "constructor_warning": (
            "DefaultSolver construction includes data formatting, fresh "
            "equilibration, KKT assembly, symbolic analysis and initial numeric "
            "factorization. Only part of it is structurally reusable. Treating "
            "the entire constructor as zero is deliberately impossible and is "
            "only an upper bound on a custom symbolic-cache fork."
        ),
    }


def update_no_go(families: dict[int, RealFamily]) -> dict[str, Any]:
    per_nc: dict[str, Any] = {}
    for nc in (2, 7, 16):
        family = families[nc]
        P_a, q_a = family.P[0], family.q[0]
        P_b, q_b = family.P[1], family.q[1]
        fresh_a = solve_baseline(P_a, q_a, family)
        fresh_b = solve_baseline(P_b, q_b, family)
        settings = fresh_settings()
        solver = clarabel.DefaultSolver(
            baseline_upper(P_a),
            q_a,
            family.G_sparse,
            family.h,
            [clarabel.NonnegativeConeT(family.h.shape[0])],
            settings,
        )
        initial = outcome(solver.solve(), solver)
        allowed = bool(solver.is_data_update_allowed())
        solver.update(P=baseline_upper(P_b), q=q_b)
        updated_b = outcome(solver.solve(), solver)
        solver.update(P=baseline_upper(P_a), q=q_a)
        restored_a = outcome(solver.solve(), solver)
        per_nc[str(nc)] = {
            "update_allowed": allowed,
            "initial_A_vs_fresh_A": compare_outcomes(fresh_a, initial),
            "updated_B_vs_fresh_B": compare_outcomes(fresh_b, updated_b),
            "restored_A_vs_fresh_A": compare_outcomes(fresh_a, restored_a),
        }
    all_dynamic_exact = all(
        item[phase]["all_exact"]
        for item in per_nc.values()
        for phase in ("updated_B_vs_fresh_B", "restored_A_vs_fresh_A")
    )
    return {
        "sequence": "A -> B -> A, two distinct saved real QPs per NC",
        "has_public_warm_start_method": hasattr(
            clarabel.DefaultSolver, "warm_start"
        ),
        "stock_update_all_fresh_exact": all_dynamic_exact,
        "per_nc": per_nc,
        "decision": "reject_stock_update" if not all_dynamic_exact else "unexpected_pass",
        "reason": (
            "The public update path reuses solver-owned scaling/state rather than "
            "reconstructing the original fresh-solver boundary.  A custom "
            "Clarabel update_fresh API would have to recompute equilibration, "
            "reset all IPM state, refresh numeric KKT values, and reuse only "
            "the symbolic/index objects."
        ),
    }


def faer_no_go(family: RealFamily) -> dict[str, Any]:
    per_sample: list[dict[str, Any]] = []
    for index in range(UNIQUE_SOLVES_PER_NC):
        P, q = family.P[index], family.q[index]
        reference = solve_baseline(P, q, family)
        settings = fresh_settings()
        settings.direct_solve_method = "faer"
        candidate = solve_with_objects(
            baseline_upper(P),
            q,
            family,
            [clarabel.NonnegativeConeT(family.h.shape[0])],
            settings,
        )
        per_sample.append(
            {"sample": index, **compare_outcomes(reference, candidate)}
        )
    exact = all(item["all_exact"] for item in per_sample)
    return {
        "nc": family.nc,
        "samples": per_sample,
        "all_exact": exact,
        "decision": "reject_for_strict_path" if not exact else "candidate",
        "reason": (
            "Faer changes the linear-solver reduction/factorization order; it is "
            "not the original qdldl numerical path even when errors are tiny."
        ),
    }


def one_process_pipeline(families: dict[int, RealFamily]) -> dict[str, Any]:
    reports: dict[str, Any] = {}
    for nc in PIPELINE_NCS:
        family = families[nc]
        lanes = [ExactLane.create(family) for _ in range(PIPELINE_LANES)]
        references = [
            solve_baseline(family.P[index], family.q[index], family)
            for index in range(PIPELINE_LANES)
        ]

        def run_lane(index: int) -> Outcome:
            value, hit = lanes[index].solve_b(
                family.P[index], family.q[index]
            )
            if not hit:
                raise GateError(f"unexpected workspace fallback NC{nc} lane{index}")
            return value

        widths: dict[str, Any] = {}
        for width in (1, 2, 4):
            durations: list[float] = []
            comparisons: list[dict[str, Any]] = []
            if width == 1:
                executor = None
            else:
                executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=width
                )
            try:
                # One untimed warm wave, then a tiny repeated timing set.
                if executor is None:
                    [run_lane(index) for index in range(PIPELINE_LANES)]
                else:
                    list(executor.map(run_lane, range(PIPELINE_LANES)))
                for _ in range(PIPELINE_REPEATS):
                    started = time.perf_counter()
                    if executor is None:
                        values = [
                            run_lane(index) for index in range(PIPELINE_LANES)
                        ]
                    else:
                        values = list(
                            executor.map(run_lane, range(PIPELINE_LANES))
                        )
                    durations.append(time.perf_counter() - started)
                    comparisons.extend(
                        compare_outcomes(reference, candidate)
                        for reference, candidate in zip(references, values)
                    )
            finally:
                if executor is not None:
                    executor.shutdown(wait=True)
            widths[str(width)] = {
                "median_wave_seconds": median(durations),
                "qps_per_second": PIPELINE_LANES / median(durations),
                "all_outcomes_raw_exact": all(
                    item["all_exact"] for item in comparisons
                ),
                "comparisons": len(comparisons),
            }
        sequential = widths["1"]["median_wave_seconds"]
        for value in widths.values():
            value["speedup_vs_one_thread"] = sequential / value[
                "median_wave_seconds"
            ]
        reports[str(nc)] = {
            "unique_real_qps": PIPELINE_LANES,
            "one_process": True,
            "one_lane_local_workspace_per_concurrent_qp": True,
            "widths": widths,
        }
    return {
        "reports": reports,
        "scope_warning": (
            "This is independent solver-only scheduling on an unreserved login "
            "CPU, not an end-to-end or deployment claim. Production already has "
            "outer scene workers; a central bounded queue must be tested under "
            "the real p15/p24 CPU allocation to avoid oversubscription."
        ),
    }


def endpoint_projection(
    component_speedup: float, p15: dict[str, Any]
) -> dict[str, Any]:
    timings = p15["baseline"]["runtime_metrics"]["timings_seconds"]
    clarabel = float(timings["qp_clarabel_direct_seconds"])
    admm = float(timings["admm_total_seconds"])
    input_wall = float(timings["input_wall_seconds"])

    def amdahl(fraction: float) -> float:
        return 1.0 / (1.0 - fraction + fraction / component_speedup)

    measured_admm_fraction = clarabel / admm
    measured_input_fraction = clarabel / input_wall
    return {
        "component": "fresh CPU Clarabel call only",
        "component_speedup": component_speedup,
        "source_report": str(P15_REPORT),
        "source_report_sha256": sha256(P15_REPORT),
        "p15_summed_worker_time_fractions": {
            "clarabel_over_admm": measured_admm_fraction,
            "clarabel_over_input_wall": measured_input_fraction,
        },
        "Amdahl_upper_bounds_if_no_new_overhead": {
            "admm_speedup": amdahl(measured_admm_fraction),
            "grasp_input_speedup": amdahl(measured_input_fraction),
            "sensitivity_if_Clarabel_fraction_0.424": amdahl(0.424),
        },
        "not_included": [
            "GPU preprocess/residual/backward",
            "mesh queries",
            "MuJoCo",
            "hand projection",
            "init/eval and epoch I/O",
            "any queue/IPC/waiting overhead",
        ],
    }


def prior_parallel_evidence(aggregate: dict[str, Any]) -> dict[str, Any]:
    methods = aggregate["methods"]
    return {
        "source": str(AGGREGATE_REPORT),
        "source_sha256": sha256(AGGREGATE_REPORT),
        "wrapper_sequential_weighted_qps": methods["wrapper_seq"][
            "production_weighted_effective_samples_per_second"
        ],
        "fresh_direct_thread4_weighted_qps": methods["direct_thread_4"][
            "production_weighted_effective_samples_per_second"
        ],
        "fresh_direct_thread4_component_speedup_vs_wrapper": methods[
            "direct_thread_4"
        ]["production_weighted_speedup_vs_wrapper_seq"],
        "per_nc_best_exact_diagnostic_component_speedup": aggregate[
            "per_nc_best_exact_diagnostic_upper_bound"
        ]["production_weighted_speedup_vs_wrapper_seq"],
        "warning": aggregate["per_nc_best_exact_diagnostic_upper_bound"][
            "warning"
        ],
        "interpretation": (
            "Independent fresh Clarabel QPs can be scheduled concurrently without "
            "changing per-QP arithmetic, but this is component throughput. The "
            "production outer worker pool already supplies concurrency."
        ),
    }


def call_chain_contract() -> dict[str, Any]:
    return {
        "source_locations": {
            "ADMM_loop": "dexonomy/op/gen_grasp_admm.py:1018",
            "project_position_normal": "dexonomy/op/gen_grasp_admm.py:1027",
            "QP_call": "dexonomy/op/gen_grasp_admm.py:1039",
            "object_feedback_update": "dexonomy/op/gen_grasp_admm.py:1068",
            "hand_projection_and_MuJoCo": "dexonomy/op/gen_grasp_admm.py:1084",
            "dual_feedback": "dexonomy/op/gen_grasp_admm.py:1131",
            "fixed_constraint_cache": "dexonomy/qp/qp_single.py:491",
            "P_q_formula": "dexonomy/qp/qp_single.py:274",
            "fresh_solver_boundary": "dexonomy/qp/qp_single.py:211",
        },
        "per_ADMM_object_step": {
            "P": "changes: contact position/normal -> grasp F -> F.T@F",
            "q": "changes: gravity@F",
            "A_or_G": "fixed for one NC and friction coefficient",
            "b_or_h": "fixed for one NC",
            "cone": "fixed NonnegativeCone(7*NC+1)",
            "NC": "fixed within one template/sample; differs across template families",
        },
        "causal_feedback": (
            "Clarabel x changes the residual/backward gradient, which updates cp_o; "
            "mesh projection, Sharpa projection, MuJoCo and the dual update then "
            "feed the next ADMM step. Therefore warm-start/update differences are "
            "closed-loop semantic differences, not isolated harmless noise."
        ),
    }


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    output_dir = output_boundary(args.output_dir)
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        raise GateError(
            "CPU-only gate requires CUDA_VISIBLE_DEVICES empty or -1"
        )

    families = {nc: load_family(nc) for nc in OFFICIAL_NCS}
    input_paths = tuple(family.path for family in families.values()) + (
        AGGREGATE_REPORT,
        P15_REPORT,
    )
    before = snapshot(PRODUCTION_SOURCES + input_paths)
    aggregate = json.loads(AGGREGATE_REPORT.read_text())
    p15 = json.loads(P15_REPORT.read_text())
    weights = {
        int(key): int(value)
        for key, value in aggregate["production_weights"].items()
    }

    structure = structural_audit(families)
    cumulative = cumulative_exact_gate(families, weights)
    phases = phase_breakdown(families, weights)
    update = update_no_go(families)
    faer = faer_no_go(families[16])
    pipeline = one_process_pipeline(families)
    component_speedup = cumulative["official_weighted"][
        "candidate_b_cumulative_component_speedup"
    ]
    endpoint = endpoint_projection(component_speedup, p15)
    after = snapshot(PRODUCTION_SOURCES + input_paths)
    immutable = before == after

    exact_pass = all(
        (
            cumulative["candidate_a"][
                "all_full_Clarabel_outcomes_raw_exact"
            ],
            cumulative["candidate_b"][
                "all_full_Clarabel_outcomes_raw_exact"
            ],
            cumulative["candidate_b"][
                "all_observed_calls_used_workspace"
            ],
            all(
                width["all_outcomes_raw_exact"]
                for report in pipeline["reports"].values()
                for width in report["widths"].values()
            ),
            phases["all_full_Clarabel_outcomes_raw_exact"],
            immutable,
        )
    )
    unsafe_rejected = (
        update["decision"] == "reject_stock_update"
        and faer["decision"] == "reject_for_strict_path"
    )
    report = {
        "schema": "dexonomy-clarabel-exact-reuse-cpu-gate-v1",
        "passed": exact_pass and unsafe_rejected,
        "decision": (
            "go_lab_exact_CSC_workspace_then_real_endpoint_gate"
            if exact_pass and unsafe_rejected
            else "stop"
        ),
        "scope": {
            "cpu_only": True,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "unique_real_qps_solved_per_official_nc": UNIQUE_SOLVES_PER_NC,
            "official_nc_count": len(OFFICIAL_NCS),
            "no_production_edit": True,
            "no_template_edit": True,
            "no_git": True,
            "component_not_endpoint": True,
        },
        "versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "clarabel": clarabel.__version__,
        },
        "call_chain": call_chain_contract(),
        "matrix_structure": structure,
        "cumulative_exact_gate": cumulative,
        "phase_breakdown": phases,
        "stock_update_no_go": update,
        "faer_no_go": faer,
        "single_process_multi_qp": pipeline,
        "prior_parallel_evidence": prior_parallel_evidence(aggregate),
        "component_to_endpoint": endpoint,
        "symbolic_numeric_reuse": {
            "safe_now": [
                "settings and cone descriptions",
                "G/h sparse objects",
                "per-NC upper-CSC P indices and lane-local value buffer",
            ],
            "not_safe_through_public_API": [
                "DefaultSolver.update across changing P/q",
                "warm start (no public method and not fresh semantics)",
                "numeric factorization or IPM variables",
            ],
            "custom_Clarabel_fork_minimum_contract": [
                "group by NC plus exact P/G structural fingerprints",
                "reuse only CSC/KKT index maps and qdldl symbolic analysis",
                "recompute original fresh equilibration for every P/q",
                "refresh all numeric KKT values/factorizations",
                "reset every primal/dual/IPM/refinement variable",
                "retain qdldl and original operation order",
                "A->B->A compare x/z/s/scalars/status/iterations raw bytes",
            ],
            "why_not_tens_fold": (
                "The safe workspace removes Python/SciPy sparse scaffolding only. "
                "Fresh equilibration plus repeated numeric KKT factorization and "
                "IPM iterations remain. Even a perfect symbolic cache cannot make "
                "those mandatory numerical stages free; low-rank/Woodbury or a "
                "different linear solver changes the original reduction order."
            ),
        },
        "next_gate": {
            "name": "one-H100 real full-QP endpoint A/B/A",
            "GPU_requirement": "one H100 only; no wide run",
            "samples": "two real scenes for NC2, NC7, NC16; 3 ADMM steps each",
            "baseline": "current exact CUDA islands plus fresh Clarabel",
            "candidate": (
                "baseline plus per-worker candidate A+B; fresh Clarabel remains"
            ),
            "exactness": (
                "raw P CSC, q/G/h, x/z/s, residual, backward gradients, cp_o, "
                "cp_h and lam at every step; A->B->A"
            ),
            "promotion": (
                "only if exact and full QP endpoint improves >=1.03 without "
                "increasing fallback/failure counts"
            ),
            "custom_fork_afterward": (
                "Only if phase timing shows constructor/symbolic setup still large "
                "enough to justify a fresh-equilibrating qdldl symbolic-cache API."
            ),
        },
        "immutability": {
            "passed": immutable,
            "before": before,
            "after": after,
        },
    }
    write_json_atomic(output_dir / "report.json", report)
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "decision": report["decision"],
                "component_speedup": component_speedup,
                "stock_update_decision": update["decision"],
                "output": str(output_dir / "report.json"),
            },
            sort_keys=True,
        )
    )
    if not report["passed"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
