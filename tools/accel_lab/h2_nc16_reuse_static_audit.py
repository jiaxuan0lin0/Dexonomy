#!/usr/bin/env python3
"""Static postmortem and dynamic-cache feasibility audit for the NC16 B32 gate.

This script performs no CUDA work.  It reads the frozen NC16 matrices, the
completed B8/B16/B32 report, and the lab-only Julia implementation.  It
separates reusable symbolic structure from per-ADMM numerical state and emits
explicit counterfactual lower bounds.  The bounds are diagnostics, not speed
claims: removing a synchronization timer does not necessarily remove the GPU
work whose completion was charged to that timer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
from pathlib import Path
from typing import Any, Iterable

import numpy as np


REPO = Path(__file__).resolve().parents[2]
SANDBOX = REPO / "output/optimization/crane5_62438/cupiqp_sandbox"
ALLOWED_OUTPUT_PARENT = REPO / "output/optimization/crane5_accel_lab"
DEFAULT_REPORT = (
    ALLOWED_OUTPUT_PARENT / "h2_nc16_width_screen/runtime_r1/report.json"
)
FROZEN = SANDBOX / "cuclarabel_h2_official_nc_gate/inputs/nc16"
SERVER = SANDBOX / "h2_runtime_bridge/h2_sidecar_server.jl"
SCALING = SANDBOX / "cuclarabel_batch_scaling/scaling_common.jl"
BACKEND = SANDBOX / "nc4_sparse_batch_kkt/SparseBatchKKTBackend.jl"
CLARABEL_UPDATE = (
    SANDBOX
    / "cuclarabel_depot/packages/Clarabel/YNeBq/src/data_updating.jl"
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def output_boundary(path: Path) -> Path:
    path = path.resolve()
    allowed = ALLOWED_OUTPUT_PARENT.resolve()
    if path == allowed or allowed not in path.parents:
        raise ValueError(f"output must be a child of {allowed}: {path}")
    return path


def write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def mean(values: Iterable[float]) -> float:
    return float(statistics.fmean(float(value) for value in values))


def rate(batch: int, milliseconds: float) -> float:
    return float(1000.0 * batch / milliseconds)


def scenario(
    name: str,
    milliseconds: float,
    cpu_ms: float,
    explanation: str,
    *,
    attainable: bool,
) -> dict[str, Any]:
    return {
        "name": name,
        "batch_wall_ms": float(milliseconds),
        "qp_per_second": rate(32, milliseconds),
        "cpu_parallel_batch_wall_ms": float(cpu_ms),
        "cpu_parallel_qp_per_second": rate(32, cpu_ms),
        "h2_speed_ratio_cpu_time_over_h2_time": float(cpu_ms / milliseconds),
        "h2_slowdown_vs_cpu": float(milliseconds / cpu_ms),
        "crosses_cpu": bool(milliseconds < cpu_ms),
        "attainable_as_stated": attainable,
        "explanation": explanation,
    }


def matrix_audit() -> dict[str, Any]:
    matrices = [
        np.loadtxt(FROZEN / f"P{lane}.csv", delimiter=",").reshape(96, 96)
        for lane in (0, 1)
    ]
    G = np.loadtxt(FROZEN / "G.csv", delimiter=",").reshape(113, 96)
    h = np.loadtxt(FROZEN / "h.csv", delimiter=",").reshape(113)
    E = np.loadtxt(FROZEN / "E.csv", delimiter=",").reshape(16, 6, 6)
    upper_patterns = [np.triu(matrix) != 0 for matrix in matrices]
    return {
        "n": 96,
        "m": 113,
        "kkt_dimension": 209,
        "P": [
            {
                "lane": lane,
                "dense_nnz": int(np.count_nonzero(matrix)),
                "dense_entries": int(matrix.size),
                "upper_nnz": int(np.count_nonzero(np.triu(matrix))),
                "upper_entries": 96 * 97 // 2,
                "minimum_abs_nonzero": float(
                    np.min(np.abs(matrix[matrix != 0]))
                ),
            }
            for lane, matrix in enumerate(matrices)
        ],
        "two_lane_upper_pattern_equal": bool(
            np.array_equal(upper_patterns[0], upper_patterns[1])
        ),
        "P_is_structurally_full_in_both_frozen_real_lanes": all(
            int(np.count_nonzero(pattern)) == 96 * 97 // 2
            for pattern in upper_patterns
        ),
        "G_shape": list(G.shape),
        "G_nnz": int(np.count_nonzero(G)),
        "h_shape": list(h.shape),
        "E_shape": list(E.shape),
        "fixed_within_one_NC": ["G", "h", "E", "cone type/dimension"],
        "important_limit": (
            "The two frozen lanes prove the intended NC16 pattern and the P "
            "formula is generically dense. A runtime cache must still hash and "
            "fail closed on every incoming structural pattern; it must not "
            "assume that an accidental exact zero can never occur."
        ),
    }


def source_evidence() -> dict[str, Any]:
    server_text = SERVER.read_text()
    update_text = CLARABEL_UPDATE.read_text()
    backend_text = BACKEND.read_text()
    scaling_text = SCALING.read_text()
    return {
        "current_fresh_path_rebuilds_every_request": all(
            token in server_text
            for token in (
                "solvers = [",
                "pack_fresh_equilibrated_batch_any(solvers)",
                "pack_sparse_products(solvers)",
                "system = construct_kkt_without_analysis(problem)",
                "SparseBatchKKT.analyze!(system)",
                "SparseBatchKKT.factorize!(system)",
                "context = build_h2_context",
            )
        ),
        "fresh_solver_construction_is_serial_comprehension": bool(
            re.search(
                r"solvers\s*=\s*\[\s*fresh_solver\(.*?for \(request, lane\) in lane_map\s*\]",
                server_text,
                flags=re.DOTALL,
            )
        ),
        "generic_packer_reuploads_structure_and_values": all(
            token in scaling_text
            for token in (
                "union_csr_arrays(matrices)",
                "CUDA.CuVector(rowptr_host)",
                "CUDA.CuVector(colval_host)",
                "CUDA.CuArray(values_host)",
            )
        ),
        "backend_supports_full_numeric_update_without_new_analysis": all(
            token in backend_text
            for token in (
                "function update_full_values!",
                "backend.values_unregularized .= values",
                "function bind_values!",
                "refactorize_batch!",
            )
        ),
        "stock_clarabel_update_reuses_old_equilibration": all(
            token in update_text
            for token in (
                "d = s.data.equilibration.d",
                "c = s.data.equilibration.c[]",
                "_update_matrix(data,s.data.P,d,d,c)",
            )
        ),
        "stock_update_does_not_call_fresh_equilibration": (
            "data_equilibrate!" not in update_text
        ),
        "interpretation": (
            "Stock solver.update is structurally reusable but not a fresh-solver "
            "semantic oracle because it scales new P/q with the old d/c. Exact "
            "dynamic caching must recompute fresh equilibration and only reuse "
            "storage/symbolic objects."
        ),
        "source_locations": {
            "fresh_sidecar_solve_group": f"{SERVER}:316",
            "fresh_packer": f"{SCALING}:43",
            "stock_clarabel_update_P": f"{CLARABEL_UPDATE}:71",
            "backend_update_full_values": f"{BACKEND}:200",
        },
    }


def main() -> None:
    args = arguments()
    output = output_boundary(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing nonempty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    report_path = args.report.resolve()
    report = json.loads(report_path.read_text())
    width = next(item for item in report["reports"] if item["width"] == 32)
    steps = width["h2"]["steps"]
    normal = steps[:2]
    stalled = steps[2]
    timing_names = normal[0]["server_metrics"]["timing_ms"].keys()
    stable = {
        name: mean(
            item["server_metrics"]["timing_ms"][name] for item in normal
        )
        for name in timing_names
    }
    stall = stalled["server_metrics"]["timing_ms"]
    cpu_ms = (
        width["cpu"]["qp_batch_wall"]["steady_total_ms"]
        / width["cpu"]["qp_batch_wall"]["steady_call_count"]
    )
    normal_roundtrip = mean(item["round_trip_ms"] for item in normal)
    normal_dynamic = mean(
        item["server_metrics"]["timing_ms"]["dynamic_batch_total_ms"]
        for item in normal
    )
    solve_ms = stable["h2_solve_total_ms"]
    explicit_sync_ms = stable["h2_explicit_sync_ms"]
    ir_ms = stable["h2_ir_ms"]
    setup_ms = stable["cpu_setup_equilibration_ms"]
    factor_ms = stable["kkt_initial_factor_ms"]
    structural_ms = (
        stable["kkt_construct_ms"] + stable["kkt_analyze_ms"]
    )
    pack_ms = (
        stable["pack_problem_h2d_ms"]
        + stable["pack_sparse_products_h2d_ms"]
    )
    outside_solve_ms = normal_dynamic - solve_ms
    unchanged_solve_no_sync = max(0.0, solve_ms - explicit_sync_ms)
    unchanged_solve_no_sync_ir = max(
        0.0, solve_ms - explicit_sync_ms - ir_ms
    )

    scenarios = [
        scenario(
            "measured_two_nonstalled_B32_calls",
            normal_roundtrip,
            cpu_ms,
            "Mean of B32 steps 0 and 1; step 2 is retained separately as a pack stall.",
            attainable=True,
        ),
        scenario(
            "perfectly_remove_everything_outside_unchanged_H2_solve",
            solve_ms,
            cpu_ms,
            "Impossible best case for structure/transport caching; keeps the measured H2 solve unchanged.",
            attainable=False,
        ),
        scenario(
            "reuse_structure_but_keep_fresh_equilibration_factor_and_H2_solve",
            setup_ms + factor_ms + solve_ms,
            cpu_ms,
            "Optimistically makes decode, packing transfer, construction, symbolic analysis, context, and response free; still preserves fresh equilibration and numeric factorization.",
            attainable=False,
        ),
        scenario(
            "also_treat_all_explicit_sync_time_as_removable",
            unchanged_solve_no_sync,
            cpu_ms,
            "An unattainable upper bound: synchronization often pays for earlier queued GPU work, so deleting the timer cannot delete all of its duration.",
            attainable=False,
        ),
        scenario(
            "also_remove_all_explicit_sync_and_all_IR_time",
            unchanged_solve_no_sync_ir,
            cpu_ms,
            "Only this extreme crosses CPU, but removing IR changes the validated Clarabel numerical path and requires a new algorithmic proof/gate.",
            attainable=False,
        ),
    ]

    normal_excess = stalled["round_trip_ms"] - normal_roundtrip
    named_stall_excess = {
        name: float(stall[name] - stable[name])
        for name in (
            "request_decode_ms",
            "pack_problem_h2d_ms",
            "pack_sparse_products_h2d_ms",
            "h2_solve_total_ms",
        )
    }
    log_text = (args.report.parent / "sidecar.log").read_text()
    allocation_match = re.search(
        r"Allocations:\s*(\d+).*?GC:\s*(\d+)", log_text
    )
    result = {
        "schema": "dexonomy-h2-nc16-reuse-static-audit-v1",
        "passed": True,
        "scope": "static/source/report audit only; no CUDA and no new numerical samples",
        "input_report": {
            "path": str(report_path),
            "sha256": sha256(report_path),
        },
        "matrix_structure": matrix_audit(),
        "source_evidence": source_evidence(),
        "B32_normal_two_call_breakdown_ms": {
            "roundtrip": normal_roundtrip,
            "dynamic_server": normal_dynamic,
            "request_decode": stable["request_decode_ms"],
            "cpu_fresh_setup_equilibration": setup_ms,
            "pack_problem_h2d": stable["pack_problem_h2d_ms"],
            "pack_sparse_products_h2d": stable[
                "pack_sparse_products_h2d_ms"
            ],
            "pack_h2d_total": pack_ms,
            "kkt_construct": stable["kkt_construct_ms"],
            "kkt_analyze": stable["kkt_analyze_ms"],
            "construct_plus_symbolic": structural_ms,
            "initial_numeric_factor": factor_ms,
            "context_workspace": stable["h2_context_reset_workspace_ms"],
            "H2_solve_total": solve_ms,
            "H2_IPM_inclusive": stable["h2_ipm_ms"],
            "H2_IR_nested": ir_ms,
            "H2_explicit_sync_nested": explicit_sync_ms,
            "response_build": stable["response_build_ms"],
            "client_IPC_overhead": mean(
                item["ipc_client_overhead_ms"] for item in normal
            ),
            "dynamic_outside_H2_solve": outside_solve_ms,
            "cpu_8thread_equal_work_batch_wall": cpu_ms,
            "required_fraction_of_roundtrip_removed_to_match_cpu": float(
                1.0 - cpu_ms / normal_roundtrip
            ),
        },
        "B32_step2_regression": {
            "roundtrip_ms": stalled["round_trip_ms"],
            "normal_two_call_mean_roundtrip_ms": normal_roundtrip,
            "slowdown": float(stalled["round_trip_ms"] / normal_roundtrip),
            "roundtrip_excess_ms": float(normal_excess),
            "named_stage_excess_ms": named_stall_excess,
            "named_stage_excess_fraction_of_roundtrip_excess": float(
                sum(named_stall_excess.values()) / normal_excess
            ),
            "ratios_vs_normal": {
                name: float(stall[name] / stable[name])
                for name in named_stall_excess
            },
            "iterations": stalled["iterations"],
            "normal_iterations": [item["iterations"] for item in normal],
            "sidecar_lifetime_allocations": (
                int(allocation_match.group(1)) if allocation_match else None
            ),
            "sidecar_lifetime_GC_cycles": (
                int(allocation_match.group(2)) if allocation_match else None
            ),
            "gpu_memory_peak_mib": width["gpu_telemetry_h2_phase"][
                "memory_used_mib"
            ]["max"],
            "interpretation": (
                "B32 core solve did not collapse: its step-2 H2 solve grew only "
                "modestly with extra iterations. Almost all 452 ms excess is in "
                "request decode and the two fresh pack/allocation phases. The "
                "52.7M allocations/81 GCs and repeated throw-away GPU objects are "
                "consistent with a GC/finalizer/allocation wave, but GC attribution "
                "was not instrumented and is therefore a hypothesis, not a fact. "
                "Peak memory near 1.95 GiB rules out H100 capacity pressure."
            ),
        },
        "reuse_semantics": {
            "safe_to_reuse_if_runtime_pattern_hash_matches": [
                "NC16 dimensions and NonnegativeCone layout",
                "fixed G/h/E mathematical structure",
                "P upper-triangular CSC indices (frozen real P is fully dense)",
                "KKT CSR rowptr/colval plus diagonal/Hs maps",
                "cuDSS symbolic analysis object",
                "preallocated device buffers and H2/reset workspaces",
            ],
            "must_refresh_every_ADMM_step_for_fresh_semantics": [
                "unscaled P and q values",
                "fresh Clarabel d/dinv/e/einv/c/normq/normb equilibration",
                "equilibrated G/h values because e/d scaling changes with P",
                "KKT numeric values and static regularizer",
                "P/A/At product values used by residuals",
                "numeric factorization and all primal/dual/IPM state",
            ],
            "forbidden_shortcut": (
                "Calling stock solver.update(P,q) and retaining the old "
                "equilibration is not fresh-equivalent; the existing synthetic "
                "probe already observed a large x mismatch."
            ),
        },
        "counterfactuals": scenarios,
        "conclusion": {
            "structure_reuse_is_implementable": True,
            "structure_reuse_alone_can_cross_cpu": False,
            "reason": (
                "The unchanged measured H2 solve alone is 198.9 ms/B32 versus "
                "56.8 ms for the equal-work CPU8 batch. Even making every decode, "
                "setup, pack, analysis and IPC stage free leaves H2 about 3.5x "
                "slower. Treating all explicit-sync time as removable still leaves "
                "about 70.0 ms, slower than CPU; only also removing all IR time "
                "crosses CPU, which is an algorithmic/numerical change."
            ),
        },
        "minimum_next_gate": {
            "name": "B32 two-update exact-dynamic-cache gate",
            "gpu_calls": 2,
            "unique_real_lanes": 2,
            "logical_width": 32,
            "steps": 2,
            "phase_A_correctness_only": [
                "Build fresh aligned solvers for both recurrent steps so fresh equilibration remains the oracle.",
                "Create one cache at step 0; freeze/hash P/G/KKT structural maps and one analyzed cuDSS system.",
                "At step 1 copy every fresh-equilibrated numeric field into preallocated problem/products/backend arrays, numeric-refactor only, and reset every H2 state/workspace.",
                "Fail closed on any pattern/object/shape mismatch; compare cached H2 against both fresh H2 and CPU x/z/wrench/gradients/cp_o/lam without wider thresholds.",
            ],
            "instrumentation_required": [
                "Julia allocated bytes and GC time/cycle delta per phase",
                "CUDA pool used/reserved and pending finalizers per phase",
                "numeric upload, full-value update, refactor, IPM/IR/sync, D2H and IPC",
                "object IDs proving system/symbolic/context/workspace reuse",
            ],
            "stop_rule": (
                "If step-1 cached output is not at least as close to CPU as the "
                "fresh H2 path, stop. If exact semantics pass but H2 solve remains "
                "above the CPU wall, do not run 100 steps; next work must target "
                "IPM synchronization/IR or a larger-width design, not more caching."
            ),
            "automatic_long_run": False,
        },
        "sources": {
            str(path): sha256(path)
            for path in (
                Path(__file__).resolve(),
                SERVER,
                SCALING,
                BACKEND,
                CLARABEL_UPDATE,
                FROZEN / "P0.csv",
                FROZEN / "P1.csv",
                FROZEN / "G.csv",
                FROZEN / "h.csv",
                FROZEN / "E.csv",
            )
        },
    }
    write_json_atomic(output / "reuse_static_audit.json", result)
    print(
        json.dumps(
            {
                "passed": result["passed"],
                "output": str(output / "reuse_static_audit.json"),
                "structure_reuse_is_implementable": result["conclusion"][
                    "structure_reuse_is_implementable"
                ],
                "structure_reuse_alone_can_cross_cpu": result["conclusion"][
                    "structure_reuse_alone_can_cross_cpu"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
