#!/usr/bin/env python3
"""Static/CPU gate and launch contract for the lab-only B32 sync A/B."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
LAB = REPO / "tools/accel_lab"
OUT_ROOT = REPO / "output/optimization/crane5_accel_lab"
ADAPTER = LAB / "h2_b32_sync_ab_adapter.jl"
AB_SERVER = LAB / "h2_b32_sync_ab_sidecar.jl"
AB_DRIVER = LAB / "h2_b32_sync_ab_gate.py"
AB_LAUNCHER = LAB / "run_h2_b32_sync_ab_gate.sh"
CACHE_SERVER = LAB / "h2_nc16_dynamic_cache_sidecar.jl"
RUNTIME_R3 = OUT_ROOT / "h2_nc16_dynamic_cache/runtime_r3/report.json"
ASYNC_DESIGN = REPO / (
    "output/optimization/crane5_62438/cupiqp_sandbox/"
    "cuclarabel_async_kkt/DESIGN.md"
)
CPU_SMOKE = OUT_ROOT / "h2_b32_sync_ab/cpu_autograd_smoke_r6/report.json"
SIGNATURE_CPU = OUT_ROOT / "h2_b32_sync_ab/signature_protocol_cpu_r1/report.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if OUT_ROOT.resolve() not in output.parents or output.exists():
        raise SystemExit("output must be a new child of crane5_accel_lab")

    adapter = ADAPTER.read_text()
    adapter_compact = "".join(adapter.split())
    ab_server = AB_SERVER.read_text()
    ab_server_compact = "".join(ab_server.split())
    ab_driver = AB_DRIVER.read_text()
    cache = CACHE_SERVER.read_text()
    runtime_envelope = json.loads(RUNTIME_R3.read_text())
    runtime = runtime_envelope["report"]
    cpu_smoke = json.loads(CPU_SMOKE.read_text())
    signature_cpu = json.loads(SIGNATURE_CPU.read_text())
    required = {
        "process_local": "process-local" in adapter.lower(),
        "async_solve_only": '"solve",b.cudss_solver' in adapter_compact
        and "asynchronous=true" in adapter_compact,
        "event_on_current_stream": "CUDA.record(event,CUDA.stream())" in adapter_compact,
        "event_host_wait": "CUDA.synchronize(event)" in adapter,
        "task_fail_closed": "changed Julia task" in adapter,
        "stream_fail_closed": "changed CUDA stream" in adapter,
        "analysis_stays_blocking": '"analysis_async"=>false' in adapter_compact,
        "factor_stays_blocking": '"factorization_async"=>false' in adapter_compact,
        "refactor_stays_blocking": '"refactorization_async"=>false' in adapter_compact,
        "ir_retained": '"ir_removed"=>false' in adapter_compact,
        "statement_order_retained": '"statement_order_changed"=>false' in adapter_compact,
        "thresholds_retained": '"thresholds_widened"=>false' in adapter_compact,
        "cache_server_is_includable": "abspath(PROGRAM_FILE) == @__FILE__" in cache,
        "five_call_same_input_fail_closed": "A/B wire inputs are not identical" in ab_server
        and "SYNC_AB_MODES=(:blocking,:blocking,:event_async,:event_async,:blocking,)"
        in ab_server_compact,
        "fresh_objects_each_branch": ab_server.count(
            "assets, output, phases = run_fresh_control("
        )
        == 1,
        "dispatcher_installed_top_level_before_solve_group": (
            ab_server.index("H2B32SyncABAdapter.install_dispatch!()")
            < ab_server.index("function solve_group")
        ),
        "cold_a_derives_complete_call_signature": all(
            fragment in ab_server
            for fragment in (
                "SYNC_AB_COLD_A_SIGNATURE",
                "invocation_signature",
                '"cold_a_is_only_numeric_count_source" => true',
                '"category_names" => category_names',
                '"category_counts" => category_counts',
            )
        ),
        "invalid_profile_total_equality_removed": (
            "blocking_cudss_solves\"] == profile.kkt_solve_calls"
            not in ab_server
            and "async_cudss_solves\"] == profile.kkt_solve_calls"
            not in ab_server
        ),
        "warm_a_and_b_vectors_exact": all(
            fragment in ab_server
            for fragment in (
                "a2_full_vector_equals_a1",
                "b2_full_vector_equals_b1",
                "a1_to_b1_only_one_for_one_mechanism_substitution",
                "a1_to_b1_cudss_call_total_conserved",
                "a1_to_b1_wait_call_total_conserved",
            )
        ),
        "atomic_fail_closed_error_snapshot_complete": all(
            fragment in ab_server
            for fragment in (
                "write_signature_error_snapshot",
                '"post_solve_invocation_signature_validation"',
                '"adapter_before"',
                '"adapter_after"',
                '"profile_call_counts"',
                '"phases" => phases',
                'write_server_audit(index, Symbol("error_" * mode), record)',
            )
        ),
        "driver_checks_every_field": "bitwise_all_fields" in ab_driver
        and "strict_all_lanes" in ab_driver,
        "driver_independently_rechecks_server_signature": all(
            fragment in ab_driver
            for fragment in (
                "load_server_audits",
                "validate_server_signature_bracket",
                "a1_a2_full_vectors_exact",
                "b1_b2_full_vectors_exact",
                "a1_to_b1_only_one_for_one_mechanism_substitution",
                "profile_kkt_not_assumed_equal_to_all_cudss_solves",
            )
        ),
        "driver_has_cpu_control": "fresh_cpu_batch" in ab_driver,
        "three_independent_autograd_branches": all(
            fragment in ab_driver
            for fragment in (
                '("cpu", "cold_a", "a1", "b1", "b2", "a2")',
                "base.clone_state(state) for state in immutable_states",
                'prepared["cpu"]',
                'prepared["a1"]',
                'prepared["b1"]',
            )
        ),
        "retain_graph_not_used": "retain_graph" not in ab_driver,
        "fresh_cpu_autograd_bracket_passed": bool(cpu_smoke["passed"])
        and bool(cpu_smoke["branch_tensor_storage_unique"])
        and cpu_smoke["branches"]
        == ["cpu", "cold_a", "a1", "b1", "b2", "a2"],
        "cpu_signature_protocol_accepts_valid_and_rejects_drift": bool(
            signature_cpu["passed"]
        )
        and set(signature_cpu["rejected_mutations"])
        == {"a2_extra_blocking", "b2_extra_async", "b1_missing_event"},
        "launcher_requires_one_gpu": '"gres/gpu=1"' in AB_LAUNCHER.read_text(),
        "runtime_r3_server_numeric_pass": bool(
            runtime["gates"]["server_structure_and_numeric_copy"]
        ),
        "runtime_r3_cache_fresh_status_iter_exact": all(
            lane["cached_vs_fresh"]["status_exact"]
            and lane["cached_vs_fresh"]["iterations_exact"]
            for lane in runtime["steps"][1]["lane_records"]
        ),
    }
    b32_protocol = {
        "width": 32,
        "steps": 1,
        "real_lanes": 2,
        "lane_schedule": [index % 2 for index in range(32)],
        "order": ["cold_A_excluded", "A1", "B1", "B2", "A2"],
        "same_wire_input_required": True,
        "fresh_candidate_objects_required": True,
        "comparisons": [
            "x", "z", "wrench", "position_gradient", "normal_gradient",
            "total_position_gradient", "status", "iterations", "all_output_fields",
        ],
        "candidate_vs_fresh_h2_bitwise_required": True,
        "candidate_vs_fresh_h2_strict_required": True,
        "cpu_thresholds_unchanged": True,
        "ir_required": True,
        "run_allowed": True,
    }
    b64_protocol = dict(b32_protocol)
    b64_protocol.update({
        "width": 64,
        "lane_schedule": [index % 2 for index in range(64)],
        "run_allowed": False,
        "blocked_until": (
            "both B-vs-closest-A strict/status/iter gates pass; the cold-A-"
            "derived full call vector passes exact A1/A2 and B1/B2 replay plus "
            "one-for-one A-to-B mechanism substitution with conserved totals; "
            "A-vs-A and B-vs-B nondeterminism is reported; and measured/"
            "projected B64 roundtrip lower bound is <=113.564 ms"
        ),
        "protocol_only": True,
    })
    report = {
        "schema": "dexonomy-h2-b32-sync-ab-static-v2",
        "passed": all(required.values()),
        "checks": required,
        "runtime_r3_evidence": {
            "cached_step1_roundtrip_ms": 871.37,
            "fresh_control_roundtrip_ms": 485.14,
            "cached_solve_ms": 190.49,
            "cached_explicit_sync_ms": 130.04,
            "cached_vs_fresh_h2_strict_lane_count": sum(
                lane["cached_vs_fresh"]["gate_passed"]
                for lane in runtime["steps"][1]["lane_records"]
            ),
            "cached_vs_fresh_h2_total_lanes": 32,
            "cpu_failures_retained_as_diagnostic": [
                "wrench", "position_gradient", "normal_gradient"
            ],
        },
        "theoretical_lower_bound": {
            "cpu8_b32_break_even_ms": 56.782,
            "cpu8_b64_break_even_ms": 113.564,
            "invalid_r2_warm_candidate_roundtrip_ms_diagnostic_only": 397.0,
            "runtime_r3_explicit_sync_ms": 130.04,
            "optimistic_r2_minus_all_sync_ms": 266.96,
            "interpretation": (
                "An event host-wait preserves the dependency and cannot assume "
                "the 130.04 ms disappears. Even the physically impossible bound "
                "that subtracts all of it remains 2.35x above the B64 CPU8 cap; "
                "therefore sync replacement alone cannot unlock B64 for speed."
            ),
        },
        "b32": b32_protocol,
        "b64": b64_protocol,
        "sources": {
            "adapter": digest(ADAPTER),
            "ab_server": digest(AB_SERVER),
            "ab_driver": digest(AB_DRIVER),
            "ab_launcher": digest(AB_LAUNCHER),
            "cache_server": digest(CACHE_SERVER),
            "runtime_r3": digest(RUNTIME_R3),
            "async_design": digest(ASYNC_DESIGN),
            "cpu_smoke": digest(CPU_SMOKE),
            "signature_cpu": digest(SIGNATURE_CPU),
        },
        "gpu_started": False,
        "estimated_gpu_wall_minutes": "6-10 including Julia startup; numerical A/B is one B32 step per branch",
        "requested_resources": "job62495 step: exactly 1 GPU, exactly 8 CPU, 64G inherited parent memory is sufficient",
        "launch_command": (
            "srun --jobid=62495 --overlap --exact --nodes=1 --ntasks=1 "
            "--cpus-per-task=8 --mem=64G --gres=gpu:1 bash tools/accel_lab/"
            "run_h2_b32_sync_ab_gate.sh output/optimization/"
            "crane5_accel_lab/h2_b32_sync_ab/runtime_r4_call_signature "
            "sab4.sock"
        ),
    }
    output.mkdir(parents=True)
    temporary = output / f".static_gate.{os.getpid()}.tmp"
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, output / "static_gate.json")
    if not report["passed"]:
        raise SystemExit("static gate failed")
    print(output / "static_gate.json")


if __name__ == "__main__":
    main()
