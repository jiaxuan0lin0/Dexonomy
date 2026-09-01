#!/usr/bin/env python3
"""Static NC16 H2 synchronization and post-B32 width-capacity audit.

No CUDA code is executed.  This audit separates barriers that merely enforce
stream dependencies from host decisions that are algorithmically serial, and
checks whether B32 is a real implementation limit or only a lab/protocol
constant.  It also computes the maximum B64/B128/B256 roundtrip compatible
with the measured saturated CPU8 throughput.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[2]
SANDBOX = REPO / "output/optimization/crane5_62438/cupiqp_sandbox"
LAB = REPO / "output/optimization/crane5_accel_lab"
WIDTH_REPORT = LAB / "h2_nc16_width_screen/runtime_r1/report.json"
REUSE_AUDIT = (
    LAB / "h2_nc16_width_screen/reuse_static_audit_r1/reuse_static_audit.json"
)
CLIENT = SANDBOX / "h2_runtime_bridge/h2_sidecar_client.py"
SERVER = SANDBOX / "h2_runtime_bridge/h2_sidecar_server.jl"
BACKEND = SANDBOX / "nc4_sparse_batch_kkt/SparseBatchKKTBackend.jl"
H2_IR = SANDBOX / "cuclarabel_device_ir_h2/SlimDeviceIRH2.jl"
H2_COORDINATOR = (
    SANDBOX / "cuclarabel_device_ir_h2/optimized_cached_coordinator_h2.jl"
)
THIN_COORDINATOR = (
    SANDBOX / "cuclarabel_batch_scaling/thin_quiet_coordinator.jl"
)
REMAINING_SYNC = (
    SANDBOX
    / "cuclarabel_batch_scaling/optimized/REMAINING_SYNC_AUDIT.md"
)
H2_REPORT = SANDBOX / "cuclarabel_device_ir_h2/REPORT.md"
ALLOWED_OUTPUT = LAB
WIDTHS = (64, 128, 256)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_int_constant(text: str, name: str) -> int:
    matches = re.findall(
        rf"^(?:const\s+)?{re.escape(name)}\s*=\s*(\d+)\s*$",
        text,
        flags=re.MULTILINE,
    )
    if len(matches) != 1:
        raise RuntimeError(f"expected one {name} constant, got {matches}")
    return int(matches[0])


def source_hits(path: Path, pattern: str) -> list[dict[str, Any]]:
    regex = re.compile(pattern)
    return [
        {"line": index, "text": line.strip()}
        for index, line in enumerate(path.read_text().splitlines(), start=1)
        if regex.search(line)
    ]


def output_boundary(path: Path) -> Path:
    path = path.resolve()
    allowed = ALLOWED_OUTPUT.resolve()
    if path == allowed or allowed not in path.parents:
        raise ValueError(f"output must stay below {allowed}")
    return path


def write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def width_record(report: dict[str, Any], width: int) -> dict[str, Any]:
    matches = [item for item in report["reports"] if int(item["width"]) == width]
    if len(matches) != 1:
        raise RuntimeError(f"expected one B{width} report")
    return matches[0]


def main() -> None:
    args = arguments()
    output = output_boundary(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing nonempty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    report = json.loads(WIDTH_REPORT.read_text())
    reuse = json.loads(REUSE_AUDIT.read_text())
    b16 = width_record(report, 16)
    b32 = width_record(report, 32)
    cpu8_qps = float(
        b32["cpu"]["qp_batch_wall"]["steady_qp_per_second"]
    )
    b16_h2_qps = float(
        b16["h2"]["roundtrip"]["steady_qp_per_second"]
    )
    b32_h2_qps = float(
        b32["h2"]["roundtrip"]["steady_qp_per_second"]
    )
    b32_normal_roundtrip_ms = float(
        reuse["B32_normal_two_call_breakdown_ms"]["roundtrip"]
    )
    b32_normal_solve_ms = float(
        reuse["B32_normal_two_call_breakdown_ms"]["H2_solve_total"]
    )
    b16_median_solve_ms = float(
        b16["h2"]["server_metric_summaries"]["timing_ms"]
        ["h2_solve_total_ms"]["median"]
    )
    width_thresholds = []
    for width in WIDTHS:
        max_roundtrip_ms = 1000.0 * width / cpu8_qps
        width_thresholds.append(
            {
                "width": width,
                "cpu8_saturated_reference_qp_per_second": cpu8_qps,
                "maximum_roundtrip_ms_to_match_cpu8_throughput": max_roundtrip_ms,
                "minimum_qp_per_second": cpu8_qps,
                "headroom_vs_normal_B32_roundtrip": max_roundtrip_ms
                / b32_normal_roundtrip_ms,
                "interpretation": (
                    "Throughput equality at fixed saturated CPU8 capacity; this "
                    "is not a latency SLO and assumes CPU throughput no longer "
                    "increases with additional queued lanes."
                ),
            }
        )

    client_text = CLIENT.read_text()
    server_text = SERVER.read_text()
    backend_text = BACKEND.read_text()
    client_max = parse_int_constant(client_text, "MAX_BATCH")
    server_max = parse_int_constant(server_text, "MAX_BATCH")
    nc16_n = 96
    nc16_m = 113

    def request_bytes(width: int) -> int:
        scalars = (
            width * nc16_n * nc16_n
            + width * nc16_n
            + nc16_m * nc16_n
            + nc16_m
        )
        return scalars * 8

    def response_bytes(width: int) -> int:
        metric_bytes = 24 * 8
        lane_bytes = width + 2 * width * 4
        numerical = width * (nc16_n + nc16_m) * 8
        return metric_bytes + lane_bytes + numerical

    width_feasibility = []
    b32_peak_mib = float(
        reuse["B32_step2_regression"]["gpu_memory_peak_mib"]
    )
    for width in WIDTHS:
        width_feasibility.append(
            {
                "width": width,
                "request_mib": request_bytes(width) / (1024**2),
                "response_mib": response_bytes(width) / (1024**2),
                "naive_linear_memory_from_observed_B32_mib": b32_peak_mib
                * width
                / 32.0,
                "memory_warning": (
                    "The linear number is only a capacity sanity check; cuDSS "
                    "workspace/factor memory can be nonlinear and must be "
                    "measured at each fail-closed width."
                ),
            }
        )

    sync_hits = {
        "backend_direct_cuda_synchronize": source_hits(
            BACKEND, r"CUDA\.synchronize\(\)"
        ),
        "backend_cudss_async_false": source_hits(
            BACKEND, r"asynchronous\s*=\s*false"
        ),
        "h2_algorithmic_anyflag_d2h": source_hits(
            H2_IR, r"Array\(w\.anyflag\)"
        ),
        "h2_success_vector_d2h": source_hits(
            H2_IR, r"success_h\s*=\s*Array\(w\.success\)"
        ),
        "h2_explicit_endpoint_sync_counter": source_hits(
            H2_IR, r"endpoint_full_syncs"
        ),
        "coordinator_sync_wrapper": source_hits(
            THIN_COORDINATOR, r"function explicit_sync!|CUDA\.synchronize\(\)"
        ),
    }
    checks = {
        "reuse_audit_passed": bool(reuse["passed"]),
        "width_report_contains_b16_b32": bool(b16) and bool(b32),
        "cpu8_reference_positive": cpu8_qps > 0,
        "client_max_batch_is_32": client_max == 32,
        "server_max_batch_is_32": server_max == 32,
        "protocol_batch_field_is_uint32": '"<8sIIQIIIIQQ"' in client_text,
        "server_payload_uses_checked_multiply": "Base.checked_mul" in server_text,
        "generic_packer_has_no_B32_cap": "batch >= 2" in (
            SANDBOX / "cuclarabel_batch_scaling/scaling_common.jl"
        ).read_text(),
        "backend_batch_is_dynamic_int": "batch::Int" in backend_text,
        "cudss_ubatch_uses_runtime_batch": (
            'CUDSS.cudss_set(solver, "ubatch_size", batch)' in backend_text
        ),
        "h2_anyflag_is_algorithmic_host_boundary": bool(
            sync_hits["h2_algorithmic_anyflag_d2h"]
        ),
        "backend_cudss_is_forced_synchronous": bool(
            sync_hits["backend_cudss_async_false"]
        ),
    }

    result = {
        "schema": "dexonomy-h2-nc16-sync-width-static-v1",
        "passed": all(checks.values()),
        "scope": "static/source/existing-report audit only; no CUDA or new samples",
        "checks": checks,
        "measured_anchors": {
            "cpu8_B32_steady_qp_per_second": cpu8_qps,
            "H2_B16_steady_qp_per_second": b16_h2_qps,
            "H2_B32_aggregate_steady_qp_per_second_with_stall": b32_h2_qps,
            "H2_B32_normal_roundtrip_ms": b32_normal_roundtrip_ms,
            "H2_B32_normal_solve_ms": b32_normal_solve_ms,
            "H2_B16_median_solve_ms": b16_median_solve_ms,
            "B32_over_B16_core_solve_ratio_for_2x_lanes": (
                b32_normal_solve_ms / b16_median_solve_ms
            ),
            "B32_over_B16_core_throughput_scaling": (
                2.0 * b16_median_solve_ms / b32_normal_solve_ms
            ),
            "H2_B32_peak_memory_mib": b32_peak_mib,
        },
        "cpu8_crossover_roundtrip_limits": width_thresholds,
        "max_batch_audit": {
            "client_constant": client_max,
            "server_constant": server_max,
            "verdict": (
                "B32 is a frozen lab/client/server admission constant, not an "
                "identified Clarabel, protocol-field, Julia-index, or cuDSS "
                "algorithm limit. The protocol batch field is UInt32; dynamic "
                "array sizes and cuDSS ubatch_size already consume runtime B."
            ),
            "required_changes_for_probe": [
                "raise matching client/server MAX_BATCH admission constants",
                "raise the lab driver's frozen width allow-list",
                "allocate a new cache per tested width; never resize a live cache",
                "retain checked payload multiplication and per-width timeouts",
                "fail closed if cgroup memory, CUDA pool, cuDSS info, or pattern hashes fail",
            ],
            "not_required": [
                "wire-format change",
                "NC formula change",
                "Cint KKT structure change at NC16",
                "IR removal or threshold widening",
            ],
            "width_payload_and_memory_sanity": width_feasibility,
        },
        "sync_source_evidence": sync_hits,
        "sync_classification": {
            "algorithmically_serial_keep": [
                {
                    "boundary": "H2 IR anyflag scalar D2H",
                    "reason": (
                        "Julia must know whether another correction solve is "
                        "needed. It cannot be overlapped past the branch without "
                        "moving the exact loop/control policy onto the device."
                    ),
                },
                {
                    "boundary": "cuDSS factor/solve consumer dependency",
                    "reason": (
                        "Numerical values/RHS must be complete before cuDSS and "
                        "solutions must be complete before residual kernels. "
                        "A full-device sync may be replaceable, but the dependency is not."
                    ),
                },
                {
                    "boundary": "final x/z/status output",
                    "reason": "The Python caller cannot advance ADMM without these values.",
                },
            ],
            "potentially_replace_full_device_with_stream_ordering": [
                "pre-cuDSS pack_rhs/update-value CUDA.synchronize calls",
                "Hs/regularizer producer-to-refactor barriers",
                "same-stream coordinator barriers followed only by dependent kernels",
                "endpoint barriers immediately followed by a blocking D2H",
            ],
            "host_mirror_candidates_without_math_change": [
                "healthy-path full status/active masks can stay device-resident with one aggregate flag",
                "sigma/alpha audit mirrors can materialize only on events/final output",
                "IR success/detail/accounting vectors can remain device-resident as H2 already proves",
            ],
            "critical_warning": (
                "The measured 128.9 ms explicit-sync region is inclusive waiting "
                "for previously queued kernels/cuDSS. It is not removable wall "
                "time. Asynchronous execution can remove host/API serialization "
                "only; CUDA-event attribution is required before a speed claim."
            ),
        },
        "minimum_non_algorithm_changing_sync_gate_after_cache": {
            "name": "NC16 B32 one-step stream-dependency A/B",
            "data": "same two real NC16 lanes alternated to B32; one dynamic step",
            "variants": [
                "current synchronous cached path",
                "same math/order with only proven full-device barriers replaced by same-stream CUDA events and asynchronous cuDSS",
            ],
            "must_keep": [
                "all IR calls/correction decisions",
                "fresh equilibration and numeric factorization",
                "kernel statement/order per lane",
                "status/iterations/failure policies and existing thresholds",
            ],
            "instrumentation": [
                "CUDA events around producer, cuDSS factor/solve, residual consumer",
                "host wall and explicit synchronization call count",
                "cuDSS info, status/iterations, x/z/wrench/gradients/cp_o/lam",
                "timeout/deadlock and rare failure-detail materialization",
            ],
            "stop_rules": [
                "any numerical gate or dependency assertion fails",
                "any asynchronous cuDSS call observes stale RHS/factor/solution",
                "host wall does not improve beyond run-to-run noise",
            ],
            "automatic_long_run": False,
        },
        "post_cache_width_probe_candidate": {
            "order": [64, 128, 256],
            "one_width_per_approval": True,
            "steps_per_width": 1,
            "unique_real_lanes": 2,
            "eligibility": (
                "Only after the B32 exact dynamic-cache semantic gate. Each width "
                "must pass structure/numeric/state gates and beat its crossover "
                "roundtrip limit before the next width is attempted."
            ),
            "no_run_performed": True,
        },
        "sources": {
            str(path): sha256(path)
            for path in (
                Path(__file__).resolve(),
                WIDTH_REPORT,
                REUSE_AUDIT,
                CLIENT,
                SERVER,
                BACKEND,
                H2_IR,
                H2_COORDINATOR,
                THIN_COORDINATOR,
                REMAINING_SYNC,
                H2_REPORT,
            )
        },
    }
    write_json_atomic(output / "sync_width_audit.json", result)
    print(
        json.dumps(
            {
                "passed": result["passed"],
                "path": str(output / "sync_width_audit.json"),
                "roundtrip_limits_ms": {
                    str(item["width"]): item[
                        "maximum_roundtrip_ms_to_match_cpu8_throughput"
                    ]
                    for item in width_thresholds
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
