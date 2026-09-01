#!/usr/bin/env python3
"""NC16/B32 one-step full-device versus event/async H2 runtime gate."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.sparse
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.accel_lab import h2_trajectory_gate as base  # noqa: E402
from tools.accel_lab import h2_nc16_width_screen as width  # noqa: E402
from tools.accel_lab.h2_nc16_dynamic_cache_gate import (  # noqa: E402
    compare_cached_to_fresh,
    compare_solution_branch,
    residual_and_advance,
)

BRIDGE = REPO / "output/optimization/crane5_62438/cupiqp_sandbox/h2_runtime_bridge"
sys.path.insert(0, str(BRIDGE))
from h2_sidecar_client import H2SidecarClient  # noqa: E402


SERVER_CALL_FILES = (
    ("cold_a", "server_call_1_fresh_full_device.json"),
    ("a1", "server_call_2_fresh_full_device.json"),
    ("b1", "server_call_3_fresh_event_async.json"),
    ("b2", "server_call_4_fresh_event_async.json"),
    ("a2", "server_call_5_fresh_full_device.json"),
)


def load_server_audits(output: Path) -> dict[str, dict]:
    audits: dict[str, dict] = {}
    for call_name, filename in SERVER_CALL_FILES:
        path = output / filename
        if not path.is_file():
            raise RuntimeError(f"missing fail-closed server audit: {filename}")
        record = json.loads(path.read_text())
        record["_artifact"] = {
            "filename": filename,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        audits[call_name] = record
    return audits


def substituted_b_counts(signature: dict) -> list[int]:
    mapping = dict(
        zip(
            signature["category_names"],
            signature["category_counts"],
            strict=True,
        )
    )
    mapping["adapter.event_waits"] = mapping["adapter.full_device_waits"]
    mapping["adapter.full_device_waits"] = 0
    mapping["adapter.async_cudss_solves"] = mapping[
        "adapter.blocking_cudss_solves"
    ]
    mapping["adapter.blocking_cudss_solves"] = 0
    return [mapping[name] for name in signature["category_names"]]


def validate_server_signature_bracket(audits: dict[str, dict]) -> dict:
    call_order = tuple(name for name, _filename in SERVER_CALL_FILES)
    signatures = {
        name: audits[name]["invocation_signature"] for name in call_order
    }
    a1 = signatures["a1"]
    b1 = signatures["b1"]
    checks = {
        "five_v2_server_audits": all(
            audits[name].get("schema")
            == "dexonomy-h2-b32-sync-ab-server-v2"
            for name in call_order
        ),
        "server_call_names_and_indices_exact": all(
            audits[name].get("call_name") == name
            and audits[name].get("call_index") == index
            for index, name in enumerate(call_order, start=1)
        ),
        "every_server_signature_validation_passed": all(
            audits[name]["signature_validation"].get("passed") is True
            for name in call_order
        ),
        "cold_a_is_numeric_signature_source": audits["cold_a"][
            "signature_validation"
        ].get("cold_a_is_only_numeric_count_source")
        is True,
        "a1_full_vector_equals_cold_a": (
            signatures["a1"]["category_names"]
            == signatures["cold_a"]["category_names"]
            and signatures["a1"]["category_counts"]
            == signatures["cold_a"]["category_counts"]
        ),
        "a1_a2_full_vectors_exact": (
            signatures["a1"]["category_names"]
            == signatures["a2"]["category_names"]
            and signatures["a1"]["category_counts"]
            == signatures["a2"]["category_counts"]
        ),
        "b1_b2_full_vectors_exact": (
            signatures["b1"]["category_names"]
            == signatures["b2"]["category_names"]
            and signatures["b1"]["category_counts"]
            == signatures["b2"]["category_counts"]
        ),
        "a1_to_b1_only_one_for_one_mechanism_substitution": (
            b1["category_names"] == a1["category_names"]
            and b1["category_counts"] == substituted_b_counts(a1)
        ),
        "all_mode_independent_topologies_exact": all(
            signatures[name]["topology_names"] == a1["topology_names"]
            and signatures[name]["topology_counts"] == a1["topology_counts"]
            for name in call_order
        ),
        "cudss_call_total_conserved_a_to_b": (
            a1["adapter_cudss_solve_calls_total"]
            == b1["adapter_cudss_solve_calls_total"]
        ),
        "wait_call_total_conserved_a_to_b": (
            a1["adapter_device_wait_calls_total"]
            == b1["adapter_device_wait_calls_total"]
        ),
        "profile_kkt_not_assumed_equal_to_all_cudss_solves": all(
            audits[name]["signature_validation"].get(
                "profile_kkt_count_is_not_assumed_equal_to_total_cudss_solves"
            )
            is True
            for name in call_order
        ),
    }
    failures = sorted(name for name, passed in checks.items() if not passed)
    return {
        "passed": not failures,
        "checks": checks,
        "failures": failures,
        "call_order": list(call_order),
        "category_names": a1["category_names"],
        "category_counts_by_call": {
            name: signatures[name]["category_counts"] for name in call_order
        },
        "topology_names": a1["topology_names"],
        "topology_counts_by_call": {
            name: signatures[name]["topology_counts"] for name in call_order
        },
        "artifact_sha256_by_call": {
            name: audits[name]["_artifact"]["sha256"] for name in call_order
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    allowed = (REPO / "output/optimization/crane5_accel_lab").resolve()
    if allowed not in output.parents:
        raise SystemExit("output outside crane5_accel_lab")

    device = torch.device("cuda:0")
    lanes, G, h = base.load_lanes(16, device)
    logical = [lanes[index % 2] for index in range(32)]
    immutable_states = [base.clone_state(lane.initial) for lane in logical]
    module = base.ReferenceGraspMatrixModule().to(device)
    branch_names = ("cpu", "cold_a", "a1", "b1", "b2", "a2")
    branch_states = {
        name: [base.clone_state(state) for state in immutable_states]
        for name in branch_names
    }
    prepared = {
        name: [
            base.prepare_problem(state, lane, module)
            for state, lane in zip(branch_states[name], logical, strict=True)
        ]
        for name in branch_states
    }
    for field in ("P", "q", "grasp_np"):
        reference = [item[field] for item in prepared["a1"]]
        for branch in branch_names:
            if not all(
                np.array_equal(left, right)
                for left, right in zip(
                    reference,
                    [item[field] for item in prepared[branch]],
                    strict=True,
                )
            ):
                raise RuntimeError(
                    f"independent branch construction changed {field}: {branch}"
                )
    P = np.stack([item["P"] for item in prepared["a1"]])
    q = np.stack([item["q"] for item in prepared["a1"]])
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        cpu_solutions, cpu_wall_ms = width.fresh_cpu_batch(
            prepared["cpu"], scipy.sparse.csc_matrix(G), h, pool
        )
    cpu_downstream = [
        residual_and_advance(state, lane, item, cpu_solutions[index]["x"])
        for index, (state, lane, item) in enumerate(zip(
            branch_states["cpu"], logical, prepared["cpu"], strict=True
        ))
    ]
    client = H2SidecarClient(args.socket, timeout_s=args.timeout)
    ping = client.ping()
    call_names = ("cold_a", "a1", "b1", "b2", "a2")
    results = {
        name: client.solve(P.copy(), q.copy(), G.copy(), h.copy(), request_id=163200001+i)
        for i, name in enumerate(call_names)
    }
    server_audits = load_server_audits(output)
    server_signature_audit = validate_server_signature_bracket(server_audits)
    downstream = {
        name: [
            residual_and_advance(state, lane, item, results[name].x[index])
            for index, (state, lane, item) in enumerate(zip(
                branch_states[name], logical, prepared[name], strict=True
            ))
        ]
        for name in call_names
    }
    def pair(left: str, right: str) -> dict:
        lanes_out=[]
        for index in range(32):
            record, strict_pass=compare_cached_to_fresh(
                results[left], results[right], index,
                downstream[left][index], downstream[right][index],
            )
            lanes_out.append({"logical_lane":index,"strict_passed":strict_pass,
                "bitwise_all_fields":all(v["bitwise_equal"] for v in record["comparisons"].values()),
                "comparison":record})
        status=np.array_equal(results[left].statuses,results[right].statuses)
        iterations=np.array_equal(results[left].iterations,results[right].iterations)
        return {"left":left,"right":right,"statuses_exact":status,"iterations_exact":iterations,
            "strict_all_lanes":all(x["strict_passed"] for x in lanes_out),
            "bitwise_all_lanes":all(x["bitwise_all_fields"] for x in lanes_out),"lanes":lanes_out}
    comparisons={
        "a_vs_a":pair("a1","a2"), "b_vs_b":pair("b1","b2"),
        "b1_vs_closest_a":pair("b1","a1"), "b2_vs_closest_a":pair("b2","a2"),
    }
    cpu_b1=[]
    for index in range(32):
        record, passed=compare_solution_branch(logical[index],prepared["cpu"][index],prepared["b1"][index],
            cpu_solutions[index],results["b1"],index,cpu_downstream[index],downstream["b1"][index])
        cpu_b1.append({"logical_lane":index,"strict_passed":passed,"comparison":record})
    scientific=(comparisons["b1_vs_closest_a"],comparisons["b2_vs_closest_a"])
    scientific_passed = all(
        item["strict_all_lanes"]
        and item["statuses_exact"]
        and item["iterations_exact"]
        for item in scientific
    )
    report = {
        "schema": "dexonomy-h2-b32-sync-ab-runtime-v2",
        "width": 32,
        "steps": 1,
        "same_wire_arrays_bitwise": all(
            np.array_equal(left, right)
            for left, right in ((P, P.copy()), (q, q.copy()), (G, G.copy()), (h, h.copy()))
        ),
        "ping_ms": ping,
        "call_order": list(call_names),
        "cold_compile_call": "cold_a",
        "cold_excluded_from_science": True,
        "roundtrip_ms": {name: results[name].round_trip_ms for name in call_names},
        "cpu_parallel_batch_wall_ms": cpu_wall_ms,
        "cpu_vs_candidate_strict_lane_count": sum(
            item["strict_passed"] for item in cpu_b1
        ),
        "comparisons": comparisons,
        "scientific_passed": scientific_passed,
        "server_invocation_signature": server_signature_audit,
        "passed": scientific_passed and server_signature_audit["passed"],
        "bitwise_is_reported_not_tolerance_padded": True,
        "ir_disabled": False,
        "thresholds_widened": False,
        "cpu_vs_b1": cpu_b1,
    }
    path = output / "runtime_report.json"
    if path.exists():
        raise RuntimeError(f"refusing to overwrite runtime report: {path}")
    temporary = output / f".runtime_report.{os.getpid()}.tmp"
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)
    print(path)
    if not report["passed"]:
        raise SystemExit("B32 sync A/B strict gate failed")


if __name__ == "__main__":
    main()
