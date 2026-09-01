#!/usr/bin/env python3
"""Persistent-worker steady-state gate for the exact Sharpa event pipeline.

The earlier r3/r4 A/B/A measurements started a new process topology for every
letter.  CUDA Graph capture is process private, so those walls measured a
different number/order of captures and could not decide steady-state speed.

This lab-only gate fixes that confound without changing production code:

* four one-process pools model the current four-process MPS topology;
* one service process with one persistent four-thread executor models the
  exact-r3 event topology;
* both topologies stay alive for the entire gate;
* the frozen exact-r3 inputs run first, outside every measured wall, and must
  reproduce the r4 scientific files byte for byte;
* four disjoint batches of four fresh real NC=16 records from 16 distinct
  scenes are each warmed once in both topologies, then run measured A/B/A;
* process start, imports, CUDA Graph capture, alias preflight and traces are
  excluded from timing, while fresh-record preparation/finalization and IPC
  remain included;
* PID continuity and unchanged graph miss/capture counters prove that no
  measured sample silently paid a new capture;
* every measured B output must be raw identical to both current-production A
  brackets, all paths run 100 ADMM steps without early stopping/fallback, and
  promotion still requires the unchanged 1.08 speedup and 10% A-spread gates.

Import, ``static-audit`` and unit tests initialize neither CUDA nor Slurm.  A
separate allocation-owned launcher must establish a private MPS namespace.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
from dataclasses import dataclass
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys
import threading
import time
import traceback
from typing import Any, Iterable, Sequence


REPOSITORY = Path(__file__).resolve().parents[3]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from tools.accel_lab.tests import (  # noqa: E402
    grasp_event_pipeline_real_gpu_gate as exact_gate,
)


LANES = 4
NC = 16
ADMM_STEPS = 100
MEASURED_BATCHES = 4
MINIMUM_SPEEDUP = 1.08
MAX_BASELINE_RELATIVE_SPREAD = 0.10
MODE_ORDER = ("current_mps_before", "event_pipeline", "current_mps_after")
EXPECTED_GPU_UUID = "GPU-72c40760-0a8c-35d5-450a-de42413b0031"
GRAPH_CACHE_LIMIT = 12

EXACT_R3_ROOT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_event_pipeline/"
    "job62495_exact_r3"
)
EXACT_R3_REPORT = EXACT_R3_ROOT / "report.json"
EXPECTED_EXACT_R3_REPORT_SHA256 = (
    "db0c61d7544df1cf340af75929021dd582b00b9df573bda6993cef2691b56008"
)
EXACT_GATE_SOURCE = Path(exact_gate.__file__).resolve()
EXPECTED_EXACT_GATE_SHA256 = (
    "317a46d712715d4bdcc84bbab73096a902a444820971396c3c0d96e7a496c887"
)
TEMPLATE_ROOT = REPOSITORY / "assets/hand/sharpa/init_tmpl"
B64_PLAN_SPEC = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_nc16_gpu_island_width/"
    "job62495_diverse_r1/diverse/b64/scalar_before_spec.json"
)
EXPECTED_B64_PLAN_SPEC_SHA256 = (
    "1d252e3595d51eeb3df8f1969b8d65b579f35c0e703f109e60d555ff5fb65e94"
)


class GateError(RuntimeError):
    """A fail-closed scientific or performance contract was not satisfied."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _write_json_fresh(path: Path, value: Any) -> None:
    if path.exists() or path.is_symlink():
        raise GateError(f"refusing to overwrite existing path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def _snapshot_files(root: Path, pattern: str = "**/*") -> dict[str, str]:
    if not root.exists():
        return {}
    return {
        path.relative_to(root).as_posix(): _sha256_file(path)
        for path in sorted(root.glob(pattern))
        if path.is_file()
    }


def _scientific_manifest(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for name in ("grasp_data", "debug"):
        base = root / name
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file():
                result[f"{name}/{path.relative_to(base).as_posix()}"] = (
                    _sha256_file(path)
                )
    return result


def _normal_uuid(value: str) -> str:
    return str(value).lower().removeprefix("gpu-").replace("-", "")


def _pinned_authority() -> tuple[exact_gate.Authority, dict[str, Any]]:
    """Load exact-r3 and reject any source/evidence drift before CUDA."""

    if not EXACT_R3_REPORT.is_file() or EXACT_R3_REPORT.is_symlink():
        raise GateError(f"pinned exact-r3 report is missing/linked: {EXACT_R3_REPORT}")
    if _sha256_file(EXACT_R3_REPORT) != EXPECTED_EXACT_R3_REPORT_SHA256:
        raise GateError("pinned exact-r3 report bytes changed")
    if _sha256_file(EXACT_GATE_SOURCE) != EXPECTED_EXACT_GATE_SHA256:
        raise GateError("exact event implementation changed since exact-r3")

    report = _load_json(EXACT_R3_REPORT)
    gates = report.get("gates", {})
    scope = report.get("scope", {})
    required_gates = (
        gates.get("normal_and_fault_r4_trace_raw_exact")
        == {"normal": True, "fault": True}
        and gates.get("normal_and_fault_scientific_exact")
        == {"normal": True, "fault": True}
        and gates.get("normal_fast_path_no_fallback") is True
        and gates.get("normal_all_six_internal_boundaries_present") is True
        and gates.get("lane_local_restart_replay_exact") is True
        and gates.get("fault_peer_lanes_unchanged") is True
        and gates.get("fault_peer_internal_boundaries_unchanged") is True
        and gates.get("all_100_steps_no_early_stop") is True
    )
    if not all(
        (
            report.get("passed") is True,
            report.get("decision") == "eligible_for_clean_aba_timing",
            report.get("gate_source_sha256") == EXPECTED_EXACT_GATE_SHA256,
            required_gates,
            int(scope.get("lanes", -1)) == LANES,
            int(scope.get("nc", -1)) == NC,
            int(scope.get("admm_steps", -1)) == ADMM_STEPS,
            scope.get("early_stop_allowed") is False,
            _normal_uuid(scope.get("expected_gpu_uuid", ""))
            == _normal_uuid(EXPECTED_GPU_UUID),
        )
    ):
        raise GateError("exact-r3 does not satisfy the pinned authority contract")

    production_expected = gates["production_dependencies_immutable"]
    production_current = {
        path: _sha256_file(Path(path)) for path in production_expected
    }
    if production_current != production_expected:
        raise GateError("production dependencies changed since exact-r3")
    template_expected = gates["original_33_templates_immutable"]
    template_current = _snapshot_files(TEMPLATE_ROOT, "*.npy")
    template_digest = _sha256_bytes(
        json.dumps(template_current, sort_keys=True).encode()
    )
    if not (
        len(template_current) == int(template_expected["file_count"]) == 33
        and template_digest == template_expected["snapshot_sha256"]
    ):
        raise GateError("original 33 templates changed since exact-r3")

    authority = exact_gate.load_authority()
    if tuple(authority.input_paths) != tuple(
        report["gates"]["selected_inputs_immutable"]
    ):
        # Dict insertion order is not a scientific ordering authority.  The
        # exact set is checked here; the r4 scalar spec remains lane ordering.
        if set(authority.input_paths) != set(
            report["gates"]["selected_inputs_immutable"]
        ):
            raise GateError("exact-r3 selected inputs differ from r4 authority")
    return authority, report


def performance_decision(
    a1_walls: Sequence[float],
    b_walls: Sequence[float],
    a2_walls: Sequence[float],
) -> dict[str, Any]:
    """Conservative aggregate A/B/A decision with unchanged thresholds."""

    triples = tuple(tuple(float(value) for value in values) for values in (
        a1_walls,
        b_walls,
        a2_walls,
    ))
    if any(len(values) != MEASURED_BATCHES for values in triples):
        raise GateError(
            f"expected exactly {MEASURED_BATCHES} measured batches per mode"
        )
    if any(not math.isfinite(value) or value <= 0 for values in triples for value in values):
        raise GateError(f"invalid persistent A/B/A walls: {triples}")

    totals = tuple(sum(values) for values in triples)
    baseline_mean = statistics.fmean((totals[0], totals[2]))
    spread = abs(totals[0] - totals[2]) / baseline_mean
    speedup = min(totals[0], totals[2]) / totals[1]
    per_batch = []
    for index, (a1, b, a2) in enumerate(zip(*triples)):
        local_mean = statistics.fmean((a1, a2))
        per_batch.append(
            {
                "batch": index,
                "a1_seconds": a1,
                "b_seconds": b,
                "a2_seconds": a2,
                "conservative_speedup": min(a1, a2) / b,
                "baseline_relative_spread": abs(a1 - a2) / local_mean,
            }
        )
    return {
        "sequence_within_each_batch": list(MODE_ORDER),
        "measured_batches": MEASURED_BATCHES,
        "walls_seconds_by_mode": dict(zip(MODE_ORDER, triples)),
        "total_seconds_by_mode": dict(zip(MODE_ORDER, totals)),
        "comparison_uses_faster_aggregate_a_bracket": True,
        "conservative_speedup": speedup,
        "minimum_speedup": MINIMUM_SPEEDUP,
        "baseline_relative_spread": spread,
        "maximum_baseline_relative_spread": MAX_BASELINE_RELATIVE_SPREAD,
        "stable_bracket": spread <= MAX_BASELINE_RELATIVE_SPREAD,
        "per_batch_diagnostics_not_independent_promotion_gates": per_batch,
        "passed": bool(
            speedup >= MINIMUM_SPEEDUP
            and spread <= MAX_BASELINE_RELATIVE_SPREAD
        ),
    }


def _build_batches(paths: Sequence[str]) -> tuple[tuple[str, ...], ...]:
    """Create deterministic, disjoint, lane-rotated four-record batches."""

    expected = LANES * MEASURED_BATCHES
    if len(paths) != expected or len(set(paths)) != expected:
        raise GateError(f"measurement plan requires {expected} unique records")
    result = []
    for batch_index in range(MEASURED_BATCHES):
        values = list(paths[batch_index * LANES : (batch_index + 1) * LANES])
        rotation = batch_index % LANES
        values = values[rotation:] + values[:rotation]
        result.append(tuple(values))
    return tuple(result)


def _select_fresh_nc16_batches(
    authority: exact_gate.Authority,
) -> tuple[
    tuple[tuple[str, ...], ...],
    dict[str, str],
    dict[str, tuple[str, ...]],
]:
    """Reuse a pinned real-NC16 plan; never scan/decode hundreds of NPYs.

    The B64 screen already decoded and raw-hashed 64 unique real NC=16 records
    from 64 scenes.  Reading this small frozen JSON is both stronger and much
    gentler on NFS than opening records until 16 happen to have the right NC.
    Actual selected bytes are re-hashed once before process startup.
    """

    if not B64_PLAN_SPEC.is_file() or B64_PLAN_SPEC.is_symlink():
        raise GateError(f"pinned B64 NC16 plan is missing/linked: {B64_PLAN_SPEC}")
    if _sha256_file(B64_PLAN_SPEC) != EXPECTED_B64_PLAN_SPEC_SHA256:
        raise GateError("pinned B64 NC16 plan bytes changed")
    plan = _load_json(B64_PLAN_SPEC)["plan"]
    if not all(
        (
            int(plan.get("width", -1)) == 64,
            int(plan.get("contact_count", -1)) == NC,
            int(plan.get("unique_lane_count", -1)) == 64,
            plan.get("has_duplicate_lane") is False,
            len(plan.get("lanes", ())) == 64,
        )
    ):
        raise GateError("pinned B64 plan is not the validated 64-record NC16 plan")

    excluded = {str(Path(path).resolve()) for path in authority.input_paths}
    selected: list[str] = []
    hashes: dict[str, str] = {}
    scene_keys: dict[str, tuple[str, ...]] = {}
    for lane in plan["lanes"]:
        path = str(Path(lane["logical_input_path"]).resolve())
        if path in excluded:
            continue
        scene_key = tuple(str(value) for value in lane["scene_key"])
        digest = str(lane["raw_sha256"])
        if not scene_key or len(digest) != 64:
            raise GateError(f"malformed pinned NC16 lane: {lane}")
        selected.append(path)
        hashes[path] = digest
        scene_keys[path] = scene_key
        if len(selected) == LANES * MEASURED_BATCHES:
            break
    if len(selected) != LANES * MEASURED_BATCHES:
        raise GateError("pinned B64 plan does not contain 16 fresh records")
    if len(set(scene_keys.values())) != len(selected):
        raise GateError("selected NC16 timing records must use unique real scenes")
    if excluded.intersection(selected):
        raise GateError("measurement records overlap exact-r3 warmup records")
    return _build_batches(selected), hashes, scene_keys


def _graph_stats_payload(glue: Any) -> dict[str, Any]:
    stats = glue.stats()
    return {
        "graph_pairs": int(stats.graph_pairs),
        "contact_counts": list(stats.contact_counts),
        "cache_hits": int(stats.cache_hits),
        "cache_misses": int(stats.cache_misses),
        "evictions": int(stats.evictions),
        "capture_seconds": float(stats.capture_seconds),
    }


def _counter_delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    return {
        key: int(after.get(key, 0)) - int(before.get(key, 0))
        for key in sorted(set(before) | set(after))
    }


def _baseline_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """One persistent current-production worker; called repeatedly by one pool."""

    import torch

    from dexonomy.op import gen_grasp_admm as grasp
    from dexonomy.qp.qp_cuda_graph_exact import (
        get_process_exact_cuda_graph_qp_glue,
    )
    from dexonomy.util.admm_mesh_query import mesh_query_runtime
    from tools.accel_lab import grasp_persistent_owner_gate as owner_gate

    if len(payload["input_paths"]) != 1:
        raise GateError("each persistent baseline worker requires one record")
    path = payload["input_paths"][0]
    chunk = grasp.SceneTaskChunk(
        tuple(payload["scene_key"]),
        int(payload["lane"]),
        ((path, payload["config"], int(payload["gpu"])),),
    )
    before_counts = dict(mesh_query_runtime().counts)
    started = time.perf_counter()
    result_paths = owner_gate._uuid_checked_production_worker(chunk)
    torch.cuda.synchronize(int(payload["gpu"]))
    inside = time.perf_counter() - started
    after_counts = dict(mesh_query_runtime().counts)
    delta = _counter_delta(before_counts, after_counts)
    glue = get_process_exact_cuda_graph_qp_glue(
        torch.device(f"cuda:{int(payload['gpu'])}"),
        max_contact_graphs=GRAPH_CACHE_LIMIT,
    )
    actual_uuid = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    if _normal_uuid(actual_uuid) != _normal_uuid(payload["expected_gpu_uuid"]):
        raise GateError(
            f"baseline worker UUID mismatch: {actual_uuid} != "
            f"{payload['expected_gpu_uuid']}"
        )
    all_steps = (
        len(result_paths) == 1
        and isinstance(result_paths[0], str)
        and Path(result_paths[0]).is_file()
        and int(delta.get("qp_call_count", 0)) == ADMM_STEPS
        and int(delta.get("terminated_count", 0)) == 0
    )
    return {
        "pid": os.getpid(),
        "lane": int(payload["lane"]),
        "input_path": path,
        "result_paths": list(result_paths),
        "wall_seconds_inside_worker": inside,
        "runtime_count_delta": delta,
        "all_100_steps": all_steps,
        "no_early_stop": int(delta.get("terminated_count", 0)) == 0,
        "graph_stats": _graph_stats_payload(glue),
        "gpu_uuid": actual_uuid,
    }


def _validate_event_states(states: Sequence[Any]) -> None:
    if len(states) != LANES:
        raise GateError(f"event service expected {LANES} states")
    if {int(state.nc) for state in states} != {NC}:
        raise GateError("event service requires homogeneous NC=16")
    if any(str(state.cfg.hand_name) != "sharpa" for state in states):
        raise GateError("event service is Sharpa-only")
    if any(int(state.grasp_cfg.step) != ADMM_STEPS for state in states):
        raise GateError("event service requires exactly 100 ADMM steps")


def _bind_event_resources(states: Sequence[Any], resources: Sequence[Any]) -> dict[str, Any]:
    """Bind fresh states to warm process-private graphs and streams.

    A new scene necessarily has a new read-only mesh/BVH.  The persistent
    wrapper is retargeted to that mesh while retaining its lane-private output
    scratch and external-stream wrapper.  Retention is important: destroying
    and recreating Warp external-stream wrappers can unregister a still-live
    stream in Warp 1.8.  CUDA Graph glue and stream ownership remain unchanged.
    Per-batch unmeasured scene warmup pays model/BVH construction before A/B/A.
    """

    checks: list[dict[str, Any]] = []
    for lane, (state, resource) in enumerate(zip(states, resources)):
        source = state.mesh_query.warp_query
        lane_warp = resource.warp_query
        if source.device != lane_warp.device or source.wp_device != lane_warp.wp_device:
            raise GateError("fresh scene moved a persistent event lane to another device")
        lane_warp.mesh = source.mesh
        lane_warp.vertices = source.vertices
        lane_warp.normals = source.normals
        lane_warp.faces = source.faces
        item = {
            "lane": lane,
            "source_and_wrapper_mesh_id_equal": (
                int(source.mesh.id) == int(lane_warp.mesh.id)
            ),
            "source_and_wrapper_vertices_storage_equal": (
                source.vertices.data_ptr() == lane_warp.vertices.data_ptr()
            ),
            "source_and_wrapper_normals_storage_equal": (
                source.normals.data_ptr() == lane_warp.normals.data_ptr()
            ),
            "source_and_wrapper_faces_storage_equal": (
                source.faces.data_ptr() == lane_warp.faces.data_ptr()
            ),
            "graph_glue_still_persistent": state.qpsolver._qp_gpu_glue is None,
        }
        if not all(value for key, value in item.items() if key != "lane"):
            raise GateError(f"fresh event state resource binding failed: {item}")
        state.mesh_query.warp_query = lane_warp
        state.qpsolver._qp_gpu_glue = resource.graph_glue
        checks.append(item)
    return {"checks": checks, "passed": len(checks) == LANES}


def _run_event_states(
    states: Sequence[Any],
    resources: Sequence[Any],
    executor: concurrent.futures.ThreadPoolExecutor,
) -> dict[str, Any]:
    """Run one fresh four-record batch on already-live event resources."""

    import torch

    from dexonomy.op import gen_grasp_admm as grasp

    origin = torch.cuda.Event(enable_timing=True)
    origin.record(torch.cuda.default_stream(states[0].device))
    origin.synchronize()
    host_origin = time.perf_counter()
    barrier = threading.Barrier(LANES)
    lane_spec = {
        "trace_enabled": False,
        "timeline_enabled": False,
        "fault": None,
    }
    futures = tuple(
        executor.submit(
            exact_gate._run_fast_lane,
            lane,
            state,
            resource,
            barrier,
            origin,
            host_origin,
            lane_spec,
        )
        for lane, (state, resource) in enumerate(zip(states, resources))
    )
    lane_results = [future.result() for future in futures]
    failures = [result.failure for result in lane_results if result.failure is not None]
    if failures:
        raise GateError(f"event fast path fell back/failed: {failures}")
    ordered_states = [None] * LANES
    for result in lane_results:
        ordered_states[result.lane] = result.state
    if any(state is None for state in ordered_states):
        raise GateError("event service lost one lane state")
    if any(
        state.terminated or int(state.iteration) != ADMM_STEPS
        for state in ordered_states
    ):
        raise GateError("event service did not complete all 100 steps")
    result_paths = [
        grasp._finalize_batch2_grasp_state(state) for state in ordered_states
    ]
    if any(
        not isinstance(path, str) or not Path(path).is_file()
        for path in result_paths
    ):
        raise GateError(f"event service did not commit every result: {result_paths}")
    torch.cuda.synchronize(states[0].device)
    audits = [result.default_device_audit for result in lane_results]
    device_contract = all(
        audit is not None
        and audit["during"] == audit["target"]
        and audit["probe_device"] == audit["target"]
        and audit["after"] == audit["before"]
        for audit in audits
    )
    return {
        "result_paths": result_paths,
        "lane_fallback_counts": [0] * LANES,
        "completed_iterations": [int(state.iteration) for state in ordered_states],
        "all_100_steps": True,
        "no_early_stop": True,
        "thread_default_device_contract_passed": device_contract,
        "lane_thread_default_device_audits": audits,
    }


def _event_service_main(connection, bootstrap: dict[str, Any]) -> None:
    """Spawn-only persistent event owner.  All CUDA objects stay in this PID."""

    resources = None
    executor = None
    try:
        import torch
        from omegaconf import OmegaConf

        from dexonomy.op import gen_grasp_admm as grasp
        from tools.accel_lab import grasp_persistent_owner_gate as owner_gate

        observed = exact_gate._assert_runtime_environment(
            bootstrap["expected_gpu_uuid"], LANES
        )
        gpu = int(bootstrap["gpu"])
        grasp.init_worker(gpu, True)
        owner_gate._assert_current_torch_uuid(bootstrap["expected_gpu_uuid"])
        executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=LANES,
            thread_name_prefix="persistent-event-lane",
        )
        connection.send({"ok": True, "ready": True, "pid": os.getpid(), "gpu_uuid": observed})
        while True:
            request = connection.recv()
            command = request.get("command")
            if command == "shutdown":
                connection.send({"ok": True, "shutdown": True, "pid": os.getpid()})
                return
            if command not in ("warm", "run"):
                raise GateError(f"unknown event service command: {command}")

            started = time.perf_counter()
            config = OmegaConf.create(request["config"])
            params = tuple(
                (path, config, gpu) for path in request["input_paths"]
            )
            states = tuple(grasp._prepare_batch2_grasp_state(param) for param in params)
            _validate_event_states(states)
            if command == "warm":
                if resources is not None:
                    raise GateError("event service may warm exactly once")
                resources, ownership = exact_gate._build_lane_resources(states)
                if not ownership["passed"]:
                    raise GateError(f"event warm ownership failed: {ownership}")
                alias_preflight = exact_gate._alias_preflight(states, resources)
                if not alias_preflight["passed"]:
                    raise GateError(f"event warm alias preflight failed: {alias_preflight}")
                binding = {"warm_resources_built_from_states": True, "passed": True}
            else:
                if resources is None:
                    raise GateError("event service run requested before warmup")
                ownership = None
                alias_preflight = None
                binding = _bind_event_resources(states, resources)

            before_graphs = [
                _graph_stats_payload(resource.graph_glue) for resource in resources
            ]
            mode = _run_event_states(states, resources, executor)
            after_graphs = [
                _graph_stats_payload(resource.graph_glue) for resource in resources
            ]
            mode.update(
                {
                    "pid": os.getpid(),
                    "input_paths": list(request["input_paths"]),
                    "wall_seconds_inside_service": time.perf_counter() - started,
                    "graph_stats_before": before_graphs,
                    "graph_stats_after": after_graphs,
                    "resource_binding": binding,
                    "warm_ownership": ownership,
                    "warm_alias_preflight": alias_preflight,
                    "trace_enabled": False,
                }
            )
            connection.send({"ok": True, "report": mode})
    except BaseException as error:
        try:
            connection.send(
                {
                    "ok": False,
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(),
                }
            )
        except BaseException:
            pass
        raise
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        connection.close()


@dataclass
class _PersistentTopologies:
    context: Any
    baseline_pools: list[Any]
    event_process: Any
    event_connection: Any
    event_pid: int

    @classmethod
    def start(cls, gpu: int, expected_gpu_uuid: str) -> "_PersistentTopologies":
        context = mp.get_context("spawn")
        os.environ["DEXONOMY_OWNER_EXPECTED_GPU_UUID"] = expected_gpu_uuid
        baseline_pools: list[Any] = []
        process = None
        parent_connection = None
        try:
            baseline_pools = [context.Pool(processes=1) for _ in range(LANES)]
            parent_connection, child_connection = context.Pipe(duplex=True)
            process = context.Process(
                target=_event_service_main,
                args=(
                    child_connection,
                    {"gpu": int(gpu), "expected_gpu_uuid": expected_gpu_uuid},
                ),
                name="persistent-event-service",
            )
            process.start()
            child_connection.close()
            if not parent_connection.poll(300.0):
                raise GateError("event service did not become ready within 300s")
            ready = parent_connection.recv()
            if not ready.get("ok") or not ready.get("ready"):
                raise GateError(f"event service failed during startup: {ready}")
        except BaseException as error:
            if process is not None and process.is_alive():
                process.terminate()
                process.join(timeout=30.0)
            if parent_connection is not None:
                parent_connection.close()
            for pool in baseline_pools:
                pool.terminate()
            for pool in baseline_pools:
                pool.join()
            if isinstance(error, GateError):
                raise
            raise GateError("persistent topologies failed during startup") from error
        return cls(
            context=context,
            baseline_pools=baseline_pools,
            event_process=process,
            event_connection=parent_connection,
            event_pid=int(ready["pid"]),
        )

    def run_baseline(self, payloads: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if len(payloads) != LANES:
            raise GateError("baseline dispatch requires exactly four lane payloads")
        started = time.perf_counter()
        pending = [
            pool.apply_async(_baseline_worker, (payload,))
            for pool, payload in zip(self.baseline_pools, payloads)
        ]
        lane_reports = [result.get(timeout=1800.0) for result in pending]
        wall = time.perf_counter() - started
        lane_reports.sort(key=lambda item: item["lane"])
        return {
            "wall_seconds_coordinator": wall,
            "lane_reports": lane_reports,
            "pids": [int(item["pid"]) for item in lane_reports],
            "all_100_steps": all(item["all_100_steps"] for item in lane_reports),
            "no_early_stop": all(item["no_early_stop"] for item in lane_reports),
            "trace_enabled": False,
        }

    def run_event(self, request: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        self.event_connection.send(request)
        if not self.event_connection.poll(1800.0):
            raise GateError("event service batch exceeded the 1800s stall limit")
        try:
            response = self.event_connection.recv()
        except EOFError as error:
            raise GateError("event service exited during a batch") from error
        wall = time.perf_counter() - started
        if not response.get("ok"):
            raise GateError(
                f"event service failed: {response.get('error')}\n"
                f"{response.get('traceback', '')}"
            )
        report = response["report"]
        report["wall_seconds_coordinator"] = wall
        return report

    def close(self) -> None:
        try:
            if self.event_process.is_alive():
                try:
                    self.event_connection.send({"command": "shutdown"})
                    self.event_connection.recv()
                except BaseException:
                    pass
                self.event_process.join(timeout=30.0)
            if self.event_process.is_alive():
                self.event_process.terminate()
                self.event_process.join(timeout=30.0)
        finally:
            self.event_connection.close()
            for pool in self.baseline_pools:
                try:
                    pool.close()
                except BaseException:
                    pool.terminate()
            for pool in self.baseline_pools:
                pool.join()

    def abort(self) -> None:
        try:
            if self.event_process.is_alive():
                self.event_process.terminate()
                self.event_process.join(timeout=30.0)
        finally:
            self.event_connection.close()
            for pool in self.baseline_pools:
                pool.terminate()
            for pool in self.baseline_pools:
                pool.join()


def _baseline_payloads(
    authority: exact_gate.Authority,
    input_paths: Sequence[str],
    output_root: Path,
    gpu: int,
    expected_gpu_uuid: str,
    scene_keys: dict[str, tuple[str, ...]] | None = None,
) -> list[dict[str, Any]]:
    config = exact_gate.rebase_config(authority, output_root, gpu)
    scene_keys = {} if scene_keys is None else scene_keys
    return [
        {
            "lane": lane,
            "scene_key": list(scene_keys.get(path, authority.scene_key)),
            "input_paths": [path],
            "config": copy.deepcopy(config),
            "gpu": int(gpu),
            "expected_gpu_uuid": expected_gpu_uuid,
        }
        for lane, path in enumerate(input_paths)
    ]


def _event_request(
    authority: exact_gate.Authority,
    command: str,
    input_paths: Sequence[str],
    output_root: Path,
    gpu: int,
) -> dict[str, Any]:
    return {
        "command": command,
        "input_paths": list(input_paths),
        "config": exact_gate.rebase_config(authority, output_root, gpu),
    }


def _baseline_graph_signatures(mode: dict[str, Any]) -> list[dict[str, Any]]:
    return [item["graph_stats"] for item in mode["lane_reports"]]


def _graph_capture_unchanged(
    warm: Sequence[dict[str, Any]], measured: Iterable[Sequence[dict[str, Any]]]
) -> bool:
    warm = list(warm)
    for snapshots in measured:
        snapshots = list(snapshots)
        if len(snapshots) != len(warm):
            return False
        for initial, current in zip(warm, snapshots):
            if (
                current.get("cache_misses") != initial.get("cache_misses")
                or current.get("capture_seconds") != initial.get("capture_seconds")
                or current.get("graph_pairs") != 1
                or current.get("contact_counts") != [NC]
                or current.get("evictions") != 0
            ):
                return False
    return True


def _immutable_snapshot(
    authority: exact_gate.Authority, selected_hashes: dict[str, str]
) -> dict[str, Any]:
    exact = _load_json(EXACT_R3_REPORT)
    measured_now = {
        path: _sha256_file(Path(path)) for path in selected_hashes
    }
    if measured_now != selected_hashes:
        raise GateError("selected NC16 bytes differ from the pinned B64 raw hashes")
    return {
        "warm_inputs": {
            path: _sha256_file(Path(path)) for path in authority.input_paths
        },
        "measurement_inputs": measured_now,
        "templates": _snapshot_files(TEMPLATE_ROOT, "*.npy"),
        "production": {
            path: _sha256_file(Path(path))
            for path in exact["gates"]["production_dependencies_immutable"]
        },
        "exact_gate_source": _sha256_file(EXACT_GATE_SOURCE),
        "exact_r3_report": _sha256_file(EXACT_R3_REPORT),
        "b64_plan_spec": _sha256_file(B64_PLAN_SPEC),
        "persistent_gate_source": _sha256_file(Path(__file__).resolve()),
    }


def _assert_immutable(
    before: dict[str, Any],
    authority: exact_gate.Authority,
    selected_hashes: dict[str, str],
) -> None:
    after = _immutable_snapshot(authority, selected_hashes)
    if after != before:
        raise GateError("input/template/production/exact-authority bytes changed")


def _run_timing(args: argparse.Namespace) -> dict[str, Any]:
    authority, exact_report = _pinned_authority()
    if _normal_uuid(args.expected_gpu_uuid) != _normal_uuid(EXPECTED_GPU_UUID):
        raise GateError("launcher/gate GPU UUID differs from the pinned crane5 H100")
    artifact = args.artifact_root.resolve()
    if artifact.exists() or artifact.is_symlink():
        raise GateError(f"refusing to overwrite artifact root: {artifact}")
    artifact.mkdir(parents=True)

    batches, selected_hashes, selected_scene_keys = (
        _select_fresh_nc16_batches(authority)
    )
    before = _immutable_snapshot(authority, selected_hashes)
    if len(before["templates"]) != 33:
        raise GateError("original Sharpa template inventory is not 33")
    selection = {
        "warm_exact_r3_inputs": list(authority.input_paths),
        "measured_batches": [list(batch) for batch in batches],
        "measurement_input_sha256": selected_hashes,
        "measurement_scene_keys": {
            path: list(selected_scene_keys[path]) for path in selected_hashes
        },
        "all_measured_records_unique": len(selected_hashes)
        == LANES * MEASURED_BATCHES,
        "warm_and_measured_disjoint": not set(authority.input_paths).intersection(
            selected_hashes
        ),
        "warm_authority_scene_key": list(authority.scene_key),
        "unique_measurement_scene_count": len(
            set(selected_scene_keys.values())
        ),
        "nc": NC,
    }
    _write_json_fresh(artifact / "selection.json", selection)

    topologies = _PersistentTopologies.start(args.gpu, args.expected_gpu_uuid)
    clean_close = False
    try:
        warm_root = artifact / "unmeasured_warmup"
        baseline_warm_root = warm_root / "current_mps"
        event_warm_root = warm_root / "event_pipeline"
        baseline_warm_root.mkdir(parents=True)
        event_warm_root.mkdir(parents=True)
        warm_started = time.perf_counter()
        baseline_warm = topologies.run_baseline(
            _baseline_payloads(
                authority,
                authority.input_paths,
                baseline_warm_root,
                args.gpu,
                args.expected_gpu_uuid,
            )
        )
        event_warm = topologies.run_event(
            _event_request(
                authority,
                "warm",
                authority.input_paths,
                event_warm_root,
                args.gpu,
            )
        )
        warm_wall = time.perf_counter() - warm_started
        baseline_pids = baseline_warm["pids"]
        if len(set(baseline_pids)) != LANES:
            raise GateError(f"baseline pools did not own four PIDs: {baseline_pids}")
        if int(event_warm["pid"]) != topologies.event_pid:
            raise GateError("event service PID changed during warmup")

        warm_manifests = {
            "current_mps": _scientific_manifest(baseline_warm_root),
            "event_pipeline": _scientific_manifest(event_warm_root),
        }
        warm_exact = all(
            manifest == authority.scientific_manifest
            for manifest in warm_manifests.values()
        )
        if not warm_exact:
            raise GateError("persistent warmup outputs differ from frozen r4 authority")

        warm_baseline_graphs = _baseline_graph_signatures(baseline_warm)
        warm_event_graphs = event_warm["graph_stats_after"]
        rounds: list[dict[str, Any]] = []
        for batch_index, input_paths in enumerate(batches):
            round_root = artifact / f"measured_batch_{batch_index:02d}"
            prewarm_roots = {
                "current_mps": round_root / "unmeasured_scene_prewarm/current_mps",
                "event_pipeline": round_root / "unmeasured_scene_prewarm/event_pipeline",
            }
            roots = {
                label: round_root / label for label in MODE_ORDER
            }
            for root in (*prewarm_roots.values(), *roots.values()):
                root.mkdir(parents=True)

            prewarm_started = time.perf_counter()
            baseline_scene_prewarm = topologies.run_baseline(
                _baseline_payloads(
                    authority,
                    input_paths,
                    prewarm_roots["current_mps"],
                    args.gpu,
                    args.expected_gpu_uuid,
                    selected_scene_keys,
                )
            )
            event_scene_prewarm = topologies.run_event(
                _event_request(
                    authority,
                    "run",
                    input_paths,
                    prewarm_roots["event_pipeline"],
                    args.gpu,
                )
            )
            prewarm_wall = time.perf_counter() - prewarm_started
            prewarm_manifests = {
                label: _scientific_manifest(root)
                for label, root in prewarm_roots.items()
            }
            prewarm_exact = (
                prewarm_manifests["current_mps"]
                == prewarm_manifests["event_pipeline"]
            )
            if not prewarm_exact:
                raise GateError(
                    f"batch {batch_index} scene-prewarm outputs are not raw exact"
                )

            a1 = topologies.run_baseline(
                _baseline_payloads(
                    authority,
                    input_paths,
                    roots[MODE_ORDER[0]],
                    args.gpu,
                    args.expected_gpu_uuid,
                    selected_scene_keys,
                )
            )
            candidate = topologies.run_event(
                _event_request(
                    authority,
                    "run",
                    input_paths,
                    roots[MODE_ORDER[1]],
                    args.gpu,
                )
            )
            a2 = topologies.run_baseline(
                _baseline_payloads(
                    authority,
                    input_paths,
                    roots[MODE_ORDER[2]],
                    args.gpu,
                    args.expected_gpu_uuid,
                    selected_scene_keys,
                )
            )
            manifests = {
                label: _scientific_manifest(roots[label]) for label in MODE_ORDER
            }
            raw_exact = (
                manifests[MODE_ORDER[0]]
                == manifests[MODE_ORDER[1]]
                == manifests[MODE_ORDER[2]]
            )
            rounds.append(
                {
                    "batch": batch_index,
                    "input_paths": list(input_paths),
                    "scene_keys": [
                        list(selected_scene_keys[path]) for path in input_paths
                    ],
                    "unmeasured_scene_prewarm": {
                        "wall_seconds": prewarm_wall,
                        "current_mps": baseline_scene_prewarm,
                        "event_pipeline": event_scene_prewarm,
                        "scientific_files_raw_exact": prewarm_exact,
                        "scientific_manifest_sha256": {
                            label: _sha256_bytes(
                                json.dumps(manifest, sort_keys=True).encode()
                            )
                            for label, manifest in prewarm_manifests.items()
                        },
                    },
                    "sequence": list(MODE_ORDER),
                    "current_mps_before": a1,
                    "event_pipeline": candidate,
                    "current_mps_after": a2,
                    "scientific_manifest_sha256": {
                        label: _sha256_bytes(
                            json.dumps(manifest, sort_keys=True).encode()
                        )
                        for label, manifest in manifests.items()
                    },
                    "scientific_files_raw_exact": raw_exact,
                }
            )
            _assert_immutable(before, authority, selected_hashes)

        topologies.close()
        clean_close = True
    finally:
        if not clean_close:
            topologies.abort()

    a1_walls = [row[MODE_ORDER[0]]["wall_seconds_coordinator"] for row in rounds]
    b_walls = [row[MODE_ORDER[1]]["wall_seconds_coordinator"] for row in rounds]
    a2_walls = [row[MODE_ORDER[2]]["wall_seconds_coordinator"] for row in rounds]
    performance = performance_decision(a1_walls, b_walls, a2_walls)

    baseline_measured_graphs = []
    event_measured_graphs = []
    baseline_pid_stable = True
    event_pid_stable = True
    all_steps = baseline_warm["all_100_steps"] and event_warm["all_100_steps"]
    no_early_stop = baseline_warm["no_early_stop"] and event_warm["no_early_stop"]
    no_fallback = event_warm["lane_fallback_counts"] == [0] * LANES
    thread_device_contract = event_warm["thread_default_device_contract_passed"]
    for row in rounds:
        scene_prewarm = row["unmeasured_scene_prewarm"]
        prewarm_baseline = scene_prewarm["current_mps"]
        prewarm_event = scene_prewarm["event_pipeline"]
        baseline_measured_graphs.append(
            _baseline_graph_signatures(prewarm_baseline)
        )
        event_measured_graphs.append(prewarm_event["graph_stats_after"])
        baseline_pid_stable &= prewarm_baseline["pids"] == baseline_pids
        event_pid_stable &= int(prewarm_event["pid"]) == topologies.event_pid
        all_steps &= prewarm_baseline["all_100_steps"]
        all_steps &= prewarm_event["all_100_steps"]
        no_early_stop &= prewarm_baseline["no_early_stop"]
        no_early_stop &= prewarm_event["no_early_stop"]
        no_fallback &= prewarm_event["lane_fallback_counts"] == [0] * LANES
        thread_device_contract &= prewarm_event[
            "thread_default_device_contract_passed"
        ]
        for label in (MODE_ORDER[0], MODE_ORDER[2]):
            mode = row[label]
            baseline_measured_graphs.append(_baseline_graph_signatures(mode))
            baseline_pid_stable &= mode["pids"] == baseline_pids
            all_steps &= mode["all_100_steps"]
            no_early_stop &= mode["no_early_stop"]
        candidate = row[MODE_ORDER[1]]
        event_measured_graphs.append(candidate["graph_stats_after"])
        event_pid_stable &= int(candidate["pid"]) == topologies.event_pid
        all_steps &= candidate["all_100_steps"]
        no_early_stop &= candidate["no_early_stop"]
        no_fallback &= candidate["lane_fallback_counts"] == [0] * LANES
        thread_device_contract &= candidate["thread_default_device_contract_passed"]

    graph_capture_excluded = all(
        (
            _graph_capture_unchanged(
                warm_baseline_graphs, baseline_measured_graphs
            ),
            _graph_capture_unchanged(warm_event_graphs, event_measured_graphs),
        )
    )
    outputs_exact = all(
        row["scientific_files_raw_exact"]
        and row["unmeasured_scene_prewarm"]["scientific_files_raw_exact"]
        for row in rounds
    )
    exact_authority = warm_exact and exact_report.get("passed") is True
    passed = all(
        (
            performance["passed"],
            exact_authority,
            outputs_exact,
            all_steps,
            no_early_stop,
            no_fallback,
            thread_device_contract,
            baseline_pid_stable,
            event_pid_stable,
            graph_capture_excluded,
        )
    )
    report = {
        "schema": "dexonomy-event-persistent-steady-aba-v1",
        "passed": passed,
        "artifact_root": str(artifact),
        "scope": {
            "hand": "sharpa",
            "warm_authority_scene_key": list(authority.scene_key),
            "measurement_scene_count": LANES * MEASURED_BATCHES,
            "nc": NC,
            "lanes": LANES,
            "measured_batches": MEASURED_BATCHES,
            "unique_measured_records": LANES * MEASURED_BATCHES,
            "admm_steps": ADMM_STEPS,
            "early_stop_allowed": False,
            "sequence_per_batch": list(MODE_ORDER),
            "baseline": "four persistent one-process MPS pools",
            "candidate": "one persistent process/four persistent host threads",
            "timed_includes": [
                "fresh record load and state preparation",
                "100 ADMM steps",
                "result finalization and scientific output writes",
                "coordinator-to-worker IPC",
            ],
            "timed_excludes": [
                "process and thread-pool start",
                "Python/Torch/Warp/MuJoCo imports",
                "CUDA Graph capture",
                "mesh/BVH/model first construction",
                "one full 100-step per-topology scene prewarm per batch",
                "alias preflight",
                "all traces and per-step shadow comparisons",
            ],
        },
        "authority": {
            "exact_r3_report": str(EXACT_R3_REPORT),
            "exact_r3_report_sha256": _sha256_file(EXACT_R3_REPORT),
            "exact_event_source": str(EXACT_GATE_SOURCE),
            "exact_event_source_sha256": _sha256_file(EXACT_GATE_SOURCE),
            "pinned_b64_nc16_plan": str(B64_PLAN_SPEC),
            "pinned_b64_nc16_plan_sha256": _sha256_file(B64_PLAN_SPEC),
            "warmup_outputs_raw_exact_to_r4": warm_exact,
        },
        "selection": selection,
        "unmeasured_warmup": {
            "wall_seconds": warm_wall,
            "current_mps": baseline_warm,
            "event_pipeline": event_warm,
            "scientific_manifest_sha256": {
                label: _sha256_bytes(json.dumps(value, sort_keys=True).encode())
                for label, value in warm_manifests.items()
            },
        },
        "rounds": rounds,
        "performance": performance,
        "gates": {
            "pinned_exact_r3_all_six_boundaries_and_outputs_raw_exact": exact_authority,
            "all_scene_prewarm_and_measured_outputs_raw_exact": outputs_exact,
            "all_modes_100_steps": all_steps,
            "no_early_stop": no_early_stop,
            "candidate_no_fallback": no_fallback,
            "candidate_thread_default_device_contract": thread_device_contract,
            "baseline_four_pids_persistent": baseline_pid_stable,
            "event_service_pid_persistent": event_pid_stable,
            "all_postwarm_graph_miss_and_capture_counters_unchanged": graph_capture_excluded,
            "trace_disabled_during_warmup_and_measurement": True,
            "minimum_speedup": MINIMUM_SPEEDUP,
            "maximum_baseline_relative_spread": MAX_BASELINE_RELATIVE_SPREAD,
            "selected_inputs_immutable": True,
            "original_33_templates_immutable": True,
            "production_dependencies_immutable": True,
        },
        "decision": (
            "eligible_for_broader_nc_and_scene_gate"
            if passed
            else "reject_or_debug_without_production_change"
        ),
    }
    _write_json_fresh(artifact / "report.json", report)
    return report


def static_audit() -> dict[str, Any]:
    authority, exact = _pinned_authority()
    templates = _snapshot_files(TEMPLATE_ROOT, "*.npy")
    b64_plan = _load_json(B64_PLAN_SPEC)["plan"]
    checks = {
        "exact_r3_pinned_and_passed": exact.get("passed") is True,
        "exact_r3_all_internal_boundaries_raw_exact": bool(
            exact["gates"]["normal_all_six_internal_boundaries_present"]
            and all(exact["gates"]["normal_and_fault_r4_trace_raw_exact"].values())
        ),
        "warm_authority_has_four_unique_nc16_records": (
            len(authority.input_paths) == LANES
            and len(set(authority.input_paths)) == LANES
        ),
        "original_template_inventory_is_33": len(templates) == 33,
        "thresholds_unchanged": (
            MINIMUM_SPEEDUP == exact_gate.MINIMUM_SPEEDUP == 1.08
            and MAX_BASELINE_RELATIVE_SPREAD
            == exact_gate.MAX_BASELINE_RELATIVE_SPREAD
            == 0.10
        ),
        "four_fresh_batches_configured": MEASURED_BATCHES == 4,
        "all_runs_are_100_steps": ADMM_STEPS == exact_gate.ADMM_STEPS == 100,
        "diverse_b64_nc16_plan_pinned": (
            _sha256_file(B64_PLAN_SPEC) == EXPECTED_B64_PLAN_SPEC_SHA256
            and int(b64_plan["contact_count"]) == NC
            and int(b64_plan["unique_lane_count"]) == 64
            and b64_plan["has_duplicate_lane"] is False
        ),
    }
    return {
        "schema": "dexonomy-event-persistent-steady-static-v1",
        "scope": "CPU/static only; no record scan, CUDA, MPS, Slurm or output mutation",
        "design": {
            "baseline_processes": LANES,
            "event_service_processes": 1,
            "event_persistent_threads": LANES,
            "unmeasured_warmup_uses_exact_r3_records": True,
            "each_diverse_scene_batch_is_prewarmed_in_both_topologies": True,
            "measured_unique_records": LANES * MEASURED_BATCHES,
            "measured_sequence_per_batch": list(MODE_ORDER),
            "pid_and_graph_counter_continuity_required": True,
            "trace_enabled_in_timing": False,
        },
        "authority": {
            "exact_r3_report": str(EXACT_R3_REPORT),
            "exact_r3_report_sha256": _sha256_file(EXACT_R3_REPORT),
            "exact_gate_source_sha256": _sha256_file(EXACT_GATE_SOURCE),
            "b64_nc16_plan_spec_sha256": _sha256_file(B64_PLAN_SPEC),
            "persistent_gate_source_sha256": _sha256_file(
                Path(__file__).resolve()
            ),
        },
        "checks": checks,
        "passed": all(checks.values()),
        "runtime_authorized_by_static_audit": False,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("static-audit")
    audit.add_argument("--output", type=Path)
    timing = commands.add_parser("timing")
    timing.add_argument("artifact_root", type=Path)
    timing.add_argument("--gpu", type=int, default=0)
    timing.add_argument("--expected-gpu-uuid", default=EXPECTED_GPU_UUID)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.command == "static-audit":
        report = static_audit()
        if args.output is not None:
            _write_json_fresh(args.output.resolve(), report)
    else:
        report = _run_timing(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
