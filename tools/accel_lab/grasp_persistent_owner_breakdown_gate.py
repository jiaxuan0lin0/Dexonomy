#!/usr/bin/env python3
"""Lab-only phase breakdown and threaded-hand feasibility gate.

This diagnostic keeps the already proven persistent GPU owner and exact
NC-wide object step.  It runs the same eight real inputs for exactly 100 ADMM
steps with no early stop, first with the current serial lane hand/MuJoCo loop
and then with eight persistent CPU threads owning the independent lane calls.
Each mode has one warm and one measured wave.  Every wave uses fresh grasp
state/output roots and must match the frozen r4 exact scientific tree byte for
byte.

The subphase timers are diagnostic, not promotion timing: host timers preserve
the call order and CUDA events record work on the shared Torch/Warp stream.
Only the final wave boundary synchronizes CUDA.  No production file, template,
Slurm state, or existing artifact is changed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any


REPOSITORY = Path(__file__).resolve().parents[2]
LAB_DIR = Path(__file__).resolve().parent
for entry in (str(REPOSITORY), str(LAB_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import grasp_persistent_owner_gate as base
import grasp_persistent_owner_steady_gate as steady


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


class _TimedOwner(base._PersistentNcOwner):
    """Exact owner with non-mutating host/CUDA-event phase instrumentation."""

    def begin_wave(self) -> None:
        self.host_seconds = defaultdict(float)
        self.call_counts = defaultdict(int)
        self.cuda_events: list[tuple[str, Any, Any]] = []

    def _host(self, name: str, operation):
        started = time.perf_counter()
        try:
            return operation()
        finally:
            self.host_seconds[name] += time.perf_counter() - started
            self.call_counts[name] += 1

    def _cuda(self, name: str, operation):
        import torch

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        value = operation()
        end.record()
        self.cuda_events.append((name, start, end))
        return value

    def finish_wave(self) -> dict:
        import torch

        torch.cuda.synchronize()
        cuda_milliseconds = defaultdict(float)
        for name, start, end in self.cuda_events:
            cuda_milliseconds[name] += float(start.elapsed_time(end))
        return {
            "host_seconds": dict(sorted(self.host_seconds.items())),
            "call_counts": dict(sorted(self.call_counts.items())),
            "cuda_milliseconds": dict(sorted(cuda_milliseconds.items())),
            "cuda_event_note": (
                "Torch events use the shared Torch/Warp device stream. Host "
                "preprocess_to_d2h includes the natural synchronization at "
                "grasp_batch.cpu(); no per-subphase synchronize was inserted."
            ),
        }

    def solve_qp_wave(self, contexts: tuple[Any, ...], step: int):
        """Byte-for-byte copy of the proven path with timers around boundaries."""

        import numpy as np
        import torch

        if len(contexts) != self.width:
            raise ValueError(f"Expected {self.width} contexts")
        states = tuple(context.state for context in contexts)
        nc_values = {int(state.nc) for state in states}
        if len(nc_values) != 1:
            raise ValueError(f"NC-wide wave crossed buckets: {sorted(nc_values)}")
        nc = next(iter(nc_values))

        def setup():
            for state in states:
                state.qpsolver.set_num_contact(nc)
            if not all(
                np.array_equal(
                    states[0].qpsolver.E_matrix, state.qpsolver.E_matrix
                )
                for state in states[1:]
            ):
                raise RuntimeError("Same-NC E matrices differ")
            centers = torch.stack(
                [
                    torch.from_numpy(
                        np.asarray(state.grasp_data["ext_center"])
                    ).to(dtype=torch.float32, device=self.device)
                    for state in states
                ]
            )
            positions = torch.stack([context.projected for context in contexts])
            normals = torch.stack([context.normal for context in contexts])
            return centers, positions, normals

        centers, positions, normals = self._host("torch_input_assembly", setup)
        preprocess, residual = self._graph_pair(nc)

        def preprocess_to_cpu():
            grasp_batch = self._cuda(
                "torch_preprocess",
                lambda: preprocess(positions, normals, centers),
            )
            # This is the original synchronization boundary before Clarabel.
            grasp_numpy = grasp_batch.detach().cpu().numpy()
            return grasp_batch, grasp_numpy

        grasp_batch, grasp_numpy = self._host(
            "torch_preprocess_to_d2h", preprocess_to_cpu
        )
        gravities = tuple(
            np.asarray(state.grasp_data["ext_wrench"]) for state in states
        )

        def solve_all():
            futures = tuple(
                self.pool.submit(
                    self._solve_one,
                    state.qpsolver,
                    grasp_numpy[lane],
                    gravities[lane],
                )
                for lane, state in enumerate(states)
            )
            self.diagnostics["parallel_clarabel_call_count"] += self.width
            values = []
            for lane, future in enumerate(futures):
                value = future.result()
                if value is None:
                    raise RuntimeError(f"Clarabel returned None in lane {lane}")
                values.append(np.asarray(value))
            return values

        solutions = self._host("cpu_clarabel_parallel", solve_all)

        def residual_enqueue():
            solution_batch = torch.from_numpy(
                np.stack([value.reshape(nc, 6) for value in solutions])
            ).to(dtype=torch.float32, device=self.device).detach()
            e_matrix = torch.from_numpy(states[0].qpsolver.E_matrix).to(
                dtype=torch.float32, device=self.device
            )
            gravity_batch = torch.stack(
                [
                    torch.from_numpy(gravity).to(
                        dtype=torch.float32, device=self.device
                    )
                    for gravity in gravities
                ]
            )
            error_batch = self._cuda(
                "torch_residual",
                lambda: residual(
                    grasp_batch, solution_batch, e_matrix, gravity_batch
                ),
            )
            return tuple(
                error_batch[lane] ** 2
                if states[lane].grasp_cfg.square_res
                or str(states[lane].cfg.hand_name) == "shadow"
                else error_batch[lane]
                for lane in range(self.width)
            )

        losses = self._host("torch_residual_enqueue", residual_enqueue)
        return base._WideOutcome(tuple(losses), tuple(solutions), grasp_batch)


def _timed_wide_wave(states, owner: _TimedOwner, step: int) -> None:
    """Proven no-fallback wave with exact phase timers."""

    import torch

    owner.diagnostics["wide_wave_attempt_count"] += 1
    contexts = owner._host(
        "warp_projection_host",
        lambda: owner._cuda(
            "warp_projection",
            lambda: base._wide_projection(states, owner, step),
        ),
    )
    outcome = owner.solve_qp_wave(contexts, step)
    owner._host(
        "torch_backward_enqueue",
        lambda: owner._cuda(
            "torch_backward", lambda: torch.autograd.backward(outcome.losses)
        ),
    )
    owner._host(
        "warp_commit_host",
        lambda: owner._cuda(
            "warp_commit",
            lambda: base._wide_object_commit(contexts, owner, step),
        ),
    )
    owner.diagnostics["wide_wave_commit_count"] += 1


def _advance_lane_timed(state):
    from dexonomy.op import gen_grasp_admm as grasp

    started = time.perf_counter()
    grasp._advance_batch2_hand_dual(state)
    return time.perf_counter() - started


def _run_wave(spec: dict, wave: dict, owner: _TimedOwner, hand_pool) -> dict:
    import torch
    from omegaconf import OmegaConf
    from dexonomy.op import gen_grasp_admm as grasp

    width = int(spec["width"])
    nc = int(spec["nc"])
    gpu = int(spec["gpu"])
    config = OmegaConf.create(wave["config"])
    torch.cuda.synchronize()
    wave_started = time.perf_counter()
    prepare_started = time.perf_counter()
    states = tuple(
        grasp._prepare_batch2_grasp_state((path, config, gpu))
        for path in spec["input_paths"]
    )
    base._assert_state_contract(states, width, nc)
    prepare_seconds = time.perf_counter() - prepare_started

    owner.begin_wave()
    diag_before = steady._counter_snapshot(owner.diagnostics)
    wide_seconds = 0.0
    hand_wall_seconds = 0.0
    hand_lane_worker_seconds = 0.0
    hand_step_max_seconds = 0.0
    for step in range(base.ADMM_STEPS):
        started = time.perf_counter()
        _timed_wide_wave(states, owner, step)
        wide_seconds += time.perf_counter() - started

        started = time.perf_counter()
        if wave["hand_mode"] == "threaded":
            lane_seconds = list(hand_pool.map(_advance_lane_timed, states))
        else:
            lane_seconds = [_advance_lane_timed(state) for state in states]
        hand_wall_seconds += time.perf_counter() - started
        hand_lane_worker_seconds += sum(lane_seconds)
        hand_step_max_seconds += max(lane_seconds)
    if any(
        state.terminated or state.iteration != base.ADMM_STEPS for state in states
    ):
        raise RuntimeError("A diagnostic state did not complete exactly 100 steps")

    finalize_started = time.perf_counter()
    results = [grasp._finalize_batch2_grasp_state(state) for state in states]
    torch.cuda.synchronize()
    finalize_seconds = time.perf_counter() - finalize_started
    wall_seconds = time.perf_counter() - wave_started
    phase = owner.finish_wave()
    diag_after = steady._counter_snapshot(owner.diagnostics)
    diag_delta = steady._counter_delta(diag_after, diag_before)
    expected_graphs = {str(nc): 1} if wave["captures_graph"] else {}
    contract = all(
        (
            diag_delta["wide_wave_attempt_count"] == base.ADMM_STEPS,
            diag_delta["wide_wave_commit_count"] == base.ADMM_STEPS,
            diag_delta["wide_wave_rollback_count"] == 0,
            diag_delta["ordered_scalar_fallback_lane_count"] == 0,
            diag_delta["parallel_clarabel_call_count"]
            == width * base.ADMM_STEPS,
            diag_delta["sequential_shadow_call_count"] == 0,
            diag_delta["graph_capture_by_nc"] == expected_graphs,
            len(results) == width,
        )
    )
    if not contract:
        raise RuntimeError(f"Diagnostic owner path contract failed: {diag_delta}")
    report = {
        "name": wave["name"],
        "hand_mode": wave["hand_mode"],
        "kind": wave["kind"],
        "included_in_performance_comparison": wave["kind"] == "measured",
        "wall_seconds": wall_seconds,
        "prepare_states_seconds": prepare_seconds,
        "wide_object_100step_host_seconds": wide_seconds,
        "hand_mujoco_dual_100step_wall_seconds": hand_wall_seconds,
        "hand_lane_worker_sum_seconds": hand_lane_worker_seconds,
        "hand_per_step_max_sum_seconds": hand_step_max_seconds,
        "finalize_output_seconds": finalize_seconds,
        "unattributed_host_seconds": wall_seconds
        - prepare_seconds
        - wide_seconds
        - hand_wall_seconds
        - finalize_seconds,
        "wide_subphases": phase,
        "owner_diagnostics_delta": diag_delta,
        "fast_path_contract_passed": contract,
        "result_count": len(results),
    }
    del results, states
    gc.collect()
    return report


def _child(spec_path: Path) -> dict:
    from dexonomy.op import gen_grasp_admm as grasp

    spec = _load_json(spec_path)
    observed_uuid, thread_env = steady._validate_child_environment(spec)
    gpu = int(spec["gpu"])
    grasp.init_worker(gpu, True)
    observed_torch_uuid = base._assert_current_torch_uuid(
        spec["expected_gpu_uuid"]
    )
    # Build the owner after the first wave states determine the same device;
    # every gate configuration is explicitly CUDA logical device 0 under MPS.
    import torch

    owner = _TimedOwner(
        width=int(spec["width"]),
        device=torch.device(f"cuda:{gpu}"),
        cpu_workers=int(spec["cpu_solver_workers"]),
        sequential_clarabel_shadow=False,
        fault_stage="none",
        fault_step=-1,
    )
    hand_pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=int(spec["width"]),
        thread_name_prefix="mujoco-hand-lane",
    )
    try:
        waves = [
            _run_wave(spec, wave, owner, hand_pool) for wave in spec["waves"]
        ]
    finally:
        hand_pool.shutdown(wait=True, cancel_futures=True)
        owner.close()
    result = {
        "schema": "dexonomy-persistent-owner-breakdown-child-v1",
        "waves": waves,
        "child_pid": os.getpid(),
        "observed_gpu_uuid": observed_uuid,
        "observed_torch_uuid": observed_torch_uuid,
        "mps_pipe": os.environ["CUDA_MPS_PIPE_DIRECTORY"],
        "native_thread_environment": thread_env,
    }
    _atomic_json(Path(spec["artifact_root"]) / "child_report.json", result)
    return result


def _run_child(spec_path: Path) -> dict:
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "child", str(spec_path)],
        cwd=str(REPOSITORY),
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            f"Breakdown child failed\nSTDOUT:\n{completed.stdout}\n"
            f"STDERR:\n{completed.stderr}"
        )
    spec = _load_json(spec_path)
    return _load_json(Path(spec["artifact_root"]) / "child_report.json")


def _production_reference(report: dict) -> dict:
    performance = report["performance"]
    labels = ("production_before", "production_after")
    faster = min(
        labels,
        key=lambda label: report["statistics"][label]["median_seconds"],
    )
    waves = [
        wave
        for wave in report["modes"][faster]["waves"]
        if wave["included_in_statistics"]
    ]
    field_names = (
        "pipeline_body_seconds",
        "qp_total_seconds",
        "admm_object_step_seconds",
        "admm_hand_step_seconds",
        "admm_dual_update_seconds",
        "mujoco_seconds",
        "mesh_query_host_seconds",
        "output_io_seconds",
        "qp_cuda_graph_capture_seconds",
    )
    medians = {}
    for field in field_names:
        values = [
            float(wave["metrics_delta"]["timings_seconds"].get(field, 0.0))
            for wave in waves
        ]
        medians[field] = {
            "worker_sum_median_seconds": statistics.median(values),
            "balanced_width8_proxy_seconds": statistics.median(values) / 8.0,
        }
    return {
        "source_report": report["artifact_root"] + "/report.json",
        "source_report_sha256": None,
        "faster_production_label": faster,
        "wall_median_seconds": report["statistics"][faster]["median_seconds"],
        "gpu_telemetry": report["modes"][faster]["gpu_telemetry"],
        "measured_metric_medians": medians,
        "warning": (
            "Worker-sum/8 is only a balanced-overlap proxy. Nested timing "
            "fields are never added together."
        ),
        "reported_stable_bracket": performance[
            "production_bracket_stable_at_10_percent"
        ],
    }


def _ipc_ownership_audit() -> dict:
    path = REPOSITORY / "dexonomy/op/gen_grasp_admm.py"
    source = path.read_text(encoding="utf-8")
    required = (
        "class _Batch2GraspState",
        "sim_env: MuJoCo_OptEnv",
        "cp_o: torch.Tensor",
        "cp_h: torch.Tensor",
        "lam: torch.Tensor",
        "mesh_query: object",
        "qpsolver: ContactQPTorch",
    )
    missing = [fragment for fragment in required if fragment not in source]
    nc = 16
    lane_step_bytes = nc * 3 * 4 * 2
    return {
        "passed": not missing,
        "source": str(path),
        "source_sha256": _sha256(path),
        "required_fragments": list(required),
        "missing_fragments": missing,
        "current_state_is_not_process_message": (
            "_Batch2GraspState co-owns a live MuJoCo environment, Warp mesh "
            "query, CUDA autograd tensors, and Clarabel wrapper. It cannot be "
            "safely pickled or shared across MPS worker processes."
        ),
        "minimal_safe_boundary": (
            "GPU owner keeps cp_o/cp_h/lam, Warp/Torch graphs and dual update. "
            "Each persistent CPU producer owns only one lane's MuJoCo/Sharpa "
            "state; owner sends the original GPU-computed cp_cpu after D2H and "
            "producer returns cpn_h. Owner commits H2D/dual updates in canonical "
            "lane order."
        ),
        "minimum_payload_estimate": {
            "nc": nc,
            "cp_cpu_plus_cpn_h_bytes_per_lane_step": lane_step_bytes,
            "eight_lanes_100steps_bytes": lane_step_bytes * 8 * 100,
            "synchronization_round_trips": 100,
        },
        "process_prototype_blocker": (
            "There is no CPU-only lane-state constructor or split hand "
            "prepare/CPU/commit API. Creating producers today would either "
            "duplicate CUDA contexts/full states or change numeric operation "
            "placement. A production-quality process prototype first requires "
            "that explicit refactor plus a 100-step raw-exact gate."
        ),
        "threaded_prototype_rationale": (
            "Threads keep the proven state and one CUDA owner intact while "
            "parallelizing independent MuJoCo/hand calls. It has no serialization "
            "or CUDA-IPC semantic change, and raw exactness remains fail-closed."
        ),
    }


def _run(args: argparse.Namespace) -> dict:
    input_root = args.input_root.resolve()
    profile = args.profile_config.resolve()
    exact_root = args.exact_artifact_root.resolve()
    steady_report_path = args.steady_reference_report.resolve()
    artifact = args.artifact_root.resolve()
    if artifact.exists():
        raise FileExistsError(f"Refusing to overwrite artifact root: {artifact}")
    if not input_root.is_dir() or not profile.is_file():
        raise FileNotFoundError("Input root or profile is missing")
    allocated_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "0") or 0)
    required_cpus = max(args.width, args.cpu_solver_workers)
    if allocated_cpus < required_cpus:
        raise RuntimeError(f"Need at least {required_cpus} CPUs")

    exact = _load_json(exact_root / "report.json")
    if not exact.get("passed") or exact.get("gate_source_sha256") != _sha256(
        Path(base.__file__)
    ):
        raise RuntimeError("Frozen r4 exact authority is invalid or drifted")
    if (
        int(exact["scope"]["nc"]) != args.nc
        or int(exact["scope"]["width"]) != args.width
    ):
        raise RuntimeError("Diagnostic scope differs from r4")
    steady_report = _load_json(steady_report_path)
    if not steady_report.get("passed"):
        raise RuntimeError("Steady reference report did not pass exactness")
    production_reference = _production_reference(steady_report)
    production_reference["source_report"] = str(steady_report_path)
    production_reference["source_report_sha256"] = _sha256(steady_report_path)

    scene_key, input_paths = base._select_same_nc(
        input_root, args.nc, args.width
    )
    selected = {path: _sha256(Path(path)) for path in input_paths}
    if selected != exact["gates"]["selected_inputs_immutable"]["sha256"]:
        raise RuntimeError("Selected inputs differ from r4")
    authority = base._scientific_manifest(exact_root / "candidate")
    if authority != base._scientific_manifest(exact_root / "scalar"):
        raise RuntimeError("r4 scientific authorities differ")
    authority_before = base._snapshot_files(exact_root)
    templates = REPOSITORY / "assets/hand/sharpa/init_tmpl"
    templates_before = base._snapshot_files(templates, "*.npy")
    production_before = {
        str(path): _sha256(path) for path in base.PRODUCTION_DEPENDENCIES
    }
    ipc_audit = _ipc_ownership_audit()
    if not ipc_audit["passed"]:
        raise RuntimeError(f"State ownership source drifted: {ipc_audit}")

    artifact.mkdir(parents=True)
    wave_definitions = (
        ("serial_warm", "serial", "warm"),
        ("serial_measured", "serial", "measured"),
        ("threaded_warm", "threaded", "warm"),
        ("threaded_measured", "threaded", "measured"),
    )
    waves = []
    for ordinal, (name, hand_mode, kind) in enumerate(wave_definitions):
        output_root = artifact / name
        output_root.mkdir()
        config = base._timing_config(
            profile, input_root, output_root, args.gpu, args.width
        )
        waves.append(
            {
                "name": name,
                "hand_mode": hand_mode,
                "kind": kind,
                "captures_graph": ordinal == 0,
                "output_root": str(output_root),
                "config": config,
            }
        )
    spec = {
        "artifact_root": str(artifact),
        "scene_key": list(scene_key),
        "input_paths": list(input_paths),
        "gpu": int(args.gpu),
        "expected_gpu_uuid": args.expected_gpu_uuid,
        "width": int(args.width),
        "nc": int(args.nc),
        "cpu_solver_workers": int(args.cpu_solver_workers),
        "waves": waves,
    }
    spec_path = artifact / "child_spec.json"
    _atomic_json(spec_path, spec)
    sampler = base._GpuSampler(args.expected_gpu_uuid)
    sampler.start()
    try:
        child = _run_child(spec_path)
    finally:
        telemetry = sampler.finish()
    if telemetry["errors"] or telemetry["sample_count"] < 1:
        raise RuntimeError(f"GPU telemetry failed: {telemetry}")
    all_exact = True
    for definition, wave_report in zip(waves, child["waves"]):
        observed = base._scientific_manifest(Path(definition["output_root"]))
        exact_wave = observed == authority
        wave_report["scientific_file_count"] = len(observed)
        wave_report["raw_exact_to_r4"] = exact_wave
        all_exact = all_exact and exact_wave

    serial = next(
        wave for wave in child["waves"] if wave["name"] == "serial_measured"
    )
    threaded = next(
        wave for wave in child["waves"] if wave["name"] == "threaded_measured"
    )
    threaded_speedup = serial["wall_seconds"] / threaded["wall_seconds"]
    hand_speedup = (
        serial["hand_mujoco_dual_100step_wall_seconds"]
        / threaded["hand_mujoco_dual_100step_wall_seconds"]
    )
    immutable = all(
        (
            {path: _sha256(Path(path)) for path in input_paths} == selected,
            base._snapshot_files(templates, "*.npy") == templates_before,
            {
                str(path): _sha256(path) for path in base.PRODUCTION_DEPENDENCIES
            }
            == production_before,
            base._snapshot_files(exact_root) == authority_before,
        )
    )
    if not immutable:
        raise RuntimeError("An immutable input/source/authority changed")

    report = {
        "schema": "dexonomy-persistent-owner-breakdown-v1",
        "passed": all_exact and immutable,
        "artifact_root": str(artifact),
        "gate_source_sha256": _sha256(Path(__file__)),
        "scope": {
            "scene_key": list(scene_key),
            "input_count": len(input_paths),
            "nc": args.nc,
            "width": args.width,
            "admm_steps": base.ADMM_STEPS,
            "early_stop_allowed": False,
            "measured_waves_per_hand_mode": 1,
            "allocated_cpus": allocated_cpus,
            "allocated_gpus": 1,
        },
        "exactness_authority": {
            "report": str(exact_root / "report.json"),
            "report_sha256": _sha256(exact_root / "report.json"),
            "scientific_file_count": len(authority),
        },
        "production_r1_reference": production_reference,
        "state_ownership_and_ipc_audit": ipc_audit,
        "instrumentation_contract": {
            "host_call_order_unchanged": True,
            "subphase_cuda_synchronizations_inserted": False,
            "one_cuda_sync_at_wave_end": True,
            "cuda_events_on_shared_torch_warp_stream": True,
            "timing_is_diagnostic_not_promotion": True,
        },
        "waves": child["waves"],
        "gpu_telemetry": telemetry,
        "comparison": {
            "serial_owner_wall_seconds": serial["wall_seconds"],
            "threaded_hand_owner_wall_seconds": threaded["wall_seconds"],
            "threaded_owner_speedup": threaded_speedup,
            "serial_hand_wall_seconds": serial[
                "hand_mujoco_dual_100step_wall_seconds"
            ],
            "threaded_hand_wall_seconds": threaded[
                "hand_mujoco_dual_100step_wall_seconds"
            ],
            "threaded_hand_speedup": hand_speedup,
            "production_faster_a_median_seconds": production_reference[
                "wall_median_seconds"
            ],
            "threaded_owner_speedup_vs_production": production_reference[
                "wall_median_seconds"
            ]
            / threaded["wall_seconds"],
        },
        "gates": {
            "all_four_waves_raw_exact_to_r4": all_exact,
            "all_waves_100_steps_no_early_stop": True,
            "owner_no_fallback": True,
            "selected_inputs_immutable": immutable,
            "original_33_templates_immutable": immutable,
            "production_sources_immutable": immutable,
            "r4_authority_immutable": immutable,
        },
        "decision": (
            "threaded_hand_feasible_exact"
            if all_exact and threaded_speedup > 1.0
            else "threaded_hand_exact_but_not_profitable"
            if all_exact
            else "threaded_hand_not_exact_reject"
        ),
    }
    _atomic_json(artifact / "report.json", report)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run")
    run.add_argument("input_root", type=Path)
    run.add_argument("profile_config", type=Path)
    run.add_argument("exact_artifact_root", type=Path)
    run.add_argument("steady_reference_report", type=Path)
    run.add_argument("artifact_root", type=Path)
    run.add_argument("--gpu", type=int, default=0)
    run.add_argument("--expected-gpu-uuid", required=True)
    run.add_argument("--nc", type=int, default=16)
    run.add_argument("--width", type=int, default=8)
    run.add_argument("--cpu-solver-workers", type=int, default=8)
    child = subparsers.add_parser("child", help=argparse.SUPPRESS)
    child.add_argument("spec", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.command == "run":
        report = _run(args)
    else:
        try:
            report = _child(args.spec.resolve())
        except BaseException as error:
            traceback.print_exc()
            raise SystemExit(2) from error
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.command == "run" and not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
