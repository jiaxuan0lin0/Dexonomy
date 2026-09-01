#!/usr/bin/env python3
"""Run the existing matcher A/B/A gate with the r5 stream repair sidecar.

This file is deliberately an experiment-side adapter.  It does not edit the
production Warp helper or the original CUDA-graph gate.  During this process
only, it:

* reuses Warp's active Stream object when Torch already uses the same handle;
* keeps each candidate's warm-up and capture on one persistent Torch/Warp
  stream; and
* leaves the existing gate's independently allocated eager/candidate leaves,
  B=10/H=8192 shape, 100 losses, 99 backwards, raw checkpoint comparisons,
  complete output comparisons, and eager-A1/graph-B/eager-A2 timing intact.

The inner gate report is immutable.  This wrapper writes a separate report
that records the r5 evidence, temporary interposition, cold capture cost,
first-use latency, and long-run amortization.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import math
import os
import time
import traceback
from pathlib import Path
from typing import Any, Iterator


REPOSITORY = Path(__file__).resolve().parents[3]
if str(REPOSITORY) not in os.sys.path:
    os.sys.path.insert(0, str(REPOSITORY))

from tools.accel_lab import init_matcher_cuda_graph_gate as gate  # noqa: E402
from tools.accel_lab import init_matcher_warp_capture_probe as probe  # noqa: E402


LAB_ROOT = gate.LAB_ROOT
OUTPUT_PREFIX = "init_matcher_cuda_graph_repaired_timing"
R5_MATCHER_EVIDENCE = (
    LAB_ROOT
    / "init_matcher_warp_capture_probe_job62495_r5__matcher_reuse_active"
    / "report.json"
)
R1_INNER_EVIDENCE = (
    LAB_ROOT
    / "init_matcher_cuda_graph_repaired_timing_job62495_r1"
    / "inner_gate"
    / "report.json"
)
TEMPLATE_ROOT = REPOSITORY / "assets" / "hand" / "sharpa" / "init_tmpl"
PRODUCTION_WARP_UTIL = REPOSITORY / "dexonomy" / "util" / "warp_util.py"
PRODUCTION_GEN_INIT = REPOSITORY / "dexonomy" / "op" / "gen_init.py"
DEFAULT_HORIZONS = (1, 10, 100, 1_000, 10_000)


class RepairedTimingError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RepairedTimingError(message)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_output_root(path: Path) -> Path:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(LAB_ROOT)
    except ValueError as exc:
        raise RepairedTimingError(f"output must remain below {LAB_ROOT}") from exc
    require(relative.parts, "output cannot be the lab root")
    require(
        relative.parts[0].startswith(OUTPUT_PREFIX),
        f"fresh output name must begin with {OUTPUT_PREFIX}",
    )
    require(not resolved.exists(), f"refusing to overwrite {resolved}")
    return resolved


def write_json_create(path: Path, value: object) -> None:
    raw = (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(descriptor, raw)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def immutable_science_snapshot() -> dict[str, object]:
    templates = sorted(TEMPLATE_ROOT.glob("*.npy"))
    require(len(templates) == 33, f"expected 33 original templates, found {len(templates)}")
    return {
        "production_warp_util": {
            "path": str(PRODUCTION_WARP_UTIL),
            "bytes": PRODUCTION_WARP_UTIL.stat().st_size,
            "sha256": sha256_file(PRODUCTION_WARP_UTIL),
        },
        "original_template_count": len(templates),
        "original_templates": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in templates
        },
    }


def validated_r5_matcher_evidence() -> dict[str, object]:
    require(R5_MATCHER_EVIDENCE.is_file(), "r5 matcher evidence is missing")
    raw = R5_MATCHER_EVIDENCE.read_bytes()
    report = json.loads(raw)
    result = report.get("result", {})
    contract = result.get("contract", {})
    checkpoint = result.get("all_iteration_checkpoints_raw_exact", {})
    leaves = result.get("complete_matcher_leaves_raw_exact", {})
    transport = result.get("capture", {}).get("transport", {})
    stats = report.get("stream_reuse_stats", {})
    source_evidence = report.get("static_source_audit", {}).get("evidence", {})

    checks = {
        "passed": report.get("status") == "passed",
        "matcher_reuse_active": (
            report.get("layer") == "matcher" and report.get("variant") == "reuse_active"
        ),
        "official_shape_and_steps": contract == {
            "H": gate.SEMANTIC_H,
            "backward_and_adam_updates": gate.SEMANTIC_UPDATES,
            "early_stop": False,
            "loss_evaluations": gate.SEMANTIC_STEPS,
            "real_scene_block": gate.SEMANTIC_B,
        },
        "all_checkpoints_raw_exact": bool(checkpoint.get("passed")),
        "complete_matcher_leaves_raw_exact": bool(leaves.get("passed")),
        "same_persistent_stream": (
            transport.get("stream_policy")
            == "same_persistent_stream_for_warmup_and_capture"
            and bool(transport.get("warm_and_capture_torch_handle_equal"))
            and bool(transport.get("warm_and_capture_warp_object_identical"))
        ),
        "strict_global_capture": transport.get("capture_error_mode") == "global",
        "active_stream_was_reused": int(stats.get("reused_active", 0)) > 0,
        "existing_gate_source_unchanged_since_r5": (
            source_evidence.get("existing_gate", {}).get("sha256")
            == sha256_file(Path(gate.__file__).resolve())
        ),
        "repair_source_unchanged_since_r5": (
            source_evidence.get("probe_source", {}).get("sha256")
            == sha256_file(Path(probe.__file__).resolve())
        ),
        "production_warp_source_unchanged_since_r5": (
            source_evidence.get("production_warp_util", {}).get("sha256")
            == sha256_file(PRODUCTION_WARP_UTIL)
        ),
    }
    require(all(checks.values()), f"r5 matcher evidence drifted: {checks}")
    return {
        "path": str(R5_MATCHER_EVIDENCE),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "checks": checks,
        "capture_seconds": result["capture"]["seconds_excluded_from_any_speed_claim"],
        "stream_reuse_stats": stats,
    }


def validated_r1_failure_evidence() -> dict[str, object]:
    """Freeze the exact failure that motivates only the postprocess repair."""

    require(R1_INNER_EVIDENCE.is_file(), "r1 inner failure evidence is missing")
    raw = R1_INNER_EVIDENCE.read_bytes()
    report = json.loads(raw)
    gates = report.get("gates", {})
    expected_error = (
        "Output 0 of MeshQueryPointBackward is a view and its base or another "
        "view of its base has been modified inplace"
    )
    checks = {
        "failed_only_after_science_gate": report.get("status") == "failed_closed",
        "precise_multiview_version_error": expected_error in str(report.get("error")),
        "all_checkpoints_raw_exact_before_failure": bool(
            gates.get("all_iteration_checkpoints", {}).get("passed")
        ),
        "complete_matcher_tree_raw_exact_before_failure": bool(
            gates.get("complete_matcher_tree", {}).get("passed")
        ),
        "complete_filter_and_payload_raw_exact_before_failure": bool(
            gates.get("cumulative_lazy_endpoint", {}).get("passed")
        ),
        "failure_was_second_timing_replay_postprocess": any(
            "b_run, b_output = memory_and_time" in line
            for line in report.get("traceback", [])
        )
        and any(
            "result = postprocess_matcher" in line
            for line in report.get("traceback", [])
        ),
        "timing_result_not_published": report.get("timing") == {},
    }
    require(all(checks.values()), f"r1 failure evidence drifted: {checks}")
    return {
        "path": str(R1_INNER_EVIDENCE),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "checks": checks,
        "diagnosis": (
            "a later graph replay overwrites a base shared by multiple "
            "MeshQueryPointBackward views; grad-enabled postprocess performs the "
            "autograd version check even though no downstream backward is requested"
        ),
    }


def downstream_no_backward_audit() -> dict[str, object]:
    """Prove that the matcher/postprocess boundary is inference-only downstream."""

    production = PRODUCTION_GEN_INIT.read_text(encoding="utf-8")
    production_tail = production[production.index("ret_dict = ho_matcher.forward") :]
    endpoint = inspect.getsource(gate.run_lazy_postmatcher_endpoint)
    # Audit the source text directly.  Importing the full production registry
    # initializes Warp/MuJoCo and would turn this CPU/static audit into a CUDA
    # runtime probe on login nodes.
    wrapped_filter_start = production.index("    @torch.no_grad()\n    def _wrapped_filter")
    wrapped_filter_end = production.index("\n    def _pose_filter", wrapped_filter_start)
    wrapped_filter = production[wrapped_filter_start:wrapped_filter_end]
    matcher_call = production_tail.index("ret_dict = ho_matcher.forward")
    filter_call = production_tail.index("ret_dict = init_filter.forward")
    numpy_conversion = production_tail.index("ret_dict[k] = v.cpu().numpy()")
    checks = {
        "production_order_is_match_filter_numpy": (
            matcher_call < filter_call < numpy_conversion
        ),
        "production_tail_has_no_backward": ".backward(" not in production_tail,
        "production_tail_has_no_requires_grad": "requires_grad" not in production_tail,
        "production_filter_stage_is_no_grad": "@torch.no_grad()" in wrapped_filter,
        "lab_endpoint_detaches_every_matcher_field_first": (
            "detached = {key: value.detach() for key, value in matched.items()}"
            in endpoint
            and endpoint.index("detached =") < endpoint.index("lazy_filter.forward(")
        ),
        "lab_filter_consumes_detached_mapping": (
            "lazy_filter.forward(\n        detached" in endpoint
        ),
        "lab_payload_consumes_filtered_values": "filtered=filtered" in endpoint,
    }
    require(all(checks.values()), f"postmatcher downstream audit failed: {checks}")
    return {
        "passed": True,
        "checks": checks,
        "production_gen_init": {
            "path": str(PRODUCTION_GEN_INIT),
            "sha256": sha256_file(PRODUCTION_GEN_INIT),
        },
        "semantic_boundary": (
            "no_grad covers only replay-time postprocess reads after the captured "
            "100-loss/99-backward optimization; it does not cover graph capture, "
            "replay execution, loss, backward, or Adam"
        ),
    }


def repair_contract_audit() -> dict[str, object]:
    graph_init = inspect.getsource(gate.ExactMatcherGraph.__init__)
    gate_run = inspect.getsource(gate.run)
    capture = inspect.getsource(probe._capture_matcher_on_warm_stream)
    sidecar = inspect.getsource(repaired_graph_capture)
    replay_sidecar = sidecar[sidecar.index("    def replay(") :]
    checks = {
        "candidate_q_is_independent_clone": (
            "initial_q.detach().clone().requires_grad_()" in graph_init
        ),
        "candidate_t_is_independent_clone": (
            'obj_sample["trans_o2c_init"].detach().clone().requires_grad_()' in graph_init
        ),
        "eager_and_graph_objects_are_distinct": (
            'timing_oracle = prod["HandObjMatcher"]' in gate_run
            and "timing_graph = ExactMatcherGraph(" in gate_run
        ),
        "timing_order_is_aba": (
            '"order": ["eager_A1", "graph_B", "eager_A2"]' in gate_run
        ),
        "persistent_warm_capture_stream": (
            "candidate.stream = torch.cuda.Stream" not in capture
            and "candidate.stream.wait_stream(parent)" in capture
            and "stream=candidate.stream" in capture
        ),
        "active_wrapper_reuse_is_scoped": (
            "finally:" in inspect.getsource(probe.active_stream_reuse)
            and "wp.stream_from_torch = installed" in inspect.getsource(
                probe.active_stream_reuse
            )
        ),
        "capture_is_strict": (
            'capture_error_mode="global"' in capture
            and 'capture_error_mode="relaxed"' not in capture
        ),
        "replay_postprocess_only_is_no_grad": (
            "candidate.graph.replay()" in replay_sidecar
            and "with gate.torch.no_grad():" in replay_sidecar
            and replay_sidecar.index("candidate.graph.replay()")
            < replay_sidecar.index("with gate.torch.no_grad():")
            < replay_sidecar.index("result = gate.postprocess_matcher(")
            and "optimization_loop(" not in replay_sidecar
        ),
        "replay_interposition_is_process_local_and_restored": (
            "gate.ExactMatcherGraph.replay = replay" in replay_sidecar
            and "gate.ExactMatcherGraph.replay = original_replay" in replay_sidecar
        ),
    }
    require(all(checks.values()), f"repair contract source audit failed: {checks}")
    return {
        "passed": True,
        "checks": checks,
        "repair_scope": (
            "process-local capture/replay method interposition plus process-local "
            "wp.stream_from_torch interposition; all restored in finally blocks"
        ),
        "downstream_no_backward": downstream_no_backward_audit(),
    }


@contextlib.contextmanager
def repaired_graph_capture(
    ledger: list[dict[str, object]],
    replay_ledger: list[dict[str, object]] | None = None,
) -> Iterator[None]:
    """Temporarily repair lab capture transport and inference-only postprocess."""

    original_capture = gate.ExactMatcherGraph.capture
    original_replay = gate.ExactMatcherGraph.replay
    if replay_ledger is None:
        replay_ledger = []

    def capture(candidate: Any, tmpl_sample: dict[str, Any], obj_sample: dict[str, Any]) -> None:
        started = time.perf_counter()
        succeeded = False
        transport: dict[str, object] | None = None
        try:
            transport = probe._capture_matcher_on_warm_stream(
                gate=gate,
                candidate=candidate,
                tmpl_sample=tmpl_sample,
                obj_sample=obj_sample,
            )
            succeeded = True
        finally:
            total = time.perf_counter() - started
            recording = (
                None
                if getattr(candidate, "capture_seconds", None) is None
                else float(candidate.capture_seconds)
            )
            ledger.append(
                {
                    "purpose": (
                        "science_checkpoint_graph"
                        if getattr(candidate, "checkpoints", None) is not None
                        else "uninstrumented_timing_graph"
                    ),
                    "succeeded": succeeded,
                    "required_warmup_restaging_and_capture_seconds": total,
                    "graph_recording_seconds": recording,
                    "pre_recording_warmup_and_restaging_seconds": (
                        None if recording is None else max(0.0, total - recording)
                    ),
                    "transport": transport,
                }
            )

    def replay(
        candidate: Any,
        tmpl_sample: dict[str, Any],
        obj_sample: dict[str, Any],
    ) -> dict[str, Any]:
        gate.require(
            candidate.captured and candidate.terminal is not None,
            "graph was not captured",
        )
        grad_enabled_before = bool(gate.torch.is_grad_enabled())
        with gate.torch.cuda.stream(candidate.stream), gate.wp.ScopedStream(
            candidate.warp_stream
        ):
            candidate.stage_loaded_inputs(tmpl_sample, obj_sample)
            candidate.graph.replay()
            # CUDA replay overwrites terminal buffers in place.  Warp's custom
            # autograd Function returns multiple views of those buffers, so a
            # later grad-enabled read triggers PyTorch's version/view guard.
            # Postprocess is a terminal inference transform: production filters
            # then converts to NumPy, and the exact lab endpoint detaches every
            # field before filtering.  Keep no_grad strictly around these reads;
            # the captured 99 backwards and Adam updates remain unchanged.
            with gate.torch.no_grad():
                result = gate.postprocess_matcher(
                    device=candidate.device,
                    opt_q=candidate.opt_q,
                    opt_t=candidate.opt_t,
                    obj_scale=candidate.obj_scale,
                    terminal=candidate.terminal,
                    tmpl_sample=tmpl_sample,
                    obj_sample=obj_sample,
                )
        replay_ledger.append(
            {
                "grad_enabled_before_replay_postprocess": grad_enabled_before,
                "postprocess_grad_enabled": False,
                "output_key_order": list(result),
                "scope": "postprocess_matcher_only",
            }
        )
        return result

    gate.ExactMatcherGraph.capture = capture
    gate.ExactMatcherGraph.replay = replay
    try:
        yield
    finally:
        gate.ExactMatcherGraph.replay = original_replay
        gate.ExactMatcherGraph.capture = original_capture


def strict_inner_science_gate(inner: dict[str, Any]) -> dict[str, object]:
    gates = inner.get("gates", {})
    timing = inner.get("timing", {})
    checks = {
        "all_100_q_t_loss_and_99_grad_checkpoints_raw_exact": bool(
            gates.get("all_iteration_checkpoints", {}).get("passed")
        ),
        "complete_matcher_tree_raw_exact": bool(
            gates.get("complete_matcher_tree", {}).get("passed")
        ),
        "deterministic_filter_raw_exact": bool(
            gates.get("deterministic_filter", {}).get("passed")
        ),
        "serialized_complete_init_raw_exact": bool(
            gates.get("serialized_complete_init", {}).get("passed")
        ),
        "cumulative_lazy_endpoint_raw_exact": bool(
            gates.get("cumulative_lazy_endpoint", {}).get("passed")
        ),
        "uninstrumented_warm_endpoint_raw_exact": bool(
            timing.get("uninstrumented_warm_cumulative_raw_exact", {}).get("passed")
        ),
        "eager_A1_endpoint_raw_exact": bool(
            timing.get("eager_A1_cumulative_raw_exact", {}).get("passed")
        ),
        "repaired_graph_B_endpoint_raw_exact": bool(
            timing.get("timed_graph_cumulative_raw_exact", {}).get("passed")
        ),
        "eager_A2_endpoint_raw_exact": bool(
            timing.get("eager_A2_cumulative_raw_exact", {}).get("passed")
        ),
        "aba_order": timing.get("order") == ["eager_A1", "graph_B", "eager_A2"],
    }
    return {"passed": all(checks.values()), "checks": checks}


def amortization_report(
    timing: dict[str, Any],
    timing_capture: dict[str, object],
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
) -> dict[str, object]:
    runs = timing["runs"]
    eager = float(timing["eager_bracket_wall_seconds"])
    replay = float(runs["graph_B"]["wall_seconds"])
    recording = float(timing_capture["graph_recording_seconds"])
    required_cold = float(
        timing_capture["required_warmup_restaging_and_capture_seconds"]
    )
    require(eager > 0 and replay > 0, "invalid non-positive A/B timing")
    require(recording >= 0 and required_cold >= recording, "invalid capture timing")
    rows: dict[str, object] = {}
    for tasks in horizons:
        require(tasks > 0, "amortization horizon must be positive")
        graph_recording_only = replay + recording / tasks
        full_required_cold = replay + required_cold / tasks
        rows[str(tasks)] = {
            "tasks": tasks,
            "candidate_seconds_per_task_graph_recording_only": graph_recording_only,
            "candidate_seconds_per_task_full_required_cold": full_required_cold,
            "speedup_graph_recording_only": eager / graph_recording_only,
            "speedup_full_required_cold": eager / full_required_cold,
        }
    margin = eager - replay
    break_even = None if margin <= 0 else int(math.ceil(required_cold / margin))
    return {
        "scope": timing.get("timed_scope"),
        "eager_bracket_seconds_per_task": eager,
        "steady_graph_replay_seconds_per_task": replay,
        "steady_replay_speedup": eager / replay,
        "graph_recording_seconds": recording,
        "required_warmup_restaging_and_capture_seconds": required_cold,
        "first_task_including_graph_recording_seconds": replay + recording,
        "first_task_including_full_required_cold_seconds": replay + required_cold,
        "break_even_task_count_full_required_cold": break_even,
        "asymptotic_seconds_per_task": replay,
        "asymptotic_speedup": eager / replay,
        "horizons": rows,
        "boundary_note": (
            "cold cost begins at ExactMatcherGraph.capture(); graph object construction, "
            "real-input loading, and this gate's validation-only science graph are excluded"
        ),
    }


def run(args: argparse.Namespace) -> int:
    output_root = validate_output_root(args.output_root)
    output_root.mkdir(parents=True, exist_ok=False)
    inner_root = output_root / "inner_gate"
    report: dict[str, object] = {
        "status": "running",
        "kind": "dexonomy_init_matcher_repaired_cuda_graph_aba_gate",
        "contract": {
            "hand": "sharpa",
            "B": gate.SEMANTIC_B,
            "H": gate.SEMANTIC_H,
            "loss_iterations": gate.SEMANTIC_STEPS,
            "backward_iterations": gate.SEMANTIC_UPDATES,
            "early_stop": False,
            "timing_order": ["eager_A1", "repaired_exact_graph_B", "eager_A2"],
            "production_core_edited": False,
            "original_templates_edited": False,
        },
        "inner_report": str(inner_root / "report.json"),
    }
    code = 2
    before = immutable_science_snapshot()
    capture_ledger: list[dict[str, object]] = []
    replay_ledger: list[dict[str, object]] = []
    stream_stats: Any = None
    try:
        report["immutable_science_before"] = before
        report["r5_matcher_evidence"] = validated_r5_matcher_evidence()
        report["r1_failure_evidence"] = validated_r1_failure_evidence()
        report["repair_contract_audit"] = repair_contract_audit()
        report["warp_runtime_bootstrap"] = probe.initialize_warp_runtime()
        report["environment"] = probe.validate_runtime(args)

        inner_args = argparse.Namespace(
            output_root=inner_root,
            family=args.family,
            scenes=args.scenes,
            workers=args.workers,
            seed=args.seed,
        )
        with probe.active_stream_reuse(True) as stats:
            stream_stats = stats
            with repaired_graph_capture(capture_ledger, replay_ledger):
                inner_code = gate.run(inner_args)

        inner_path = inner_root / "report.json"
        require(inner_path.is_file(), "inner gate did not write its immutable report")
        inner_raw = inner_path.read_bytes()
        inner = json.loads(inner_raw)
        report["inner_report_sha256"] = hashlib.sha256(inner_raw).hexdigest()
        report["inner_status"] = inner.get("status")
        report["inner_exit_code"] = inner_code
        report["stream_reuse_stats"] = stream_stats.report()
        report["capture_ledger"] = capture_ledger
        report["replay_postprocess_ledger"] = replay_ledger
        require(inner_code in (0, 3), f"inner gate failed closed with code {inner_code}")
        require(len(capture_ledger) == 2, "expected one science and one timing graph capture")
        require(all(bool(item["succeeded"]) for item in capture_ledger), "capture failed")
        timing_capture = next(
            item
            for item in capture_ledger
            if item["purpose"] == "uninstrumented_timing_graph"
        )
        science = strict_inner_science_gate(inner)
        report["strict_inner_science_gate"] = science
        require(bool(science["passed"]), "inner raw-exact science gate failed")
        report["amortization"] = amortization_report(inner["timing"], timing_capture)

        after = immutable_science_snapshot()
        report["immutable_science_after"] = after
        report["immutable_science_unchanged"] = before == after
        require(before == after, "production Warp source or original templates changed")
        report["status"] = inner["status"]
        report["decision"] = inner.get("decision")
        code = inner_code
    except Exception as exc:
        report["status"] = "failed_closed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc().splitlines()
        report["capture_ledger"] = capture_ledger
        report["replay_postprocess_ledger"] = replay_ledger
        if stream_stats is not None:
            report["stream_reuse_stats"] = stream_stats.report()
        report["immutable_science_after_failure"] = immutable_science_snapshot()
        report["immutable_science_unchanged_after_failure"] = (
            before == report["immutable_science_after_failure"]
        )
        code = 2
    finally:
        write_json_create(output_root / "report.json", report)
    return code


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--output-root", required=True, type=Path)
    result.add_argument("--family", default=gate.DEFAULT_FAMILY)
    result.add_argument("--scenes", choices=(10, 20), default=10, type=int)
    result.add_argument("--workers", default=8, type=int)
    result.add_argument("--seed", default=12, type=int)
    result.add_argument("--expected-job-id", default=probe.EXPECTED_JOB_ID)
    result.add_argument("--expected-gpu-uuid", default=probe.EXPECTED_GPU_UUID)
    return result


def main() -> int:
    args = parser().parse_args()
    args.output_root = args.output_root.resolve()
    require(0 <= args.workers <= 30, "workers must fit the crane5 child step")
    template = TEMPLATE_ROOT / f"{args.family}.npy"
    require(template.is_file(), f"unknown Sharpa template: {args.family}")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
