#!/usr/bin/env python3
"""Isolated real-Sharpa oracle for batched FP64 cuPIQP.

This tool does not alter the production QP path.  It deliberately reports two
separate experiments so matrix-construction differences cannot be mistaken for
solver differences:

``solver_only``
    Build the production FP64 P/q on the CPU from the production FP32 grasp
    matrix, copy those exact arrays to the GPU, and compare batched cuPIQP with
    per-sample production-equivalent Clarabel.

``gpu_native``
    Starting from the *same* production FP32 grasp matrix, build P/q in a
    native batched FP64 GPU expression, report its P/q difference from the CPU
    construction, and solve that separate problem with cuPIQP.

For both experiments, the JSON report contains per-lane status, objective,
constraint/KKT diagnostics, solution and model-wrench differences, GPU timing,
and a production FP32 residual-gradient comparison.  The latter is important
because this contact QP can have non-unique parameter vectors even when the
resulting wrench and ADMM gradient agree closely.

The reproducible path is split across ``--phase prepare``, ``--phase solve``,
and ``--phase compare`` so Torch/Clarabel and cuPIQP may live in isolated
environments. ``--phase all`` is an explicit convenience for a tested
site-packages overlay; it never installs or mutates either environment.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class BenchmarkError(RuntimeError):
    """Expected configuration, dependency, input, or solver error."""


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _nonnegative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare per-sample CPU Clarabel with FP64 batched cuPIQP on "
            "real Sharpa grasp .npy payloads. Results are JSON on stdout."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "input_root",
        type=Path,
        nargs="?",
        help="Sharpa grasp .npy file, or a directory searched recursively (prepare/all)",
    )
    parser.add_argument(
        "--phase",
        choices=("prepare", "solve", "compare", "all"),
        required=True,
        help=(
            "prepare writes a CPU-reference NPZ; solve consumes it in a cuPIQP "
            "environment and writes solutions; compare consumes both in the "
            "Dexonomy environment; all runs every stage in one overlay environment"
        ),
    )
    parser.add_argument(
        "--prepared-npz",
        type=Path,
        default=None,
        help="prepare output, or solve/compare input",
    )
    parser.add_argument(
        "--solutions-npz",
        type=Path,
        default=None,
        help="solve output or compare input",
    )
    parser.add_argument(
        "--overwrite-artifacts",
        action="store_true",
        help="permit prepare/solve to replace their explicitly named NPZ output",
    )
    parser.add_argument(
        "--contact-count",
        type=_positive_int,
        required=False,
        help="select only payloads with this NC",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=32,
        help=(
            "cuPIQP lane count B; prepare selects 2B real payloads so a disjoint "
            "second batch can drive update(P,c)+solve timing"
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--miu-coef",
        type=float,
        nargs=2,
        metavar=("SLIDING", "TORSIONAL"),
        default=(0.1, 0.0),
        help="production soft-contact coefficients",
    )
    parser.add_argument(
        "--warmup-solves",
        type=_nonnegative_int,
        default=2,
        help="extra solves after the separately reported cold solve",
    )
    parser.add_argument(
        "--timing-repeats",
        type=_positive_int,
        default=10,
        help="timed solves after cold solve and warmup",
    )
    parser.add_argument(
        "--max-iter",
        type=_positive_int,
        default=None,
        help="override cuPIQP's FP64 iteration limit",
    )
    parser.add_argument(
        "--cupiqp-profile",
        choices=("tight", "default"),
        default="tight",
        help=(
            "tight uses abs/gap=1e-10, rel/gap-rel=1e-11 and always-on "
            "iterative refinement; explicit --eps-* flags override the profile"
        ),
    )
    parser.add_argument("--eps-abs", type=float, default=None)
    parser.add_argument("--eps-rel", type=float, default=None)
    parser.add_argument("--eps-gap-abs", type=float, default=None)
    parser.add_argument("--eps-gap-rel", type=float, default=None)
    parser.add_argument(
        "--tight-clarabel-tol",
        type=float,
        default=1e-12,
        help="tol_feas/tol_gap_abs/tol_gap_rel for the mathematical CPU oracle",
    )
    parser.add_argument(
        "--cupiqp-verbose", action="store_true", help="show cuPIQP iteration logs"
    )
    parser.add_argument(
        "--fresh-preconditioner-on-update",
        action="store_true",
        help=(
            "recompute Ruiz scaling after every P/q update; the candidate "
            "default reuses the setup scaling and still validates every final KKT"
        ),
    )
    return parser.parse_args(argv)


def _runtime_dependencies(
    phase: str = "all", requested_device: str | None = None
) -> dict[str, Any]:
    required_by_phase = {
        "prepare": ("torch", "scipy", "qpsolvers"),
        "solve": ("cupy", "cupiqp"),
        "compare": ("torch",),
        "all": ("torch", "scipy", "qpsolvers", "cupy", "cupiqp"),
    }
    required = required_by_phase[phase]
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        detail = ", ".join(missing)
        message = f"missing required benchmark module(s) for phase {phase}: {detail}."
        if "cupy" in missing or "cupiqp" in missing:
            message += (
                " cuPIQP is not published on PyPI; clone "
                "https://github.com/PREDICT-EPFL/cupiqp and install it in an "
                "isolated environment with `python -m pip install \".[cuda12]\"` "
                "(or `.[cuda13]` for CUDA 13). Do not install it into the "
                "Dexonomy conda environment; use the documented phase split or "
                "an explicit site-packages overlay."
            )
        raise BenchmarkError(message)

    try:
        torch = importlib.import_module("torch") if "torch" in required else None
        scipy_sparse = (
            importlib.import_module("scipy.sparse") if "scipy" in required else None
        )
        qpsolvers = (
            importlib.import_module("qpsolvers") if "qpsolvers" in required else None
        )
        cp = importlib.import_module("cupy") if "cupy" in required else None
        if requested_device is not None and cp is not None:
            device_text = requested_device.split(":", 1)[-1]
            device_index = int(device_text) if device_text != "cuda" else 0
            if torch is not None:
                torch.cuda.set_device(device_index)
            cp.cuda.Device(device_index).use()
        cupiqp = importlib.import_module("cupiqp") if "cupiqp" in required else None
        needs_constraint_builder = phase in ("prepare", "all")
        needs_residual = phase in ("prepare", "compare", "all")
        qp_single = (
            importlib.import_module("dexonomy.qp.qp_single")
            if needs_constraint_builder
            else None
        )
        qp_graph = (
            importlib.import_module("dexonomy.qp.qp_cuda_graph_prototype")
            if needs_residual
            else None
        )
    except Exception as error:
        raise BenchmarkError(
            "failed to initialize the benchmark dependencies: "
            f"{type(error).__name__}: {error}. Verify that Torch, CuPy, Warp, "
            "cuPIQP, qpsolvers, and Clarabel use a compatible CUDA/Python stack."
        ) from error

    if cupiqp is not None and not hasattr(cupiqp, "DenseSolver"):
        raise BenchmarkError(
            "installed `cupiqp` has no DenseSolver; install the current official "
            "PREDICT-EPFL/cupiqp package"
        )
    return {
        "torch": torch,
        "sp": scipy_sparse,
        "qpsolvers": qpsolvers,
        "cp": cp,
        "cupiqp": cupiqp,
        "ContactQPTorch": qp_single.ContactQPTorch if qp_single is not None else None,
        "ReferenceGraspMatrixModule": (
            qp_graph.ReferenceGraspMatrixModule if qp_graph is not None else None
        ),
        "WrenchResidualModule": (
            qp_graph.WrenchResidualModule if qp_graph is not None else None
        ),
    }


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _norm(value: np.ndarray, order: float | int = 2) -> float:
    array = np.asarray(value, dtype=np.float64)
    if array.size == 0:
        return 0.0
    return float(np.linalg.norm(array.reshape(-1), ord=order))


def _array_difference(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    if reference.shape != candidate.shape:
        return {
            "shape_equal": False,
            "reference_shape": list(reference.shape),
            "candidate_shape": list(candidate.shape),
        }
    difference = candidate.astype(np.float64) - reference.astype(np.float64)
    max_abs = float(np.max(np.abs(difference), initial=0.0))
    reference_max = float(np.max(np.abs(reference), initial=0.0))
    reference_l2 = _norm(reference)
    return {
        "shape_equal": True,
        "reference_dtype": str(reference.dtype),
        "candidate_dtype": str(candidate.dtype),
        "values": int(reference.size),
        "bitwise_equal": bool(
            reference.dtype == candidate.dtype and np.array_equal(reference, candidate)
        ),
        "different_values": int(np.count_nonzero(reference != candidate)),
        "max_abs": max_abs,
        "max_abs_relative_to_reference_max": (
            max_abs / reference_max if reference_max > 0.0 else (0.0 if max_abs == 0.0 else None)
        ),
        "l2": _norm(difference),
        "relative_l2": (
            _norm(difference) / reference_l2
            if reference_l2 > 0.0
            else (0.0 if not np.any(difference) else None)
        ),
    }


def _cosine(reference: np.ndarray, candidate: np.ndarray) -> float | None:
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    cand = np.asarray(candidate, dtype=np.float64).reshape(-1)
    denominator = _norm(ref) * _norm(cand)
    if denominator == 0.0:
        return 1.0 if np.array_equal(ref, cand) else None
    return float(np.dot(ref, cand) / denominator)


def _status_record(status: Any) -> dict[str, Any]:
    name = getattr(status, "name", None) or str(status)
    raw_value = getattr(status, "value", None)
    return {
        "name": str(name),
        "value": int(raw_value) if isinstance(raw_value, (int, np.integer)) else raw_value,
        "solved": str(name) == "CUPIQP_SOLVED",
    }


def _candidate_paths(root: Path) -> list[Path]:
    resolved = root.expanduser().resolve()
    if resolved.is_file():
        if resolved.suffix != ".npy":
            raise BenchmarkError(f"input file is not .npy: {resolved}")
        return [resolved]
    if not resolved.is_dir():
        raise BenchmarkError(f"input_root does not exist or is not a directory: {resolved}")
    return sorted(resolved.rglob("*.npy"), key=lambda path: str(path))


def _validated_payload(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        loaded = np.load(path, allow_pickle=True)
        payload = loaded.item()
    except Exception as error:
        return None, f"load_error:{type(error).__name__}"
    if not isinstance(payload, dict):
        return None, "not_dict"
    required = ("hand_cbody", "obj_cpn_w", "ext_center", "ext_wrench")
    missing = [key for key in required if key not in payload]
    if missing:
        return None, "missing:" + ",".join(missing)
    try:
        count = len(payload["hand_cbody"])
        contacts = np.asarray(payload["obj_cpn_w"])
        center = np.asarray(payload["ext_center"])
        wrench = np.asarray(payload["ext_wrench"])
    except Exception as error:
        return None, f"invalid_fields:{type(error).__name__}"
    if contacts.shape != (count, 6):
        return None, f"obj_cpn_w_shape:{contacts.shape}"
    if center.size < 3:
        return None, f"ext_center_shape:{center.shape}"
    if wrench.size != 6:
        return None, f"ext_wrench_shape:{wrench.shape}"
    return payload, None


def _select_layout_round_robin(
    root: Path, contact_count: int, batch_size: int
) -> tuple[list[tuple[Path, dict[str, Any]]], dict[str, Any]]:
    paths = _candidate_paths(root)
    buckets: dict[tuple[str, ...], list[tuple[Path, dict[str, Any]]]] = (
        collections.defaultdict(list)
    )
    rejection_counts: collections.Counter[str] = collections.Counter()
    valid_sharpa = 0
    for path in paths:
        payload, reason = _validated_payload(path)
        if payload is None:
            rejection_counts[reason or "invalid"] += 1
            continue
        valid_sharpa += 1
        if len(payload["hand_cbody"]) != contact_count:
            rejection_counts["different_contact_count"] += 1
            continue
        layout = tuple(str(value) for value in payload["hand_cbody"])
        buckets[layout].append((path, payload))

    ordered = [buckets[key] for key in sorted(buckets, key=repr)]
    selected: list[tuple[Path, dict[str, Any]]] = []
    maximum_depth = max((len(bucket) for bucket in ordered), default=0)
    for depth in range(maximum_depth):
        for bucket in ordered:
            if depth < len(bucket):
                selected.append(bucket[depth])
                if len(selected) == batch_size:
                    break
        if len(selected) == batch_size:
            break
    matching = sum(len(bucket) for bucket in ordered)
    if len(selected) < batch_size:
        raise BenchmarkError(
            f"only found {matching} valid Sharpa payload(s) with NC={contact_count}; "
            f"batch_size={batch_size} requires at least {batch_size}"
        )
    return selected, {
        "npy_files_scanned": len(paths),
        "valid_sharpa_payloads": valid_sharpa,
        "matching_contact_count": matching,
        "matching_layouts": len(buckets),
        "selection_policy": "sorted layout round-robin, then sorted path depth",
        "rejections": dict(sorted(rejection_counts.items())),
    }


def _torch_gpu_timed(torch: Any, function: Callable[[], Any]) -> tuple[Any, float, float]:
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    wall_start = time.perf_counter()
    start_event.record()
    result = function()
    end_event.record()
    end_event.synchronize()
    return result, float(start_event.elapsed_time(end_event)), time.perf_counter() - wall_start


def _cupy_gpu_timed(cp: Any, function: Callable[[], Any]) -> tuple[Any, float, float]:
    start_event = cp.cuda.Event()
    end_event = cp.cuda.Event()
    wall_start = time.perf_counter()
    start_event.record()
    result = function()
    end_event.record()
    end_event.synchronize()
    return result, float(cp.cuda.get_elapsed_time(start_event, end_event)), time.perf_counter() - wall_start


def _production_grasp_batch(
    selected: list[tuple[Path, dict[str, Any]]], deps: dict[str, Any], device: Any
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    torch = deps["torch"]
    positions = np.stack(
        [np.asarray(data["obj_cpn_w"][:, :3], dtype=np.float64) for _, data in selected]
    )
    normals = np.stack(
        [np.asarray(data["obj_cpn_w"][:, 3:], dtype=np.float64) for _, data in selected]
    )
    centers = np.stack(
        [np.asarray(data["ext_center"], dtype=np.float32).reshape(-1)[:3] for _, data in selected]
    )
    gravities = np.stack(
        [np.asarray(data["ext_wrench"], dtype=np.float32).reshape(6) for _, data in selected]
    )
    position_t = torch.tensor(positions, dtype=torch.float64, device=device)
    normal_t = torch.tensor(normals, dtype=torch.float64, device=device)
    center_t = torch.tensor(centers, dtype=torch.float32, device=device)
    module = deps["ReferenceGraspMatrixModule"]().to(device)

    def build() -> Any:
        with torch.no_grad():
            return torch.stack(
                [module(position_t[index], normal_t[index], center_t[index]) for index in range(len(selected))]
            ).contiguous()

    grasp_t, gpu_ms, wall_seconds = _torch_gpu_timed(torch, build)
    if grasp_t.dtype != torch.float32:
        raise BenchmarkError(f"production grasp unexpectedly has dtype {grasp_t.dtype}, expected torch.float32")
    d2h_start = time.perf_counter()
    grasp_np = grasp_t.detach().cpu().numpy()
    d2h_seconds = time.perf_counter() - d2h_start
    return grasp_t, grasp_np, gravities, centers, {
        "implementation": "ReferenceGraspMatrixModule, one production call per lane",
        "input_position_normal_dtype": "torch.float64",
        "gravity_center_dtype": "torch.float32",
        "output_dtype": str(grasp_np.dtype),
        "shape": list(grasp_np.shape),
        "gpu_event_ms": gpu_ms,
        "wall_seconds": wall_seconds,
        "d2h_wall_seconds": d2h_seconds,
    }


def _cpu_production_matrices(
    grasp: np.ndarray, e_matrix: np.ndarray, gravity: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    p_values = []
    q_values = []
    flat_values = []
    lane_seconds = []
    for index in range(grasp.shape[0]):
        started = time.perf_counter()
        # Literal operation/order from solve_qp_numpy_interface.  FP32 grasp
        # @ NumPy FP64 E promotes the result and all following matrices to FP64.
        param_to_force = grasp[index] @ e_matrix
        flat = np.transpose(param_to_force, (1, 0, 2)).reshape(6, -1)
        p_values.append(flat.T @ flat)
        q_values.append(gravity[index] @ flat)
        flat_values.append(flat)
        lane_seconds.append(time.perf_counter() - started)
    p = np.stack(p_values)
    q = np.stack(q_values)
    flat = np.stack(flat_values)
    if p.dtype != np.float64 or q.dtype != np.float64:
        raise BenchmarkError(f"production P/q promotion changed: got P={p.dtype}, q={q.dtype}, expected float64")
    return p, q, flat, {
        "implementation": "literal per-sample NumPy solve_qp_numpy_interface P/q order",
        "P_dtype": str(p.dtype),
        "q_dtype": str(q.dtype),
        "P_shape": list(p.shape),
        "q_shape": list(q.shape),
        "per_lane_seconds": lane_seconds,
        "total_seconds": float(sum(lane_seconds)),
    }


def _problem_metrics(
    p: np.ndarray,
    q: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    x: np.ndarray | None,
    z_upper: np.ndarray | None = None,
    s_upper: np.ndarray | None = None,
) -> dict[str, Any] | None:
    if x is None:
        return None
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(x)):
        return {"finite_solution": False}
    gx = g @ x
    margin = h - gx
    px = p @ x
    result: dict[str, Any] = {
        "finite_solution": True,
        "objective": float(0.5 * np.dot(x, px) + np.dot(q, x)),
        "primal_violation_inf": float(np.max(np.maximum(-margin, 0.0), initial=0.0)),
        "constraint_margin_min": float(np.min(margin, initial=np.inf)),
        "unconstrained_gradient_inf": _norm(px + q, order=np.inf),
    }
    if z_upper is not None:
        z = np.asarray(z_upper, dtype=np.float64).reshape(-1)
        if z.shape == h.shape and np.all(np.isfinite(z)):
            stationarity = px + q + g.T @ z
            stationarity_scale = max(
                1.0, _norm(px, np.inf), _norm(q, np.inf), _norm(g.T @ z, np.inf)
            )
            result["kkt"] = {
                "stationarity_inf": _norm(stationarity, order=np.inf),
                "stationarity_relative_inf": _norm(stationarity, order=np.inf) / stationarity_scale,
                "dual_nonnegative_violation_inf": float(
                    np.max(np.maximum(-z, 0.0), initial=0.0)
                ),
                "complementarity_inf_using_exact_margin": _norm(z * margin, order=np.inf),
            }
        else:
            result["kkt"] = {"available": False, "reason": "upper dual missing, wrong-shaped, or non-finite"}
    else:
        result["kkt"] = {"available": False, "reason": "upper dual unavailable"}
    if s_upper is not None:
        slack = np.asarray(s_upper, dtype=np.float64).reshape(-1)
        if slack.shape == h.shape and np.all(np.isfinite(slack)):
            result["slack"] = {
                "identity_Gx_plus_s_minus_h_inf": _norm(gx + slack - h, order=np.inf),
                "nonnegative_violation_inf": float(
                    np.max(np.maximum(-slack, 0.0), initial=0.0)
                ),
            }
    return result


def _solve_cpu_clarabel(
    p_batch: np.ndarray,
    q_batch: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    deps: dict[str, Any],
    settings_overrides: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    qpsolvers = deps["qpsolvers"]
    sp = deps["sp"]
    batch_size, variables = q_batch.shape
    dual_count = h.size
    x_batch = np.full((batch_size, variables), np.nan, dtype=np.float64)
    z_batch = np.full((batch_size, dual_count), np.nan, dtype=np.float64)
    lanes = []
    lane_wall = []
    for index in range(batch_size):
        started = time.perf_counter()
        problem = qpsolvers.Problem(
            sp.csc_matrix(p_batch[index]),
            q_batch[index],
            sp.csc_matrix(g),
            h,
        )
        try:
            solution = qpsolvers.solve_problem(
                problem,
                solver="clarabel",
                verbose=False,
                **(settings_overrides or {}),
            )
            error = None
        except Exception as caught:
            solution = None
            error = f"{type(caught).__name__}: {caught}"
        elapsed = time.perf_counter() - started
        lane_wall.append(elapsed)
        if solution is None:
            lanes.append({"status": "exception", "found": False, "error": error, "wall_seconds": elapsed})
            continue
        status = solution.extras.get("status")
        found = bool(solution.found)
        x = np.asarray(solution.x, dtype=np.float64).reshape(-1)
        z = np.asarray(solution.z, dtype=np.float64).reshape(-1)
        if found:
            x_batch[index] = x
            if z.shape == (dual_count,):
                z_batch[index] = z
        lanes.append(
            {
                "status": str(status),
                "found": found,
                "wall_seconds": elapsed,
                "solver_reported_objective": _finite_float(solution.obj),
                "solver_reported_solve_seconds": _finite_float(solution.extras.get("solve_time")),
                "error": error,
                "problem_metrics": _problem_metrics(
                    p_batch[index], q_batch[index], g, h, x if found else None, z if found else None
                ),
            }
        )
    return x_batch, z_batch, lanes, {
        "adapter": "qpsolvers.solve_problem(..., solver='clarabel')",
        "settings_overrides": settings_overrides or {},
        "production_equivalence": (
            "same Problem/Clarabel adapter used internally by solve_qp; solve_problem is used "
            "here only to retain the dual/status diagnostics discarded by solve_qp_numpy_interface"
        ),
        "per_lane_wall_seconds": lane_wall,
        "total_wall_seconds": float(sum(lane_wall)),
        "samples_per_second": batch_size / sum(lane_wall) if sum(lane_wall) > 0.0 else None,
        "found": int(sum(bool(lane.get("found")) for lane in lanes)),
    }


def _from_torch_dlpack(cp: Any, tensor: Any) -> Any:
    if hasattr(cp, "from_dlpack"):
        return cp.from_dlpack(tensor)
    # Compatibility with older CuPy versions.
    torch_dlpack = importlib.import_module("torch.utils.dlpack")
    return cp.fromDlpack(torch_dlpack.to_dlpack(tensor))


def _gpu_problem_arrays(
    grasp_t: Any,
    p_cpu: np.ndarray,
    q_cpu: np.ndarray,
    e_matrix: np.ndarray,
    gravity: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    cp: Any,
) -> dict[str, Any]:
    batch_size = p_cpu.shape[0]

    def h2d_source() -> tuple[Any, Any, Any, Any]:
        p_source = cp.asarray(p_cpu, dtype=cp.float64, order="C")
        q_source = cp.asarray(q_cpu, dtype=cp.float64, order="C")
        g_source = cp.broadcast_to(
            cp.asarray(g, dtype=cp.float64)[None, :, :], (batch_size, *g.shape)
        ).copy()
        h_source = cp.broadcast_to(
            cp.asarray(h, dtype=cp.float64)[None, :], (batch_size, h.size)
        ).copy()
        return p_source, q_source, g_source, h_source

    (p_source, q_source, g_gpu, h_gpu), source_ms, source_wall = _cupy_gpu_timed(cp, h2d_source)

    if isinstance(grasp_t, np.ndarray):
        grasp_cp = cp.asarray(grasp_t, dtype=cp.float32)
    else:
        grasp_cp = _from_torch_dlpack(cp, grasp_t.detach())
    e_gpu = cp.asarray(e_matrix, dtype=cp.float64)
    gravity_gpu = cp.asarray(gravity, dtype=cp.float32)

    def native_build() -> tuple[Any, Any]:
        # Explicit casts reproduce NumPy's FP32@FP64 promotion while keeping
        # all reductions native to the GPU and batched across lanes.
        param_to_force = cp.matmul(
            grasp_cp.astype(cp.float64), e_gpu[None, :, :, :]
        )
        flat = cp.transpose(param_to_force, (0, 2, 1, 3)).reshape(batch_size, 6, -1)
        p_native = cp.matmul(cp.swapaxes(flat, -1, -2), flat)
        q_native = cp.matmul(
            gravity_gpu.astype(cp.float64)[:, None, :], flat
        ).squeeze(1)
        return p_native, q_native

    (p_native, q_native), native_ms, native_wall = _cupy_gpu_timed(cp, native_build)
    # Copies are diagnostic-only and excluded from both construction and solve timings.
    p_source_roundtrip = cp.asnumpy(p_source)
    q_source_roundtrip = cp.asnumpy(q_source)
    p_native_cpu = cp.asnumpy(p_native)
    q_native_cpu = cp.asnumpy(q_native)
    return {
        "p_source": p_source,
        "q_source": q_source,
        "p_native": p_native,
        "q_native": q_native,
        "g": g_gpu,
        "h": h_gpu,
        "p_native_cpu": p_native_cpu,
        "q_native_cpu": q_native_cpu,
        "source_h2d": {
            "real_problem_matrices": batch_size,
            "gpu_event_ms": source_ms,
            "wall_seconds": source_wall,
            "P_roundtrip_vs_source": _array_difference(p_cpu, p_source_roundtrip),
            "q_roundtrip_vs_source": _array_difference(q_cpu, q_source_roundtrip),
        },
        "native_build_timing": {
            "real_problem_matrices": batch_size,
            "gpu_event_ms": native_ms,
            "wall_seconds": native_wall,
        },
    }


def _solver_settings(solver: Any, args: argparse.Namespace) -> dict[str, Any]:
    settings = solver.settings
    settings.verbose = bool(args.cupiqp_verbose)
    settings.compute_timings = True
    if args.cupiqp_profile == "tight":
        settings.eps_abs = 1e-10
        settings.eps_rel = 1e-11
        settings.eps_duality_gap_abs = 1e-10
        settings.eps_duality_gap_rel = 1e-11
        if not hasattr(settings, "iterative_refinement_always_enabled"):
            raise BenchmarkError(
                "installed cuPIQP Settings lacks iterative_refinement_always_enabled required by --cupiqp-profile tight"
            )
        settings.iterative_refinement_always_enabled = True
    if not hasattr(settings, "preconditioner_reuse_on_update"):
        raise BenchmarkError(
            "installed cuPIQP Settings lacks preconditioner_reuse_on_update"
        )
    settings.preconditioner_reuse_on_update = not bool(
        args.fresh_preconditioner_on_update
    )
    overrides = {
        "max_iter": args.max_iter,
        "eps_abs": args.eps_abs,
        "eps_rel": args.eps_rel,
        "eps_duality_gap_abs": args.eps_gap_abs,
        "eps_duality_gap_rel": args.eps_gap_rel,
    }
    for key, value in overrides.items():
        if value is not None:
            if not hasattr(settings, key):
                raise BenchmarkError(f"installed cuPIQP Settings has no expected field {key!r}")
            setattr(settings, key, value)
    return {
        key: _jsonable(getattr(settings, key))
        for key in (
            "dtype",
            "max_iter",
            "eps_abs",
            "eps_rel",
            "check_duality_gap",
            "eps_duality_gap_abs",
            "eps_duality_gap_rel",
            "preconditioner_iter",
            "preconditioner_reuse_on_update",
            "enable_cuda_graph",
            "compute_timings",
            "iterative_refinement_always_enabled",
        )
        if hasattr(settings, key)
    }


def _cupiqp_info_arrays(cp: Any, info: Any) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for name in (
        "primal_obj",
        "dual_obj",
        "duality_gap",
        "duality_gap_rel",
        "primal_res",
        "primal_res_rel",
        "dual_res",
        "dual_res_rel",
        "rho",
        "delta",
        "mu",
        "primal_step",
        "dual_step",
        "setup_time",
        "solve_time",
        "run_time",
        "kkt_factor_time",
        "kkt_solve_time",
    ):
        if hasattr(info, name):
            result[name] = np.asarray(cp.asnumpy(getattr(info, name)))
    if hasattr(info, "iter"):
        result["iter"] = np.asarray(info.iter)
    return result


def _run_cupiqp(
    label: str,
    p_gpu: Any,
    q_gpu: Any,
    g_gpu: Any,
    h_gpu: Any,
    update_problem_batches: list[tuple[Any, Any]],
    deps: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    cp = deps["cp"]
    try:
        solver = deps["cupiqp"].DenseSolver(dtype="float64")
        settings = _solver_settings(solver, args)

        def setup() -> None:
            solver.setup(P=p_gpu, c=q_gpu, G=g_gpu, h_u=h_gpu, h_l=None)

        _, setup_ms, setup_wall = _cupy_gpu_timed(cp, setup)
        cold_status, cold_ms, cold_wall = _cupy_gpu_timed(cp, solver.solve)
        if not update_problem_batches:
            raise BenchmarkError(
                f"cuPIQP {label} timing requires at least one distinct real P/q update batch"
            )

        update_sequence = [*update_problem_batches, (p_gpu, q_gpu)]
        sequence_index = 0

        def update_and_solve() -> tuple[Any, int]:
            nonlocal sequence_index
            target_index = sequence_index % len(update_sequence)
            target_p, target_q = update_sequence[target_index]
            sequence_index += 1
            solver.update(P=target_p, c=target_q)
            return solver.solve(), target_index

        warmup = []
        for _ in range(args.warmup_solves):
            (status, target_index), gpu_ms, wall = _cupy_gpu_timed(
                cp, update_and_solve
            )
            warmup.append({"gpu_event_ms": gpu_ms, "wall_seconds": wall, "updated_problem_batch": target_index, "status": [_status_record(item) for item in (status if isinstance(status, list) else [status])]})
        measured = []
        measured_statuses = []
        for _ in range(args.timing_repeats):
            (status, target_index), gpu_ms, wall = _cupy_gpu_timed(
                cp, update_and_solve
            )
            measured.append({"gpu_event_ms": gpu_ms, "wall_seconds": wall, "updated_problem_batch": target_index})
            measured_statuses.append(status if isinstance(status, list) else [status])

        # Correctness diagnostics must always refer to the primary batch,
        # independent of warmup/repeat parity. This restore is intentionally
        # excluded from the measured timing.
        solver.update(P=p_gpu, c=q_gpu)
        final_primary_status = solver.solve()
    except Exception as error:
        raise BenchmarkError(
            f"cuPIQP {label} setup/solve failed: {type(error).__name__}: {error}"
        ) from error

    result = solver.result
    x = np.asarray(cp.asnumpy(result.x), dtype=np.float64)
    z_upper = np.asarray(cp.asnumpy(result.z_u), dtype=np.float64)
    s_upper = np.asarray(cp.asnumpy(result.s_u), dtype=np.float64)
    statuses = list(result.info.status)
    info = _cupiqp_info_arrays(cp, result.info)
    gpu_times = np.asarray([item["gpu_event_ms"] for item in measured], dtype=np.float64)
    wall_times = np.asarray([item["wall_seconds"] for item in measured], dtype=np.float64)
    batch_size = x.shape[0]
    lane_status = []
    for index, status in enumerate(statuses):
        record = _status_record(status)
        record["info"] = {
            name: _finite_float(values[index])
            for name, values in info.items()
            if index < len(values)
        }
        lane_status.append(record)
    final_measured = final_primary_status if isinstance(final_primary_status, list) else [final_primary_status]
    status_consistent = (
        len(final_measured) == len(statuses)
        and all(_status_record(a)["name"] == _status_record(b)["name"] for a, b in zip(final_measured, statuses))
    )
    return {
        "x": x,
        "z_upper": z_upper,
        "s_upper": s_upper,
        "lane_status": lane_status,
        "settings": settings,
        "timing": {
            "steady_state_definition": (
                "solver.update(P=new_real_P, c=new_real_q) + solver.solve(); "
                "G/h and fixed-NC structure are reused"
            ),
            "real_problem_batches_alternated": len(update_sequence),
            "setup": {"gpu_event_ms": setup_ms, "wall_seconds": setup_wall},
            "cold_solve": {
                "gpu_event_ms": cold_ms,
                "wall_seconds": cold_wall,
                "status": [_status_record(item) for item in (cold_status if isinstance(cold_status, list) else [cold_status])],
            },
            "extra_warmup_solves": warmup,
            "measured_repeats": args.timing_repeats,
            "measured_gpu_event_ms": gpu_times,
            "measured_wall_seconds": wall_times,
            "median_gpu_event_ms": float(np.median(gpu_times)),
            "min_gpu_event_ms": float(np.min(gpu_times)),
            "max_gpu_event_ms": float(np.max(gpu_times)),
            "median_wall_seconds": float(np.median(wall_times)),
            "samples_per_second_from_median_gpu_time": (
                batch_size * 1000.0 / float(np.median(gpu_times))
                if float(np.median(gpu_times)) > 0.0
                else None
            ),
        },
        "final_status_matches_unmeasured_primary_restore_return": status_consistent,
    }


def _solution_comparison(
    reference_x: np.ndarray | None,
    candidate_x: np.ndarray | None,
    p_reference: np.ndarray,
    q_reference: np.ndarray,
    flat_reference: np.ndarray,
    gravity: np.ndarray,
) -> dict[str, Any] | None:
    if reference_x is None or candidate_x is None:
        return None
    reference = np.asarray(reference_x, dtype=np.float64).reshape(-1)
    candidate = np.asarray(candidate_x, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(reference)) or not np.all(np.isfinite(candidate)):
        return {"available": False, "reason": "non-finite solution"}
    solution_report = _array_difference(reference, candidate)
    solution_report["cosine_similarity"] = _cosine(reference, candidate)
    ref_objective = float(0.5 * reference @ p_reference @ reference + q_reference @ reference)
    cand_objective = float(0.5 * candidate @ p_reference @ candidate + q_reference @ candidate)
    ref_wrench = flat_reference @ reference + gravity.astype(np.float64)
    cand_wrench = flat_reference @ candidate + gravity.astype(np.float64)
    wrench_delta = cand_wrench - ref_wrench
    return {
        "solution": solution_report,
        "objective_under_cpu_production_problem": {
            "clarabel": ref_objective,
            "candidate": cand_objective,
            "candidate_minus_clarabel": cand_objective - ref_objective,
            "absolute_difference": abs(cand_objective - ref_objective),
            "relative_to_max_abs_objective": abs(cand_objective - ref_objective)
            / max(1.0, abs(ref_objective), abs(cand_objective)),
        },
        "model_wrench_fp64_under_cpu_production_map": {
            "clarabel_equilibrium_norm": _norm(ref_wrench),
            "candidate_equilibrium_norm": _norm(cand_wrench),
            "vector_difference_max_abs": _norm(wrench_delta, order=np.inf),
            "vector_difference_l2": _norm(wrench_delta),
        },
    }


def _production_residual_oracles(
    grasp_t: Any,
    solutions: dict[str, np.ndarray],
    e_matrix: np.ndarray,
    gravity: np.ndarray,
    deps: dict[str, Any],
    device: Any,
) -> dict[str, list[dict[str, Any] | None]]:
    torch = deps["torch"]
    residual = deps["WrenchResidualModule"]().to(device)
    e_t = torch.tensor(e_matrix, dtype=torch.float32, device=device)
    gravity_t = torch.tensor(gravity, dtype=torch.float32, device=device)
    output: dict[str, list[dict[str, Any] | None]] = {name: [] for name in solutions}
    for name, x_batch in solutions.items():
        for index in range(grasp_t.shape[0]):
            x = np.asarray(x_batch[index])
            if not np.all(np.isfinite(x)):
                output[name].append(None)
                continue
            leaf = grasp_t[index].detach().clone().requires_grad_(True)
            solution_t = torch.tensor(
                x.reshape(-1, 6), dtype=torch.float32, device=device
            ).detach()
            error = residual(leaf, solution_t, e_t, gravity_t[index])
            loss = error.square()
            loss.backward()
            output[name].append(
                {
                    "wrench_error": float(error.detach().cpu()),
                    "square_loss": float(loss.detach().cpu()),
                    "grasp_gradient": leaf.grad.detach().cpu().numpy(),
                }
            )
    torch.cuda.synchronize(device)
    return output


def _gradient_comparison(
    reference: dict[str, Any] | None, candidate: dict[str, Any] | None
) -> dict[str, Any] | None:
    if reference is None or candidate is None:
        return None
    ref_grad = reference["grasp_gradient"]
    cand_grad = candidate["grasp_gradient"]
    difference = _array_difference(ref_grad, cand_grad)
    return {
        "definition": (
            "same production FP32 WrenchResidualModule; detached solution cast to FP32; "
            "loss = wrench_error.square(); derivative with respect to the same FP32 grasp matrix"
        ),
        "clarabel_wrench_error": reference["wrench_error"],
        "candidate_wrench_error": candidate["wrench_error"],
        "clarabel_square_loss": reference["square_loss"],
        "candidate_square_loss": candidate["square_loss"],
        "grasp_gradient": {
            **difference,
            "cosine_similarity": _cosine(ref_grad, cand_grad),
        },
    }


def _native_matrix_report(
    p_cpu: np.ndarray, q_cpu: np.ndarray, p_native: np.ndarray, q_native: np.ndarray
) -> dict[str, Any]:
    return {
        "aggregate": {
            "P": _array_difference(p_cpu, p_native),
            "q": _array_difference(q_cpu, q_native),
        },
        "per_lane": [
            {
                "lane": index,
                "P": _array_difference(p_cpu[index], p_native[index]),
                "q": _array_difference(q_cpu[index], q_native[index]),
            }
            for index in range(p_cpu.shape[0])
        ],
    }


def _summary(lanes: list[dict[str, Any]]) -> dict[str, Any]:
    status_counts = collections.Counter(lane["cupiqp_status"]["name"] for lane in lanes)

    def values(getter: Callable[[dict[str, Any]], Any]) -> list[float]:
        found = []
        for lane in lanes:
            try:
                value = getter(lane)
            except (KeyError, TypeError):
                continue
            parsed = _finite_float(value)
            if parsed is not None:
                found.append(parsed)
        return found

    metrics: dict[str, tuple[str, Callable[[dict[str, Any]], Any]]] = {
        "max_cupiqp_primal_violation_inf": ("max", lambda lane: lane["cupiqp_problem_metrics"]["primal_violation_inf"]),
        "max_cupiqp_stationarity_inf": ("max", lambda lane: lane["cupiqp_problem_metrics"]["kkt"]["stationarity_inf"]),
        "max_objective_abs_difference": ("max", lambda lane: lane["comparison_to_cpu_clarabel"]["objective_under_cpu_production_problem"]["absolute_difference"]),
        "max_solution_abs_difference": ("max", lambda lane: lane["comparison_to_cpu_clarabel"]["solution"]["max_abs"]),
        "max_wrench_vector_l2_difference": ("max", lambda lane: lane["comparison_to_cpu_clarabel"]["model_wrench_fp64_under_cpu_production_map"]["vector_difference_l2"]),
        "max_wrench_vector_inf_difference": ("max", lambda lane: lane["comparison_to_cpu_clarabel"]["model_wrench_fp64_under_cpu_production_map"]["vector_difference_max_abs"]),
        "max_residual_gradient_abs_difference": ("max", lambda lane: lane["production_residual_gradient_vs_clarabel"]["grasp_gradient"]["max_abs"]),
        "max_residual_gradient_relative_l2": ("max", lambda lane: lane["production_residual_gradient_vs_clarabel"]["grasp_gradient"]["relative_l2"]),
        "min_residual_gradient_cosine": ("min", lambda lane: lane["production_residual_gradient_vs_clarabel"]["grasp_gradient"]["cosine_similarity"]),
        "max_objective_abs_difference_vs_tight": ("max", lambda lane: lane["comparison_to_cpu_clarabel_tight"]["objective_under_cpu_production_problem"]["absolute_difference"]),
        "max_wrench_vector_l2_difference_vs_tight": ("max", lambda lane: lane["comparison_to_cpu_clarabel_tight"]["model_wrench_fp64_under_cpu_production_map"]["vector_difference_l2"]),
        "max_wrench_vector_inf_difference_vs_tight": ("max", lambda lane: lane["comparison_to_cpu_clarabel_tight"]["model_wrench_fp64_under_cpu_production_map"]["vector_difference_max_abs"]),
        "max_residual_gradient_abs_difference_vs_tight": ("max", lambda lane: lane["production_residual_gradient_vs_clarabel_tight"]["grasp_gradient"]["max_abs"]),
        "max_residual_gradient_relative_l2_vs_tight": ("max", lambda lane: lane["production_residual_gradient_vs_clarabel_tight"]["grasp_gradient"]["relative_l2"]),
        "min_residual_gradient_cosine_vs_tight": ("min", lambda lane: lane["production_residual_gradient_vs_clarabel_tight"]["grasp_gradient"]["cosine_similarity"]),
    }
    result: dict[str, Any] = {
        "status_counts": dict(sorted(status_counts.items())),
        "solved_lanes": int(sum(lane["cupiqp_status"]["solved"] for lane in lanes)),
        "total_lanes": len(lanes),
    }
    for name, (reduction, getter) in metrics.items():
        found = values(getter)
        result[name] = (max(found) if reduction == "max" else min(found)) if found else None
    return result


def _stage_lanes(
    selected: list[tuple[Path, dict[str, Any]]],
    cupiqp_result: dict[str, Any],
    p_problem: np.ndarray,
    q_problem: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    cpu_x: np.ndarray,
    cpu_tight_x: np.ndarray,
    p_cpu: np.ndarray,
    q_cpu: np.ndarray,
    flat_cpu: np.ndarray,
    gravity: np.ndarray,
    gradients: dict[str, list[dict[str, Any] | None]],
    gradient_key: str,
) -> list[dict[str, Any]]:
    lanes = []
    for index, (path, data) in enumerate(selected):
        candidate_x = cupiqp_result["x"][index]
        reference_x = cpu_x[index] if np.all(np.isfinite(cpu_x[index])) else None
        tight_reference_x = (
            cpu_tight_x[index] if np.all(np.isfinite(cpu_tight_x[index])) else None
        )
        lanes.append(
            {
                "lane": index,
                "path": str(path),
                "hand_layout": [str(value) for value in data["hand_cbody"]],
                "cupiqp_status": cupiqp_result["lane_status"][index],
                "cupiqp_problem_metrics": _problem_metrics(
                    p_problem[index],
                    q_problem[index],
                    g,
                    h,
                    candidate_x,
                    cupiqp_result["z_upper"][index],
                    cupiqp_result["s_upper"][index],
                ),
                "comparison_to_cpu_clarabel": _solution_comparison(
                    reference_x,
                    candidate_x,
                    p_cpu[index],
                    q_cpu[index],
                    flat_cpu[index],
                    gravity[index],
                ),
                "comparison_to_cpu_clarabel_tight": _solution_comparison(
                    tight_reference_x,
                    candidate_x,
                    p_cpu[index],
                    q_cpu[index],
                    flat_cpu[index],
                    gravity[index],
                ),
                "production_residual_gradient_vs_clarabel": _gradient_comparison(
                    gradients["clarabel"][index], gradients[gradient_key][index]
                ),
                "production_residual_gradient_vs_clarabel_tight": _gradient_comparison(
                    gradients["clarabel_tight"][index], gradients[gradient_key][index]
                ),
            }
        )
    return lanes


def _run_all(args: argparse.Namespace) -> dict[str, Any]:
    deps = _runtime_dependencies("all", args.device)
    torch = deps["torch"]
    cp = deps["cp"]
    if not torch.cuda.is_available():
        raise BenchmarkError("Torch reports CUDA unavailable; this cuPIQP oracle is GPU-only")
    try:
        device = torch.device(args.device)
    except Exception as error:
        raise BenchmarkError(f"invalid Torch device {args.device!r}: {error}") from error
    if device.type != "cuda":
        raise BenchmarkError(f"--device must be CUDA, got {device}")
    torch.cuda.set_device(device)
    device_index = torch.cuda.current_device() if device.index is None else device.index

    # The first B samples are the correctness batch.  A second disjoint B of
    # real contact geometries drives update+solve timing; timing the same P/q
    # repeatedly would not model production ADMM iterations.
    selected_all, selection_report = _select_layout_round_robin(
        args.input_root, args.contact_count, args.batch_size * 2
    )
    selected = selected_all[: args.batch_size]
    timing_selected = selected_all[args.batch_size :]
    with cp.cuda.Device(device_index):
        grasp_all_t, grasp_all_np, gravity_all, centers_all, grasp_report = _production_grasp_batch(
            selected_all, deps, device
        )
        qp = deps["ContactQPTorch"](
            list(args.miu_coef), backend="clarabel_cpu", runtime_backend="exact_cache"
        )
        qp.set_num_contact(args.contact_count)
        e_matrix = np.asarray(qp.E_matrix)
        g = np.asarray(qp.G_matrix)
        h = np.asarray(qp.h_matrix)
        p_all_cpu, q_all_cpu, flat_all_cpu, matrix_report = _cpu_production_matrices(
            grasp_all_np, e_matrix, gravity_all
        )
        p_cpu = p_all_cpu[: args.batch_size]
        q_cpu = q_all_cpu[: args.batch_size]
        flat_cpu = flat_all_cpu[: args.batch_size]
        gravity = gravity_all[: args.batch_size]
        grasp_t = grasp_all_t[: args.batch_size]
        cpu_x, cpu_z, cpu_lanes, cpu_timing = _solve_cpu_clarabel(
            p_cpu, q_cpu, g, h, deps
        )
        tight_overrides = {
            "tol_feas": args.tight_clarabel_tol,
            "tol_gap_abs": args.tight_clarabel_tol,
            "tol_gap_rel": args.tight_clarabel_tol,
            "tol_infeas_abs": args.tight_clarabel_tol,
            "tol_infeas_rel": args.tight_clarabel_tol,
        }
        cpu_tight_x, cpu_tight_z, cpu_tight_lanes, cpu_tight_timing = (
            _solve_cpu_clarabel(p_cpu, q_cpu, g, h, deps, tight_overrides)
        )
        gpu_arrays = _gpu_problem_arrays(
            grasp_all_t, p_all_cpu, q_all_cpu, e_matrix, gravity_all, g, h, cp
        )
        batch = args.batch_size
        g_primary = gpu_arrays["g"][:batch]
        h_primary = gpu_arrays["h"][:batch]
        solver_only = _run_cupiqp(
            "solver_only",
            gpu_arrays["p_source"][:batch],
            gpu_arrays["q_source"][:batch],
            g_primary,
            h_primary,
            [(gpu_arrays["p_source"][batch:], gpu_arrays["q_source"][batch:])],
            deps,
            args,
        )
        gpu_native = _run_cupiqp(
            "gpu_native",
            gpu_arrays["p_native"][:batch],
            gpu_arrays["q_native"][:batch],
            g_primary,
            h_primary,
            [(gpu_arrays["p_native"][batch:], gpu_arrays["q_native"][batch:])],
            deps,
            args,
        )
        gradients = _production_residual_oracles(
            grasp_t,
            {
                "clarabel": cpu_x,
                "clarabel_tight": cpu_tight_x,
                "solver_only": solver_only["x"],
                "gpu_native": gpu_native["x"],
            },
            e_matrix,
            gravity,
            deps,
            device,
        )

    solver_only_lanes = _stage_lanes(
        selected,
        solver_only,
        p_cpu,
        q_cpu,
        g,
        h,
        cpu_x,
        cpu_tight_x,
        p_cpu,
        q_cpu,
        flat_cpu,
        gravity,
        gradients,
        "solver_only",
    )
    native_p = gpu_arrays["p_native_cpu"][: args.batch_size]
    native_q = gpu_arrays["q_native_cpu"][: args.batch_size]
    gpu_native_lanes = _stage_lanes(
        selected,
        gpu_native,
        native_p,
        native_q,
        g,
        h,
        cpu_x,
        cpu_tight_x,
        p_cpu,
        q_cpu,
        flat_cpu,
        gravity,
        gradients,
        "gpu_native",
    )
    clarabel_default_vs_tight = [
        {
            "lane": index,
            "path": str(selected[index][0]),
            "solution_objective_wrench": _solution_comparison(
                cpu_x[index] if np.all(np.isfinite(cpu_x[index])) else None,
                cpu_tight_x[index] if np.all(np.isfinite(cpu_tight_x[index])) else None,
                p_cpu[index],
                q_cpu[index],
                flat_cpu[index],
                gravity[index],
            ),
            "production_residual_gradient": _gradient_comparison(
                gradients["clarabel"][index], gradients["clarabel_tight"][index]
            ),
        }
        for index in range(args.batch_size)
    ]

    return {
        "schema": "dexonomy-sharpa-cupiqp-oracle-v1",
        "separation_contract": {
            "solver_only": "cuPIQP receives an exact FP64 H2D copy of per-sample CPU production P/q",
            "gpu_native": "cuPIQP receives separately constructed batched GPU FP64 P/q; its construction error is reported independently",
            "no_combined_error_claim": True,
        },
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "cuda_runtime_seen_by_torch": str(torch.version.cuda),
            "cupy": str(cp.__version__),
            "cupiqp": _package_version("cupiqp") or getattr(deps["cupiqp"], "__version__", None),
            "qpsolvers": _package_version("qpsolvers"),
            "clarabel": _package_version("clarabel"),
        },
        "input": {
            "root": str(args.input_root.expanduser().resolve()),
            "contact_count": args.contact_count,
            "batch_size": args.batch_size,
            "selected_paths": [str(path) for path, _ in selected],
            "timing_update_paths": [str(path) for path, _ in timing_selected],
            "selected_real_payloads_total": len(selected_all),
            "correctness_batch_size": args.batch_size,
            "timing_uses_disjoint_second_batch": True,
            "selection": selection_report,
        },
        "device": {
            "requested": args.device,
            "resolved_index": device_index,
            "name": torch.cuda.get_device_name(device_index),
        },
        "problem": {
            "dtype": "float64",
            "variables": int(6 * args.contact_count),
            "upper_inequalities": int(7 * args.contact_count + 1),
            "lower_inequality_block": "omitted",
            "miu_coef": list(args.miu_coef),
            "E_dtype": str(e_matrix.dtype),
            "G_dtype": str(g.dtype),
            "h_dtype": str(h.dtype),
        },
        "production_reference": {
            "grasp_matrix": grasp_report,
            "cpu_P_q": matrix_report,
            "cpu_clarabel": {
                "timing": cpu_timing,
                "lanes": [
                    {"lane": index, "path": str(selected[index][0]), **lane}
                    for index, lane in enumerate(cpu_lanes)
                ],
            },
            "cpu_clarabel_tight": {
                "purpose": "mathematical-accuracy oracle; production behavior remains the default Clarabel baseline",
                "timing": cpu_tight_timing,
                "lanes": [
                    {"lane": index, "path": str(selected[index][0]), **lane}
                    for index, lane in enumerate(cpu_tight_lanes)
                ],
            },
            "clarabel_default_vs_tight": clarabel_default_vs_tight,
        },
        "stages": {
            "solver_only": {
                "definition": (
                    "CPU production FP64 P/q copied unchanged to GPU; all comparison error in "
                    "this stage is downstream of the matrix-construction boundary"
                ),
                "source_h2d": gpu_arrays["source_h2d"],
                "cupiqp_timing": solver_only["timing"],
                "cupiqp_settings": solver_only["settings"],
                "summary": _summary(solver_only_lanes),
                "lanes": solver_only_lanes,
            },
            "gpu_native": {
                "definition": (
                    "same production FP32 grasp matrix; batched CuPy FP64 E/gravity promotion "
                    "and P/q reductions; solved as a distinct cuPIQP problem"
                ),
                "P_q_construction_timing": gpu_arrays["native_build_timing"],
                "P_q_vs_cpu_production": _native_matrix_report(
                    p_cpu, q_cpu, native_p, native_q
                ),
                "cupiqp_timing": gpu_native["timing"],
                "cupiqp_settings": gpu_native["settings"],
                "summary": _summary(gpu_native_lanes),
                "lanes": gpu_native_lanes,
            },
        },
        "interpretation_notes": [
            "A non-solved cuPIQP status is a hard deployment failure even if its returned x has small residuals.",
            "gpu_native cupiqp_problem_metrics use native P/q; its comparison_to_cpu_clarabel is explicitly re-evaluated under CPU production P/q.",
            "The production residual-gradient oracle casts each detached solution to FP32 exactly at the existing downstream boundary.",
            "Cold/setup timing includes cuPIQP/Warp initialization effects; use measured median for steady-state solver throughput.",
            "This is a single-QP numerical oracle; deployment still requires the separate 100-step full-pipeline behavior gate.",
        ],
    }


def _artifact_fingerprint(arrays: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = np.ascontiguousarray(arrays[name])
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(repr(array.shape).encode("ascii"))
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _write_npz(
    path: Path | None,
    schema: str,
    metadata: dict[str, Any],
    arrays: dict[str, np.ndarray],
    overwrite: bool,
) -> Path:
    if path is None:
        raise BenchmarkError("this phase requires an explicit NPZ output path")
    resolved = path.expanduser().resolve()
    if resolved.suffix.lower() != ".npz":
        raise BenchmarkError(f"artifact path must end in .npz: {resolved}")
    if resolved.exists() and not overwrite:
        raise BenchmarkError(
            f"refusing to overwrite existing artifact {resolved}; pass --overwrite-artifacts explicitly"
        )
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": np.asarray(schema),
        "metadata_json": np.asarray(
            json.dumps(_jsonable(metadata), sort_keys=True, allow_nan=False)
        ),
        **arrays,
    }
    with resolved.open("wb") as stream:
        np.savez(stream, **payload)
    return resolved


def _read_npz(path: Path | None, expected_schema: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if path is None:
        raise BenchmarkError("this phase requires an explicit NPZ input path")
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise BenchmarkError(f"artifact does not exist: {resolved}")
    try:
        with np.load(resolved, allow_pickle=False) as archive:
            schema = str(archive["schema"].item())
            metadata = json.loads(str(archive["metadata_json"].item()))
            arrays = {
                name: np.array(archive[name], copy=True)
                for name in archive.files
                if name not in ("schema", "metadata_json")
            }
    except Exception as error:
        raise BenchmarkError(
            f"failed to read artifact {resolved}: {type(error).__name__}: {error}"
        ) from error
    if schema != expected_schema:
        raise BenchmarkError(
            f"artifact {resolved} has schema {schema!r}, expected {expected_schema!r}"
        )
    return metadata, arrays


def _torch_device_for_phase(deps: dict[str, Any], requested: str) -> tuple[Any, int]:
    torch = deps["torch"]
    if not torch.cuda.is_available():
        raise BenchmarkError("Torch reports CUDA unavailable; prepare/compare require the production CUDA path")
    try:
        device = torch.device(requested)
    except Exception as error:
        raise BenchmarkError(f"invalid Torch device {requested!r}: {error}") from error
    if device.type != "cuda":
        raise BenchmarkError(f"--device must be CUDA, got {device}")
    torch.cuda.set_device(device)
    return device, torch.cuda.current_device() if device.index is None else device.index


def _cupy_device_index(requested: str) -> int:
    text = str(requested).strip().lower()
    if text == "cuda":
        return 0
    if text.startswith("cuda:"):
        text = text.split(":", 1)[1]
    try:
        index = int(text)
    except ValueError as error:
        raise BenchmarkError(f"--device must look like cuda:0 for solve, got {requested!r}") from error
    if index < 0:
        raise BenchmarkError(f"CUDA device index must be non-negative, got {index}")
    return index


def _run_prepare(args: argparse.Namespace) -> dict[str, Any]:
    deps = _runtime_dependencies("prepare")
    device, device_index = _torch_device_for_phase(deps, args.device)
    selected_all, selection_report = _select_layout_round_robin(
        args.input_root, args.contact_count, args.batch_size * 2
    )
    grasp_t, grasp, gravity, centers, grasp_report = _production_grasp_batch(
        selected_all, deps, device
    )
    # The tensor is no longer needed; retaining only its exact FP32 bytes makes
    # the boundary portable to a cuPIQP-only environment.
    del grasp_t
    qp = deps["ContactQPTorch"](
        list(args.miu_coef), backend="clarabel_cpu", runtime_backend="exact_cache"
    )
    qp.set_num_contact(args.contact_count)
    e_matrix = np.asarray(qp.E_matrix)
    g = np.asarray(qp.G_matrix)
    h = np.asarray(qp.h_matrix)
    p_all, q_all, flat_all, matrix_report = _cpu_production_matrices(
        grasp, e_matrix, gravity
    )
    batch = args.batch_size
    cpu_x, cpu_z, cpu_lanes, cpu_timing = _solve_cpu_clarabel(
        p_all[:batch], q_all[:batch], g, h, deps
    )
    tight_overrides = {
        "tol_feas": args.tight_clarabel_tol,
        "tol_gap_abs": args.tight_clarabel_tol,
        "tol_gap_rel": args.tight_clarabel_tol,
        "tol_infeas_abs": args.tight_clarabel_tol,
        "tol_infeas_rel": args.tight_clarabel_tol,
    }
    cpu_tight_x, cpu_tight_z, cpu_tight_lanes, cpu_tight_timing = (
        _solve_cpu_clarabel(
            p_all[:batch], q_all[:batch], g, h, deps, tight_overrides
        )
    )
    arrays = {
        "grasp_fp32": grasp,
        "gravity_fp32": gravity,
        "centers_fp32": centers,
        "E_fp64": e_matrix,
        "G_fp64": g,
        "h_fp64": h,
        "P_cpu_fp64": p_all,
        "q_cpu_fp64": q_all,
        "flat_cpu_fp64": flat_all[:batch],
        "clarabel_x_fp64": cpu_x,
        "clarabel_z_fp64": cpu_z,
        "clarabel_tight_x_fp64": cpu_tight_x,
        "clarabel_tight_z_fp64": cpu_tight_z,
    }
    fingerprint = _artifact_fingerprint(arrays)
    selected_paths = [str(path) for path, _ in selected_all]
    layouts = [[str(value) for value in data["hand_cbody"]] for _, data in selected_all]
    metadata = {
        "schema": "dexonomy-sharpa-cupiqp-prepare-v1",
        "fingerprint": fingerprint,
        "created_by_phase": "prepare",
        "contact_count": args.contact_count,
        "batch_size": batch,
        "real_problem_batches": 2,
        "miu_coef": list(args.miu_coef),
        "selected_paths": selected_paths,
        "hand_layouts": layouts,
        "selection": selection_report,
        "production_grasp": grasp_report,
        "cpu_P_q": matrix_report,
        "cpu_clarabel_timing": cpu_timing,
        "cpu_clarabel_lanes": cpu_lanes,
        "cpu_clarabel_tight_timing": cpu_tight_timing,
        "cpu_clarabel_tight_lanes": cpu_tight_lanes,
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": str(deps["torch"].__version__),
            "qpsolvers": _package_version("qpsolvers"),
            "clarabel": _package_version("clarabel"),
        },
        "device": {"requested": args.device, "index": device_index, "name": deps["torch"].cuda.get_device_name(device_index)},
    }
    output = _write_npz(
        args.prepared_npz,
        "dexonomy-sharpa-cupiqp-prepare-v1",
        metadata,
        arrays,
        args.overwrite_artifacts,
    )
    return {
        "phase": "prepare",
        "prepared_npz": str(output),
        "fingerprint": fingerprint,
        "correctness_batch_size": batch,
        "disjoint_real_timing_batch_size": batch,
        "clarabel_found": cpu_timing["found"],
        "clarabel_tight_found": cpu_tight_timing["found"],
        "next": (
            "run --phase solve --prepared-npz <this file> --solutions-npz <new file> "
            "inside the cuPIQP overlay environment"
        ),
    }


def _solver_artifact_view(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "lane_status": result["lane_status"],
        "settings": result["settings"],
        "timing": result["timing"],
        "final_status_matches_unmeasured_primary_restore_return": result[
            "final_status_matches_unmeasured_primary_restore_return"
        ],
    }


def _run_solve(args: argparse.Namespace) -> dict[str, Any]:
    deps = _runtime_dependencies("solve", args.device)
    prepared_metadata, prepared = _read_npz(
        args.prepared_npz, "dexonomy-sharpa-cupiqp-prepare-v1"
    )
    batch = int(prepared_metadata["batch_size"])
    if prepared["P_cpu_fp64"].shape[0] != batch * 2:
        raise BenchmarkError("prepared artifact must contain two disjoint real P/q batches")
    fingerprint = _artifact_fingerprint(prepared)
    if fingerprint != prepared_metadata.get("fingerprint"):
        raise BenchmarkError("prepared artifact fingerprint mismatch; file is corrupt or fields were mixed")
    cp = deps["cp"]
    device_index = _cupy_device_index(args.device)
    with cp.cuda.Device(device_index):
        gpu_arrays = _gpu_problem_arrays(
            prepared["grasp_fp32"],
            prepared["P_cpu_fp64"],
            prepared["q_cpu_fp64"],
            prepared["E_fp64"],
            prepared["gravity_fp32"],
            prepared["G_fp64"],
            prepared["h_fp64"],
            cp,
        )
        g_primary = gpu_arrays["g"][:batch]
        h_primary = gpu_arrays["h"][:batch]
        solver_only = _run_cupiqp(
            "solver_only",
            gpu_arrays["p_source"][:batch],
            gpu_arrays["q_source"][:batch],
            g_primary,
            h_primary,
            [(gpu_arrays["p_source"][batch:], gpu_arrays["q_source"][batch:])],
            deps,
            args,
        )
        gpu_native = _run_cupiqp(
            "gpu_native",
            gpu_arrays["p_native"][:batch],
            gpu_arrays["q_native"][:batch],
            g_primary,
            h_primary,
            [(gpu_arrays["p_native"][batch:], gpu_arrays["q_native"][batch:])],
            deps,
            args,
        )
    arrays = {
        "solver_only_x_fp64": solver_only["x"],
        "solver_only_z_upper_fp64": solver_only["z_upper"],
        "solver_only_s_upper_fp64": solver_only["s_upper"],
        "gpu_native_x_fp64": gpu_native["x"],
        "gpu_native_z_upper_fp64": gpu_native["z_upper"],
        "gpu_native_s_upper_fp64": gpu_native["s_upper"],
        "P_native_fp64": gpu_arrays["p_native_cpu"],
        "q_native_fp64": gpu_arrays["q_native_cpu"],
    }
    metadata = {
        "schema": "dexonomy-sharpa-cupiqp-solutions-v1",
        "prepared_fingerprint": fingerprint,
        "batch_size": batch,
        "contact_count": int(prepared_metadata["contact_count"]),
        "device": {"requested": args.device, "index": device_index},
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "cupy": str(cp.__version__),
            "cupiqp": _package_version("cupiqp") or getattr(deps["cupiqp"], "__version__", None),
        },
        "source_h2d": gpu_arrays["source_h2d"],
        "native_build_timing": gpu_arrays["native_build_timing"],
        "solver_only": _solver_artifact_view(solver_only),
        "gpu_native": _solver_artifact_view(gpu_native),
    }
    output = _write_npz(
        args.solutions_npz,
        "dexonomy-sharpa-cupiqp-solutions-v1",
        metadata,
        arrays,
        args.overwrite_artifacts,
    )
    return {
        "phase": "solve",
        "solutions_npz": str(output),
        "prepared_fingerprint": fingerprint,
        "solver_only_status_counts": dict(
            collections.Counter(item["name"] for item in metadata["solver_only"]["lane_status"])
        ),
        "gpu_native_status_counts": dict(
            collections.Counter(item["name"] for item in metadata["gpu_native"]["lane_status"])
        ),
        "solver_only_update_plus_solve_median_ms": solver_only["timing"]["median_gpu_event_ms"],
        "gpu_native_update_plus_solve_median_ms": gpu_native["timing"]["median_gpu_event_ms"],
        "next": (
            "run --phase compare --prepared-npz <prepare file> --solutions-npz "
            "<this file> in the Dexonomy Torch environment"
        ),
    }


def _result_from_solution_artifact(
    metadata: dict[str, Any], arrays: dict[str, np.ndarray], stage: str
) -> dict[str, Any]:
    prefix = stage
    return {
        "x": arrays[f"{prefix}_x_fp64"],
        "z_upper": arrays[f"{prefix}_z_upper_fp64"],
        "s_upper": arrays[f"{prefix}_s_upper_fp64"],
        "lane_status": metadata[stage]["lane_status"],
        "settings": metadata[stage]["settings"],
        "timing": metadata[stage]["timing"],
    }


def _run_compare(args: argparse.Namespace) -> dict[str, Any]:
    deps = _runtime_dependencies("compare")
    prepared_metadata, prepared = _read_npz(
        args.prepared_npz, "dexonomy-sharpa-cupiqp-prepare-v1"
    )
    solution_metadata, solutions = _read_npz(
        args.solutions_npz, "dexonomy-sharpa-cupiqp-solutions-v1"
    )
    if solution_metadata.get("prepared_fingerprint") != prepared_metadata.get("fingerprint"):
        raise BenchmarkError("solutions artifact was produced from a different prepared artifact")
    fingerprint = _artifact_fingerprint(prepared)
    if fingerprint != prepared_metadata.get("fingerprint"):
        raise BenchmarkError("prepared artifact fingerprint mismatch; file is corrupt or fields were mixed")
    batch = int(prepared_metadata["batch_size"])
    device, device_index = _torch_device_for_phase(deps, args.device)
    torch = deps["torch"]
    grasp_t = torch.tensor(
        prepared["grasp_fp32"][:batch], dtype=torch.float32, device=device
    )
    solver_only = _result_from_solution_artifact(
        solution_metadata, solutions, "solver_only"
    )
    gpu_native = _result_from_solution_artifact(
        solution_metadata, solutions, "gpu_native"
    )
    gradients = _production_residual_oracles(
        grasp_t,
        {
            "clarabel": prepared["clarabel_x_fp64"],
            "clarabel_tight": prepared["clarabel_tight_x_fp64"],
            "solver_only": solver_only["x"],
            "gpu_native": gpu_native["x"],
        },
        prepared["E_fp64"],
        prepared["gravity_fp32"][:batch],
        deps,
        device,
    )
    selected = [
        (
            Path(prepared_metadata["selected_paths"][index]),
            {"hand_cbody": prepared_metadata["hand_layouts"][index]},
        )
        for index in range(batch)
    ]
    p_cpu = prepared["P_cpu_fp64"][:batch]
    q_cpu = prepared["q_cpu_fp64"][:batch]
    native_p = solutions["P_native_fp64"][:batch]
    native_q = solutions["q_native_fp64"][:batch]
    common = (
        selected,
        prepared["G_fp64"],
        prepared["h_fp64"],
        prepared["clarabel_x_fp64"],
        prepared["clarabel_tight_x_fp64"],
        p_cpu,
        q_cpu,
        prepared["flat_cpu_fp64"],
        prepared["gravity_fp32"][:batch],
        gradients,
    )
    solver_only_lanes = _stage_lanes(
        common[0], solver_only, p_cpu, q_cpu, *common[1:], "solver_only"
    )
    native_lanes = _stage_lanes(
        common[0], gpu_native, native_p, native_q, *common[1:], "gpu_native"
    )
    clarabel_default_vs_tight = [
        {
            "lane": index,
            "path": prepared_metadata["selected_paths"][index],
            "solution_objective_wrench": _solution_comparison(
                prepared["clarabel_x_fp64"][index]
                if np.all(np.isfinite(prepared["clarabel_x_fp64"][index]))
                else None,
                prepared["clarabel_tight_x_fp64"][index]
                if np.all(np.isfinite(prepared["clarabel_tight_x_fp64"][index]))
                else None,
                p_cpu[index],
                q_cpu[index],
                prepared["flat_cpu_fp64"][index],
                prepared["gravity_fp32"][index],
            ),
            "production_residual_gradient": _gradient_comparison(
                gradients["clarabel"][index], gradients["clarabel_tight"][index]
            ),
        }
        for index in range(batch)
    ]
    return {
        "schema": "dexonomy-sharpa-cupiqp-oracle-v1",
        "phase": "compare",
        "artifact_link": {
            "prepared_npz": str(args.prepared_npz.expanduser().resolve()),
            "solutions_npz": str(args.solutions_npz.expanduser().resolve()),
            "verified_fingerprint": fingerprint,
        },
        "separation_contract": {
            "solver_only": "exact CPU production FP64 P/q H2D",
            "gpu_native": "same production FP32 grasp, GPU FP64 batched P/q",
            "no_combined_error_claim": True,
        },
        "versions": {
            "prepare": prepared_metadata.get("versions"),
            "solve": solution_metadata.get("versions"),
            "compare": {"python": sys.version.split()[0], "numpy": np.__version__, "torch": str(torch.__version__)},
        },
        "device": {"requested": args.device, "index": device_index, "name": torch.cuda.get_device_name(device_index)},
        "input": {
            "contact_count": int(prepared_metadata["contact_count"]),
            "batch_size": batch,
            "selected_paths": prepared_metadata["selected_paths"][:batch],
            "timing_update_paths": prepared_metadata["selected_paths"][batch:],
            "selection": prepared_metadata.get("selection"),
        },
        "production_reference": {
            "grasp_matrix": prepared_metadata.get("production_grasp"),
            "cpu_P_q": prepared_metadata.get("cpu_P_q"),
            "cpu_clarabel": {
                "timing": prepared_metadata.get("cpu_clarabel_timing"),
                "lanes": [
                    {
                        "lane": index,
                        "path": prepared_metadata["selected_paths"][index],
                        **prepared_metadata["cpu_clarabel_lanes"][index],
                    }
                    for index in range(batch)
                ],
            },
            "cpu_clarabel_tight": {
                "purpose": "mathematical-accuracy oracle; not the production behavior baseline",
                "timing": prepared_metadata.get("cpu_clarabel_tight_timing"),
                "lanes": [
                    {
                        "lane": index,
                        "path": prepared_metadata["selected_paths"][index],
                        **prepared_metadata["cpu_clarabel_tight_lanes"][index],
                    }
                    for index in range(batch)
                ],
            },
            "clarabel_default_vs_tight": clarabel_default_vs_tight,
        },
        "stages": {
            "solver_only": {
                "source_h2d": solution_metadata.get("source_h2d"),
                "cupiqp_timing": solver_only["timing"],
                "cupiqp_settings": solver_only["settings"],
                "summary": _summary(solver_only_lanes),
                "lanes": solver_only_lanes,
            },
            "gpu_native": {
                "P_q_construction_timing": solution_metadata.get("native_build_timing"),
                "P_q_vs_cpu_production": _native_matrix_report(p_cpu, q_cpu, native_p, native_q),
                "cupiqp_timing": gpu_native["timing"],
                "cupiqp_settings": gpu_native["settings"],
                "summary": _summary(native_lanes),
                "lanes": native_lanes,
            },
        },
        "interpretation_notes": [
            "Production-default Clarabel is the behavior baseline; tight Clarabel is the mathematical-accuracy baseline.",
            "A GPU result closer to tight Clarabel must not be rejected solely because it differs from default Clarabel by the same amount as default-vs-tight.",
            "This single-QP oracle does not replace the required 100-step full-pipeline behavior comparison.",
        ],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.tight_clarabel_tol <= 0.0 or not math.isfinite(args.tight_clarabel_tol):
        raise BenchmarkError("--tight-clarabel-tol must be finite and positive")
    if args.phase in ("prepare", "all"):
        if args.input_root is None:
            raise BenchmarkError(f"--phase {args.phase} requires input_root")
        if args.contact_count is None:
            raise BenchmarkError(f"--phase {args.phase} requires --contact-count")
    if args.phase in ("solve", "compare") and args.prepared_npz is None:
        raise BenchmarkError(f"--phase {args.phase} requires --prepared-npz")
    if args.phase in ("solve", "compare") and args.solutions_npz is None:
        raise BenchmarkError(f"--phase {args.phase} requires --solutions-npz")
    if args.phase == "prepare" and args.prepared_npz is None:
        raise BenchmarkError("--phase prepare requires --prepared-npz output")
    if args.phase == "prepare":
        return _run_prepare(args)
    if args.phase == "solve":
        return _run_solve(args)
    if args.phase == "compare":
        return _run_compare(args)
    return _run_all(args)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        report = run(args)
    except BenchmarkError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
    print(json.dumps(_jsonable(report), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
