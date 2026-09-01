#!/usr/bin/env python3
"""Lab-only gate for leading-batch ReLUQP cache bucketing.

The exact segmented-graph gate keys its constraint/solver/graph cache by the
literal ``(leading QP batch, contacts, device)`` shape.  That is safe, but
three independent real B10 blocks can have three different tail sizes and
therefore pay three cold captures and retain three large workspaces.

This gate keeps each B10 filter semantically independent and changes only the
outer, row-independent QP batch dimension.  A candidate bucket is populated as

``[all real rows, copies of the last real row as dummy rows]``.

The copies make the global ``torch.all(converge_flag)`` decision logically
identical to the unpadded solve: every dummy has the convergence history of an
already-present real row.  Results and every convergence flag are sliced back
to the real prefix before the QP threshold is evaluated.  All reductions
inside a real row retain their original contact/constraint dimensions and
order.  CUDA may nevertheless choose a shape-dependent kernel, so CPU raw
equality is only a feasibility result; the three-real-B10 runtime gate remains
fail-closed on byte equality.

Nothing in this module is imported or selected by production.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch

REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from tools.accel_lab import init_filter_qp_segment_graph_gate as graph_gate
from tools.accel_lab.init_exact_lab import (
    ALLOWED_OUTPUT_ROOT,
    StageBook,
    _base_cfg,
    _environment_report,
    _family_sample_key,
    _import_production,
    _load_object_cache,
    _new_template_loader,
    _object_block_fingerprint,
    _to_device,
    _write_json_create,
)
from tools.accel_lab.init_filter_lazy_index_gate import (
    LazyIndexInitFilter,
    _assert_gpu,
)
from tools.accel_lab.init_object_superbatch_gate import (
    CANONICAL_B,
    DEFAULT_GPU_UUID,
    OFFICIAL_H,
    _normal_uuid,
    _sha256_file,
)

DEFAULT_FAMILY = graph_gate.DEFAULT_FAMILY
BLOCK_COUNT = 3
SCENES = BLOCK_COUNT * CANONICAL_B
OFFICIAL_QP_SCALAR_CAPACITY = 30_000
DEFAULT_ALIGNMENTS = (64, 128, 256, 512, 1024)
MAX_PADDING_FRACTION = 0.25
MAX_CACHED_STATIC_BYTES = 8 * 1024**3
EXPECTED_GEN_INIT_SHA256 = graph_gate.EXPECTED_GEN_INIT_SHA256
EXPECTED_QP_SOURCE_SHA256 = graph_gate.EXPECTED_QP_SOURCE_SHA256


class GateError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise GateError(message)


@dataclass(frozen=True)
class BatchPolicy:
    name: str
    alignment: int | None = None
    fixed_batch: int | None = None
    use_official_capacity: bool = False
    ceil_power_of_two: bool = False

    def target(self, batch: int, contacts: int) -> int:
        batch = int(batch)
        contacts = int(contacts)
        require(batch > 0 and contacts > 0, "batch and contacts must be positive")
        capacity = OFFICIAL_QP_SCALAR_CAPACITY // contacts
        require(batch <= capacity, "real QP chunk exceeds official capacity")
        if self.name == "exact":
            target = batch
        elif self.use_official_capacity:
            target = capacity
        elif self.ceil_power_of_two:
            target = 1 << (batch - 1).bit_length()
            target = min(target, capacity)
        elif self.fixed_batch is not None:
            target = int(self.fixed_batch)
        else:
            require(
                self.alignment is not None and self.alignment > 0,
                "aligned policy requires a positive alignment",
            )
            target = math.ceil(batch / self.alignment) * self.alignment
            target = min(target, capacity)
        require(target >= batch, "bucket may not truncate a real QP batch")
        return target


EXACT_POLICY = BatchPolicy("exact")
CAPACITY_POLICY = BatchPolicy("official_capacity", use_official_capacity=True)
CEIL_POWER2_POLICY = BatchPolicy("ceil_power2", ceil_power_of_two=True)


def _aligned_policy(alignment: int) -> BatchPolicy:
    return BatchPolicy(f"align_{int(alignment)}", alignment=int(alignment))


def _rho_count() -> int:
    rhos = [0.1]
    rho = 0.1 / 5.0
    while rho >= 1e-3:
        rhos.append(rho)
        rho /= 5.0
    rho = 0.1 * 5.0
    while rho <= 1e3:
        rhos.append(rho)
        rho *= 5.0
    return len(rhos)


def _cached_static_bytes(batch: int, contacts: int) -> int:
    """Exact persistent tensor bytes for one current bank key.

    This includes cached G/l/h and every persistent tensor constructed by
    production ``_RELUQP``.  It intentionally excludes dynamic P/q/target
    temporaries and the backend-owned CUDA graph private pool; those are
    measured by the future runtime gate.
    """

    batch = int(batch)
    contacts = int(contacts)
    nx = 6 * contacts
    nc = nx + contacts + 1
    state = nx + 2 * nc
    rhos = _rho_count()
    float_elements = (
        batch * nc * nx  # cached G
        + 2 * batch * nc  # cached l/h
        + rhos  # rho values
        + 2 * rhos * nc * nc  # rho and inverse-rho matrices
        + nx * nx  # sigma
        + (rhos + 1) * batch * state * state  # W_ks
        + (rhos + 1) * batch * state  # b_ks
        + 2 * batch * state  # output/tmp_output
    )
    int64_elements = 2 * batch  # rho_ind and help_arange
    return int(float_elements * 4 + int64_elements * 8)


def _tensor_storage_bytes(root: Any) -> int:
    """Count unique tensor storages reachable from a CPU bank."""

    seen_objects: set[int] = set()
    seen_storages: set[tuple[str, int, int]] = set()
    total = 0

    def visit(value: Any) -> None:
        nonlocal total
        identity = id(value)
        if identity in seen_objects:
            return
        seen_objects.add(identity)
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            key = (str(value.device), int(storage.data_ptr()), int(storage.nbytes()))
            if key not in seen_storages:
                seen_storages.add(key)
                total += int(storage.nbytes())
            return
        if isinstance(value, dict):
            for child in value.values():
                visit(child)
            return
        if isinstance(value, (tuple, list)):
            for child in value:
                visit(child)
            return
        if hasattr(value, "__dict__"):
            for child in vars(value).values():
                visit(child)

    visit(root)
    return total


def _policy_model(
    batches: Iterable[int], contacts: int, policy: BatchPolicy
) -> dict[str, object]:
    real = [int(value) for value in batches]
    require(real, "shape policy requires at least one real QP call")
    targets = [policy.target(value, contacts) for value in real]
    keys = list(dict.fromkeys(targets))
    misses = len(keys)
    hits = len(targets) - misses
    real_rows = sum(real)
    executed_rows = sum(targets)
    cached_bytes = sum(_cached_static_bytes(value, contacts) for value in keys)
    capacity = OFFICIAL_QP_SCALAR_CAPACITY // int(contacts)

    def partition(full: bool) -> dict[str, object]:
        selected = [
            target
            for real_batch, target in zip(real, targets)
            if (real_batch == capacity) is full
        ]
        unique = list(dict.fromkeys(selected))
        misses = len(unique)
        hits = len(selected) - misses
        return {
            "call_count": len(selected),
            "execution_batches": selected,
            "unique_execution_shapes": unique,
            "cache_hits": hits,
            "cache_misses": misses,
            "cache_hit_rate": hits / len(selected) if selected else None,
        }

    return {
        "policy": policy.name,
        "contacts": int(contacts),
        "real_batches": real,
        "execution_batches": targets,
        "call_count": len(real),
        "unique_shape_count": misses,
        "cold_capture_count": misses,
        "cache_hits": hits,
        "cache_misses": misses,
        "cache_hit_rate": hits / len(real),
        "real_rows": real_rows,
        "executed_rows": executed_rows,
        "dummy_rows": executed_rows - real_rows,
        "padding_fraction_of_real": (executed_rows - real_rows) / real_rows,
        "cached_static_bytes_lower_bound": cached_bytes,
        "cached_static_gib_lower_bound": cached_bytes / 1024**3,
        "within_static_memory_cap": cached_bytes <= MAX_CACHED_STATIC_BYTES,
        "cache_key_contract": "(execution_batch, contacts, device)",
        "full_chunk_capacity": capacity,
        "full_chunks": partition(True),
        "variable_tails": partition(False),
    }


def _candidate_models(batches: Iterable[int], contacts: int) -> list[dict[str, object]]:
    values = tuple(int(value) for value in batches)
    policies = (
        EXACT_POLICY,
        CEIL_POWER2_POLICY,
        *(_aligned_policy(value) for value in DEFAULT_ALIGNMENTS),
        CAPACITY_POLICY,
    )
    return [_policy_model(values, contacts, policy) for policy in policies]


def _select_policy(batches: Iterable[int], contacts: int) -> tuple[BatchPolicy, list[dict[str, object]]]:
    values = tuple(int(value) for value in batches)
    policies = (
        EXACT_POLICY,
        CEIL_POWER2_POLICY,
        *(_aligned_policy(value) for value in DEFAULT_ALIGNMENTS),
        CAPACITY_POLICY,
    )
    modeled = [(policy, _policy_model(values, contacts, policy)) for policy in policies]
    exact = modeled[0][1]
    eligible = [
        (policy, model)
        for policy, model in modeled[1:]
        if int(model["unique_shape_count"]) < int(exact["unique_shape_count"])
        and float(model["padding_fraction_of_real"]) <= MAX_PADDING_FRACTION
        and bool(model["within_static_memory_cap"])
        and int(model["cached_static_bytes_lower_bound"])
        <= int(exact["cached_static_bytes_lower_bound"])
    ]
    if not eligible:
        return EXACT_POLICY, [model for _, model in modeled]
    selected, _ = min(
        eligible,
        key=lambda item: (
            int(item[1]["unique_shape_count"]),
            int(item[1]["cached_static_bytes_lower_bound"]),
            int(item[1]["dummy_rows"]),
        ),
    )
    return selected, [model for _, model in modeled]


def _last_row_pad_args(
    args: tuple[Any, ...], target_batch: int
) -> tuple[tuple[Any, ...], dict[str, object]]:
    real_batch = int(args[0].shape[0])
    require(real_batch > 0, "cannot pad an empty QP call")
    require(target_batch >= real_batch, "target batch truncates real rows")
    require(
        all(int(value.shape[0]) == real_batch for value in args[:4]),
        "QP input leading dimensions differ",
    )
    indices = torch.cat(
        (
            torch.arange(real_batch, device=args[0].device),
            torch.full(
                (target_batch - real_batch,),
                real_batch - 1,
                dtype=torch.long,
                device=args[0].device,
            ),
        )
    )
    padded = tuple(value.index_select(0, indices) for value in args[:4]) + (args[4],)
    prefix = indices[:real_batch]
    expected_prefix = torch.arange(real_batch, device=indices.device)
    require(torch.equal(prefix, expected_prefix), "real rows are not an unchanged prefix")
    return padded, {
        "real_batch": real_batch,
        "execution_batch": int(target_batch),
        "dummy_rows": int(target_batch - real_batch),
        "real_prefix_identity": True,
        "dummy_source_rule": "copies of the last real row",
        "index_sha256": graph_gate._tensor_identity(indices)["sha256"],
    }


def _slice_trace_record(record: dict[str, Any], real_batch: int) -> dict[str, Any]:
    key = list(record["key"])
    shape_key = list(record["shape_key"])
    execution_key = list(key)
    execution_shape_key = list(shape_key)
    key[0] = int(real_batch)
    shape_key[0] = int(real_batch)
    return {
        "key": key,
        "shape_key": shape_key,
        "execution_key": execution_key,
        "execution_shape_key": execution_shape_key,
        "check_steps": list(record["check_steps"]),
        "converge_flags": [value[:real_batch].clone() for value in record["converge_flags"]],
        "solution": record["solution"][:real_batch].clone(),
        "contact_wrenches": record["contact_wrenches"][:real_batch].clone(),
        "wrench_error": record["wrench_error"][:real_batch].clone(),
    }


class DuplicatePaddedQPBank:
    """Bucket wrapper around the already-audited fixed-shape bank."""

    def __init__(self, policy: BatchPolicy, *, use_cuda_graph: bool):
        self.policy = policy
        self.bank = graph_gate.FixedShapeQPBank(use_cuda_graph=use_cuda_graph)
        self.trace_enabled = False
        self.trace_records: list[dict[str, Any]] = []
        self.calls: list[dict[str, object]] = []

    def get_qp_error(
        self,
        pos: torch.Tensor,
        normal: torch.Tensor,
        gravity: torch.Tensor,
        gravity_center: torch.Tensor,
        miu_coef: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        real_batch, contacts = (int(value) for value in pos.shape[:-1])
        target = self.policy.target(real_batch, contacts)
        padded, detail = _last_row_pad_args(
            (pos, normal, gravity, gravity_center, miu_coef), target
        )
        self.bank.trace_enabled = self.trace_enabled
        self.bank.trace_records.clear()
        contact_wrenches, wrench_error = self.bank.get_qp_error(*padded)
        if self.trace_enabled:
            require(len(self.bank.trace_records) == 1, "bucket bank lost its QP trace")
            self.trace_records.append(
                _slice_trace_record(self.bank.trace_records[0], real_batch)
            )
        self.calls.append(detail)
        return contact_wrenches[:real_batch], wrench_error[:real_batch]

    def stats(self) -> dict[str, object]:
        result = self.bank.stats()
        result["policy"] = self.policy.name
        result["calls"] = list(self.calls)
        return result


def _make_cpu_args(batch: int, contacts: int, seed: int) -> tuple[Any, ...]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    return (
        torch.randn((batch, contacts, 3), generator=generator, dtype=torch.float32),
        torch.randn((batch, contacts, 3), generator=generator, dtype=torch.float32),
        torch.randn((batch, 6), generator=generator, dtype=torch.float32),
        torch.randn((batch, 3), generator=generator, dtype=torch.float32),
        [0.2, 0.001],
    )


def _cpu_padding_exact_gate() -> dict[str, object]:
    contacts = graph_gate.OFFICIAL_CONTACTS
    policy = BatchPolicy("cpu_fixed_8", fixed_batch=8)
    sequence = (("a0", 3, 8), ("b", 5, 19), ("c", 6, 31), ("a1", 3, 8))
    bank = DuplicatePaddedQPBank(policy, use_cuda_graph=False)
    bank.trace_enabled = True
    torch_state = torch.get_rng_state().clone()
    python_state = random.getstate()
    variants: dict[str, object] = {}
    passed = True
    multiple_checks = True
    for name, batch, seed in sequence:
        args = _make_cpu_args(batch, contacts, seed)
        reference_trace, reference_values = graph_gate._run_fresh_reference_qp(args)
        bank.trace_records.clear()
        candidate_values = bank.get_qp_error(*args)
        candidate_trace = list(bank.trace_records)
        trace = graph_gate._compare_qp_traces(reference_trace, candidate_trace)
        outputs_exact = all(
            graph_gate._raw_equal(left, right)
            for left, right in zip(reference_values, candidate_values)
        )
        variant_passed = bool(trace["passed"] and outputs_exact)
        multiple_checks &= bool(reference_trace) and len(
            reference_trace[0]["converge_flags"]
        ) > 1
        variants[name] = {
            "passed": variant_passed,
            "real_batch": batch,
            "execution_batch": policy.target(batch, contacts),
            "all_get_qp_outputs_raw_exact": outputs_exact,
            "trace": trace,
        }
        passed &= variant_passed
    stats = bank.stats()
    # Trace clones are audit outputs, not part of the persistent cache model.
    bank.bank.trace_records.clear()
    bank.bank.trace_enabled = False
    measured_storage = _tensor_storage_bytes(bank.bank)
    estimated_storage = _cached_static_bytes(8, contacts)
    checks = {
        "all_real_results_and_flags_raw_exact": passed,
        "real_batch_sizes_changed": [value[1] for value in sequence] == [3, 5, 6, 3],
        "one_execution_shape_only": stats["shape_keys"] == [[8, contacts, "cpu"]],
        "one_miss_three_hits": (
            stats["constraint_misses"] == 1
            and stats["solver_misses"] == 1
            and stats["constraint_hits"] == 3
            and stats["solver_hits"] == 3
        ),
        "multiple_convergence_checks_exercised": multiple_checks,
        "rng_unchanged": (
            torch.equal(torch_state, torch.get_rng_state())
            and python_state == random.getstate()
        ),
        "static_memory_formula_exact_on_cpu_bank": measured_storage == estimated_storage,
    }
    return {
        "passed": all(checks.values()),
        "contacts": contacts,
        "order": [value[0] for value in sequence],
        "real_batches": [value[1] for value in sequence],
        "execution_batches": [8] * len(sequence),
        "checks": checks,
        "variants": variants,
        "cache": stats,
        "memory": {
            "measured_unique_storage_bytes": measured_storage,
            "formula_bytes": estimated_storage,
        },
        "policy_model": _policy_model(
            [value[1] for value in sequence], contacts, policy
        ),
    }


def _source_audit() -> dict[str, object]:
    base = graph_gate._source_audit()
    qp_path = REPOSITORY / "dexonomy" / "qp" / "qp_batched.py"
    init_path = REPOSITORY / "dexonomy" / "op" / "gen_init.py"
    qp_source = qp_path.read_text()
    init_source = init_path.read_text()
    checks = {
        "base_segment_graph_gate_still_passes": bool(base["passed"]),
        "qp_source_locked": _sha256_file(qp_path) == EXPECTED_QP_SOURCE_SHA256,
        "gen_init_source_locked": _sha256_file(init_path) == EXPECTED_GEN_INIT_SHA256,
        "exact_cache_key_includes_leading_batch": (
            "return int(batch), int(contacts), str(torch.device(device))"
            in (REPOSITORY / "tools" / "accel_lab" / "init_filter_qp_segment_graph_gate.py").read_text()
        ),
        "official_chunk_capacity_is_30000_over_contacts": (
            "batch_size = qp_cfg.batch_size // obj_point.shape[-2]" in init_source
        ),
        "target_reduction_does_not_cross_batch_axis": all(
            marker in qp_source
            for marker in (
                "flatten_param2force.transpose(-1, -2) @ flatten_param2force",
                "gravity.unsqueeze(-2) @ flatten_param2force",
                "contact_wrenches.sum(dim=1)",
            )
        ),
        "residual_norms_only_reduce_last_axis": (
            qp_source.count("dim=-1, ord=torch.inf") >= 6
        ),
        "only_cross_row_stop_is_boolean_all": "if torch.all(converge_flag):" in qp_source,
        "solver_zeroes_every_call": "self.output[:] = (" in qp_source,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "base_segment_graph_gate": base,
        "semantic_argument": {
            "real_row_prefix": "unchanged and in original order",
            "dummy_rows": "exact copies of the last real row",
            "per_row_reductions": "same contact/constraint axes and order",
            "global_all": (
                "duplicates cannot change the Boolean all result if each copied "
                "lane is raw-identical to its source lane"
            ),
            "output": "discard dummy suffix before thresholding",
            "remaining_runtime_risk": (
                "CUDA libraries may select a different kernel from the larger outer "
                "batch shape; only the real-GPU raw gate can close that risk"
            ),
        },
    }


def _validate_output(path: Path) -> Path:
    require(not path.exists() and not path.is_symlink(), f"refusing to overwrite {path}")
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ALLOWED_OUTPUT_ROOT)
    except ValueError as exc:
        raise GateError(f"output must stay below {ALLOWED_OUTPUT_ROOT}") from exc
    require(len(relative.parts) == 1, "output must be one direct lab directory")
    require(
        relative.name.startswith("init_filter_qp_shape_bucket"),
        "output directory has the wrong prefix",
    )
    return resolved


def _launcher(output_root: Path) -> str:
    runner = REPOSITORY / "tools" / "accel_lab" / "run_init_filter_qp_shape_bucket_gate.sh"
    return f"{runner} {output_root}"


def _run_static(args: argparse.Namespace) -> int:
    output_root = _validate_output(args.output_root)
    output_root.mkdir(parents=True, exist_ok=False)
    source = _source_audit()
    cpu = _cpu_padding_exact_gate()
    known_evidence = graph_gate._validated_lazy_evidence()
    report = {
        "kind": "dexonomy_init_filter_qp_shape_bucket_static_gate",
        "status": "static_ready_for_three_real_b10_gpu_gate"
        if source["passed"] and cpu["passed"] and known_evidence["passed"]
        else "static_no_go",
        "source_audit": source,
        "cpu_padding_raw_exact": cpu,
        "known_single_b10_evidence": {
            "path": known_evidence["path"],
            "real_qp_stage_input_counts": known_evidence[
                "real_qp_stage_input_counts"
            ],
            "note": (
                "one validated B10 shape is evidence for the starting point only; "
                "it is not used to claim a three-block hit rate"
            ),
        },
        "gpu_not_started": True,
        "three_block_hit_rate_pending_runtime": True,
        "fresh_launcher_not_executed": _launcher(
            ALLOWED_OUTPUT_ROOT / "init_filter_qp_shape_bucket_b30_nc7_runtime_r1"
        ),
        "runtime_scope": {
            "family": args.family,
            "scenes": SCENES,
            "semantic_blocks": BLOCK_COUNT,
            "block_shape": [CANONICAL_B, OFFICIAL_H],
            "matcher_calls": BLOCK_COUNT,
            "filter_calls": BLOCK_COUNT,
            "shape_sequence_source": "actual lazy-filter QP inputs after loss/collision",
            "policies_modeled": [
                "exact",
                "ceil_power2",
                *[f"align_{value}" for value in DEFAULT_ALIGNMENTS],
                "official_capacity",
            ],
            "selection_constraints": {
                "fewer_cold_captures_than_exact": True,
                "maximum_padding_fraction_of_real": MAX_PADDING_FRACTION,
                "candidate_static_cache_not_larger_than_exact": True,
                "maximum_cached_static_bytes": MAX_CACHED_STATIC_BYTES,
            },
            "raw_exact_gate": (
                "all three blocks: QP outputs, solution/contact/wrench bytes, every "
                "25-step convergence flag, and threshold masks"
            ),
            "cold_capture_gate": (
                "actual unique keys, hit rate, graph capture count and summed capture seconds"
            ),
            "memory_gate": (
                "analytical persistent bytes plus isolated CUDA allocated/reserved peaks"
            ),
        },
    }
    _write_json_create(output_root / "report.json", report)
    return 0 if report["status"] == "static_ready_for_three_real_b10_gpu_gate" else 2


def _record_args(record: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(record["qp_inputs"]) + (record["miu_coef"],)


def _sum_capture_seconds(stats: dict[str, object]) -> tuple[int, float]:
    segments = stats["segments"]
    captures = sum(int(value["graph_captures"]) for value in segments.values())
    seconds = sum(float(value["capture_seconds"]) for value in segments.values())
    return captures, seconds


def _execute_candidate(
    records: list[dict[str, Any]], policy: BatchPolicy, threshold: float
) -> tuple[dict[str, object], Any]:
    candidate: Any
    if policy.name == "exact":
        candidate = graph_gate.FixedShapeQPBank(use_cuda_graph=True)
    else:
        candidate = DuplicatePaddedQPBank(policy, use_cuda_graph=True)
    candidate.trace_enabled = True
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline_allocated = int(torch.cuda.memory_allocated())
    baseline_reserved = int(torch.cuda.memory_reserved())
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    calls = []
    all_passed = True
    for index, reference in enumerate(records):
        args = _record_args(reference)
        candidate.trace_records.clear()
        values = candidate.get_qp_error(*args)
        trace = list(candidate.trace_records)
        comparison = graph_gate._compare_qp_traces([reference], trace)
        output_exact = (
            graph_gate._raw_equal(reference["contact_wrenches"], values[0])
            and graph_gate._raw_equal(reference["wrench_error"], values[1])
        )
        threshold_exact = graph_gate._raw_equal(
            reference["wrench_error"] < threshold,
            values[1] < threshold,
        )
        passed = bool(comparison["passed"] and output_exact and threshold_exact)
        calls.append(
            {
                "index": index,
                "block_index": reference["block_index"],
                "real_shape_key": reference["shape_key"],
                "passed": passed,
                "outputs_raw_exact": output_exact,
                "threshold_mask_raw_exact": threshold_exact,
                "trace": comparison,
            }
        )
        all_passed &= passed
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    peak_allocated = int(torch.cuda.max_memory_allocated())
    peak_reserved = int(torch.cuda.max_memory_reserved())
    stats = candidate.stats()
    captures, capture_seconds = _sum_capture_seconds(stats)
    return {
        "passed": all_passed,
        "policy": policy.name,
        "elapsed_seconds_including_cold": elapsed,
        "calls": calls,
        "cache": stats,
        "graph_capture_count": captures,
        "graph_capture_seconds": capture_seconds,
        "baseline_allocated_bytes": baseline_allocated,
        "baseline_reserved_bytes": baseline_reserved,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "incremental_peak_allocated_bytes": max(0, peak_allocated - baseline_allocated),
        "incremental_peak_reserved_bytes": max(0, peak_reserved - baseline_reserved),
    }, candidate


def _release_candidate(candidate: Any) -> None:
    del candidate
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def _run_gpu(args: argparse.Namespace) -> int:
    output_root = _validate_output(args.output_root)
    require(1 <= args.workers <= 30, "workers must stay in 1..30")
    template_path = (
        REPOSITORY / "assets" / "hand" / "sharpa" / "init_tmpl" / f"{args.family}.npy"
    )
    require(template_path.is_file(), f"unknown official template: {args.family}")
    contacts = graph_gate._template_contact_count(template_path)
    gpu = _assert_gpu(args.expected_gpu_uuid)
    source = _source_audit()
    require(bool(source["passed"]), "source contract changed")
    protected = [
        template_path,
        REPOSITORY / "dexonomy" / "qp" / "qp_batched.py",
        REPOSITORY / "dexonomy" / "op" / "gen_init.py",
        REPOSITORY / "dexonomy" / "data" / "obj_loader.py",
        REPOSITORY / "dexonomy" / "data" / "hand_loader.py",
    ]
    protected_before = {str(path): _sha256_file(path) for path in protected}
    output_root.mkdir(parents=True, exist_ok=False)
    _write_json_create(output_root / "environment.json", _environment_report(args))
    report: dict[str, Any] = {
        "kind": "dexonomy_init_filter_qp_shape_bucket_three_b10_gate",
        "status": "running",
        "family": args.family,
        "contacts": contacts,
        "scenes": SCENES,
        "semantic_blocks": BLOCK_COUNT,
        "gpu": gpu,
        "source_audit": source,
        "blocks": [],
        "gates": {},
    }
    try:
        prod = _import_production()
        from dexonomy.op.gen_init import valid_index_padding

        cfg = _base_cfg(
            scenes=SCENES,
            workers=args.workers,
            seed=args.seed,
            output_root=output_root,
        )
        cfg.tmpl_name = args.family
        require(int(cfg.op.object.batch_size) == CANONICAL_B, "semantic B10 changed")
        require(int(cfg.op.filter.qp.batch_size) == OFFICIAL_QP_SCALAR_CAPACITY, "QP capacity changed")
        book = StageBook()
        blocks, fingerprints = _load_object_cache(cfg, prod, book)
        require(len(blocks) == BLOCK_COUNT, "real object loader did not produce three B10 blocks")
        require(
            all(len(block["scene_path"]) == CANONICAL_B for block in blocks),
            "one real block is not full B10",
        )
        report["object_cache"] = {
            "stages": book.summary(),
            "fingerprints": fingerprints,
        }
        loader = _new_template_loader(cfg, args.family, prod)
        coll_env = prod["WarpCollisionEnv"]("cuda:0")
        matcher = prod["HandObjMatcher"](cfg.op.matcher, "cuda:0", coll_env)
        oracle = prod["InitFilter"](cfg.op.filter, "cuda:0", coll_env)
        lazy_filter = LazyIndexInitFilter(oracle, valid_index_padding)
        reference_records: list[dict[str, Any]] = []
        try:
            for block_index, block in enumerate(blocks):
                sample_key = _family_sample_key(cfg, args.family, block, prod)
                obj_sample = _to_device(block, "cuda:0")
                tmpl_sample = loader.get_batched_data(
                    obj_sample["rot_o2c_init"].shape[:2],
                    "cuda:0",
                    sample_key=sample_key,
                )
                require(
                    tuple(obj_sample["rot_o2c_init"].shape[:2])
                    == (CANONICAL_B, OFFICIAL_H),
                    "matcher input differs from real B10/H8192",
                )
                coll_env.load(obj_sample["col_plane"], obj_sample["col_mesh"])
                matched = matcher.forward(tmpl_sample, obj_sample)
                filter_seed = prod["stable_seed"](
                    int(cfg.tmpl_snapshot_seed), "filter", sample_key
                )
                with graph_gate._reference_qp_trace(patch_init_global=True) as trace:
                    filtered, detail = lazy_filter.forward(
                        dict(matched), deterministic_seed=filter_seed
                    )
                require(trace, f"block {block_index} produced no QP calls")
                for record in trace:
                    require(
                        int(record["shape_key"][1]) == contacts,
                        "QP contact count differs from template",
                    )
                    record["block_index"] = block_index
                    reference_records.append(record)
                report["blocks"].append(
                    {
                        "block_index": block_index,
                        "sample_key": sample_key,
                        "object_fingerprint": fingerprints[block_index],
                        "qp_shape_keys": [record["shape_key"] for record in trace],
                        "lazy_filter": detail,
                        "final_count": int(filtered["obj_id"].shape[0]),
                    }
                )
                del filtered, matched, tmpl_sample, obj_sample
        finally:
            loader.stop()

        real_batches = [int(record["shape_key"][0]) for record in reference_records]
        selected, models = _select_policy(real_batches, contacts)
        report["shape_policy"] = {
            "actual_real_batches": real_batches,
            "models": models,
            "selected": selected.name,
        }
        threshold = float(cfg.op.filter.qp.thre)
        exact_result, exact_bank = _execute_candidate(
            reference_records, EXACT_POLICY, threshold
        )
        report["exact_key_baseline"] = exact_result
        _release_candidate(exact_bank)
        exact_bank = None
        bucket_result = None
        if selected.name != "exact":
            bucket_result, bucket_bank = _execute_candidate(
                reference_records, selected, threshold
            )
            report["bucket_candidate"] = bucket_result
            _release_candidate(bucket_bank)
            bucket_bank = None

        exact_model = next(value for value in models if value["policy"] == "exact")
        selected_model = next(value for value in models if value["policy"] == selected.name)
        bucket_exact = bucket_result is not None and bool(bucket_result["passed"])
        captures_reduced = (
            bucket_result is not None
            and int(bucket_result["graph_capture_count"])
            < int(exact_result["graph_capture_count"])
        )
        memory_safe = (
            int(selected_model["cached_static_bytes_lower_bound"])
            <= MAX_CACHED_STATIC_BYTES
            and int(selected_model["cached_static_bytes_lower_bound"])
            <= int(exact_model["cached_static_bytes_lower_bound"])
            and bucket_result is not None
            and int(bucket_result["peak_allocated_bytes"]) < int(gpu["total_memory_bytes"])
        )
        report["gates"]["raw_exact"] = {
            "passed": bucket_exact,
            "all_real_rows_flags_solutions_wrenches_and_threshold_masks": bucket_exact,
        }
        report["gates"]["cold_capture"] = {
            "passed": captures_reduced,
            "exact_capture_count": exact_result["graph_capture_count"],
            "bucket_capture_count": None
            if bucket_result is None
            else bucket_result["graph_capture_count"],
            "exact_capture_seconds": exact_result["graph_capture_seconds"],
            "bucket_capture_seconds": None
            if bucket_result is None
            else bucket_result["graph_capture_seconds"],
        }
        report["gates"]["memory"] = {
            "passed": memory_safe,
            "maximum_cached_static_bytes": MAX_CACHED_STATIC_BYTES,
            "exact_model": exact_model,
            "selected_model": selected_model,
        }
        invariants = {
            "three_object_blocks_immutable": all(
                _object_block_fingerprint(block) == fingerprint
                for block, fingerprint in zip(blocks, fingerprints)
            ),
            "production_and_template_immutable": (
                {str(path): _sha256_file(path) for path in protected}
                == protected_before
            ),
            "gpu_uuid_still_expected": (
                _normal_uuid(torch.cuda.get_device_properties(0).uuid)
                == _normal_uuid(args.expected_gpu_uuid)
            ),
        }
        report["gates"]["invariants"] = {
            "passed": all(invariants.values()),
            **invariants,
        }
        all_passed = all(
            bool(report["gates"][name]["passed"])
            for name in ("raw_exact", "cold_capture", "memory", "invariants")
        )
        report["status"] = "go_bucket_exact_reduces_cold_shapes" if all_passed else "no_go"
        return 0 if all_passed else 3
    except BaseException as exc:
        report["status"] = "error"
        report["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        raise
    finally:
        report["protected_sha256"] = protected_before
        _write_json_create(output_root / "report.json", report)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--family", default=DEFAULT_FAMILY)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--expected-gpu-uuid", default=DEFAULT_GPU_UUID)
    return parser


def main() -> int:
    args = _parser().parse_args()
    args.output_root = args.output_root.resolve()
    if args.static_only:
        return _run_static(args)
    return _run_gpu(args)


if __name__ == "__main__":
    raise SystemExit(main())
