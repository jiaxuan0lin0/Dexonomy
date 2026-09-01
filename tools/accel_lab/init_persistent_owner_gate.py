#!/usr/bin/env python3
"""Lab-only exact gate for one persistent init owner across Sharpa templates.

The production epoch runner currently launches one fresh ``dexrun op=init``
process for every unfinished template in every epoch.  This gate leaves that
runner untouched and compares its process topology with a candidate topology:

* oracle: A, B, A are each executed by a fresh Python/CUDA process;
* candidate: one process owns the object block, Warp collision environment and
  matcher while executing A, B, A sequentially;
* per-template mutable state (template loader, InitFilter and fixed-shape QP
  bank) is always constructed and destroyed inside one template scope.

The GPU phase is intentionally a future launcher target.  It consumes one
already-published real B10 object block and compares all 14 matcher fields, all
14 filtered fields and all 100 serialized payload records as raw bytes.  The
A -> B -> A return detects cross-template state contamination.  This module's
``static`` command is CPU-only and is safe to run on a login node.

Nothing in this file edits production code, original templates, an existing
report, or a Git worktree.
"""

from __future__ import annotations

MODULE_IMPORT_STARTED = __import__("time").perf_counter()

import argparse
import ast
import gc
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterable, Sequence

REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

import numpy as np
import torch

from tools.accel_lab.init_exact_lab import (
    ALLOWED_OUTPUT_ROOT,
    StageBook,
    _base_cfg,
    _build_payloads,
    _family_sample_key,
    _import_production,
    _new_template_loader,
    _object_block_fingerprint,
    _to_device,
    _write_json_create,
)
from tools.accel_lab.init_filter_lazy_index_gate import LazyIndexInitFilter
from tools.accel_lab.init_filter_qp_segment_graph_gate import (
    CachedQPFilterMethod,
    FixedShapeQPBank,
)
from tools.accel_lab.init_object_shared_pack_gate import _template_snapshot
from tools.accel_lab.init_object_superbatch_gate import (
    CANONICAL_B,
    DEFAULT_GPU_UUID,
    MemoryPayloadSink,
    _assert_gpu,
    _sha256_file,
)
from tools.exact_npy_pack import PackReader, create_bundle_from_raw_records


DEFAULT_FAMILIES = ("9_Palmar_Pinch", "1_Large_Diameter")
DEFAULT_SEQUENCE = (DEFAULT_FAMILIES[0], DEFAULT_FAMILIES[1], DEFAULT_FAMILIES[0])
DEFAULT_OBJECT_LOGICAL_PATH = "epoch-000/block-000000.npy"
DEFAULT_EVIDENCE = (
    ALLOWED_OUTPUT_ROOT
    / "init_object_shared_pack_job62495_gpu_r1"
    / "report.json"
)
EXPECTED_MATCHER_FIELDS = 14
EXPECTED_FILTER_FIELDS = 14
EXPECTED_PAYLOADS = CANONICAL_B * 10
GIB = 1024**3


class GateError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise GateError(message)


def _validate_new_output(path: Path, *, leaf_only: bool) -> Path:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ALLOWED_OUTPUT_ROOT)
    except ValueError as error:
        raise GateError(f"output escapes lab root: {resolved}") from error
    require(bool(relative.parts), "output may not be the lab root")
    require(
        relative.parts[0].startswith("init_persistent_owner"),
        "output must start with init_persistent_owner",
    )
    if leaf_only:
        require(len(relative.parts) == 1, "driver/static output must be one lab leaf")
    require(not resolved.exists() and not resolved.is_symlink(), "output exists")
    return resolved


def _validate_existing_object_bundle(path: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(ALLOWED_OUTPUT_ROOT)
    except ValueError as error:
        raise GateError(f"object bundle escapes lab root: {resolved}") from error
    require(resolved.is_file() and not resolved.is_symlink(), "object bundle missing")
    return resolved


def _known_families() -> set[str]:
    return {
        path.stem
        for path in (
            REPOSITORY / "assets" / "hand" / "sharpa" / "init_tmpl"
        ).glob("*.npy")
        if path.is_file()
    }


def _contact_count(family: str) -> int:
    path = (
        REPOSITORY
        / "assets"
        / "hand"
        / "sharpa"
        / "init_tmpl"
        / f"{family}.npy"
    )
    require(path.is_file(), f"unknown Sharpa template: {family}")
    payload = np.load(path, allow_pickle=True).item()
    return int(np.asarray(payload["hand_cpn_w"]).shape[0])


def _validate_sequence(families: Sequence[str]) -> tuple[str, ...]:
    sequence = tuple(families)
    require(len(sequence) == 3, "gate requires exactly A B A")
    require(sequence[0] == sequence[2], "positions 0 and 2 must be the same A")
    require(sequence[0] != sequence[1], "A and B must be distinct templates")
    missing = sorted(set(sequence) - _known_families())
    require(not missing, f"unknown Sharpa templates: {missing}")
    return sequence


def _call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _call_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return None


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise GateError(f"function {name} is absent")


def _call_lines(node: ast.AST, target: str) -> list[int]:
    return sorted(
        child.lineno
        for child in ast.walk(node)
        if isinstance(child, ast.Call) and _call_name(child.func) == target
    )


def _literal_strings(node: ast.AST) -> set[str]:
    return {
        child.value
        for child in ast.walk(node)
        if isinstance(child, ast.Constant) and isinstance(child.value, str)
    }


def _source_audit() -> dict[str, Any]:
    runner_path = REPOSITORY / "tools" / "run_epoch_pipeline.py"
    dispatch_path = REPOSITORY / "tools" / "run_epoch_pipeline_family_dispatch_v4.py"
    runner_text = runner_path.read_text(encoding="utf-8")
    dispatch_text = dispatch_path.read_text(encoding="utf-8")
    runner_tree = ast.parse(runner_text, filename=str(runner_path))
    dispatch_tree = ast.parse(dispatch_text, filename=str(dispatch_path))

    run_stage = _function(runner_tree, "_run_stage")
    init_command = _function(runner_tree, "_init_command")
    init_epoch = _function(runner_tree, "_run_init_epoch")
    main = _function(runner_tree, "main")
    dispatch = _function(dispatch_tree, "dispatch")
    init_literals = _literal_strings(init_command)

    init_template_loops = [
        node.lineno
        for node in ast.walk(init_epoch)
        if isinstance(node, (ast.For, ast.AsyncFor))
    ]
    main_epoch_ranges = [
        node.lineno
        for node in ast.walk(main)
        if isinstance(node, ast.Call)
        and _call_name(node.func) == "range"
        and any(
            isinstance(argument, ast.Name) and argument.id == "TOTAL_EPOCHS"
            for argument in node.args
        )
    ]
    checks = {
        "run_stage_uses_blocking_subprocess_run": bool(
            _call_lines(run_stage, "subprocess.run")
        ),
        "init_epoch_builds_one_init_command_inside_template_worker": bool(
            _call_lines(init_epoch, "_init_command") and init_template_loops
        ),
        "init_epoch_launches_each_command_via_run_stage": bool(
            _call_lines(init_epoch, "_run_stage")
        ),
        "init_child_is_dexrun_op_init": "op=init" in init_literals,
        "init_child_runs_one_local_epoch": "op.epoch=1" in init_literals,
        "top_level_loops_fixed_total_epochs": bool(main_epoch_ranges),
        "family_dispatch_adds_a_blocking_family_process": bool(
            _call_lines(dispatch, "subprocess.run")
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "source_sha256": {
            str(runner_path): _sha256_file(runner_path),
            str(dispatch_path): _sha256_file(dispatch_path),
        },
        "evidence_lines": {
            "run_stage_subprocess_run": _call_lines(run_stage, "subprocess.run"),
            "init_epoch_init_command": _call_lines(init_epoch, "_init_command"),
            "init_epoch_run_stage": _call_lines(init_epoch, "_run_stage"),
            "init_epoch_loops": sorted(init_template_loops),
            "main_total_epoch_range": main_epoch_ranges,
            "dispatch_subprocess_run": _call_lines(dispatch, "subprocess.run"),
        },
        "conclusion": (
            "For every unfinished template, _run_init_epoch constructs one "
            "dexrun op=init op.epoch=1 command and waits for subprocess.run. "
            "The child exits before that GPU worker advances to its next template; "
            "main repeats the topology for each of the fixed ten epochs. Family "
            "dispatch may add another outer process but does not preserve the inner "
            "init child's Python/CUDA/Warp state."
        ),
    }


def _launcher_source_audit() -> dict[str, Any]:
    path = REPOSITORY / "tools" / "accel_lab" / "run_init_persistent_owner_gate.sh"
    source = path.read_text(encoding="utf-8")
    checks = {
        "pinned_to_parent_job_62495": (
            "expected_job_id=62495" in source
            and "SLURM_JOB_ID" in source
        ),
        "requires_dedicated_non_batch_step": all(
            marker in source for marker in ("SLURM_STEP_ID", "batch", "extern")
        ),
        "requires_one_step_gpu_entry": (
            "SLURM_STEP_GPUS" in source and "== *,*" in source
        ),
        "requires_logical_cuda_zero": "CUDA_VISIBLE_DEVICES:-} != 0" in source,
        "requires_exactly_eight_cpus": "SLURM_CPUS_PER_TASK:-0} != 8" in source,
        "queries_exact_step_record": (
            "scontrol show step -o" in source and "expected_job_id}.${SLURM_STEP_ID}" in source
        ),
        "step_must_be_running_on_crane5": (
            "NodeList=crane5" in source and "State=RUNNING" in source
        ),
        "step_tres_must_prove_one_gpu": (
            "step_tres" in source and "gres/gpu=1" in source
        ),
        "physical_uuid_is_explicit_and_unique": all(
            marker in source
            for marker in (
                "GPU-72c40760-0a8c-35d5-450a-de42413b0031",
                "nvidia-smi --query-gpu=uuid",
                "${#visible_uuids[@]} != 1",
                "--expected-gpu-uuid",
            )
        ),
        "fresh_output_rejects_files_and_symlinks": (
            "-e ${output_root} || -L ${output_root}" in source
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "path": str(path),
        "sha256": _sha256_file(path),
    }


def _evidence_projection(report: dict[str, Any]) -> dict[str, Any]:
    require(report.get("status") == "go_exact_shared_object_pack", "bad evidence status")
    gpu = report.get("gpu_full_output")
    require(isinstance(gpu, dict) and gpu.get("passed") is True, "GPU evidence failed")
    preparation = report["object_preparation"]
    stages = preparation["direct_stages"]
    blocks = int(preparation["bundle"]["record_count"])
    require(blocks >= 1, "evidence has no object blocks")

    loader_construct = float(stages["object_cache_loader_construct"]["total_s"])
    materialize_per_block = float(
        stages["object_cache_materialize"]["total_s"]
    ) / blocks
    fingerprint_per_block = float(
        stages["object_cache_fingerprint"]["total_s"]
    ) / blocks
    encode_per_block = float(preparation["encode_seconds"]) / blocks
    publish = float(preparation["atomic_publish_seconds"])
    packed_read = float(preparation["packed_seconds_per_block"])
    direct_b10 = loader_construct + materialize_per_block + fingerprint_per_block
    one_b10_pack_build = direct_b10 + encode_per_block + publish

    first_matcher = float(gpu["direct"]["matcher_s"])
    warm_matcher = float(gpu["packed"]["matcher_s"])
    first_filter = float(gpu["direct"]["filter"]["filter_elapsed_s"])
    warm_filter = float(gpu["packed"]["filter"]["filter_elapsed_s"])
    first_payload = float(
        gpu["direct"]["filter"]["stages"]["complete_payload"]["total_s"]
    )
    warm_payload = float(
        gpu["packed"]["filter"]["stages"]["complete_payload"]["total_s"]
    )
    rows: dict[str, Any] = {}
    for count in (2, 4, 16, 33):
        legacy = count * (direct_b10 + first_matcher + first_filter + first_payload)
        shared_fresh = one_b10_pack_build + count * (
            packed_read + first_matcher + first_filter + first_payload
        )
        persistent = (
            one_b10_pack_build
            + packed_read
            + first_matcher
            + first_filter
            + first_payload
            + (count - 1) * (warm_matcher + warm_filter + warm_payload)
        )
        owner_only = (
            packed_read
            + first_matcher
            + first_filter
            + first_payload
            + (count - 1) * (warm_matcher + warm_filter + warm_payload)
        )
        init_speedup = legacy / persistent
        rows[str(count)] = {
            "templates": count,
            "legacy_fresh_process_init_seconds": legacy,
            "shared_pack_but_fresh_process_seconds": shared_fresh,
            "shared_pack_persistent_owner_seconds": persistent,
            "persistent_owner_consumption_excluding_pack_build_seconds": owner_only,
            "full_init_speedup_vs_legacy": init_speedup,
            "incremental_owner_speedup_after_shared_pack": shared_fresh / persistent,
            "whole_epoch_amdahl_sensitivity": {
                str(fraction): 1.0 / ((1.0 - fraction) + fraction / init_speedup)
                for fraction in (0.1, 0.25, 0.4, 0.5)
            },
        }
    return {
        "passed": True,
        "measured_components_seconds": {
            "object_loader_construct_once_per_fresh_process": loader_construct,
            "object_materialize_per_b10": materialize_per_block,
            "object_fingerprint_per_b10": fingerprint_per_block,
            "estimated_direct_object_b10": direct_b10,
            "estimated_one_b10_pack_build_and_publish": one_b10_pack_build,
            "packed_read_one_b10": packed_read,
            "first_matcher_call": first_matcher,
            "same_process_warm_matcher_call": warm_matcher,
            "first_filter_call": first_filter,
            "same_process_warm_filter_call": warm_filter,
            "first_use_matcher_gap": first_matcher - warm_matcher,
        },
        "rows": rows,
        "scope": (
            "End-to-end init for one B10 block: object acquisition, matcher, "
            "filter and 100 payloads. Grasp/eval/publication are excluded."
        ),
        "caveat": (
            "The 25.843s -> 0.814s matcher gap is a first-use gap, not yet pure "
            "compile time: CUDA context, Warp module load/JIT, allocator and cache "
            "warming are confounded. The future fresh-process A/B/A gate records "
            "module import, owner setup, first use and same-family warm algorithm "
            "separately before this projection can be promoted."
        ),
    }


def _artifact_plan(sequence: Sequence[str]) -> dict[str, Any]:
    sequence = _validate_sequence(sequence)
    return {
        "sequence": list(sequence),
        "sequence_contact_counts": [_contact_count(family) for family in sequence],
        "fresh_oracle_processes": [
            {"position": index, "family": family, "process_count": 1}
            for index, family in enumerate(sequence)
        ],
        "persistent_candidate": {
            "process_count": 1,
            "sequence": list(sequence),
            "owner_state": [
                "one decoded B10 object block",
                "one immutable GPU object base cloned per family",
                "one WarpCollisionEnv loaded once",
                "one HandObjMatcher",
            ],
            "family_scoped_state_destroyed_after_every_position": [
                "HandTemplateLoader",
                "InitFilter/LazyIndexInitFilter",
                "FixedShapeQPBank and all CUDA graphs/workspaces",
                "template sample, matcher output, filtered output and payload sink",
            ],
        },
        "raw_artifacts_per_position": {
            "matcher_tensor_fields": EXPECTED_MATCHER_FIELDS,
            "filtered_tensor_fields": EXPECTED_FILTER_FIELDS,
            "complete_payload_records": EXPECTED_PAYLOADS,
        },
        "comparisons": [
            "fresh A1 == fresh A2",
            "persistent position i == fresh position i for matcher/filter/payload bytes",
            "persistent A1 == persistent A2",
            "sample_key, filter_seed, object fingerprint and template fingerprint match",
        ],
        "promotion_rule": (
            "all raw gates and memory/cache gates pass, then the artifact-free "
            "import+endpoint speedup must exceed 1.05x"
        ),
        "future_runner_integration_contract": [
            "replace only each GPU worker's per-template child loop with one owner child per epoch",
            "preserve the existing assignment order and one completion marker per template",
            "clone the immutable object tensors per family because Adam mutates trans_o2c_init",
            "on owner failure, destroy the process and replay only templates lacking valid markers",
            "repeat the raw gate with a real evolved catalog before production promotion",
        ],
        "scope_limit": (
            "This first gate is one epoch-0 real B10 block. It establishes owner-state "
            "equivalence and first-use savings, not yet evolved-catalog integration."
        ),
    }


def _run_static(args: argparse.Namespace) -> int:
    output_root = _validate_new_output(args.output_root, leaf_only=True)
    sequence = _validate_sequence(args.families)
    evidence_path = args.evidence_report.resolve()
    require(evidence_path.is_file(), f"evidence report missing: {evidence_path}")
    report: dict[str, Any] = {
        "kind": "dexonomy_init_persistent_owner_static_gate",
        "status": "running",
        "sequence": list(sequence),
        "source_audit": _source_audit(),
        "launcher_source_audit": _launcher_source_audit(),
        "future_gpu_gate": _artifact_plan(sequence),
        "template_snapshot_before": _template_snapshot(),
        "evidence": {
            "path": str(evidence_path),
            "sha256": _sha256_file(evidence_path),
        },
        "lab_files_sha256": {
            str(path): _sha256_file(path)
            for path in (
                Path(__file__).resolve(),
                REPOSITORY / "tools" / "accel_lab" / "run_init_persistent_owner_gate.sh",
                REPOSITORY / "tools" / "accel_lab" / "test_init_persistent_owner_gate.py",
            )
        },
    }
    evidence = json.loads(evidence_path.read_bytes())
    report["projection"] = _evidence_projection(evidence)
    report["template_snapshot_after"] = _template_snapshot()
    report["gates"] = {
        "runner_process_boundary_proven": bool(report["source_audit"]["passed"]),
        "launcher_fail_closed": bool(report["launcher_source_audit"]["passed"]),
        "evidence_projection_valid": bool(report["projection"]["passed"]),
        "original_33_templates_immutable": (
            report["template_snapshot_before"] == report["template_snapshot_after"]
            and report["template_snapshot_after"]["count"] == 33
        ),
    }
    report["status"] = (
        "static_ready_for_gpu_aba"
        if all(report["gates"].values())
        else "no_go_static"
    )
    output_root.mkdir(parents=True, exist_ok=False)
    _write_json_create(output_root / "report.json", report)
    return 0 if report["status"] == "static_ready_for_gpu_aba" else 2


def _tensor_records(mapping: dict[str, torch.Tensor]) -> list[tuple[str, bytes]]:
    records: list[tuple[str, bytes]] = []
    for index, (key, value) in enumerate(mapping.items()):
        require(isinstance(value, torch.Tensor), f"{key} is not a tensor")
        array = value.detach().cpu().contiguous().numpy()
        stream = io.BytesIO()
        np.save(stream, array, allow_pickle=False)
        records.append((f"{index:02d}_{key}.npy", stream.getvalue()))
    return records


def _snapshot_memory() -> dict[str, int]:
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return {
        "device_total_bytes": int(total),
        "device_used_bytes": int(total - free),
        "torch_allocated_bytes": int(torch.cuda.memory_allocated()),
        "torch_reserved_bytes": int(torch.cuda.memory_reserved()),
        "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }


def _clone_object_for_family(base: dict[str, Any]) -> dict[str, Any]:
    # HandObjMatcher mutates trans_o2c_init through Adam.  Cloning every tensor
    # is the fail-closed way to preserve the immutable owner base and exactly
    # reproduce a fresh process for every template.
    return {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in base.items()
    }


def _bundle_summary(records: Iterable[tuple[str, bytes]], path: Path) -> dict[str, Any]:
    return create_bundle_from_raw_records(list(records), path)


def _raw_record_signature(records: Iterable[tuple[str, bytes]]) -> dict[str, Any]:
    """Return an ordered SHA-256 signature without writing the large tensors.

    The steady-state gate executes many bracket oracles.  Persisting every
    matcher bundle would write several GiB that are irrelevant to timing and
    to the equality decision.  We therefore hash the exact ``.npy`` byte
    records (including dtype/shape headers), preserving path order, byte count,
    and one digest per record.  The old A/B/A gate keeps its full bundles.
    """

    ordered: list[dict[str, Any]] = []
    aggregate = hashlib.sha256()
    payload_bytes = 0
    for path, raw in records:
        require(isinstance(path, str) and bool(path), "artifact path is empty")
        require(isinstance(raw, bytes), f"artifact {path} is not raw bytes")
        encoded_path = path.encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        aggregate.update(len(encoded_path).to_bytes(8, "little"))
        aggregate.update(encoded_path)
        aggregate.update(len(raw).to_bytes(8, "little"))
        aggregate.update(bytes.fromhex(digest))
        payload_bytes += len(raw)
        ordered.append(
            {
                "path": path,
                "bytes": len(raw),
                "sha256": digest,
            }
        )
    return {
        "storage": "digest_only",
        "comparison_contract": (
            "ordered path, raw npy byte count, and SHA-256 of every raw record"
        ),
        "record_count": len(ordered),
        "payload_bytes": payload_bytes,
        "bundle_id": aggregate.hexdigest(),
        "records": ordered,
    }


def _run_one_family(
    *,
    position: int,
    family: str,
    cfg: Any,
    block_cpu: dict[str, Any],
    object_base: dict[str, Any],
    collision: Any,
    matcher: Any,
    prod: dict[str, Any],
    output_root: Path,
    artifact_mode: str = "bundles",
) -> dict[str, Any]:
    from dexonomy.op.gen_init import valid_index_padding

    family_root = output_root / f"{position:02d}_{family}"
    family_root.mkdir(parents=True, exist_ok=False)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = _snapshot_memory()
    started = time.perf_counter()
    loader_started = time.perf_counter()
    loader = _new_template_loader(cfg, family, prod)
    loader_construct_s = time.perf_counter() - loader_started
    matched: dict[str, torch.Tensor] | None = None
    filtered: dict[str, torch.Tensor] | None = None
    bank: FixedShapeQPBank | None = None
    lazy_filter: LazyIndexInitFilter | None = None
    oracle: Any = None
    tmpl_sample: dict[str, Any] | None = None
    obj_sample: dict[str, Any] | None = None
    sink: MemoryPayloadSink | None = None
    try:
        sample_key = _family_sample_key(cfg, family, block_cpu, prod)
        sample_started = time.perf_counter()
        tmpl_sample = loader.get_batched_data(
            object_base["rot_o2c_init"].shape[:2], "cuda:0", sample_key=sample_key
        )
        torch.cuda.synchronize()
        template_sample_s = time.perf_counter() - sample_started

        obj_sample = _clone_object_for_family(object_base)
        oracle = prod["InitFilter"](cfg.op.filter, "cuda:0", collision)
        bank = FixedShapeQPBank(use_cuda_graph=True)
        oracle._qp_filter = CachedQPFilterMethod(oracle, bank)
        lazy_filter = LazyIndexInitFilter(oracle, valid_index_padding)

        torch.cuda.synchronize()
        matcher_started = time.perf_counter()
        matched = matcher.forward(tmpl_sample, obj_sample)
        torch.cuda.synchronize()
        matcher_s = time.perf_counter() - matcher_started
        require(len(matched) == EXPECTED_MATCHER_FIELDS, "matcher field count drifted")

        filter_seed = prod["stable_seed"](
            int(cfg.tmpl_snapshot_seed), "filter", sample_key
        )
        filter_started = time.perf_counter()
        filtered, lazy_detail = lazy_filter.forward(
            dict(matched), deterministic_seed=filter_seed
        )
        torch.cuda.synchronize()
        filter_s = time.perf_counter() - filter_started
        require(len(filtered) == EXPECTED_FILTER_FIELDS, "filtered field count drifted")
        sink = MemoryPayloadSink()
        payload_book = StageBook()
        payload_started = time.perf_counter()
        _build_payloads(
            cfg=cfg,
            family=family,
            extra=tmpl_sample,
            filtered=filtered,
            obj_sample=obj_sample,
            sink=sink,
            prod=prod,
            book=payload_book,
        )
        torch.cuda.synchronize()
        payload_s = time.perf_counter() - payload_started
        require(sink.record_count == EXPECTED_PAYLOADS, "payload count drifted")
        endpoint_s = time.perf_counter() - started
        peak = _snapshot_memory()

        artifact_started = time.perf_counter()
        template_fingerprint = hashlib.sha256(
            b"".join(
                raw
                for _path, raw in _tensor_records(
                    {
                        key: value
                        for key, value in tmpl_sample.items()
                        if isinstance(value, torch.Tensor)
                    }
                )
            )
        ).hexdigest()
        require(artifact_mode in ("bundles", "digests"), "bad artifact mode")
        if artifact_mode == "bundles":
            artifacts = {
                "matcher": _bundle_summary(
                    _tensor_records(matched), family_root / "matcher.dxnp"
                ),
                "filtered": _bundle_summary(
                    _tensor_records(filtered), family_root / "filtered.dxnp"
                ),
                "payload": _bundle_summary(
                    sink.records, family_root / "payload.dxnp"
                ),
            }
        else:
            artifacts = {
                "matcher": _raw_record_signature(_tensor_records(matched)),
                "filtered": _raw_record_signature(_tensor_records(filtered)),
                "payload": _raw_record_signature(sink.records),
            }
        artifact_s = time.perf_counter() - artifact_started
        result = {
            "position": position,
            "family": family,
            "contact_count": int(tmpl_sample["hand_cpn_c"].shape[-2]),
            "sample_key_sha256": hashlib.sha256(sample_key.encode("utf-8")).hexdigest(),
            "filter_seed": int(filter_seed),
            "template_fingerprint": template_fingerprint,
            "object_fingerprint": _object_block_fingerprint(block_cpu),
            "scene_paths": [str(path) for path in block_cpu["scene_path"]],
            "counts": {
                "matcher_fields": len(matched),
                "filtered_fields": len(filtered),
                "payload_records": sink.record_count,
            },
            "timings_s": {
                "template_loader_construct": loader_construct_s,
                "template_sample": template_sample_s,
                "matcher": matcher_s,
                "filter": filter_s,
                "payload": payload_s,
                "family_endpoint": endpoint_s,
                "audit_artifact_write": artifact_s,
            },
            "lazy_detail": lazy_detail,
            "qp_bank_before_destroy": bank.stats(),
            "memory_before": before,
            "memory_peak": peak,
            "artifacts": artifacts,
        }
    finally:
        loader.stop()
        del sink, filtered, matched, lazy_filter, oracle, bank, obj_sample, tmpl_sample
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    result["memory_after_family_cleanup"] = _snapshot_memory()
    return result


def _run_worker(args: argparse.Namespace) -> int:
    output_root = _validate_new_output(args.output_root, leaf_only=False)
    sequence = tuple(args.families)
    require(bool(sequence), "worker sequence is empty")
    require(set(sequence).issubset(_known_families()), "worker has unknown family")
    sequence_contract = getattr(args, "sequence_contract", "aba")
    if args.mode == "singleton":
        require(len(sequence) == 1, "singleton worker requires one family")
    elif sequence_contract == "catalog":
        require(2 <= len(sequence) <= 16, "catalog sequence must have 2..16 positions")
        require(sequence[0] == sequence[-1], "catalog sequence must return to anchor")
        require(
            len(set(sequence[:-1])) == len(sequence) - 1,
            "catalog positions before the anchor return must be distinct",
        )
    else:
        _validate_sequence(sequence)
    object_bundle = _validate_existing_object_bundle(args.object_bundle)
    template_before = _template_snapshot()
    protected_paths = [
        REPOSITORY / "dexonomy" / "op" / "gen_init.py",
        REPOSITORY / "dexonomy" / "data" / "hand_loader.py",
        REPOSITORY / "dexonomy" / "data" / "obj_loader.py",
        REPOSITORY / "dexonomy" / "util" / "warp_util.py",
    ]
    protected_before = {str(path): _sha256_file(path) for path in protected_paths}
    output_root.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "kind": "dexonomy_init_persistent_owner_worker",
        "status": "running",
        "mode": args.mode,
        "sequence": list(sequence),
        "module_import_seconds": time.perf_counter() - MODULE_IMPORT_STARTED,
        "runs": [],
    }
    worker_started = time.perf_counter()
    collision = matcher = object_base = None
    try:
        context_started = time.perf_counter()
        gpu = _assert_gpu(args.expected_gpu_uuid)
        torch.cuda.init()
        torch.cuda.synchronize()
        context_s = time.perf_counter() - context_started
        after_context = _snapshot_memory()

        pack_started = time.perf_counter()
        with PackReader(object_bundle, use_mmap=True) as reader:
            block_cpu = reader.load_dict(args.object_logical_path)
            object_bundle_summary = reader.summary()
        pack_read_s = time.perf_counter() - pack_started
        require(
            len(block_cpu["scene_path"]) == CANONICAL_B,
            "persistent owner gate requires exactly one real B10 block",
        )
        cfg = _base_cfg(
            scenes=CANONICAL_B,
            workers=args.workers,
            seed=args.seed,
            output_root=output_root,
        )
        cfg.op.epoch_offset = args.epoch

        production_import_started = time.perf_counter()
        prod = _import_production()
        production_import_s = time.perf_counter() - production_import_started
        setup_started = time.perf_counter()
        object_base = _to_device(block_cpu, "cuda:0")
        collision = prod["WarpCollisionEnv"]("cuda:0")
        collision.load(object_base["col_plane"], object_base["col_mesh"])
        matcher = prod["HandObjMatcher"](cfg.op.matcher, "cuda:0", collision)
        torch.cuda.synchronize()
        owner_setup_s = time.perf_counter() - setup_started
        owner_baseline = _snapshot_memory()

        for position, family in enumerate(sequence):
            report["runs"].append(
                _run_one_family(
                    position=position,
                    family=family,
                    cfg=cfg,
                    block_cpu=block_cpu,
                    object_base=object_base,
                    collision=collision,
                    matcher=matcher,
                    prod=prod,
                    output_root=output_root,
                    artifact_mode=getattr(args, "artifact_mode", "bundles"),
                )
            )

        post_cleanup = [run["memory_after_family_cleanup"] for run in report["runs"]]
        max_growth = max(
            memory["device_used_bytes"] - owner_baseline["device_used_bytes"]
            for memory in post_cleanup
        )
        return_growth = (
            post_cleanup[-1]["device_used_bytes"]
            - post_cleanup[-2]["device_used_bytes"]
            if len(post_cleanup) >= 2
            else 0
        )
        peak_reserved = max(
            run["memory_peak"]["torch_peak_reserved_bytes"] for run in report["runs"]
        )
        max_qp_entries = max(
            len(run["qp_bank_before_destroy"]["shape_keys"])
            for run in report["runs"]
        )
        report.update(
            {
                "gpu": gpu,
                "object_bundle": object_bundle_summary,
                "object_logical_path": args.object_logical_path,
                "object_fingerprint": _object_block_fingerprint(block_cpu),
                "timings_s": {
                    "cuda_context_first_touch": context_s,
                    "object_pack_mmap_read_decode": pack_read_s,
                    "production_lazy_import": production_import_s,
                    "owner_gpu_collision_matcher_setup": owner_setup_s,
                    "family_endpoint_sum": sum(
                        run["timings_s"]["family_endpoint"] for run in report["runs"]
                    ),
                },
                "memory": {
                    "after_context": after_context,
                    "owner_baseline": owner_baseline,
                    "post_family_cleanup": post_cleanup,
                    "max_post_cleanup_growth_bytes": max_growth,
                    "return_position_growth_bytes": return_growth,
                    "max_peak_torch_reserved_bytes": peak_reserved,
                    "max_qp_shape_entries_before_family_destroy": max_qp_entries,
                    "contract": (
                        "QP/filter/template state is destroyed per family; only the "
                        "object base, collision environment and matcher persist."
                    ),
                },
            }
        )
        report["gates"] = {
            "all_counts_exact": all(
                run["counts"]
                == {
                    "matcher_fields": EXPECTED_MATCHER_FIELDS,
                    "filtered_fields": EXPECTED_FILTER_FIELDS,
                    "payload_records": EXPECTED_PAYLOADS,
                }
                for run in report["runs"]
            ),
            "family_cache_is_scoped": max_qp_entries <= args.max_qp_shapes,
            "post_cleanup_growth_bounded": max_growth <= args.max_owner_cache_bytes,
            "return_a_does_not_regrow_cache": (
                return_growth <= args.max_return_growth_bytes
            ),
            "peak_reserved_bounded": peak_reserved <= args.max_peak_reserved_bytes,
        }
        report["status"] = (
            "worker_complete" if all(report["gates"].values()) else "worker_no_go"
        )
    except Exception as error:
        report["status"] = "error"
        report["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
    finally:
        del matcher, collision, object_base
        gc.collect()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            after_release = _snapshot_memory()
            report["memory_after_owner_release"] = after_release
            memory = report.get("memory")
            if isinstance(memory, dict) and "after_context" in memory:
                residual = max(
                    0,
                    int(after_release["device_used_bytes"])
                    - int(memory["after_context"]["device_used_bytes"]),
                )
                memory["post_owner_release_residual_bytes"] = residual
                report.setdefault("gates", {})[
                    "owner_release_residual_bounded"
                ] = residual <= args.max_owner_cache_bytes
        report["worker_seconds_excluding_module_import"] = (
            time.perf_counter() - worker_started
        )
        template_after = _template_snapshot()
        protected_after = {str(path): _sha256_file(path) for path in protected_paths}
        report.setdefault("gates", {})["production_sources_immutable"] = (
            protected_before == protected_after
        )
        report["gates"]["original_33_templates_immutable"] = (
            template_before == template_after and template_after["count"] == 33
        )
        if report["status"] == "worker_complete" and not all(report["gates"].values()):
            report["status"] = "worker_no_go"
        _write_json_create(output_root / "report.json", report)
    return 0 if report["status"] == "worker_complete" else 2


def _worker_command(
    *,
    mode: str,
    output_root: Path,
    families: Sequence[str],
    args: argparse.Namespace,
) -> list[str]:
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        "worker",
        "--mode",
        mode,
        "--output-root",
        str(output_root),
        "--object-bundle",
        str(args.object_bundle),
        "--object-logical-path",
        args.object_logical_path,
        "--workers",
        str(args.workers),
        "--seed",
        str(args.seed),
        "--epoch",
        str(args.epoch),
        "--expected-gpu-uuid",
        args.expected_gpu_uuid,
        "--max-owner-cache-bytes",
        str(args.max_owner_cache_bytes),
        "--max-return-growth-bytes",
        str(args.max_return_growth_bytes),
        "--max-peak-reserved-bytes",
        str(args.max_peak_reserved_bytes),
        "--max-qp-shapes",
        str(args.max_qp_shapes),
        "--artifact-mode",
        getattr(args, "artifact_mode", "bundles"),
        "--sequence-contract",
        getattr(args, "sequence_contract", "aba"),
        "--families",
        *families,
    ]


def _launch_worker(command: list[str], log_path: Path) -> dict[str, Any]:
    started = time.perf_counter()
    with log_path.open("xb") as stream:
        completed = subprocess.run(
            command,
            cwd=REPOSITORY,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return {
        "command": command,
        "returncode": completed.returncode,
        "driver_wall_seconds": time.perf_counter() - started,
        "log": str(log_path),
    }


def _read_report(root: Path) -> dict[str, Any]:
    path = root / "report.json"
    require(path.is_file(), f"worker report missing: {path}")
    return json.loads(path.read_bytes())


def _bundle_raw_compare(left: Path, right: Path, expected_count: int) -> dict[str, Any]:
    with PackReader(left, use_mmap=True) as a, PackReader(right, use_mmap=True) as b:
        left_paths = a.paths()
        right_paths = b.paths()
        order_exact = left_paths == right_paths
        common = [path for path in left_paths if path in set(right_paths)]
        mismatches = [path for path in common if a.read_raw(path) != b.read_raw(path)]
        return {
            "passed": (
                order_exact
                and len(left_paths) == expected_count
                and len(right_paths) == expected_count
                and not mismatches
            ),
            "expected_count": expected_count,
            "left_count": len(left_paths),
            "right_count": len(right_paths),
            "path_order_exact": order_exact,
            "raw_exact_count": len(common) - len(mismatches),
            "raw_mismatch_count": len(mismatches),
            "raw_mismatch_examples": mismatches[:16],
            "left_bundle_id": a.summary()["bundle_id"],
            "right_bundle_id": b.summary()["bundle_id"],
        }


def _signature_raw_compare(
    left: dict[str, Any], right: dict[str, Any], expected_count: int
) -> dict[str, Any]:
    left_records = left.get("records", [])
    right_records = right.get("records", [])
    left_paths = [record.get("path") for record in left_records]
    right_paths = [record.get("path") for record in right_records]
    order_exact = left_paths == right_paths
    exact_rows = [
        a.get("bytes") == b.get("bytes") and a.get("sha256") == b.get("sha256")
        for a, b in zip(left_records, right_records)
    ]
    raw_exact_count = sum(exact_rows)
    mismatch_paths = [
        str(a.get("path"))
        for a, b in zip(left_records, right_records)
        if a.get("bytes") != b.get("bytes") or a.get("sha256") != b.get("sha256")
    ]
    passed = (
        left.get("storage") == "digest_only"
        and right.get("storage") == "digest_only"
        and order_exact
        and len(left_records) == expected_count
        and len(right_records) == expected_count
        and raw_exact_count == expected_count
        and left.get("bundle_id") == right.get("bundle_id")
    )
    return {
        "passed": passed,
        "comparison": "ordered_raw_record_sha256",
        "expected_count": expected_count,
        "left_count": len(left_records),
        "right_count": len(right_records),
        "path_order_exact": order_exact,
        "raw_sha256_exact_count": raw_exact_count,
        "raw_mismatch_count": len(mismatch_paths),
        "raw_mismatch_examples": mismatch_paths[:16],
        "left_bundle_id": left.get("bundle_id"),
        "right_bundle_id": right.get("bundle_id"),
    }


def _position_compare(left_run: dict[str, Any], right_run: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "family": left_run["family"] == right_run["family"],
        "contact_count": left_run["contact_count"] == right_run["contact_count"],
        "sample_key": left_run["sample_key_sha256"] == right_run["sample_key_sha256"],
        "filter_seed": left_run["filter_seed"] == right_run["filter_seed"],
        "template": left_run["template_fingerprint"] == right_run["template_fingerprint"],
        "object": left_run["object_fingerprint"] == right_run["object_fingerprint"],
        "scene_order": left_run["scene_paths"] == right_run["scene_paths"],
    }
    artifacts = {}
    for name, count in (
        ("matcher", EXPECTED_MATCHER_FIELDS),
        ("filtered", EXPECTED_FILTER_FIELDS),
        ("payload", EXPECTED_PAYLOADS),
    ):
        left_artifact = left_run["artifacts"][name]
        right_artifact = right_run["artifacts"][name]
        if (
            left_artifact.get("storage") == "digest_only"
            and right_artifact.get("storage") == "digest_only"
        ):
            artifacts[name] = _signature_raw_compare(
                left_artifact, right_artifact, count
            )
        else:
            artifacts[name] = _bundle_raw_compare(
                Path(left_artifact["bundle"]),
                Path(right_artifact["bundle"]),
                count,
            )
    return {
        "passed": all(checks.values()) and all(
            value["passed"] for value in artifacts.values()
        ),
        "metadata_checks": checks,
        "raw_artifacts": artifacts,
    }


def _artifact_free_seconds(report: dict[str, Any]) -> float:
    timings = report["timings_s"]
    return float(report["module_import_seconds"]) + sum(
        float(timings[name])
        for name in (
            "cuda_context_first_touch",
            "object_pack_mmap_read_decode",
            "production_lazy_import",
            "owner_gpu_collision_matcher_setup",
            "family_endpoint_sum",
        )
    )


def _run_driver(args: argparse.Namespace) -> int:
    output_root = _validate_new_output(args.output_root, leaf_only=True)
    sequence = _validate_sequence(args.families)
    args.object_bundle = _validate_existing_object_bundle(args.object_bundle)
    output_root.mkdir(parents=True, exist_ok=False)
    template_before = _template_snapshot()
    object_bundle_sha256_before = _sha256_file(args.object_bundle)
    report: dict[str, Any] = {
        "kind": "dexonomy_init_persistent_owner_exact_aba_gate",
        "status": "running",
        "sequence": list(sequence),
        "source_audit": _source_audit(),
        "object_bundle": {
            "path": str(args.object_bundle),
            "sha256_before": object_bundle_sha256_before,
        },
        "launches": [],
        "timing_order": (
            "persistent candidate first, then fresh A/B/A oracles; this makes "
            "a cold node-level Warp/module cache conservative against promotion"
        ),
    }
    try:
        persistent_root = output_root / "persistent"
        launch = _launch_worker(
            _worker_command(
                mode="persistent",
                output_root=persistent_root,
                families=sequence,
                args=args,
            ),
            output_root / "persistent.log",
        )
        report["launches"].append(launch)
        require(launch["returncode"] == 0, "persistent worker failed")
        persistent = _read_report(persistent_root)
        require(persistent.get("status") == "worker_complete", "persistent no-go")

        fresh_reports = []
        for index, family in enumerate(sequence):
            root = output_root / "fresh" / f"{index:02d}_{family}"
            root.parent.mkdir(parents=True, exist_ok=True)
            launch = _launch_worker(
                _worker_command(
                    mode="singleton",
                    output_root=root,
                    families=(family,),
                    args=args,
                ),
                output_root / f"fresh_{index:02d}.log",
            )
            report["launches"].append(launch)
            require(launch["returncode"] == 0, f"fresh worker {index} failed")
            child = _read_report(root)
            require(child.get("status") == "worker_complete", "fresh worker no-go")
            fresh_reports.append(child)

        fresh_runs = [child["runs"][0] for child in fresh_reports]
        persistent_runs = persistent["runs"]
        per_position = [
            _position_compare(fresh_runs[index], persistent_runs[index])
            for index in range(len(sequence))
        ]
        fresh_aba = _position_compare(fresh_runs[0], fresh_runs[2])
        persistent_aba = _position_compare(persistent_runs[0], persistent_runs[2])
        fresh_seconds = sum(_artifact_free_seconds(child) for child in fresh_reports)
        persistent_seconds = _artifact_free_seconds(persistent)
        speedup = fresh_seconds / persistent_seconds

        first_a_matcher = float(persistent_runs[0]["timings_s"]["matcher"])
        warm_a_matcher = float(persistent_runs[2]["timings_s"]["matcher"])
        report.update(
            {
                "fresh_workers": fresh_reports,
                "persistent_worker": persistent,
                "exact": {
                    "per_position_fresh_vs_persistent": per_position,
                    "fresh_a_b_a_return": fresh_aba,
                    "persistent_a_b_a_return": persistent_aba,
                },
                "timing": {
                    "fresh_process_sum_artifact_free_seconds": fresh_seconds,
                    "persistent_process_artifact_free_seconds": persistent_seconds,
                    "persistent_speedup": speedup,
                    "persistent_a_first_matcher_seconds": first_a_matcher,
                    "persistent_a_after_b_matcher_seconds": warm_a_matcher,
                    "same_family_first_use_gap_seconds": first_a_matcher - warm_a_matcher,
                    "interpretation": (
                        "The A1-A2 same-family gap includes CUDA/Warp first-use state; "
                        "A2 is the gate's closest estimate of true warm algorithm time. "
                        "Audit artifact writing and nvidia sampling are excluded."
                    ),
                },
            }
        )
        template_after = _template_snapshot()
        object_bundle_sha256_after = _sha256_file(args.object_bundle)
        report["object_bundle"]["sha256_after"] = object_bundle_sha256_after
        report["gates"] = {
            "all_workers_succeeded": all(
                launch["returncode"] == 0 for launch in report["launches"]
            ),
            "all_positions_raw_exact": all(value["passed"] for value in per_position),
            "fresh_a_return_raw_exact": bool(fresh_aba["passed"]),
            "persistent_a_return_raw_exact": bool(persistent_aba["passed"]),
            "persistent_memory_cache_bounded": all(
                persistent["gates"][name]
                for name in (
                    "family_cache_is_scoped",
                    "post_cleanup_growth_bounded",
                    "return_a_does_not_regrow_cache",
                    "peak_reserved_bounded",
                    "owner_release_residual_bounded",
                )
            ),
            "positive_gain": speedup >= args.minimum_speedup,
            "object_bundle_immutable": (
                object_bundle_sha256_before == object_bundle_sha256_after
            ),
            "original_33_templates_immutable": (
                template_before == template_after and template_after["count"] == 33
            ),
        }
        exact = all(
            value
            for key, value in report["gates"].items()
            if key != "positive_gain"
        )
        report["status"] = (
            "go_exact_positive_gain"
            if exact and report["gates"]["positive_gain"]
            else "no_go_exact_no_gain" if exact else "no_go_inexact_or_unbounded"
        )
    except Exception as error:
        report["status"] = "error"
        report["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
    _write_json_create(output_root / "report.json", report)
    return 0 if report["status"] == "go_exact_positive_gain" else 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    static = subparsers.add_parser("static")
    static.add_argument("--output-root", required=True, type=Path)
    static.add_argument("--evidence-report", type=Path, default=DEFAULT_EVIDENCE)
    static.add_argument("--families", nargs=3, default=DEFAULT_SEQUENCE)

    for name in ("worker", "driver"):
        child = subparsers.add_parser(name)
        child.add_argument("--output-root", required=True, type=Path)
        child.add_argument("--object-bundle", required=True, type=Path)
        child.add_argument(
            "--object-logical-path", default=DEFAULT_OBJECT_LOGICAL_PATH
        )
        child.add_argument("--workers", type=int, default=8)
        child.add_argument("--seed", type=int, default=12)
        child.add_argument("--epoch", type=int, default=0)
        child.add_argument("--expected-gpu-uuid", default=DEFAULT_GPU_UUID)
        child.add_argument("--max-owner-cache-bytes", type=int, default=12 * GIB)
        child.add_argument("--max-return-growth-bytes", type=int, default=1 * GIB)
        child.add_argument("--max-peak-reserved-bytes", type=int, default=64 * GIB)
        child.add_argument("--max-qp-shapes", type=int, default=2)
        child.add_argument(
            "--artifact-mode", choices=("bundles", "digests"), default="bundles"
        )
        child.add_argument(
            "--sequence-contract", choices=("aba", "catalog"), default="aba"
        )
        child.add_argument("--families", nargs="+", required=True)
        if name == "worker":
            child.add_argument("--mode", choices=("singleton", "persistent"), required=True)
        else:
            child.add_argument("--minimum-speedup", type=float, default=1.05)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.command == "static":
        return _run_static(args)
    require(1 <= args.workers <= 30, "workers must stay in 1..30")
    require(args.epoch >= 0, "epoch must be non-negative")
    require(args.max_owner_cache_bytes > 0, "cache byte limit must be positive")
    require(args.max_return_growth_bytes >= 0, "return growth limit must be nonnegative")
    require(args.max_peak_reserved_bytes > 0, "peak byte limit must be positive")
    require(args.max_qp_shapes >= 1, "QP shape limit must be positive")
    if args.command == "worker":
        return _run_worker(args)
    require(args.minimum_speedup > 1.0, "minimum speedup must exceed one")
    return _run_driver(args)


if __name__ == "__main__":
    raise SystemExit(main())
