#!/usr/bin/env python3
"""Clean same-process warm comparison of scalar, stream2 and stream4 init.

The fixed order is warmup -> scalar A -> two stream2 pairs -> stream4 ->
scalar B.  Scalar A/B bracket cache/JIT drift.  All variants use the same
materialized deterministic object cache and are raw-byte/field checked against
the same immutable oracle before any timing comparison is accepted.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from tools.accel_lab.init_exact_lab import (
    ALLOWED_OUTPUT_ROOT,
    DEFAULT_FAMILIES,
    StageBook,
    _base_cfg,
    _compare_trees,
    _environment_report,
    _import_production,
    _load_object_cache,
    _object_block_fingerprint,
    _run_cached_scalar,
    _run_family_streambatch,
    _tree_sha_snapshot,
    _validate_families,
    _validate_output_root,
    _variant_telemetry,
    _write_json_create,
)


def _safe_reference(path: Path, label: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(ALLOWED_OUTPUT_ROOT)
    except ValueError as exc:
        raise ValueError(f"{label} must stay below {ALLOWED_OUTPUT_ROOT}") from exc
    if resolved.is_symlink() or not resolved.is_dir():
        raise ValueError(f"unsafe {label}: {resolved}")
    return resolved


def _stage_total(result: dict, name: str) -> float:
    value = result.get("stages", {}).get(name)
    return 0.0 if value is None else float(value["total_s"])


def _single_variant_timing(
    telemetry: dict,
    result: dict,
    *,
    matcher_stage: str,
    direct_commit_s: float,
) -> dict[str, float]:
    elapsed = float(telemetry["elapsed_s"])
    small_commit = _stage_total(result, "small_file_commit")
    serialize = _stage_total(result, "payload_serialize")
    matcher = _stage_total(result, matcher_stage)
    no_publish = elapsed - small_commit
    return {
        "wall_with_small_files_s": elapsed,
        "matcher_only_s": matcher,
        "payload_serialize_s": serialize,
        "small_file_commit_s": small_commit,
        "wall_excluding_small_file_publish_s": no_publish,
        "projected_wall_with_direct_bundle_manifest_s": (
            no_publish + direct_commit_s
        ),
    }


def _paired_stream2_timing(
    telemetry: dict,
    results: list[dict],
    *,
    direct_commit_s: float,
) -> dict[str, float]:
    elapsed = float(telemetry["elapsed_s"])
    small_commit = sum(_stage_total(result, "small_file_commit") for result in results)
    serialize = sum(_stage_total(result, "payload_serialize") for result in results)
    matcher = sum(
        _stage_total(result, "matcher_100step_stream2") for result in results
    )
    no_publish = elapsed - small_commit
    return {
        "wall_with_small_files_s": elapsed,
        "matcher_only_s": matcher,
        "payload_serialize_s": serialize,
        "small_file_commit_s": small_commit,
        "wall_excluding_small_file_publish_s": no_publish,
        "projected_wall_with_direct_bundle_manifest_s": (
            no_publish + direct_commit_s
        ),
    }


def _mean_timing(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    return {key: (left[key] + right[key]) / 2.0 for key in left}


def run(args: argparse.Namespace) -> int:
    output_root = _validate_output_root(args.output_root)
    oracle_root = _safe_reference(args.oracle_root, "oracle")
    cache_scalar_root = _safe_reference(args.cache_scalar_root, "cache scalar")
    _validate_families(args.families)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("run with exactly one visible H100")

    direct_report = json.loads(args.direct_report.read_text(encoding="utf-8"))
    if direct_report.get("status") != "go_exact":
        raise RuntimeError("direct writer report is not exact GO")
    direct_commit_s = float(
        direct_report["timing_s"]["direct_bundle_plus_manifest_commit"]
    )

    output_root.mkdir(parents=True, exist_ok=False)
    _write_json_create(output_root / "environment.json", _environment_report(args))
    oracle_before = _tree_sha_snapshot(oracle_root)
    scalar_reference_before = _tree_sha_snapshot(cache_scalar_root)
    expected = args.scenes * len(args.families) * 10
    if oracle_before["record_count"] != expected:
        raise RuntimeError("oracle record count differs")
    if scalar_reference_before["record_count"] != expected:
        raise RuntimeError("cache scalar reference record count differs")
    _write_json_create(output_root / "oracle_snapshot_before.json", oracle_before)
    _write_json_create(
        output_root / "cache_scalar_snapshot_before.json", scalar_reference_before
    )

    prod = _import_production()
    cfg = _base_cfg(
        scenes=args.scenes,
        workers=args.workers,
        seed=args.seed,
        output_root=output_root,
    )
    cache_book = StageBook()
    with _variant_telemetry("object_cache", output_root) as cache_telemetry:
        blocks, cache_fingerprints = _load_object_cache(cfg, prod, cache_book)
    cache_telemetry["stages"] = cache_book.summary()

    report: dict[str, object] = {
        "status": "running",
        "order": [
            "warmup_family0",
            "scalar_a",
            "stream2_pair01_then_pair23",
            "stream4",
            "scalar_b",
        ],
        "families": list(args.families),
        "scenes": args.scenes,
        "direct_bundle_manifest_commit_s": direct_commit_s,
        "variants": {"object_cache": cache_telemetry},
        "gates": {},
    }

    # Cold kernels and allocators are paid once, outside every compared timing.
    warmup_root = output_root / "warmup" / "init_data"
    with _variant_telemetry("warmup", output_root) as warmup_telemetry:
        warmup_result, _ = _run_cached_scalar(
            cfg=cfg,
            families=args.families[:1],
            blocks=blocks,
            output_root=warmup_root,
            prod=prod,
            retain_bytes=False,
        )
    warmup_telemetry["result"] = warmup_result
    warmup_gate = _compare_trees(
        oracle_root, warmup_root, families=args.families[:1]
    )
    report["variants"]["warmup"] = warmup_telemetry
    report["gates"]["warmup_exact"] = warmup_gate
    if not warmup_gate["passed"]:
        report["status"] = "no_go_warmup"
        _write_json_create(output_root / "report.json", report)
        return 2

    scalar_a_root = output_root / "scalar_a" / "init_data"
    with _variant_telemetry("scalar_a", output_root) as scalar_a_telemetry:
        scalar_a_result, _ = _run_cached_scalar(
            cfg=cfg,
            families=args.families,
            blocks=blocks,
            output_root=scalar_a_root,
            prod=prod,
            retain_bytes=False,
        )
    scalar_a_telemetry["result"] = scalar_a_result
    scalar_a_gate = _compare_trees(oracle_root, scalar_a_root)
    report["variants"]["scalar_a"] = scalar_a_telemetry
    report["gates"]["scalar_a_exact"] = scalar_a_gate
    if not scalar_a_gate["passed"]:
        report["status"] = "no_go_scalar_a"
        _write_json_create(output_root / "report.json", report)
        return 3

    stream2_root = output_root / "stream2" / "init_data"
    stream2_results = []
    with _variant_telemetry("stream2", output_root) as stream2_telemetry:
        for start in (0, 2):
            result, _ = _run_family_streambatch(
                cfg=cfg,
                families=args.families[start : start + 2],
                factor=2,
                blocks=blocks,
                output_root=stream2_root,
                prod=prod,
                retain_bytes=False,
            )
            stream2_results.append(result)
    stream2_telemetry["results"] = stream2_results
    stream2_gate = _compare_trees(oracle_root, stream2_root)
    report["variants"]["stream2"] = stream2_telemetry
    report["gates"]["stream2_exact"] = stream2_gate
    if not stream2_gate["passed"]:
        report["status"] = "no_go_stream2"
        _write_json_create(output_root / "report.json", report)
        return 4

    stream4_root = output_root / "stream4" / "init_data"
    with _variant_telemetry("stream4", output_root) as stream4_telemetry:
        stream4_result, _ = _run_family_streambatch(
            cfg=cfg,
            families=args.families,
            factor=4,
            blocks=blocks,
            output_root=stream4_root,
            prod=prod,
            retain_bytes=False,
        )
    stream4_telemetry["result"] = stream4_result
    stream4_gate = _compare_trees(oracle_root, stream4_root)
    report["variants"]["stream4"] = stream4_telemetry
    report["gates"]["stream4_exact"] = stream4_gate
    if not stream4_gate["passed"]:
        report["status"] = "no_go_stream4"
        _write_json_create(output_root / "report.json", report)
        return 5

    scalar_b_root = output_root / "scalar_b" / "init_data"
    with _variant_telemetry("scalar_b", output_root) as scalar_b_telemetry:
        scalar_b_result, _ = _run_cached_scalar(
            cfg=cfg,
            families=args.families,
            blocks=blocks,
            output_root=scalar_b_root,
            prod=prod,
            retain_bytes=False,
        )
    scalar_b_telemetry["result"] = scalar_b_result
    scalar_b_gate = _compare_trees(oracle_root, scalar_b_root)
    report["variants"]["scalar_b"] = scalar_b_telemetry
    report["gates"]["scalar_b_exact"] = scalar_b_gate
    if not scalar_b_gate["passed"]:
        report["status"] = "no_go_scalar_b"
        _write_json_create(output_root / "report.json", report)
        return 6

    cache_after = [_object_block_fingerprint(block) for block in blocks]
    oracle_after = _tree_sha_snapshot(oracle_root)
    scalar_reference_after = _tree_sha_snapshot(cache_scalar_root)
    invariants = {
        "object_cache_immutable": cache_after == cache_fingerprints,
        "oracle_unchanged": oracle_after == oracle_before,
        "cache_scalar_reference_unchanged": (
            scalar_reference_after == scalar_reference_before
        ),
    }
    report["gates"]["invariants"] = {
        "passed": all(invariants.values()),
        **invariants,
    }

    scalar_a_timing = _single_variant_timing(
        scalar_a_telemetry,
        scalar_a_result,
        matcher_stage="matcher_100step",
        direct_commit_s=direct_commit_s,
    )
    scalar_b_timing = _single_variant_timing(
        scalar_b_telemetry,
        scalar_b_result,
        matcher_stage="matcher_100step",
        direct_commit_s=direct_commit_s,
    )
    scalar_bracket = _mean_timing(scalar_a_timing, scalar_b_timing)
    stream2_timing = _paired_stream2_timing(
        stream2_telemetry,
        stream2_results,
        direct_commit_s=direct_commit_s,
    )
    stream4_timing = _single_variant_timing(
        stream4_telemetry,
        stream4_result,
        matcher_stage="matcher_100step_stream4",
        direct_commit_s=direct_commit_s,
    )
    timings = {
        "scalar_a": scalar_a_timing,
        "scalar_b": scalar_b_timing,
        "scalar_bracket_mean": scalar_bracket,
        "stream2_two_pairs": stream2_timing,
        "stream4": stream4_timing,
    }
    report["timings"] = timings
    report["speedup_vs_scalar_bracket"] = {
        variant: {
            metric: scalar_bracket[metric] / timing[metric]
            for metric in (
                "matcher_only_s",
                "wall_excluding_small_file_publish_s",
                "projected_wall_with_direct_bundle_manifest_s",
            )
        }
        for variant, timing in (
            ("stream2_two_pairs", stream2_timing),
            ("stream4", stream4_timing),
        )
    }
    report["scalar_bracket_drift"] = {
        metric: scalar_b_timing[metric] / scalar_a_timing[metric]
        for metric in (
            "matcher_only_s",
            "wall_excluding_small_file_publish_s",
        )
    }
    report["status"] = (
        "go_exact_timing" if all(invariants.values()) else "no_go_invariant"
    )
    _write_json_create(output_root / "report.json", report)
    return 0 if report["status"] == "go_exact_timing" else 7


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--oracle-root", required=True, type=Path)
    parser.add_argument("--cache-scalar-root", required=True, type=Path)
    parser.add_argument("--direct-report", required=True, type=Path)
    parser.add_argument("--scenes", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--families", nargs=4, default=DEFAULT_FAMILIES)
    args = parser.parse_args()
    for name in ("output_root", "oracle_root", "cache_scalar_root", "direct_report"):
        setattr(args, name, getattr(args, name).resolve())
    args.families = tuple(args.families)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
