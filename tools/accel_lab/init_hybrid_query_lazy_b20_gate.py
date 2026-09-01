#!/usr/bin/env python3
"""Cumulative exact/stability gate: hybrid B20 query plus lazy B10 filter.

Both timing arms use ``LazyIndexInitFilter``.  The reference arm executes two
original B10 matchers; the candidate keeps two independent B10 Torch/Adam
lanes and combines only their Warp query into B20.  After warmup and one strict
checkpoint audit, the process executes five fully alternating reference /
hybrid pairs.  Every iteration is checked against the same complete payload
oracle and the report includes median, 20%-trimmed mean, CV, paired deltas and
a deterministic paired-bootstrap interval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import traceback
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from tools.accel_lab.init_exact_lab import (
    ALLOWED_OUTPUT_ROOT,
    StageBook,
    _base_cfg,
    _build_payloads,
    _environment_report,
    _family_sample_key,
    _import_production,
    _load_object_cache,
    _new_template_loader,
    _object_block_fingerprint,
    _validate_output_root,
    _variant_telemetry,
    _write_json_create,
)
from tools.accel_lab.init_filter_lazy_index_gate import (
    LazyIndexInitFilter,
    _compare_filtered_tensors,
    _cpu_smoke as _lazy_cpu_smoke,
    _static_source_audit as _lazy_source_audit,
)
from tools.accel_lab.init_hybrid_query_b20_gate import (
    GateRunner,
    _assert_gpu,
    _cpu_smoke as _hybrid_cpu_smoke,
    _static_source_audit as _hybrid_source_audit,
)
from tools.accel_lab.init_object_superbatch_gate import (
    CANONICAL_B,
    DEFAULT_FAMILY,
    DEFAULT_GPU_UUID,
    MemoryPayloadSink,
    OFFICIAL_H,
    OFFICIAL_OPT_STEPS,
    _compare_checkpoints,
    _compare_payload_records,
    _mapping_fingerprint,
    _normal_uuid,
    _record_identity,
    _sha256_file,
)


PAIR_COUNT = 5
BOOTSTRAP_SAMPLES = 20000


def _trimmed_mean(values: Sequence[float], trim_each_side: int = 1) -> float:
    ordered = sorted(float(value) for value in values)
    if len(ordered) <= 2 * trim_each_side:
        raise ValueError("not enough samples for requested trimmed mean")
    return float(statistics.mean(ordered[trim_each_side:-trim_each_side]))


def _series_summary(values: Sequence[float]) -> dict[str, float | int]:
    samples = [float(value) for value in values]
    if len(samples) < 2:
        raise ValueError("stability summary requires at least two samples")
    mean = float(statistics.mean(samples))
    stdev = float(statistics.stdev(samples))
    return {
        "count": len(samples),
        "mean": mean,
        "median": float(statistics.median(samples)),
        "trimmed_mean_drop_one_each_side": _trimmed_mean(samples),
        "sample_stdev": stdev,
        "cv": stdev / mean,
        "min": min(samples),
        "max": max(samples),
    }


def _paired_bootstrap(
    reference: Sequence[float],
    candidate: Sequence[float],
    *,
    seed: int,
    samples: int = BOOTSTRAP_SAMPLES,
) -> dict[str, object]:
    left = np.asarray(reference, dtype=np.float64)
    right = np.asarray(candidate, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 1 or len(left) < 2:
        raise ValueError("paired bootstrap requires equal 1-D sample arrays")
    if np.any(left <= 0) or np.any(right <= 0):
        raise ValueError("timing samples must be positive")
    ratios = left / right
    log_ratios = np.log(ratios)
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(left), size=(samples, len(left)))
    # Geometric mean is appropriate for multiplicative paired speedup and is
    # less distorted by one slow system sample than ratio-of-arithmetic-means.
    bootstrap = np.exp(log_ratios[indices].mean(axis=1))
    lower, upper = np.quantile(bootstrap, [0.025, 0.975])
    return {
        "pair_count": len(left),
        "reference_over_candidate_each_pair": ratios.tolist(),
        "candidate_minus_reference_s_each_pair": (right - left).tolist(),
        "paired_geomean_speedup": float(np.exp(log_ratios.mean())),
        "paired_median_speedup": float(np.median(ratios)),
        "bootstrap_samples": samples,
        "bootstrap_seed": seed,
        "paired_geomean_speedup_ci95": [float(lower), float(upper)],
        "lower_ci_above_one": bool(lower > 1.0),
    }


def _statistics_cpu_smoke() -> dict[str, object]:
    reference = [10.0, 10.2, 9.8, 10.1, 9.9]
    candidate = [9.0, 9.1, 8.9, 9.0, 9.05]
    left = _series_summary(reference)
    right = _series_summary(candidate)
    paired_a = _paired_bootstrap(reference, candidate, seed=71203, samples=2000)
    paired_b = _paired_bootstrap(reference, candidate, seed=71203, samples=2000)
    checks = {
        "five_samples_each": left["count"] == right["count"] == PAIR_COUNT,
        "trimmed_mean_defined": left["trimmed_mean_drop_one_each_side"] == 10.0,
        "cv_positive": left["cv"] > 0 and right["cv"] > 0,
        "bootstrap_deterministic": paired_a == paired_b,
        "known_faster_candidate_detected": paired_a["lower_ci_above_one"],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "reference": left,
        "candidate": right,
        "paired": paired_a,
    }


def _static_audit() -> dict[str, object]:
    hybrid = _hybrid_source_audit()
    lazy = _lazy_source_audit()
    return {
        "passed": bool(hybrid["passed"] and lazy["passed"]),
        "hybrid_query": hybrid,
        "lazy_filter": lazy,
        "cumulative_contract": {
            "reference": "two original B10 matchers + lazy filter per B10",
            "candidate": "hybrid B20-only Warp query + same lazy filter per B10",
            "isolated_difference": "matcher Warp query launch grouping only",
            "timing_order": [
                item
                for pair in range(PAIR_COUNT)
                for item in (f"reference_{pair}", f"hybrid_{pair}")
            ],
        },
    }


def _launcher() -> str:
    python = (
        REPO_ROOT.parent.parent
        / "miniconda3"
        / "envs"
        / "dexonomy-gpu"
        / "bin"
        / "python"
    )
    tool = (
        REPO_ROOT / "tools" / "accel_lab" / "init_hybrid_query_lazy_b20_gate.py"
    )
    output = (
        ALLOWED_OUTPUT_ROOT / "init_hybrid_query_lazy_b20_job62495_runtime_r1"
    )
    return (
        "srun --jobid=62495 --overlap --exact -w crane5 -N1 -n1 "
        "--cpus-per-task=8 --mem=128G --gres=gpu:1 "
        "bash -lc 'export CUDA_VISIBLE_DEVICES=1; "
        f"{python} {tool} --output-root {output} --workers 8'"
    )


def _run_static(args: argparse.Namespace) -> int:
    output = _validate_output_root(args.output_root)
    output.mkdir(parents=True, exist_ok=False)
    source = _static_audit()
    hybrid_cpu = _hybrid_cpu_smoke()
    lazy_cpu = _lazy_cpu_smoke()
    stats_cpu = _statistics_cpu_smoke()
    passed = bool(
        source["passed"]
        and hybrid_cpu["passed"]
        and lazy_cpu["passed"]
        and stats_cpu["passed"]
    )
    report = {
        "kind": "dexonomy_init_hybrid_query_lazy_b20_static_gate",
        "status": "static_pass" if passed else "static_fail",
        "source_audit": source,
        "cpu_smoke": {
            "hybrid_100step": hybrid_cpu,
            "lazy_filter": lazy_cpu,
            "stability_statistics": stats_cpu,
        },
        "launcher_not_executed": _launcher(),
        "estimated_one_gpu_wall": "6-12 minutes",
    }
    _write_json_create(output / "report.json", report)
    return 0 if passed else 2


class CumulativeRunner(GateRunner):
    """GateRunner with the same lazy filter installed in both arms."""

    def __init__(self, *args, valid_index_padding_fn, **kwargs):
        super().__init__(*args, **kwargs)
        self._lazy_filters = {
            id(self.reference_filter): LazyIndexInitFilter(
                self.reference_filter, valid_index_padding_fn
            ),
            id(self.hybrid_filter): LazyIndexInitFilter(
                self.hybrid_filter, valid_index_padding_fn
            ),
        }

    def _filter_payload(
        self,
        *,
        matched: Sequence[dict[str, torch.Tensor]],
        gpu_objects: Sequence[dict[str, Any]],
        filter_obj: Any,
        env: Any,
        sink: MemoryPayloadSink,
        book: StageBook,
    ) -> list[dict[str, torch.Tensor]]:
        lazy_filter = self._lazy_filters.get(id(filter_obj))
        if lazy_filter is None:
            raise RuntimeError("filter arm does not own a lazy wrapper")
        outputs = []
        for lane in range(2):
            with book.measure("filter_collision_load", synchronize=True):
                env.load(
                    gpu_objects[lane]["col_plane"], gpu_objects[lane]["col_mesh"]
                )
            seed = self.prod["stable_seed"](
                int(self.cfg.tmpl_snapshot_seed), "filter", self.sample_keys[lane]
            )
            with book.measure("lazy_filter_b10", synchronize=True):
                frozen = {
                    key: value.detach() for key, value in matched[lane].items()
                }
                filtered, detail = lazy_filter.forward(
                    frozen, deterministic_seed=seed
                )
            if detail["full_field_gathers"] != 1:
                raise RuntimeError("lazy filter did not use one final full gather")
            with book.measure("complete_payload", synchronize=True):
                _build_payloads(
                    cfg=self.cfg,
                    family=self.family,
                    extra=self.templates[lane],
                    filtered=filtered,
                    obj_sample=gpu_objects[lane],
                    sink=sink,
                    prod=self.prod,
                    book=book,
                )
            outputs.append(filtered)
        return outputs


def _compare_filtered_lanes(reference, candidate) -> dict[str, object]:
    lanes = [
        _compare_filtered_tensors(reference[lane], candidate[lane])
        for lane in range(2)
    ]
    return {"passed": all(value["passed"] for value in lanes), "lanes": lanes}


def _variant_exact(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, object]:
    filtered = _compare_filtered_lanes(reference["filtered"], candidate["filtered"])
    payload = _compare_payload_records(reference["payload"], candidate["payload"])
    return {
        "passed": bool(filtered["passed"] and payload["passed"]),
        "filtered_tensor_raw": filtered,
        "complete_payload_raw": payload,
    }


def run(args: argparse.Namespace) -> int:
    if args.static_only:
        return _run_static(args)
    output = _validate_output_root(args.output_root)
    if args.workers < 1 or args.workers > 30:
        raise ValueError("workers must stay in 1..30")
    gpu = _assert_gpu(args.expected_gpu_uuid)
    template_path = (
        REPO_ROOT
        / "assets"
        / "hand"
        / "sharpa"
        / "init_tmpl"
        / f"{args.family}.npy"
    )
    if not template_path.is_file():
        raise ValueError(f"unknown Sharpa template {args.family}")
    protected = [
        template_path,
        REPO_ROOT / "dexonomy" / "op" / "gen_init.py",
        REPO_ROOT / "dexonomy" / "util" / "warp_util.py",
    ]
    protected_before = {str(path): _sha256_file(path) for path in protected}
    output.mkdir(parents=True, exist_ok=False)
    _write_json_create(output / "environment.json", _environment_report(args))
    alternating_order = [
        item
        for pair in range(PAIR_COUNT)
        for item in (f"reference_{pair}", f"hybrid_{pair}")
    ]
    report: dict[str, Any] = {
        "kind": "dexonomy_init_hybrid_query_lazy_b20_stability_gate",
        "status": "running",
        "family": args.family,
        "scenes": 20,
        "h": OFFICIAL_H,
        "opt_steps": OFFICIAL_OPT_STEPS,
        "pair_count": PAIR_COUNT,
        "order": [
            "warmup_reference",
            "warmup_hybrid",
            "audit_reference",
            "audit_hybrid",
            *alternating_order,
        ],
        "gpu": gpu,
        "source_audit": _static_audit(),
        "variants": {},
        "gates": {},
    }
    try:
        if not report["source_audit"]["passed"]:
            raise RuntimeError("cumulative source audit failed")
        prod = _import_production()
        from dexonomy.op.gen_init import valid_index_padding

        cfg = _base_cfg(
            scenes=20,
            workers=args.workers,
            seed=args.seed,
            output_root=output,
        )
        cfg.tmpl_name = args.family
        if int(cfg.op.matcher.opt_step) != OFFICIAL_OPT_STEPS:
            raise RuntimeError("matcher is no longer exactly 100 steps")
        cache_book = StageBook()
        with _variant_telemetry("object_cache", output) as cache_telemetry:
            objects, object_fingerprints = _load_object_cache(cfg, prod, cache_book)
        cache_telemetry["stages"] = cache_book.summary()
        report["variants"]["object_cache"] = cache_telemetry
        if len(objects) != 2 or any(len(value["scene_path"]) != 10 for value in objects):
            raise RuntimeError("gate requires two consecutive full B10 blocks")

        loader = _new_template_loader(cfg, args.family, prod)
        templates = []
        sample_keys = []
        try:
            for obj in objects:
                key = _family_sample_key(cfg, args.family, obj, prod)
                templates.append(
                    loader.get_batched_data(
                        obj["rot_o2c_init"].shape[:2], "cpu", sample_key=key
                    )
                )
                sample_keys.append(key)
        finally:
            loader.stop()
        template_fingerprints = [_mapping_fingerprint(value) for value in templates]
        runner = CumulativeRunner(
            cfg=cfg,
            family=args.family,
            objects=objects,
            templates=templates,
            sample_keys=sample_keys,
            prod=prod,
            valid_index_padding_fn=valid_index_padding,
        )

        outputs: dict[str, dict[str, Any]] = {}

        def execute(name: str, hybrid: bool, capture: bool) -> None:
            with _variant_telemetry(name, output) as telemetry:
                result, filtered, sink, checkpoints = runner.execute(
                    hybrid=hybrid, capture=capture
                )
            telemetry["result"] = result
            report["variants"][name] = telemetry
            outputs[name] = {
                "result": result,
                "filtered": filtered,
                "payload": sink.records,
                "checkpoints": checkpoints,
            }

        execute("warmup_reference", False, False)
        execute("warmup_hybrid", True, False)
        execute("audit_reference", False, True)
        execute("audit_hybrid", True, True)
        for pair in range(PAIR_COUNT):
            execute(f"reference_{pair}", False, False)
            execute(f"hybrid_{pair}", True, False)

        checkpoint_gate = _compare_checkpoints(
            outputs["audit_reference"]["checkpoints"],
            outputs["audit_hybrid"]["checkpoints"],
        )
        oracle = outputs["audit_reference"]
        exact = {}
        for name in (
            "warmup_reference",
            "warmup_hybrid",
            "audit_hybrid",
            *alternating_order,
        ):
            exact[name] = _variant_exact(oracle, outputs[name])
        report["gates"]["matcher_checkpoints"] = checkpoint_gate
        report["gates"]["outputs"] = {
            "passed": all(value["passed"] for value in exact.values()),
            "variants": exact,
        }

        reference_matcher = [
            outputs[f"reference_{pair}"]["result"]["stages"]["matcher_100step"]["total_s"]
            for pair in range(PAIR_COUNT)
        ]
        hybrid_matcher = [
            outputs[f"hybrid_{pair}"]["result"]["stages"]["matcher_100step"]["total_s"]
            for pair in range(PAIR_COUNT)
        ]
        reference_full = [
            outputs[f"reference_{pair}"]["result"]["elapsed_s"]
            for pair in range(PAIR_COUNT)
        ]
        hybrid_full = [
            outputs[f"hybrid_{pair}"]["result"]["elapsed_s"]
            for pair in range(PAIR_COUNT)
        ]
        report["timings"] = {
            "matcher": {
                "reference": _series_summary(reference_matcher),
                "hybrid": _series_summary(hybrid_matcher),
                "median_ratio_speedup": statistics.median(reference_matcher)
                / statistics.median(hybrid_matcher),
                "trimmed_mean_ratio_speedup": _trimmed_mean(reference_matcher)
                / _trimmed_mean(hybrid_matcher),
                "paired": _paired_bootstrap(
                    reference_matcher,
                    hybrid_matcher,
                    seed=args.seed + 7001,
                ),
            },
            "full_hybrid_plus_lazy": {
                "reference": _series_summary(reference_full),
                "hybrid": _series_summary(hybrid_full),
                "median_ratio_speedup": statistics.median(reference_full)
                / statistics.median(hybrid_full),
                "trimmed_mean_ratio_speedup": _trimmed_mean(reference_full)
                / _trimmed_mean(hybrid_full),
                "paired": _paired_bootstrap(
                    reference_full,
                    hybrid_full,
                    seed=args.seed + 7002,
                ),
            },
            "reference_first_over_last": {
                "matcher": reference_matcher[0] / reference_matcher[-1],
                "full": reference_full[0] / reference_full[-1],
            },
        }

        invariants = {
            "object_blocks_immutable": [
                _object_block_fingerprint(value) for value in objects
            ]
            == object_fingerprints,
            "template_samples_immutable": [
                _mapping_fingerprint(value) for value in templates
            ]
            == template_fingerprints,
            "production_and_original_template_immutable": {
                str(path): _sha256_file(path) for path in protected
            }
            == protected_before,
            "gpu_uuid_still_expected": _normal_uuid(
                torch.cuda.get_device_properties(0).uuid
            )
            == _normal_uuid(args.expected_gpu_uuid),
        }
        report["gates"]["invariants"] = {
            "passed": all(invariants.values()),
            **invariants,
        }
        report["sample"] = {
            "sample_keys": sample_keys,
            "object_fingerprints": object_fingerprints,
            "template_fingerprints": template_fingerprints,
        }
        passed = bool(
            checkpoint_gate["passed"]
            and report["gates"]["outputs"]["passed"]
            and report["gates"]["invariants"]["passed"]
        )
        report["status"] = "go_exact_stability" if passed else "no_go_exactness"
        return 0 if passed else 3
    except BaseException as exc:
        report["status"] = "error"
        report["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        raise
    finally:
        _write_json_create(output / "report.json", report)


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
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
