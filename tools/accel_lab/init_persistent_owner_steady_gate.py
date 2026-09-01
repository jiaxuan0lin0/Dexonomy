#!/usr/bin/env python3
"""Unbiased warm-node steady gate for the lab-only persistent init owner.

The first A/B/A GPU gate deliberately ran the persistent candidate before all
fresh workers.  That was a useful fail-closed correctness test, but its timing
gave the candidate every node-level cold cost and then measured the baseline
after those caches had been warmed.  This gate keeps that cold observation and
adds a balanced steady-state measurement:

1. one excluded-but-reported anchor warmup;
2. one fresh oracle per official NC, in forward order;
3. one persistent owner over all official NC representatives and an anchor
   return;
4. the same fresh oracles in reverse order.

Every worker includes its real Python import, CUDA context, packed-object read,
production import, owner setup, and family endpoint in the scientific timing.
Only audit hashing and controller overhead are excluded.  Matcher/filter/payload
records are compared using ordered SHA-256 signatures of their exact raw NPY
bytes, avoiding several GiB of timing-irrelevant matcher writes.

This file is lab-only.  It never edits production sources, original templates,
or an existing output root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from tools.accel_lab import init_persistent_owner_gate as base
from tools.accel_lab.init_object_shared_pack_gate import _template_snapshot
from tools.accel_lab.init_object_superbatch_gate import DEFAULT_GPU_UUID, _sha256_file


R2_REPORT = (
    base.ALLOWED_OUTPUT_ROOT
    / "init_persistent_owner_job62495_gpu_r2"
    / "report.json"
)

# Exactly one real Sharpa family for every NC value present in the official 33.
# Keeping the representatives in ascending NC order makes the projection and
# any anomalous NC-specific timing immediately auditable.
NC_REPRESENTATIVES: tuple[tuple[int, str], ...] = (
    (2, "9_Palmar_Pinch"),
    (3, "14_Tripod"),
    (4, "7_Prismatic_3_Finger"),
    (5, "13_Precision_Sphere"),
    (6, "21_Tripod_Variation"),
    (7, "12_Precision_Disk"),
    (10, "11_Power_Sphere"),
    (11, "10_Power_Disk"),
    (12, "17_Index_Finger_Extension"),
    (13, "29_Stick"),
    (15, "2_Small_Diameter"),
    (16, "1_Large_Diameter"),
)
UNIQUE_FAMILIES = tuple(family for _nc, family in NC_REPRESENTATIVES)
CATALOG_SEQUENCE = UNIQUE_FAMILIES + (UNIQUE_FAMILIES[0],)
EXPECTED_NC_VALUES = tuple(nc for nc, _family in NC_REPRESENTATIVES)


def _official_nc_counts() -> dict[int, int]:
    counts = Counter(base._contact_count(family) for family in base._known_families())
    return dict(sorted(counts.items()))


def _validate_catalog() -> dict[str, Any]:
    actual = tuple(base._contact_count(family) for family in UNIQUE_FAMILIES)
    official = _official_nc_counts()
    checks = {
        "twelve_distinct_representatives": (
            len(UNIQUE_FAMILIES) == 12 and len(set(UNIQUE_FAMILIES)) == 12
        ),
        "representative_nc_matches_declared": actual == EXPECTED_NC_VALUES,
        "covers_every_official_nc": set(actual) == set(official),
        "official_template_count_is_33": sum(official.values()) == 33,
        "anchor_return_is_present": (
            CATALOG_SEQUENCE[0] == CATALOG_SEQUENCE[-1]
            and len(CATALOG_SEQUENCE) == 13
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "representatives": [
            {"contact_count": nc, "family": family}
            for nc, family in NC_REPRESENTATIVES
        ],
        "sequence": list(CATALOG_SEQUENCE),
        "official_nc_counts": {str(key): value for key, value in official.items()},
    }


def _launcher_audit() -> dict[str, Any]:
    path = base.REPOSITORY / "tools" / "accel_lab" / "run_init_persistent_owner_steady_gate.sh"
    source = path.read_text(encoding="utf-8")
    checks = {
        "pinned_job62495": "expected_job_id=62495" in source,
        "dedicated_child_step": all(
            marker in source for marker in ("SLURM_STEP_ID", "batch", "extern")
        ),
        "one_step_gpu": (
            "SLURM_STEP_GPUS" in source and "gres/gpu=1" in source
        ),
        "crane5_running": "NodeList=crane5" in source and "State=RUNNING" in source,
        "eight_cpus": "SLURM_CPUS_PER_TASK:-0} != 8" in source,
        "logical_cuda_zero": "CUDA_VISIBLE_DEVICES:-} != 0" in source,
        "exact_physical_uuid": all(
            marker in source
            for marker in (
                "GPU-72c40760-0a8c-35d5-450a-de42413b0031",
                "nvidia-smi --query-gpu=uuid",
                "${#visible_uuids[@]} != 1",
                "--expected-gpu-uuid",
            )
        ),
        "fresh_output_only": "-e ${output_root} || -L ${output_root}" in source,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "path": str(path),
        "sha256": _sha256_file(path),
    }


def _first_strict_break_even(
    *, fixed_seconds: float, fresh_per_template: float, owner_per_template: float
) -> int | None:
    if fresh_per_template <= owner_per_template:
        return None
    for count in range(1, 10001):
        if count * fresh_per_template > fixed_seconds + count * owner_per_template:
            return count
    return None


def _audit_r2(report: dict[str, Any]) -> dict[str, Any]:
    base.require(report.get("status") == "no_go_exact_no_gain", "unexpected r2 status")
    base.require(all(value["passed"] for value in report["exact"]["per_position_fresh_vs_persistent"]), "r2 is not exact")
    persistent = report["persistent_worker"]
    fresh = report["fresh_workers"]
    base.require(len(fresh) == 3 and len(persistent["runs"]) == 3, "r2 is not A/B/A")

    persistent_fixed = base._artifact_free_seconds(persistent) - float(
        persistent["timings_s"]["family_endpoint_sum"]
    )
    persistent_first = float(persistent["runs"][0]["timings_s"]["family_endpoint"])
    persistent_warm_increment = mean(
        float(run["timings_s"]["family_endpoint"])
        for run in persistent["runs"][1:]
    )
    fresh_artifact_free = [base._artifact_free_seconds(child) for child in fresh]
    steady_fresh_per_template = mean(fresh_artifact_free[1:])
    measured_candidate_three = base._artifact_free_seconds(persistent)
    measured_fresh_three = sum(fresh_artifact_free)

    # Conservative extrapolation carries the entire observed candidate cold
    # three-family cost, then adds only measured warm owner increments.  It
    # compares against the post-cold fresh processes, so it cannot over-credit
    # the candidate for the order artifact.
    conservative_fixed = measured_candidate_three - 3 * persistent_warm_increment
    conservative_break_even = _first_strict_break_even(
        fixed_seconds=conservative_fixed,
        fresh_per_template=steady_fresh_per_template,
        owner_per_template=persistent_warm_increment,
    )
    conservative_candidate_33 = conservative_fixed + 33 * persistent_warm_increment
    conservative_fresh_33 = 33 * steady_fresh_per_template

    warm_fresh_fixed = mean(
        base._artifact_free_seconds(child)
        - float(child["timings_s"]["family_endpoint_sum"])
        for child in fresh[1:]
    )
    warm_first_endpoint = mean(
        float(child["timings_s"]["family_endpoint_sum"]) for child in fresh[1:]
    )
    warm_model_fixed = warm_fresh_fixed + warm_first_endpoint - persistent_warm_increment
    warm_break_even = _first_strict_break_even(
        fixed_seconds=warm_model_fixed,
        fresh_per_template=steady_fresh_per_template,
        owner_per_template=persistent_warm_increment,
    )
    warm_candidate_33 = warm_model_fixed + 33 * persistent_warm_increment

    cold_components = {
        "module_import": float(persistent["module_import_seconds"]),
        "cuda_context": float(persistent["timings_s"]["cuda_context_first_touch"]),
        "object_pack_read": float(
            persistent["timings_s"]["object_pack_mmap_read_decode"]
        ),
        "production_import": float(persistent["timings_s"]["production_lazy_import"]),
        "owner_setup": float(
            persistent["timings_s"]["owner_gpu_collision_matcher_setup"]
        ),
        "first_family_endpoint": persistent_first,
        "first_family_matcher": float(
            persistent["runs"][0]["timings_s"]["matcher"]
        ),
    }
    return {
        "passed": True,
        "measured_three_position": {
            "persistent_artifact_free_seconds": measured_candidate_three,
            "fresh_artifact_free_seconds": measured_fresh_three,
            "reported_speedup": measured_fresh_three / measured_candidate_three,
        },
        "causal_order_audit": {
            "persistent_ran_first": report.get("timing_order", "").startswith(
                "persistent candidate first"
            ),
            "persistent_fixed_before_endpoints_seconds": persistent_fixed,
            "persistent_cold_components_seconds": cold_components,
            "persistent_first_endpoint_seconds": persistent_first,
            "persistent_later_endpoint_mean_seconds": persistent_warm_increment,
            "fresh_artifact_free_by_position_seconds": fresh_artifact_free,
            "conclusion": (
                "The 0.56x result is exact but not an unbiased throughput estimate: "
                "the first persistent process pays node page-cache, production import, "
                "and Warp/CUDA first-use costs before the fresh processes are launched."
            ),
        },
        "r2_derived_33_template_bounds": {
            "conservative_carry_all_observed_candidate_cold": {
                "break_even_templates": conservative_break_even,
                "fresh_33_seconds": conservative_fresh_33,
                "persistent_33_seconds": conservative_candidate_33,
                "speedup_33": conservative_fresh_33 / conservative_candidate_33,
            },
            "warm_node_two_nc_model": {
                "break_even_templates": warm_break_even,
                "fresh_33_seconds": conservative_fresh_33,
                "persistent_33_seconds": warm_candidate_33,
                "speedup_33": conservative_fresh_33 / warm_candidate_33,
            },
            "interpretation": (
                "R2 alone brackets 33-template speedup but samples only NC2 and NC16. "
                "The 12-NC balanced GPU gate is required for the promotable estimate."
            ),
        },
    }


def _page_prewarm(object_bundle: Path) -> dict[str, Any]:
    started = time.perf_counter()
    digest = hashlib.sha256()
    paths = [object_bundle]
    paths.extend(
        base.REPOSITORY
        / "assets"
        / "hand"
        / "sharpa"
        / "init_tmpl"
        / f"{family}.npy"
        for family in UNIQUE_FAMILIES
    )
    byte_count = 0
    for path in paths:
        raw = path.read_bytes()
        byte_count += len(raw)
        digest.update(len(raw).to_bytes(8, "little"))
        digest.update(raw)
    return {
        "seconds": time.perf_counter() - started,
        "files": len(paths),
        "bytes": byte_count,
        "sha256": digest.hexdigest(),
        "timing_policy": (
            "performed after the separately reported warmup and before both "
            "fresh/persistent brackets; excluded from steady timing"
        ),
    }


def _worker_command(
    *, mode: str, root: Path, families: Sequence[str], args: argparse.Namespace
) -> list[str]:
    return base._worker_command(
        mode=mode,
        output_root=root,
        families=families,
        args=args,
    )


def _launch(
    report: dict[str, Any], *, label: str, mode: str, root: Path,
    families: Sequence[str], args: argparse.Namespace
) -> dict[str, Any]:
    log = args.output_root / f"{label}.log"
    launch = base._launch_worker(
        _worker_command(mode=mode, root=root, families=families, args=args), log
    )
    launch["label"] = label
    launch["mode"] = mode
    launch["families"] = list(families)
    report["launches"].append(launch)
    base.require(launch["returncode"] == 0, f"{label} worker failed")
    child = base._read_report(root)
    base.require(child.get("status") == "worker_complete", f"{label} no-go")
    return child


def _project_33(
    *, persistent: dict[str, Any], left: dict[str, dict[str, Any]],
    right: dict[str, dict[str, Any]], warmup_seconds: float
) -> dict[str, Any]:
    nc_counts = _official_nc_counts()
    runs = persistent["runs"]
    by_family = {run["family"]: run for run in runs[:-1]}
    anchor_return = runs[-1]
    fresh_by_nc: dict[int, float] = {}
    warm_endpoint_by_nc: dict[int, float] = {}
    for nc, family in NC_REPRESENTATIVES:
        fresh_by_nc[nc] = mean(
            (base._artifact_free_seconds(left[family]), base._artifact_free_seconds(right[family]))
        )
        run = anchor_return if family == UNIQUE_FAMILIES[0] else by_family[family]
        warm_endpoint_by_nc[nc] = float(run["timings_s"]["family_endpoint"])

    candidate_fixed = base._artifact_free_seconds(persistent) - float(
        persistent["timings_s"]["family_endpoint_sum"]
    )
    first_use_penalty = max(
        0.0,
        float(runs[0]["timings_s"]["family_endpoint"])
        - float(anchor_return["timings_s"]["family_endpoint"]),
    )
    fresh_33 = sum(nc_counts[nc] * fresh_by_nc[nc] for nc in nc_counts)
    owner_endpoints_33 = sum(
        nc_counts[nc] * warm_endpoint_by_nc[nc] for nc in nc_counts
    )
    owner_33 = candidate_fixed + first_use_penalty + owner_endpoints_33
    fresh_avg = fresh_33 / 33
    owner_endpoint_avg = owner_endpoints_33 / 33
    break_even = _first_strict_break_even(
        fixed_seconds=candidate_fixed + first_use_penalty,
        fresh_per_template=fresh_avg,
        owner_per_template=owner_endpoint_avg,
    )
    cold_upper_owner_33 = warmup_seconds + owner_33
    return {
        "official_templates": 33,
        "official_nc_counts": {str(key): value for key, value in nc_counts.items()},
        "representative_fresh_artifact_free_seconds_by_nc": {
            str(key): value for key, value in fresh_by_nc.items()
        },
        "representative_owner_warm_endpoint_seconds_by_nc": {
            str(key): value for key, value in warm_endpoint_by_nc.items()
        },
        "candidate_one_process_fixed_seconds": candidate_fixed,
        "candidate_first_use_penalty_seconds": first_use_penalty,
        "steady": {
            "fresh_33_seconds": fresh_33,
            "persistent_33_seconds": owner_33,
            "speedup_33": fresh_33 / owner_33,
            "break_even_templates_at_official_nc_mix": break_even,
        },
        "explicit_warmup_upper_bound": {
            "warmup_seconds": warmup_seconds,
            "warmup_plus_persistent_33_seconds": cold_upper_owner_33,
            "single_epoch_speedup_33": fresh_33 / cold_upper_owner_33,
            "ten_epoch_speedup_33": (10 * fresh_33) / (warmup_seconds + 10 * owner_33),
        },
        "scope": (
            "One real B10 object block and one representative family for every "
            "official NC. Same-NC family-to-family variance is not inferred away."
        ),
    }


def _run_static(args: argparse.Namespace) -> int:
    output_root = base._validate_new_output(args.output_root, leaf_only=True)
    template_before = _template_snapshot()
    r2_path = args.r2_report.resolve()
    base.require(r2_path.is_file(), f"r2 report missing: {r2_path}")
    r2 = json.loads(r2_path.read_bytes())
    report = {
        "kind": "dexonomy_init_persistent_owner_steady_static",
        "status": "running",
        "catalog": _validate_catalog(),
        "r2_report": {"path": str(r2_path), "sha256": _sha256_file(r2_path)},
        "r2_audit": _audit_r2(r2),
        "launcher_audit": _launcher_audit(),
        "future_gpu_timing_order": [
            "reported anchor warmup",
            "explicit page prewarm, reported and excluded",
            "fresh forward bracket over 12 official NC representatives",
            "persistent 12 representatives plus anchor return",
            "fresh reverse bracket over the same 12 representatives",
        ],
        "artifact_policy": (
            "No matcher bundles: ordered path, byte count, and SHA-256 for every "
            "raw matcher/filter/payload NPY record. Hashing is outside endpoint timing."
        ),
        "estimated_gpu_wall_minutes": {"lower": 6, "upper": 12},
        "template_snapshot_before": template_before,
    }
    report["template_snapshot_after"] = _template_snapshot()
    report["gates"] = {
        "catalog_valid": bool(report["catalog"]["passed"]),
        "r2_audit_valid": bool(report["r2_audit"]["passed"]),
        "launcher_fail_closed": bool(report["launcher_audit"]["passed"]),
        "original_33_templates_immutable": (
            report["template_snapshot_before"] == report["template_snapshot_after"]
            and report["template_snapshot_after"]["count"] == 33
        ),
    }
    report["status"] = (
        "static_ready_for_balanced_gpu_gate"
        if all(report["gates"].values())
        else "no_go_static"
    )
    output_root.mkdir(parents=True, exist_ok=False)
    base._write_json_create(output_root / "report.json", report)
    return 0 if report["status"] == "static_ready_for_balanced_gpu_gate" else 2


def _run_driver(args: argparse.Namespace) -> int:
    args.output_root = base._validate_new_output(args.output_root, leaf_only=True)
    args.object_bundle = base._validate_existing_object_bundle(args.object_bundle)
    args.artifact_mode = "digests"
    args.sequence_contract = "catalog"
    args.output_root.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    template_before = _template_snapshot()
    bundle_sha_before = _sha256_file(args.object_bundle)
    report: dict[str, Any] = {
        "kind": "dexonomy_init_persistent_owner_balanced_steady_gate",
        "status": "running",
        "catalog": _validate_catalog(),
        "launches": [],
        "timing_order": (
            "warmup; fresh forward; persistent catalog+anchor return; fresh reverse"
        ),
        "timing_contract": (
            "Worker import/context/packed-read/production-import/setup/endpoint are "
            "included. Audit SHA-256 and driver scheduling are excluded from the "
            "scientific speedup but driver wall is reported."
        ),
        "object_bundle": {
            "path": str(args.object_bundle),
            "sha256_before": bundle_sha_before,
        },
    }
    try:
        warmup = _launch(
            report,
            label="00_warmup_anchor",
            mode="singleton",
            root=args.output_root / "warmup" / UNIQUE_FAMILIES[0],
            families=(UNIQUE_FAMILIES[0],),
            args=args,
        )
        report["page_prewarm"] = _page_prewarm(args.object_bundle)

        left: dict[str, dict[str, Any]] = {}
        for index, family in enumerate(UNIQUE_FAMILIES):
            left[family] = _launch(
                report,
                label=f"left_{index:02d}_{family}",
                mode="singleton",
                root=args.output_root / "fresh_left" / f"{index:02d}_{family}",
                families=(family,),
                args=args,
            )

        persistent = _launch(
            report,
            label="persistent_catalog",
            mode="persistent",
            root=args.output_root / "persistent",
            families=CATALOG_SEQUENCE,
            args=args,
        )

        right: dict[str, dict[str, Any]] = {}
        for reverse_index, family in enumerate(reversed(UNIQUE_FAMILIES)):
            index = len(UNIQUE_FAMILIES) - 1 - reverse_index
            right[family] = _launch(
                report,
                label=f"right_{index:02d}_{family}",
                mode="singleton",
                root=args.output_root / "fresh_right" / f"{index:02d}_{family}",
                families=(family,),
                args=args,
            )

        persistent_runs = persistent["runs"]
        by_family = {run["family"]: run for run in persistent_runs[:-1]}
        exact_by_family: dict[str, Any] = {}
        for family in UNIQUE_FAMILIES:
            candidate = by_family[family]
            exact_by_family[family] = {
                "left_vs_persistent": base._position_compare(left[family]["runs"][0], candidate),
                "right_vs_persistent": base._position_compare(right[family]["runs"][0], candidate),
                "left_vs_right": base._position_compare(left[family]["runs"][0], right[family]["runs"][0]),
            }
        anchor_return = {
            "persistent_first_vs_return": base._position_compare(
                persistent_runs[0], persistent_runs[-1]
            ),
            "left_vs_persistent_return": base._position_compare(
                left[UNIQUE_FAMILIES[0]]["runs"][0], persistent_runs[-1]
            ),
            "right_vs_persistent_return": base._position_compare(
                right[UNIQUE_FAMILIES[0]]["runs"][0], persistent_runs[-1]
            ),
        }

        left_total = sum(
            base._artifact_free_seconds(left[family]) for family in CATALOG_SEQUENCE
        )
        right_total = sum(
            base._artifact_free_seconds(right[family]) for family in CATALOG_SEQUENCE
        )
        fresh_bracket_mean = mean((left_total, right_total))
        candidate_seconds = base._artifact_free_seconds(persistent)
        conservative_speedup = min(left_total, right_total) / candidate_seconds
        aggregate_spread = abs(left_total - right_total) / fresh_bracket_mean
        warmup_seconds = base._artifact_free_seconds(warmup)
        projection = _project_33(
            persistent=persistent,
            left=left,
            right=right,
            warmup_seconds=warmup_seconds,
        )

        exact_pass = all(
            comparison["passed"]
            for family in exact_by_family.values()
            for comparison in family.values()
        ) and all(value["passed"] for value in anchor_return.values())
        template_after = _template_snapshot()
        bundle_sha_after = _sha256_file(args.object_bundle)
        report.update(
            {
                "warmup_worker": warmup,
                "fresh_left": left,
                "persistent_worker": persistent,
                "fresh_right": right,
                "exact": {
                    "by_family": exact_by_family,
                    "anchor_return": anchor_return,
                    "comparison_contract": (
                        "ordered path + byte count + SHA-256 of every raw NPY record"
                    ),
                },
                "timing": {
                    "warmup_artifact_free_seconds_excluded": warmup_seconds,
                    "fresh_forward_seconds": left_total,
                    "fresh_reverse_seconds": right_total,
                    "fresh_bracket_mean_seconds": fresh_bracket_mean,
                    "persistent_seconds": candidate_seconds,
                    "mean_speedup": fresh_bracket_mean / candidate_seconds,
                    "conservative_bracket_speedup": conservative_speedup,
                    "fresh_aggregate_bracket_spread_fraction": aggregate_spread,
                },
                "projection": projection,
                "template_snapshot_after": template_after,
            }
        )
        report["object_bundle"]["sha256_after"] = bundle_sha_after
        report["gates"] = {
            "all_launches_succeeded": all(
                launch["returncode"] == 0 for launch in report["launches"]
            ),
            "all_nc_raw_record_signatures_exact": exact_pass,
            "persistent_memory_bounded": all(persistent["gates"].values()),
            "fresh_bracket_stable": aggregate_spread <= args.max_bracket_spread,
            "conservative_positive_gain": conservative_speedup >= args.minimum_speedup,
            "object_bundle_immutable": bundle_sha_before == bundle_sha_after,
            "original_33_templates_immutable": (
                template_before == template_after and template_after["count"] == 33
            ),
        }
        report["status"] = (
            "go_exact_balanced_positive_gain"
            if all(report["gates"].values())
            else "no_go_balanced_gate"
        )
    except Exception as error:
        report["status"] = "error"
        report["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
    report["driver_wall_seconds"] = time.perf_counter() - started
    base._write_json_create(args.output_root / "report.json", report)
    return 0 if report["status"] == "go_exact_balanced_positive_gain" else 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    static = commands.add_parser("static")
    static.add_argument("--output-root", required=True, type=Path)
    static.add_argument("--r2-report", default=R2_REPORT, type=Path)

    driver = commands.add_parser("driver")
    driver.add_argument("--output-root", required=True, type=Path)
    driver.add_argument("--object-bundle", required=True, type=Path)
    driver.add_argument("--object-logical-path", default=base.DEFAULT_OBJECT_LOGICAL_PATH)
    driver.add_argument("--workers", type=int, default=8)
    driver.add_argument("--seed", type=int, default=12)
    driver.add_argument("--epoch", type=int, default=0)
    driver.add_argument("--expected-gpu-uuid", default=DEFAULT_GPU_UUID)
    driver.add_argument("--max-owner-cache-bytes", type=int, default=12 * base.GIB)
    driver.add_argument("--max-return-growth-bytes", type=int, default=1 * base.GIB)
    driver.add_argument("--max-peak-reserved-bytes", type=int, default=64 * base.GIB)
    driver.add_argument("--max-qp-shapes", type=int, default=2)
    driver.add_argument("--minimum-speedup", type=float, default=1.05)
    driver.add_argument("--max-bracket-spread", type=float, default=0.25)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.command == "static":
        return _run_static(args)
    base.require(args.workers == 8, "steady gate is pinned to eight worker threads")
    base.require(args.minimum_speedup > 1.0, "minimum speedup must exceed one")
    base.require(0.0 < args.max_bracket_spread <= 0.5, "bad bracket spread")
    return _run_driver(args)


if __name__ == "__main__":
    raise SystemExit(main())
