#!/usr/bin/env python3
"""Sequential one-GPU suite for all official Sharpa NC values.

The suite launches twelve isolated per-template gate processes, never in
parallel, inside one existing Slurm child step.  Process isolation releases
each NC's CUDA graph/private pool before the next NC while preserving a single
GPU-step scheduling boundary.  It deliberately times all twelve NC values;
the minimum/mode/median/maximum subset remains tagged for compact reporting,
but default integration is conservatively gated on all official NC values.
"""

from __future__ import annotations

import argparse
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

import numpy as np
import torch


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from tools.accel_lab.init_exact_lab import (
    ALLOWED_OUTPUT_ROOT,
    StageBook,
    _base_cfg,
    _import_production,
    _load_object_cache,
    _write_json_create,
)
from tools.accel_lab.init_filter_qp_segment_graph_gate import (
    DEFAULT_GPU_UUID,
    _sha256_file,
)


SELECTED = (
    (2, "9_Palmar_Pinch", "minimum"),
    (3, "8_Prismatic_2_Finger", "intermediate"),
    (4, "7_Prismatic_3_Finger", "highest_frequency"),
    (5, "6_Prismatic_4_Finger", "intermediate"),
    (6, "21_Tripod_Variation", "unique"),
    (7, "12_Precision_Disk", "median"),
    (10, "11_Power_Sphere", "intermediate"),
    (11, "4_Adducted_Thumb", "intermediate"),
    (12, "17_Index_Finger_Extension", "intermediate"),
    (13, "5_Light_Tool", "intermediate"),
    (15, "2_Small_Diameter", "intermediate"),
    (16, "1_Large_Diameter", "maximum"),
)
PERFORMANCE_REPRESENTATIVE_NC = (2, 4, 7, 16)
GATE = REPOSITORY / "tools" / "accel_lab" / "init_filter_qp_segment_graph_gate.py"


class SuiteError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SuiteError(message)


def _validate_output(path: Path) -> Path:
    require(not path.exists() and not path.is_symlink(), f"refusing to overwrite {path}")
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ALLOWED_OUTPUT_ROOT)
    except ValueError as exc:
        raise SuiteError(f"output must stay below {ALLOWED_OUTPUT_ROOT}") from exc
    require(len(relative.parts) == 1, "suite output must be one direct lab directory")
    require(
        relative.name.startswith("init_filter_qp_segment_graph_multinc_suite"),
        "suite output name has the wrong prefix",
    )
    return resolved


def _distribution() -> dict[str, object]:
    template_root = REPOSITORY / "assets" / "hand" / "sharpa" / "init_tmpl"
    by_nc: dict[int, list[str]] = defaultdict(list)
    protected = {}
    for path in sorted(
        template_root.glob("*.npy"), key=lambda item: int(item.stem.split("_", 1)[0])
    ):
        payload = np.load(path, allow_pickle=True).item()
        contacts = np.asarray(payload["hand_cpn_w"])
        nc = int(contacts.shape[0])
        require(contacts.shape == (nc, 6), f"invalid contacts in {path.name}")
        require(contacts.dtype == np.float32, f"non-FP32 contacts in {path.name}")
        require(len(payload["hand_cbody"]) == nc, f"contact/body mismatch in {path.name}")
        require(payload["tmpl_name"] == path.stem, f"template-name mismatch in {path.name}")
        by_nc[nc].append(path.stem)
        protected[str(path)] = _sha256_file(path)
    values = [nc for nc, names in by_nc.items() for _ in names]
    require(len(values) == 33, f"expected 33 official templates, found {len(values)}")
    selected = {family: (nc, role) for nc, family, role in SELECTED}
    for family, (nc, _) in selected.items():
        require(family in by_nc[nc], f"selected template {family} is not NC{nc}")
    mode = max(sorted(by_nc), key=lambda nc: len(by_nc[nc]))
    roles = {role: nc for nc, _, role in SELECTED}
    checks = {
        "official_template_count_33": len(values) == 33,
        "minimum_covered": roles.get("minimum") == min(values),
        "mode_covered": roles.get("highest_frequency") == mode,
        "median_covered": roles.get("median") == int(statistics.median(values)),
        "maximum_covered": roles.get("maximum") == max(values),
        "one_template_per_distinct_nc": (
            len(SELECTED) == len(by_nc)
            and {nc for nc, _, _ in SELECTED} == set(by_nc)
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "template_count": len(values),
        "distinct_nc_count": len(by_nc),
        "minimum": min(values),
        "median": statistics.median(values),
        "maximum": max(values),
        "mode": mode,
        "mean": statistics.mean(values),
        "by_nc": {
            str(nc): {"count": len(names), "templates": names}
            for nc, names in sorted(by_nc.items())
        },
        "selected": [
            {
                "contacts": nc,
                "family": family,
                "role": role,
                "performance_representative": nc in PERFORMANCE_REPRESENTATIVE_NC,
            }
            for nc, family, role in SELECTED
        ],
        "performance_representative_nc": list(PERFORMANCE_REPRESENTATIVE_NC),
        "template_sha256": protected,
    }


def _child_output(suite_root: Path, contacts: int, family: str) -> Path:
    return ALLOWED_OUTPUT_ROOT / (
        f"{suite_root.name}__nc{contacts:02d}_{family}"
    )


def _median_seconds(blocks: list[dict[str, Any]], field: str) -> float:
    values = []
    for block in blocks:
        values.extend(float(value) for value in block[field])
    return float(statistics.median(values))


def _summarize_child(path: Path, returncode: int) -> dict[str, object]:
    report_path = path / "report.json"
    if not report_path.is_file():
        return {
            "returncode": returncode,
            "report_present": False,
            "status": "missing_report",
            "default_eligible": False,
        }
    raw = report_path.read_bytes()
    report = json.loads(raw)
    gates = report.get("gates", {})
    timings = report.get("timings", {})
    filter_blocks = timings.get("filter_blocks", [])
    qp = timings.get("qp_only", {})
    qp_blocks = qp.get("blocks", [])
    strict_names = (
        "exact",
        "dynamic_cache_a_b_a_exact",
        "timing_payload_exact",
        "shape_and_graph",
        "memory",
        "invariants",
    )
    strict_exact = all(bool(gates.get(name, {}).get("passed")) for name in strict_names)
    filter_speedup = float(timings.get("filter_median_bracket_speedup", 0.0))
    qp_speedup = float(qp.get("median_bracket_speedup", 0.0))
    child_status = report.get("status")
    process_and_status_ok = (
        returncode == 0 and child_status == "go_exact_positive_gain"
    )
    default_eligible = (
        process_and_status_ok
        and strict_exact
        and filter_speedup > 1.0
        and qp_speedup > 1.0
    )
    memory = gates.get("memory", {})
    shape = gates.get("shape_and_graph", {})
    return {
        "returncode": returncode,
        "report_present": True,
        "report_path": str(report_path),
        "report_sha256": hashlib.sha256(raw).hexdigest(),
        "status": child_status,
        "process_and_status_ok": process_and_status_ok,
        "family": report.get("family"),
        "contacts": report.get("contacts"),
        "qp_call_shapes": shape.get("expected_shape_keys"),
        "graph_capture_count": shape.get("graph_capture_count"),
        "strict_exact_and_memory_passed": strict_exact,
        "filter_median_speedup": filter_speedup,
        "qp_only_median_speedup": qp_speedup,
        "reference_filter_median_seconds": _median_seconds(
            filter_blocks, "reference_seconds"
        )
        if filter_blocks
        else None,
        "candidate_filter_median_seconds": _median_seconds(
            filter_blocks, "candidate_seconds"
        )
        if filter_blocks
        else None,
        "reference_qp_only_median_seconds": _median_seconds(
            qp_blocks, "reference_seconds"
        )
        if qp_blocks
        else None,
        "candidate_qp_only_median_seconds": _median_seconds(
            qp_blocks, "candidate_seconds"
        )
        if qp_blocks
        else None,
        "reference_peak_allocated_bytes": memory.get(
            "reference_peak_allocated_bytes"
        ),
        "candidate_cold_peak_allocated_bytes": memory.get(
            "candidate_cold_peak_allocated_bytes"
        ),
        "candidate_memory_overhead_bytes": memory.get("candidate_overhead_bytes"),
        "default_eligible": default_eligible,
    }


def _run(args: argparse.Namespace) -> int:
    output_root = _validate_output(args.output_root)
    distribution = _distribution()
    child_roots = [
        _child_output(output_root, contacts, family)
        for contacts, family, _ in SELECTED
    ]
    for child in child_roots:
        require(not child.exists() and not child.is_symlink(), f"child output exists: {child}")
    output_root.mkdir(parents=True, exist_ok=False)
    environment = {
        "pid": os.getpid(),
        "python": sys.version,
        "argv": dict(vars(args)),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    # Convert Path before serializing the create-only environment record.
    environment["argv"]["output_root"] = str(args.output_root)
    _write_json_create(output_root / "environment.json", environment)
    report: dict[str, Any] = {
        "kind": "dexonomy_init_filter_qp_segment_graph_multinc_suite",
        "status": "running",
        "gpu_steps": 0 if args.static_only else 1,
        "parallel_gpu_children": 0,
        "distribution": distribution,
        "selected": [],
        "started_at_unix": time.time(),
    }
    try:
        require(bool(distribution["passed"]), "official NC distribution audit failed")
        if args.static_only:
            report["status"] = "static_ready_for_one_sequential_gpu_step"
            report["planned_children"] = [str(path) for path in child_roots]
            return 0
        require(os.environ.get("SLURM_JOB_ID") == "62495", "suite is pinned to job62495")
        require(bool(os.environ.get("SLURM_STEP_ID")), "suite requires a Slurm child step")
        require(
            os.environ.get("CUDA_VISIBLE_DEVICES") == "0",
            "suite requires exactly one logical GPU 0",
        )
        shared_cache_path = output_root / "shared_real_b10_object_block.pt"
        require(not shared_cache_path.exists(), "shared object cache already exists")
        shared_started = time.perf_counter()
        cfg = _base_cfg(
            scenes=10,
            workers=args.workers,
            seed=args.seed,
            output_root=output_root,
        )
        prod = _import_production()
        cache_book = StageBook()
        blocks, fingerprints = _load_object_cache(cfg, prod, cache_book)
        require(len(blocks) == 1, "shared cache requires exactly one real B10 block")
        require(len(blocks[0]["scene_path"]) == 10, "shared object block is not B10")
        shared_payload = {
            "kind": "dexonomy_real_b10_object_block_cache",
            "block": blocks[0],
            "fingerprint": fingerprints[0],
            "seed": args.seed,
            "scenes": 10,
        }
        torch.save(shared_payload, shared_cache_path)
        shared_sha256 = _sha256_file(shared_cache_path)
        report["shared_object_cache"] = {
            "path": str(shared_cache_path),
            "sha256": shared_sha256,
            "fingerprint": fingerprints[0],
            "elapsed_seconds": time.perf_counter() - shared_started,
            "stages": cache_book.summary(),
            "shared_by_child_count": len(SELECTED),
        }
        del shared_payload, blocks, prod
        for (contacts, family, role), child_root in zip(SELECTED, child_roots):
            command = [
                sys.executable,
                str(GATE),
                "--output-root",
                str(child_root),
                "--family",
                family,
                "--workers",
                str(args.workers),
                "--seed",
                str(args.seed),
                "--expected-gpu-uuid",
                args.expected_gpu_uuid,
                "--object-block-cache",
                str(shared_cache_path),
            ]
            started = time.perf_counter()
            completed = subprocess.run(command, cwd=REPOSITORY, check=False)
            summary = _summarize_child(child_root, completed.returncode)
            summary.update(
                {
                    "expected_contacts": contacts,
                    "role": role,
                    "elapsed_seconds": time.perf_counter() - started,
                }
            )
            report["selected"].append(summary)
        eligible = [bool(item["default_eligible"]) for item in report["selected"]]
        report["shared_object_cache"]["immutable_after_children"] = (
            _sha256_file(shared_cache_path) == shared_sha256
        )
        require(
            bool(report["shared_object_cache"]["immutable_after_children"]),
            "shared object cache changed during child gates",
        )
        report["all_official_nc_default_eligible"] = all(eligible)
        report["default_integration_recommendation"] = (
            "go_all_official_nc_with_fail_closed_shape_cache"
            if all(eligible)
            else "no_go_default"
        )
        report["status"] = (
            "all_official_nc_go" if all(eligible) else "all_official_nc_no_go"
        )
        return 0 if all(eligible) else 3
    except BaseException as exc:
        report["status"] = "error"
        report["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        raise
    finally:
        report["finished_at_unix"] = time.time()
        _write_json_create(output_root / "report.json", report)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--expected-gpu-uuid", default=DEFAULT_GPU_UUID)
    return parser


def main() -> int:
    args = _parser().parse_args()
    args.output_root = args.output_root.resolve()
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
