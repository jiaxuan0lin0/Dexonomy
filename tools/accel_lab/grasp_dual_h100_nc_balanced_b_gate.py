#!/usr/bin/env python3
"""B-only dual-H100 p15 NC-pair LPT gate for the official 330 mix."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from tools.accel_lab import grasp_dual_h100_node_gate as base  # noqa: E402
from tools.accel_lab import grasp_dual_h100_template_lpt_b_gate as p8  # noqa: E402
from tools.accel_lab import grasp_worker_saturation_aba as authority  # noqa: E402


WORKERS_PER_GPU = 15
GPU_IDS = (0, 1)
EXPECTED_INPUTS = 330
EXPECTED_QP_CALLS = 33_000
EXPECTED_OUTPUTS = 101
EXPECTED_BATCH2_LOGICAL = 328
EXPECTED_BATCH2_PAIRS = 16_400
SPLIT_NC = 6
LABEL = "b_nc_pair_lpt_p15"
SAFE_OUTPUT_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_dual_h100_nc_balanced_b"
)
RUNTIME_LAUNCHER = (
    REPOSITORY / "tools/accel_lab/run_grasp_dual_h100_nc_balanced_b_gate.sh"
)


class GateError(RuntimeError):
    pass


def nc_record_weight(nc: int) -> int:
    return 6 * int(nc) + (7 * int(nc) + 1)


@dataclass(frozen=True)
class NcAssignmentPlan:
    lane_chunks: tuple[tuple[tuple[int, ...], ...], ...]
    report: Mapping[str, Any]


def _balanced_family_partition(
    groups: Mapping[int, tuple[int, ...]], split_nc: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Exact 160/160 NC-family partition minimizing integer NC cost skew."""

    families = tuple(sorted(nc for nc in groups if nc != split_nc))
    total_weight = sum(len(groups[nc]) * nc_record_weight(nc) for nc in families)
    candidates = []
    for mask in range(1 << len(families)):
        lane0 = tuple(
            families[index]
            for index in range(len(families))
            if mask & (1 << index)
        )
        if sum(len(groups[nc]) for nc in lane0) != 160:
            continue
        weight0 = sum(len(groups[nc]) * nc_record_weight(nc) for nc in lane0)
        candidates.append((abs(total_weight - 2 * weight0), lane0))
    if not candidates:
        raise GateError("NC families have no exact 160/160 partition")
    lane0 = min(candidates)[1]
    lane1 = tuple(nc for nc in families if nc not in set(lane0))
    return lane0, lane1


def build_assignment_plan(
    inventory: base.SceneInventory | None = None,
) -> NcAssignmentPlan:
    inventory = inventory or base.load_real_inventory()
    groups_mutable: dict[int, list[int]] = defaultdict(list)
    for position, path in enumerate(inventory.relative_paths):
        groups_mutable[int(inventory.nc_by_path[path])].append(position)
    groups = {nc: tuple(values) for nc, values in sorted(groups_mutable.items())}
    if {nc: len(values) for nc, values in groups.items()} != base.OFFICIAL_NC_MIX:
        raise GateError("runtime scene is not the frozen official NC mix")
    if len(groups[SPLIT_NC]) != 10:
        raise GateError("the unique ten-record NC=6 family is required for 5+5")
    card_families = _balanced_family_partition(groups, SPLIT_NC)
    split_halves = (groups[SPLIT_NC][0::2], groups[SPLIT_NC][1::2])

    lane_chunks = []
    lane_reports = []
    all_positions: list[int] = []
    for lane, family_ncs in enumerate(card_families):
        pair_atoms = []
        singleton = None
        for nc in family_ncs + (SPLIT_NC,):
            positions = groups[nc] if nc != SPLIT_NC else split_halves[lane]
            for offset in range(0, len(positions) - 1, 2):
                pair_atoms.append(
                    (2 * nc_record_weight(nc), nc, positions[offset : offset + 2])
                )
            if len(positions) % 2:
                if singleton is not None:
                    raise GateError("each card must have exactly one NC singleton")
                singleton = (nc_record_weight(nc), nc, positions[-1])
        if singleton is None:
            raise GateError("NC=6 half did not leave one singleton")

        pair_capacities = (6,) * 7 + (5,) * 8
        chunks: list[list[tuple[int, int, tuple[int, ...]]]] = [
            [] for _ in pair_capacities
        ]
        weights = [0] * WORKERS_PER_GPU
        for atom in sorted(pair_atoms, key=lambda item: (-item[0], item[1], item[2])):
            candidates = [
                index
                for index, capacity in enumerate(pair_capacities)
                if len(chunks[index]) < capacity
            ]
            worker = min(
                candidates, key=lambda index: (weights[index], len(chunks[index]), index)
            )
            chunks[worker].append(atom)
            weights[worker] += atom[0]
        odd_worker = min(range(7, 15), key=lambda index: (weights[index], index))
        weights[odd_worker] += singleton[0]

        position_chunks = []
        chunk_reports = []
        for worker, atoms in enumerate(chunks):
            positions = tuple(position for atom in atoms for position in atom[2])
            if worker == odd_worker:
                positions += (singleton[2],)
            position_chunks.append(positions)
            all_positions.extend(positions)
            nc_mix = Counter(
                int(inventory.nc_by_path[inventory.relative_paths[position]])
                for position in positions
            )
            odd_counts = {nc: count for nc, count in nc_mix.items() if count % 2}
            chunk_reports.append(
                {
                    "worker": worker,
                    "record_count": len(positions),
                    "nc_mix": dict(sorted(nc_mix.items())),
                    "odd_nc_counts": odd_counts,
                    "nc_weight": weights[worker],
                    "pairable_logical_inputs": sum(
                        count - count % 2 for count in nc_mix.values()
                    ),
                }
            )
        lane_chunks.append(tuple(position_chunks))
        lane_positions = tuple(position for chunk in position_chunks for position in chunk)
        lane_nc_mix = Counter(
            int(inventory.nc_by_path[inventory.relative_paths[position]])
            for position in lane_positions
        )
        lane_reports.append(
            {
                "lane": lane,
                "whole_nc_families": list(family_ncs),
                "split_nc": SPLIT_NC,
                "record_count": len(lane_positions),
                "nc_mix": dict(sorted(lane_nc_mix.items())),
                "nc_weight": sum(weights),
                "chunk_size_histogram": dict(
                    sorted(Counter(map(len, position_chunks)).items())
                ),
                "pairable_logical_inputs": sum(
                    item["pairable_logical_inputs"] for item in chunk_reports
                ),
                "worker_weight_min": min(weights),
                "worker_weight_max": max(weights),
                "chunks": chunk_reports,
            }
        )

    pairable = sum(lane["pairable_logical_inputs"] for lane in lane_reports)
    family_sets = tuple(set(values) for values in card_families)
    checks = {
        "official_330_mix": sum(map(len, groups.values())) == EXPECTED_INPUTS,
        "whole_nc_families_disjoint": family_sets[0].isdisjoint(family_sets[1]),
        "all_non_split_families_owned_once": family_sets[0] | family_sets[1]
        == set(groups).difference({SPLIT_NC}),
        "nc6_exact_5_plus_5": all(len(values) == 5 for values in split_halves),
        "canonical_union_330": sorted(all_positions) == list(range(EXPECTED_INPUTS)),
        "no_duplicates": len(all_positions) == len(set(all_positions)),
        "165_per_card": all(lane["record_count"] == 165 for lane in lane_reports),
        "15_chunks_per_card": all(len(chunks) == 15 for chunks in lane_chunks),
        "chunk_sizes_7x10_7x12_1x11": all(
            Counter(map(len, chunks)) == Counter({10: 7, 12: 7, 11: 1})
            for chunks in lane_chunks
        ),
        "one_unpaired_per_card": all(
            lane["pairable_logical_inputs"] == 164 for lane in lane_reports
        ),
        "global_batch2_logical_328": pairable == EXPECTED_BATCH2_LOGICAL,
    }
    report = {
        "algorithm": (
            "keep every NC family whole except canonical NC=6 stride 5+5; "
            "choose the exact 160/160 whole-family partition minimizing NC-cost "
            "skew; form same-NC record pairs, then capacity-LPT pair atoms into "
            "seven 6-pair and eight 5-pair workers/card; append the sole NC=6 "
            "singleton to the lightest 5-pair worker"
        ),
        "weight_formula": "per_record = variables(6*NC) + constraints(7*NC+1)",
        "split_nc": SPLIT_NC,
        "lanes": lane_reports,
        "predicted_batch2_logical_input_count": pairable,
        "checks": checks,
        "passed": all(checks.values()),
    }
    return NcAssignmentPlan(tuple(lane_chunks), report)


def _nc_lpt_assignment_iterator(
    scene_units: Iterable[Any],
    *,
    cfg_dict: dict[str, Any],
    gpu_ids: Iterable[int],
    process_per_gpu: int,
    **_ignored: Any,
):
    from dexonomy.op.gen_grasp_admm import SceneTaskChunk

    units = list(scene_units)
    gpu_ids = tuple(int(value) for value in gpu_ids)
    if len(units) != 1 or len(units[0].input_sources) != EXPECTED_INPUTS:
        raise GateError("gate requires exactly the frozen official 330-input scene")
    if gpu_ids != GPU_IDS or int(process_per_gpu) != WORKERS_PER_GPU:
        raise GateError("gate requires logical GPUs 0,1 at p15/card")
    inventory = base.load_real_inventory()
    sources = tuple(units[0].input_sources)
    if tuple(source.logical_path for source in sources) != inventory.relative_paths:
        raise GateError("runtime packed source order differs from the static plan")
    plan = build_assignment_plan(inventory)
    window = []
    for lane, gpu_id in enumerate(gpu_ids):
        chunks = []
        for worker, positions in enumerate(plan.lane_chunks[lane]):
            params = tuple((sources[position], cfg_dict, gpu_id) for position in positions)
            chunks.append(
                SceneTaskChunk(units[0].scene_key, lane * WORKERS_PER_GPU + worker, params)
            )
        window.append(tuple(chunks))
    yield tuple(window)


@contextmanager
def _base_p15_nc_override():
    previous_workers = base.WORKERS_PER_GPU
    previous_iterator = base._exact_assignment_iterator
    base.WORKERS_PER_GPU = WORKERS_PER_GPU
    base._exact_assignment_iterator = _nc_lpt_assignment_iterator
    try:
        yield
    finally:
        base.WORKERS_PER_GPU = previous_workers
        base._exact_assignment_iterator = previous_iterator


def static_report() -> dict[str, Any]:
    assignment = build_assignment_plan()
    reference = p8.r1_reference_audit()
    source = authority._directory_snapshot(REPOSITORY / "dexonomy", "*.py")
    templates = authority._directory_snapshot(
        REPOSITORY / "assets/hand/sharpa/init_tmpl", "*.npy"
    )
    frozen = source.get("sha256") == p8.R1_SOURCE_SHA256 and templates.get(
        "sha256"
    ) == p8.R1_TEMPLATE_SHA256 and templates.get("file_count") == 33
    return {
        "schema": "dexonomy-dual-h100-nc-balanced-b-p15-static-v1",
        "scope": "CPU/static official-mix B-only lab gate",
        "assignment": assignment.report,
        "r1_reference": reference,
        "frozen_production_passed": frozen,
        "runtime": {
            "job_id": base.EXPECTED_JOB_ID,
            "node": "crane5",
            "gpus": 2,
            "cpus": 60,
            "workers_per_gpu": WORKERS_PER_GPU,
            "cpus_per_gpu_lane": 30,
            "safe_forkserver": True,
            "mode": LABEL,
        },
        "passed": assignment.report["passed"] and reference["passed"] and frozen,
    }


def validate_fresh_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    allowed = SAFE_OUTPUT_PARENT.resolve()
    if resolved == allowed or allowed not in resolved.parents:
        raise GateError(f"artifact root must be a fresh child of {allowed}")
    if resolved.exists() or resolved.is_symlink():
        raise GateError(f"refusing existing artifact root: {resolved}")
    return resolved


def run(args: argparse.Namespace) -> int:
    artifact_root = validate_fresh_root(args.artifact_root)
    expected_uuids = base._split_csv(args.expected_gpu_uuids)
    environment = base._runtime_environment_gate(args.expected_job_id, expected_uuids)
    cuda_probe = base._cuda_client_probe(expected_uuids)
    static = static_report()
    if not static["passed"]:
        raise GateError("static assignment/reference gate failed")
    artifact_root.mkdir(parents=True, exist_ok=False)
    base._write_json_fresh(artifact_root / "static_gate.json", static)
    inventory = base.load_real_inventory()
    cpus = tuple(environment["allocated_cpu_ids"])
    cpu_sets = base.partition_cpu_sibling_groups(cpus, base._system_cpu_topology(cpus))

    template_root = REPOSITORY / "assets/hand/sharpa/init_tmpl"
    source_root = REPOSITORY / "dexonomy"
    template_before = authority._directory_snapshot(template_root, "*.npy")
    source_before = authority._directory_snapshot(source_root, "*.py")
    r1_before = authority._directory_snapshot(p8.R1_REFERENCE_ROOT, "*.npy")
    p40_before = authority._directory_snapshot(base.STRICT_REFERENCE_ROOT, "*.npy")
    r1_report_hash = p8._sha256_file(p8.R1_REPORT)
    r1_run_hash = p8._sha256_file(p8.R1_RUN)

    with _base_p15_nc_override():
        cfg, cfg_dict, output_root, profile_gate = base._make_mode_config(
            LABEL, artifact_root, GPU_IDS
        )
        mp.set_forkserver_preload([base.PRELOAD_MODULE])
        candidate = base._run_mode(
            label=LABEL,
            gpu_ids=GPU_IDS,
            expected_uuids=expected_uuids,
            cpu_sets=cpu_sets,
            cfg=cfg,
            cfg_dict=cfg_dict,
            output_root=output_root,
            expected_paths=inventory.logical_paths,
            forkserver_context=mp.get_context("forkserver"),
            expected_namespace=base._namespace_snapshot(),
            startup_timeout_seconds=float(args.startup_timeout),
        )

    r1_exact = base._compact_scientific_comparison(
        authority._compare_scientific_outputs(p8.R1_REFERENCE_ROOT, output_root)
    )
    p40_exact = base._compact_scientific_comparison(
        authority._compare_scientific_outputs(base.STRICT_REFERENCE_ROOT, output_root)
    )
    template_after = authority._directory_snapshot(template_root, "*.npy")
    source_after = authority._directory_snapshot(source_root, "*.py")
    r1_after = authority._directory_snapshot(p8.R1_REFERENCE_ROOT, "*.npy")
    p40_after = authority._directory_snapshot(base.STRICT_REFERENCE_ROOT, "*.npy")
    counts = candidate.get("runtime_metrics", {}).get("counts", {})
    checks = {
        "runtime_passed": candidate.get("passed") is True,
        "330_33000_101": candidate.get("result_count") == EXPECTED_INPUTS
        and counts.get("input_wall_logical_count") == EXPECTED_INPUTS
        and counts.get("qp_call_count") == EXPECTED_QP_CALLS
        and counts.get("successful_grasp_count") == EXPECTED_OUTPUTS,
        "batch2_logical_328": counts.get("qp_batch2_logical_input_count")
        == EXPECTED_BATCH2_LOGICAL,
        "batch2_pairs_16400": counts.get("qp_batch2_pair_count")
        == EXPECTED_BATCH2_PAIRS,
        "r1_exact": r1_exact.get("exact") is True,
        "p40_exact": p40_exact.get("exact") is True,
        "production_immutable": source_before == source_after
        and template_before == template_after
        and template_after.get("file_count") == 33,
        "r1_immutable": r1_before == r1_after
        and r1_report_hash == p8._sha256_file(p8.R1_REPORT) == p8.R1_REPORT_SHA256
        and r1_run_hash == p8._sha256_file(p8.R1_RUN) == p8.R1_RUN_SHA256,
        "p40_immutable": p40_before == p40_after,
    }
    wall = float(candidate["wall_seconds"])
    passed = static["passed"] and all(checks.values())
    report = {
        "schema": "dexonomy-dual-h100-nc-balanced-b-p15-runtime-v1",
        "passed": passed,
        "artifact_root": str(artifact_root),
        "environment": environment,
        "cuda_probe": cuda_probe,
        "assignment": static["assignment"],
        "profile_gate": profile_gate,
        "candidate": candidate,
        "comparisons": {"r1_single_after": r1_exact, "p40_strict": p40_exact},
        "scientific_checks": checks,
        "performance": {
            "wall_seconds": wall,
            "speedup_vs_r1_single_after": p8.R1_WALL_SECONDS / wall,
            "speedup_vs_r1_old_dual": p8.R1_DUAL_WALL_SECONDS / wall,
        },
    }
    authority._write_json_atomic(artifact_root / "report.json", report)
    print(json.dumps({"passed": passed, "artifact_root": str(artifact_root), "wall_seconds": wall}, indent=2, sort_keys=True))
    return 0 if passed else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("static-audit")
    commands.add_parser("runtime-plan")
    runtime = commands.add_parser("run")
    runtime.add_argument("artifact_root", type=Path)
    runtime.add_argument("--expected-job-id", required=True)
    runtime.add_argument("--expected-gpu-uuids", required=True)
    runtime.add_argument("--startup-timeout", type=float, default=180.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "static-audit":
        value = static_report()
        print(json.dumps(value, indent=2, sort_keys=True))
        return 0 if value["passed"] else 1
    if args.command == "runtime-plan":
        print(json.dumps(static_report()["runtime"], indent=2, sort_keys=True))
        return 0
    if args.command == "run":
        return run(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
