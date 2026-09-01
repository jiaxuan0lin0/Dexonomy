#!/usr/bin/env python3
"""B-only dual-H100 p8 template-aware exact gate (lab only).

This adapter keeps the r1 CUDA-clean forkserver/runtime instrumentation and
changes only the deterministic lab assignment: 32 complete ten-record
templates are NC-weight-LPT assigned 16/card; the earliest minimum-NC
template is split 5+5.  Each card then receives eight worker chunks, seven of
size 20 and one of size 25.  No production or template file is edited.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path, PurePosixPath
import sys
from typing import Any, Iterable, Mapping, Sequence


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from tools.accel_lab import grasp_dual_h100_node_gate as base  # noqa: E402
from tools.accel_lab import grasp_worker_saturation_aba as authority  # noqa: E402


WORKERS_PER_GPU = 8
GPU_IDS = (0, 1)
EXPECTED_INPUTS = 330
EXPECTED_QP_CALLS = 33_000
EXPECTED_OUTPUTS = 101
EXPECTED_BATCH2_LOGICAL = 328
EXPECTED_BATCH2_PAIRS = 16_400
LABEL = "b_template_lpt_p8"
EXPECTED_JOB_ID = "62495"
R1_WALL_SECONDS = 39.07045846618712
R1_DUAL_WALL_SECONDS = 62.387479754164815
R1_REPORT_SHA256 = "7e7a6df374f5aff04f4661f2a33b89f331f51761afc89e4d73a38d1294866d08"
R1_RUN_SHA256 = "354ddd1f8e708710ba6af8f035217f3804ceb2c11b57d7b70f74928848fe3b25"
R1_REFERENCE_NPY_SHA256 = "4fd72e0474bec4a4e7e7bd8a706c8bc96a4d097c8ba843d6bfce801ebaef0e2f"
R1_SOURCE_SHA256 = "5b10689e7e69921e0348c718f0be864808408003c2d7000f19cbb3a4bb040433"
R1_TEMPLATE_SHA256 = "b97430e020c81c57c1d5e95bc24329575eef845b9092f9c999a7857dfb1ceeeb"
R1_ROOT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_dual_h100_node/"
    "job62495_real330_dual_p15_forkserver_r1"
)
R1_REPORT = R1_ROOT / "report.json"
R1_RUN = R1_ROOT / "single_after_run.json"
R1_REFERENCE_ROOT = R1_ROOT / "single_after"
SAFE_OUTPUT_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/"
    "grasp_dual_h100_template_lpt_b"
)
RUNTIME_LAUNCHER = (
    REPOSITORY
    / "tools/accel_lab/run_grasp_dual_h100_template_lpt_b_gate.sh"
)


class GateError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def validate_fresh_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    allowed = SAFE_OUTPUT_PARENT.resolve()
    if resolved == allowed or allowed not in resolved.parents:
        raise GateError(f"artifact root must be a fresh child of {allowed}")
    if resolved.exists() or resolved.is_symlink():
        raise GateError(f"refusing existing artifact root: {resolved}")
    return resolved


def nc_record_weight(nc: int) -> int:
    """Integer QP-dimension proxy: variables 6*NC plus constraints 7*NC+1."""

    nc = int(nc)
    if nc < 1:
        raise GateError("NC must be positive")
    return 6 * nc + (7 * nc + 1)


@dataclass(frozen=True)
class TemplateUnit:
    name: str
    canonical_order: int
    nc: int
    positions: tuple[int, ...]

    @property
    def weight(self) -> int:
        return len(self.positions) * nc_record_weight(self.nc)


@dataclass(frozen=True)
class AssignmentPlan:
    split_template: TemplateUnit
    lane_full_templates: tuple[tuple[TemplateUnit, ...], ...]
    lane_chunks: tuple[tuple[tuple[int, ...], ...], ...]
    report: Mapping[str, Any]


def _capacity_lpt(
    units: Sequence[TemplateUnit], lane_count: int, capacity: int
) -> tuple[tuple[TemplateUnit, ...], ...]:
    lanes: list[list[TemplateUnit]] = [[] for _ in range(lane_count)]
    weights = [0] * lane_count
    for unit in sorted(
        units, key=lambda item: (-item.weight, item.canonical_order, item.name)
    ):
        candidates = [index for index in range(lane_count) if len(lanes[index]) < capacity]
        if not candidates:
            raise GateError("LPT capacity exhausted")
        lane = min(candidates, key=lambda index: (weights[index], index))
        lanes[lane].append(unit)
        weights[lane] += unit.weight
    if any(len(lane) != capacity for lane in lanes):
        raise GateError("LPT did not fill every fixed-capacity lane")
    return tuple(tuple(lane) for lane in lanes)


def build_assignment_plan(inventory: base.SceneInventory | None = None) -> AssignmentPlan:
    inventory = inventory or base.load_real_inventory()
    grouped: dict[str, list[int]] = defaultdict(list)
    canonical_names: list[str] = []
    for position, path in enumerate(inventory.relative_paths):
        name = PurePosixPath(path).parts[0]
        if name not in grouped:
            canonical_names.append(name)
        grouped[name].append(position)
    units = []
    for order, name in enumerate(canonical_names):
        positions = tuple(grouped[name])
        ncs = {int(inventory.nc_by_path[inventory.relative_paths[pos]]) for pos in positions}
        if len(positions) != 10 or len(ncs) != 1:
            raise GateError(f"template is not one fixed-NC ten-record group: {name}")
        units.append(TemplateUnit(name, order, next(iter(ncs)), positions))
    if len(units) != 33:
        raise GateError("expected exactly 33 templates")

    split = min(units, key=lambda item: (item.nc, item.canonical_order, item.name))
    full_units = tuple(unit for unit in units if unit != split)
    card_templates = _capacity_lpt(full_units, lane_count=2, capacity=16)
    split_positions = (split.positions[0::2], split.positions[1::2])
    lane_chunks = []
    lane_reports = []
    all_positions: list[int] = []
    for lane, templates in enumerate(card_templates):
        worker_templates = _capacity_lpt(templates, lane_count=8, capacity=2)
        worker_weights = [sum(unit.weight for unit in pair) for pair in worker_templates]
        split_worker = min(range(8), key=lambda index: (worker_weights[index], index))
        chunks = []
        chunk_reports = []
        for worker, pair in enumerate(worker_templates):
            positions = tuple(pos for unit in pair for pos in unit.positions)
            has_split = worker == split_worker
            if has_split:
                positions += split_positions[lane]
            chunks.append(positions)
            all_positions.extend(positions)
            nc_mix = Counter(
                int(inventory.nc_by_path[inventory.relative_paths[pos]])
                for pos in positions
            )
            pairable = sum(count - count % 2 for count in nc_mix.values())
            chunk_reports.append(
                {
                    "worker": worker,
                    "full_templates": [unit.name for unit in pair],
                    "split_template_half": split.name if has_split else None,
                    "record_count": len(positions),
                    "nc_weight": sum(
                        nc_record_weight(inventory.nc_by_path[inventory.relative_paths[pos]])
                        for pos in positions
                    ),
                    "pairable_logical_inputs": pairable,
                }
            )
        lane_chunks.append(tuple(chunks))
        lane_positions = tuple(pos for chunk in chunks for pos in chunk)
        lane_reports.append(
            {
                "lane": lane,
                "record_count": len(lane_positions),
                "complete_template_count": len(templates),
                "complete_templates": [unit.name for unit in templates],
                "split_template_records": len(split_positions[lane]),
                "chunk_size_histogram": dict(sorted(Counter(map(len, chunks)).items())),
                "nc_weight": sum(
                    nc_record_weight(inventory.nc_by_path[inventory.relative_paths[pos]])
                    for pos in lane_positions
                ),
                "pairable_logical_inputs": sum(
                    chunk["pairable_logical_inputs"] for chunk in chunk_reports
                ),
                "chunks": chunk_reports,
            }
        )

    pairable = sum(lane["pairable_logical_inputs"] for lane in lane_reports)
    canonical_cover = sorted(all_positions) == list(range(EXPECTED_INPUTS))
    no_duplicates = len(all_positions) == len(set(all_positions))
    checks = {
        "split_is_earliest_minimum_nc_template": split.name == "16_Lateral"
        and split.nc == 2,
        "32_complete_templates_disjoint_16_per_card": len(
            set(card_templates[0]).intersection(card_templates[1])
        )
        == 0
        and all(len(lane) == 16 for lane in card_templates),
        "split_is_exact_5_plus_5": all(len(values) == 5 for values in split_positions)
        and set(split_positions[0]).isdisjoint(split_positions[1])
        and set(split_positions[0]) | set(split_positions[1]) == set(split.positions),
        "canonical_union_330": canonical_cover,
        "no_duplicate_inputs": no_duplicates,
        "165_records_per_card": all(lane["record_count"] == 165 for lane in lane_reports),
        "8_chunks_per_card": all(len(chunks) == 8 for chunks in lane_chunks),
        "seven_20_one_25_per_card": all(
            Counter(map(len, chunks)) == Counter({20: 7, 25: 1})
            for chunks in lane_chunks
        ),
        "predicted_batch2_logical_328": pairable == EXPECTED_BATCH2_LOGICAL,
    }
    position_plan = [[list(chunk) for chunk in lane] for lane in lane_chunks]
    report = {
        "algorithm": (
            "choose earliest minimum-NC template for canonical 5+5 stride split; "
            "capacity-LPT 32 full templates by per-record weight "
            "6*NC+(7*NC+1) into 2x16; capacity-LPT each card into 8x2 full "
            "templates; append its split half to the lightest worker"
        ),
        "weight_formula": "per_record = variables(6*NC) + constraints(7*NC+1)",
        "split_template": split.name,
        "split_nc": split.nc,
        "lanes": lane_reports,
        "predicted_batch2_logical_input_count": pairable,
        "position_plan_sha256": _sha256_json(position_plan),
        "checks": checks,
        "passed": all(checks.values()),
    }
    return AssignmentPlan(split, card_templates, tuple(lane_chunks), report)


def _template_lpt_assignment_iterator(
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
        raise GateError("B gate requires the frozen single 330-input scene")
    if gpu_ids != GPU_IDS or int(process_per_gpu) != WORKERS_PER_GPU:
        raise GateError("B gate requires logical GPUs 0,1 at p8/card")
    inventory = base.load_real_inventory()
    sources = tuple(units[0].input_sources)
    if tuple(source.logical_path for source in sources) != inventory.relative_paths:
        raise GateError("runtime packed source order differs from static plan")
    plan = build_assignment_plan(inventory)
    window = []
    for lane, gpu_id in enumerate(gpu_ids):
        chunks = []
        for worker, positions in enumerate(plan.lane_chunks[lane]):
            params = tuple((sources[pos], cfg_dict, gpu_id) for pos in positions)
            chunks.append(
                SceneTaskChunk(units[0].scene_key, lane * WORKERS_PER_GPU + worker, params)
            )
        window.append(tuple(chunks))
    yield tuple(window)


@contextmanager
def _base_p8_assignment_override():
    previous_workers = base.WORKERS_PER_GPU
    previous_iterator = base._exact_assignment_iterator
    base.WORKERS_PER_GPU = WORKERS_PER_GPU
    base._exact_assignment_iterator = _template_lpt_assignment_iterator
    try:
        yield
    finally:
        base.WORKERS_PER_GPU = previous_workers
        base._exact_assignment_iterator = previous_iterator


def r1_reference_audit() -> dict[str, Any]:
    report = json.loads(R1_REPORT.read_text(encoding="utf-8"))
    run = json.loads(R1_RUN.read_text(encoding="utf-8"))
    counts = run.get("runtime_metrics", {}).get("counts", {})
    snapshot = authority._directory_snapshot(R1_REFERENCE_ROOT, "*.npy")
    checks = {
        "r1_report_frozen": _sha256_file(R1_REPORT) == R1_REPORT_SHA256,
        "r1_run_frozen": _sha256_file(R1_RUN) == R1_RUN_SHA256,
        "r1_reference_101_frozen": snapshot.get("file_count") == EXPECTED_OUTPUTS
        and snapshot.get("sha256") == R1_REFERENCE_NPY_SHA256,
        "r1_passed": report.get("passed") is True and run.get("passed") is True,
        "r1_single_after_wall_frozen": math.isclose(
            float(run.get("wall_seconds", math.nan)),
            R1_WALL_SECONDS,
            rel_tol=0.0,
            abs_tol=1e-12,
        ),
        "r1_scope_330_33000_101": run.get("result_count") == EXPECTED_INPUTS
        and counts.get("input_wall_logical_count") == EXPECTED_INPUTS
        and counts.get("qp_call_count") == EXPECTED_QP_CALLS
        and counts.get("successful_grasp_count") == EXPECTED_OUTPUTS,
        "r1_single_after_batch2_260": counts.get("qp_batch2_logical_input_count")
        == 260,
    }
    return {
        "report": str(R1_REPORT),
        "run": str(R1_RUN),
        "output_root": str(R1_REFERENCE_ROOT),
        "wall_seconds": R1_WALL_SECONDS,
        "npy_snapshot": snapshot,
        "checks": checks,
        "passed": all(checks.values()),
    }


def static_report() -> dict[str, Any]:
    assignment = build_assignment_plan()
    reference = r1_reference_audit()
    source = authority._directory_snapshot(REPOSITORY / "dexonomy", "*.py")
    templates = authority._directory_snapshot(
        REPOSITORY / "assets/hand/sharpa/init_tmpl", "*.npy"
    )
    frozen_sources = source.get("sha256") == R1_SOURCE_SHA256
    frozen_templates = templates.get("file_count") == 33 and templates.get(
        "sha256"
    ) == R1_TEMPLATE_SHA256
    return {
        "schema": "dexonomy-dual-h100-template-lpt-b-p8-static-v1",
        "scope": "CPU/static only; B-only lab adapter; no CUDA/Slurm/production/template writes",
        "assignment": assignment.report,
        "r1_reference": reference,
        "frozen_production": {
            "source_sha256": source.get("sha256"),
            "template_sha256": templates.get("sha256"),
            "template_count": templates.get("file_count"),
            "passed": frozen_sources and frozen_templates,
        },
        "runtime": {
            "job_id": EXPECTED_JOB_ID,
            "node": "crane5",
            "gpus": 2,
            "cpus": 60,
            "workers_per_gpu": WORKERS_PER_GPU,
            "cpus_per_gpu_lane": 30,
            "mode": LABEL,
            "safe_forkserver": True,
        },
        "passed": assignment.report["passed"]
        and reference["passed"]
        and frozen_sources
        and frozen_templates,
    }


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
    allocated_cpus = tuple(environment["allocated_cpu_ids"])
    cpu_sets = base.partition_cpu_sibling_groups(
        allocated_cpus, base._system_cpu_topology(allocated_cpus)
    )

    template_root = REPOSITORY / "assets/hand/sharpa/init_tmpl"
    source_root = REPOSITORY / "dexonomy"
    template_before = authority._directory_snapshot(template_root, "*.npy")
    source_before = authority._directory_snapshot(source_root, "*.py")
    r1_before = authority._directory_snapshot(R1_REFERENCE_ROOT, "*.npy")
    p40_before = authority._directory_snapshot(base.STRICT_REFERENCE_ROOT, "*.npy")
    report_hash_before = _sha256_file(R1_REPORT)
    run_hash_before = _sha256_file(R1_RUN)

    with _base_p8_assignment_override():
        cfg, cfg_dict, output_root, profile_gate = base._make_mode_config(
            LABEL, artifact_root, GPU_IDS
        )
        mp.set_forkserver_preload([base.PRELOAD_MODULE])
        context = mp.get_context("forkserver")
        candidate = base._run_mode(
            label=LABEL,
            gpu_ids=GPU_IDS,
            expected_uuids=expected_uuids,
            cpu_sets=cpu_sets,
            cfg=cfg,
            cfg_dict=cfg_dict,
            output_root=output_root,
            expected_paths=inventory.logical_paths,
            forkserver_context=context,
            expected_namespace=base._namespace_snapshot(),
            startup_timeout_seconds=float(args.startup_timeout),
        )

    r1_comparison = base._compact_scientific_comparison(
        authority._compare_scientific_outputs(R1_REFERENCE_ROOT, output_root)
    )
    p40_comparison = base._compact_scientific_comparison(
        authority._compare_scientific_outputs(base.STRICT_REFERENCE_ROOT, output_root)
    )
    template_after = authority._directory_snapshot(template_root, "*.npy")
    source_after = authority._directory_snapshot(source_root, "*.py")
    r1_after = authority._directory_snapshot(R1_REFERENCE_ROOT, "*.npy")
    p40_after = authority._directory_snapshot(base.STRICT_REFERENCE_ROOT, "*.npy")
    counts = candidate.get("runtime_metrics", {}).get("counts", {})
    scientific_checks = {
        "candidate_runtime_passed": candidate.get("passed") is True,
        "330_inputs": candidate.get("result_count") == EXPECTED_INPUTS
        and counts.get("input_wall_logical_count") == EXPECTED_INPUTS,
        "33000_qp": counts.get("qp_call_count") == EXPECTED_QP_CALLS,
        "101_outputs": counts.get("successful_grasp_count") == EXPECTED_OUTPUTS,
        "batch2_logical_328": counts.get("qp_batch2_logical_input_count")
        == EXPECTED_BATCH2_LOGICAL,
        "batch2_pairs_16400": counts.get("qp_batch2_pair_count")
        == EXPECTED_BATCH2_PAIRS,
        "r1_raw_recursive_exact": r1_comparison.get("exact") is True,
        "p40_raw_recursive_exact": p40_comparison.get("exact") is True,
        "templates_33_immutable": template_before == template_after
        and template_after.get("file_count") == 33
        and template_after.get("sha256") == R1_TEMPLATE_SHA256,
        "production_sources_immutable": source_before == source_after
        and source_after.get("sha256") == R1_SOURCE_SHA256,
        "r1_reference_immutable": r1_before == r1_after
        and report_hash_before == _sha256_file(R1_REPORT) == R1_REPORT_SHA256
        and run_hash_before == _sha256_file(R1_RUN) == R1_RUN_SHA256,
        "p40_reference_immutable": p40_before == p40_after,
    }
    wall = float(candidate["wall_seconds"])
    passed = static["passed"] and all(scientific_checks.values())
    report = {
        "schema": "dexonomy-dual-h100-template-lpt-b-p8-runtime-v1",
        "passed": passed,
        "artifact_root": str(artifact_root),
        "environment": environment,
        "cuda_probe": cuda_probe,
        "assignment": static["assignment"],
        "profile_gate": profile_gate,
        "candidate": candidate,
        "comparisons": {"r1_single_after": r1_comparison, "p40_strict": p40_comparison},
        "scientific_checks": scientific_checks,
        "performance": {
            "candidate_wall_seconds": wall,
            "r1_single_after_wall_seconds": R1_WALL_SECONDS,
            "speedup_vs_r1_single_after": R1_WALL_SECONDS / wall,
            "r1_old_dual_wall_seconds": R1_DUAL_WALL_SECONDS,
            "speedup_vs_r1_old_dual": R1_DUAL_WALL_SECONDS / wall,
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
