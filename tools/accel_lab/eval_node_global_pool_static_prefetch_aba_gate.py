#!/usr/bin/env python3
"""R3 no-oracle eval A/B/A gate with sequential static asset prefetch.

R1 is retained as cold-start evidence: all 128 trajectories were raw exact and
the conservative speedup was 2.5947x, but A1/A2 drift was 58.72%.  R2 then
demonstrated that a full 168-worker A0 is unsafe as a warm-up: all 168 Python
workers entered NFS ``rpc_wait``, host load reached 173, and the child step was
cancelled after more than five minutes without completing.  R3 therefore does
not execute an evaluation warm-up at all.

Before the timed A1/B/A2 bracket, one controller process walks the immutable
128-record selection and reads every required file sequentially.  It parses
scene ``.npy`` files, JSON path references, MuJoCo/URDF XML dependencies, OBJ
material references and MTL texture references, thereby discovering the hand
and object meshes actually named by the frozen inputs.  Every file is read once
during prefetch and SHA-256 verified/frozen.  No evaluator, simulator, worker
pool, result timing, or task duration participates in prefetch or scheduling.

The B task plan is still frozen before prefetch and uses only static scene
grouping, record identity, chunk width five and one unit per record.  A1/B/A2
retain the 20% drift gate and full raw-byte trajectory comparison.  Cheap stat
signatures protect the prefetched graph between measured phases; a sequential
full SHA recheck occurs only after A2, outside the performance interval.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.accel_lab import eval_node_global_pool_no_oracle_aba_gate as r1


SCHEMA_VERSION = 1
MAXIMUM_A_DRIFT = 0.20
SAFE_OUTPUT_ROOT = (
    REPO_ROOT
    / "output/optimization/crane5_accel_lab/"
    "eval_node_global_pool_static_prefetch_aba"
)
R1_COLD_REPORT = (
    REPO_ROOT
    / "output/optimization/crane5_accel_lab/"
    "eval_node_global_pool_no_oracle_aba/"
    "job62495_static_nooracle_aba_r1/report.json"
)
R2_ABORT_PARTIAL = (
    REPO_ROOT
    / "output/optimization/crane5_accel_lab/"
    "eval_node_global_pool_no_oracle_steady_aba/"
    "job62495_static_nooracle_steady_aba_r2/report.partial.json"
)

GateError = r1.GateError
FamilyInput = r1.FamilyInput
TopologyContract = r1.TopologyContract


def validate_fresh_run_root(run_root: Path) -> Path:
    root = run_root.expanduser().resolve()
    safe = SAFE_OUTPUT_ROOT.resolve()
    try:
        root.relative_to(safe)
    except ValueError as exc:
        raise GateError(f"run root must be fresh under {safe}: {root}") from exc
    if root == safe:
        raise GateError("run root must be a child of the safe lab output root")
    if root.exists() or root.is_symlink():
        raise GateError(f"refusing to reuse or overwrite run root: {root}")
    return root


def _normal_repo_file(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    try:
        resolved.relative_to(REPO_ROOT)
    except ValueError as exc:
        raise GateError(f"prefetch dependency escapes repository: {resolved}") from exc
    if resolved.is_symlink() or not resolved.is_file():
        raise GateError(f"prefetch dependency is not a normal file: {resolved}")
    return resolved


def _resolve_dependency(base: Path, value: str) -> Path | None:
    value = value.strip()
    if not value or value.startswith("data:"):
        return None
    if "://" in value:
        raise GateError(f"unsupported non-local asset reference: {value}")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return _normal_repo_file(path)


def _iter_path_values(node: Any) -> list[str]:
    values: list[str] = []

    def visit(value: Any, key: str | None = None) -> None:
        if isinstance(value, Mapping):
            for child_key, child in value.items():
                visit(child, str(child_key))
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child, key)
        elif key is not None and key.endswith("_path") and isinstance(value, str):
            values.append(value)

    visit(node)
    return values


def _xml_dependencies(path: Path, raw: bytes) -> list[tuple[Path, str]]:
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise GateError(f"cannot parse XML dependency {path}: {exc}") from exc
    compiler = root.find("compiler")
    asset_dir = path.parent
    mesh_dir = path.parent
    texture_dir = path.parent
    if compiler is not None:
        if compiler.get("assetdir"):
            asset_dir = path.parent / str(compiler.get("assetdir"))
        if compiler.get("meshdir"):
            mesh_dir = path.parent / str(compiler.get("meshdir"))
        elif compiler.get("assetdir"):
            mesh_dir = asset_dir
        if compiler.get("texturedir"):
            texture_dir = path.parent / str(compiler.get("texturedir"))
        elif compiler.get("assetdir"):
            texture_dir = asset_dir

    discovered: list[tuple[Path, str]] = []
    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag == "include" and element.get("file"):
            dependency = _resolve_dependency(path.parent, str(element.get("file")))
            if dependency is not None:
                discovered.append((dependency, "xml_include"))
            continue
        raw_file = element.get("file")
        if raw_file:
            if tag in {"mesh", "skin"}:
                base = mesh_dir
                role = "mesh"
            elif tag in {"texture", "hfield"}:
                base = texture_dir
                role = "texture"
            else:
                base = asset_dir
                role = "xml_file_asset"
            dependency = _resolve_dependency(base, str(raw_file))
            if dependency is not None:
                discovered.append((dependency, role))
        # URDF spells this attribute ``filename`` rather than ``file``.
        raw_filename = element.get("filename")
        if raw_filename:
            dependency = _resolve_dependency(path.parent, str(raw_filename))
            if dependency is not None:
                discovered.append((dependency, "urdf_mesh"))
    return discovered


def _obj_dependencies(path: Path, raw: bytes) -> list[tuple[Path, str]]:
    discovered: list[tuple[Path, str]] = []
    text = raw.decode("utf-8", errors="replace")
    for line in text.splitlines():
        fields = line.strip().split(maxsplit=1)
        if len(fields) == 2 and fields[0].lower() == "mtllib":
            dependency = _resolve_dependency(path.parent, fields[1])
            if dependency is not None:
                discovered.append((dependency, "obj_material"))
    return discovered


def _mtl_dependencies(path: Path, raw: bytes) -> list[tuple[Path, str]]:
    discovered: list[tuple[Path, str]] = []
    text = raw.decode("utf-8", errors="replace")
    for line in text.splitlines():
        fields = line.strip().split()
        if len(fields) >= 2 and fields[0].lower().startswith("map_"):
            dependency = _resolve_dependency(path.parent, fields[-1])
            if dependency is not None:
                discovered.append((dependency, "material_texture"))
    return discovered


def _read_once(path: Path, *, retain_bytes: bool) -> tuple[str, os.stat_result, bytes | None]:
    digest = hashlib.sha256()
    payload = bytearray() if retain_bytes else None
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            if payload is not None:
                payload.extend(chunk)
    return digest.hexdigest(), path.stat(), None if payload is None else bytes(payload)


def sequential_static_prefetch(
    selection: Mapping[str, Any],
    hand_xml: Path,
    *,
    expected_hand_sha256: str,
) -> dict[str, Any]:
    """Read and SHA-freeze the complete static dependency graph once.

    This routine is deliberately single-process and accepts neither evaluation
    results nor timing costs.  Returned elapsed time is observer metadata only.
    """

    expected_hashes: dict[Path, str] = {}
    scene_paths: set[Path] = set()
    roles: dict[Path, set[str]] = {}
    pending: list[str] = []
    queued: set[Path] = set()

    def enqueue(path: Path, role: str, expected_sha256: str | None = None) -> None:
        resolved = _normal_repo_file(path)
        roles.setdefault(resolved, set()).add(role)
        if expected_sha256 is not None:
            previous = expected_hashes.setdefault(resolved, expected_sha256)
            if previous != expected_sha256:
                raise GateError(f"conflicting frozen hashes for {resolved}")
        if resolved not in queued:
            heapq.heappush(pending, str(resolved))
            queued.add(resolved)

    for record in selection["records"]:
        enqueue(
            Path(str(record["input_path"])),
            "frozen_grasp_input",
            str(record["input_sha256"]),
        )
        scene = _normal_repo_file(Path(str(record["scene_path"])))
        scene_paths.add(scene)
        enqueue(scene, "frozen_scene", str(record["scene_sha256"]))
    for family in selection["families"]:
        enqueue(
            Path(str(family["checkpoint"])),
            "completed_checkpoint",
            str(family["checkpoint_sha256"]),
        )
    enqueue(hand_xml, "hand_xml", expected_hand_sha256)

    started = time.perf_counter()
    entries: dict[Path, dict[str, Any]] = {}
    while pending:
        path = Path(heapq.heappop(pending))
        suffix = path.suffix.lower()
        retain = path in scene_paths or suffix in {
            ".xml",
            ".urdf",
            ".json",
            ".obj",
            ".mtl",
        }
        digest, stat, raw = _read_once(path, retain_bytes=retain)
        expected = expected_hashes.get(path)
        if expected is not None and digest != expected:
            raise GateError(f"frozen dependency SHA changed before A1: {path}")
        entries[path] = {
            "path": str(path),
            "roles": sorted(roles[path]),
            "size": stat.st_size,
            "sha256": digest,
            "stat": {
                "device": stat.st_dev,
                "inode": stat.st_ino,
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            },
        }
        discovered: list[tuple[Path, str]] = []
        if path in scene_paths:
            if raw is None:
                raise AssertionError("scene bytes were not retained")
            try:
                scene_node = np.load(io.BytesIO(raw), allow_pickle=True).item()
            except BaseException as exc:
                raise GateError(f"cannot parse frozen scene {path}: {exc}") from exc
            for raw_path in _iter_path_values(scene_node.get("scene", {})):
                dependency = _resolve_dependency(path.parent, raw_path)
                if dependency is not None:
                    discovered.append((dependency, "scene_path_dependency"))
        elif suffix in {".xml", ".urdf"} and raw is not None:
            discovered.extend(_xml_dependencies(path, raw))
        elif suffix == ".json" and raw is not None:
            try:
                json_node = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise GateError(f"cannot parse JSON dependency {path}: {exc}") from exc
            for raw_path in _iter_path_values(json_node):
                dependency = _resolve_dependency(path.parent, raw_path)
                if dependency is not None:
                    discovered.append((dependency, "json_path_dependency"))
        elif suffix == ".obj" and raw is not None:
            discovered.extend(_obj_dependencies(path, raw))
        elif suffix == ".mtl" and raw is not None:
            discovered.extend(_mtl_dependencies(path, raw))
        for dependency, role in discovered:
            enqueue(dependency, role)

    elapsed = time.perf_counter() - started
    manifest_entries = []
    for path in sorted(entries, key=str):
        entry = dict(entries[path])
        # A file may be discovered through a second semantic edge after its
        # bytes were already read.  Preserve every role without rereading it.
        entry["roles"] = sorted(roles[path])
        manifest_entries.append(entry)
    role_counts: dict[str, int] = {}
    for entry in manifest_entries:
        for role in entry["roles"]:
            role_counts[role] = role_counts.get(role, 0) + 1
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "dexonomy-sequential-static-asset-prefetch",
        "worker_count": 1,
        "executes_evaluator": False,
        "uses_evaluation_results": False,
        "uses_timing_oracle": False,
        "read_order": "lexical-priority-queue-one-file-at-a-time",
        "prefetch_wall_seconds_excluded_from_performance": elapsed,
        "file_count": len(manifest_entries),
        "total_bytes": sum(entry["size"] for entry in manifest_entries),
        "role_counts": dict(sorted(role_counts.items())),
        "entries": manifest_entries,
    }


def verify_prefetch_manifest(
    manifest: Mapping[str, Any], *, full_sha256: bool
) -> dict[str, Any]:
    checked = 0
    checked_bytes = 0
    for entry in manifest["entries"]:
        path = _normal_repo_file(Path(str(entry["path"])))
        stat = path.stat()
        expected_stat = entry["stat"]
        actual = {
            "device": stat.st_dev,
            "inode": stat.st_ino,
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
        if actual != expected_stat:
            raise GateError(f"prefetched dependency stat changed: {path}")
        if full_sha256:
            digest, _, _ = _read_once(path, retain_bytes=False)
            if digest != entry["sha256"]:
                raise GateError(f"prefetched dependency SHA changed: {path}")
        checked += 1
        checked_bytes += stat.st_size
    return {
        "file_count": checked,
        "total_bytes": checked_bytes,
        "full_sha256": full_sha256,
        "all_unchanged": True,
    }


def cold_failure_evidence() -> dict[str, Any]:
    eval_lab = r1.base._eval_lab()
    if not R1_COLD_REPORT.is_file() or R1_COLD_REPORT.is_symlink():
        raise GateError(f"missing immutable R1 evidence: {R1_COLD_REPORT}")
    if not R2_ABORT_PARTIAL.is_file() or R2_ABORT_PARTIAL.is_symlink():
        raise GateError(f"missing immutable R2 partial evidence: {R2_ABORT_PARTIAL}")
    with R1_COLD_REPORT.open("r", encoding="utf-8") as stream:
        r1_report = json.load(stream)
    with R2_ABORT_PARTIAL.open("r", encoding="utf-8") as stream:
        r2_partial = json.load(stream)
    return {
        "r1": {
            "path": str(R1_COLD_REPORT),
            "sha256": eval_lab._sha256_file(R1_COLD_REPORT),
            "status": r1_report.get("status"),
            "all_exact": r1_report.get("exactness", {}).get("all_exact"),
            "conservative_speedup": r1_report.get("performance", {}).get(
                "conservative_a_over_b_speedup"
            ),
            "a_bracket_drift_fraction": r1_report.get("performance", {}).get(
                "a_bracket_drift_fraction"
            ),
            "drift_passed": r1_report.get("performance", {}).get("drift_passed"),
        },
        "r2": {
            "partial_path": str(R2_ABORT_PARTIAL),
            "partial_sha256": eval_lab._sha256_file(R2_ABORT_PARTIAL),
            "partial_status": r2_partial.get("status"),
            "slurm_child_step": "62495.227",
            "operator_observation": {
                "provenance": "operator-observed; not inferred by this gate",
                "python_workers_in_rpc_wait": "168/168",
                "host_load": 173,
                "elapsed_without_completion_seconds_at_least": 300,
                "action": "cancelled child step only; parent allocation retained",
            },
        },
        "r3_response": (
            "no evaluation warm-up; one-process sequential static dependency prefetch"
        ),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--family", type=r1.base.parse_family_input, action="append")
    parser.add_argument("--per-family-n-worker", type=int, default=14)
    parser.add_argument("--node-cpu-budget", type=int, default=60)
    parser.add_argument("--global-workers", type=int, default=8)
    parser.add_argument("--min-speedup", type=float, default=1.20)
    parser.add_argument("--expected-slurm-job-id", required=True)
    parser.add_argument("--expected-host", default="crane5")
    parser.add_argument("--output-root", type=Path, default=SAFE_OUTPUT_ROOT)
    parser.add_argument(
        "--hand-xml", type=Path, default=REPO_ROOT / "assets/hand/sharpa/right.xml"
    )
    parser.add_argument("--obj-mass", type=float, default=0.1)
    parser.add_argument("--miu-coef", type=float, nargs=2, default=(0.6, 0.02))
    parser.add_argument("--trans-thre", type=float, default=0.05)
    parser.add_argument("--rot-thre", type=float, default=15.0)
    parser.add_argument("--hard", action="store_true")
    parser.add_argument("--skip-pregrasp", action="store_true")
    return parser


def _validate_launch(
    args: argparse.Namespace,
) -> tuple[tuple[FamilyInput, ...], TopologyContract, Path, Path]:
    if os.environ.get("SLURM_JOB_ID") != str(args.expected_slurm_job_id):
        raise GateError(
            f"must run inside requested Slurm job {args.expected_slurm_job_id}, "
            f"got {os.environ.get('SLURM_JOB_ID')!r}"
        )
    host = os.uname().nodename.split(".", 1)[0]
    if host != args.expected_host:
        raise GateError(f"expected host {args.expected_host}, got {host}")
    family_inputs = tuple(
        args.family
        if args.family is not None
        else [
            FamilyInput(family_id, root)
            for family_id, root in r1.base.DEFAULT_FAMILY_ROOTS
        ]
    )
    families = r1.base.validate_family_inputs(family_inputs)
    contract = r1.base.make_topology_contract(
        family_count=len(families),
        per_family_n_worker=args.per_family_n_worker,
        node_cpu_budget=args.node_cpu_budget,
        global_pool_workers=args.global_workers,
        cache_chunk_size=r1.STATIC_CHUNK_SIZE,
    )
    if args.min_speedup <= 0:
        raise GateError("minimum speedup must be positive")
    if len(os.sched_getaffinity(0)) < contract.node_cpu_budget:
        raise GateError("CPU affinity is smaller than the declared node budget")
    run_root = validate_fresh_run_root(args.output_root / args.run_id)
    hand_xml = _normal_repo_file(args.hand_xml)
    return families, contract, run_root, hand_xml


def _validate_frozen_sources(
    selection: Mapping[str, Any],
    selection_path: Path,
    selection_sha256: str,
    plan_path: Path,
    plan_sha256: str,
    manifest: Mapping[str, Any],
    *,
    stage: str,
) -> str:
    eval_lab = r1.base._eval_lab()
    r1.base._validate_frozen_selection(selection)
    if eval_lab._sha256_file(selection_path) != selection_sha256:
        raise GateError(f"selection manifest changed at {stage}")
    if eval_lab._sha256_file(plan_path) != plan_sha256:
        raise GateError(f"static task plan changed at {stage}")
    verify_prefetch_manifest(manifest, full_sha256=False)
    return stage


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    families, contract, run_root, hand_xml = _validate_launch(args)
    cuda_visible_devices_at_launch = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"
    eval_lab = r1.base._eval_lab()
    os.chdir(REPO_ROOT)
    run_root.mkdir(parents=True, exist_ok=False)

    selection = r1.base._freeze_selection(
        families, records_per_family=r1.RECORDS_PER_FAMILY
    )
    r1.base._validate_frozen_selection(selection)
    if selection["record_count"] != r1.EXPECTED_RECORD_COUNT:
        raise GateError("R3 selection must contain exactly 128 records")
    selection_path = run_root / "selection.json"
    eval_lab._atomic_json(selection_path, selection)
    selection_sha256 = eval_lab._sha256_file(selection_path)
    records = list(selection["records"])
    static_tasks, plan_document = r1.build_static_scene_first_plan(records)
    plan_path = run_root / "static-task-plan.json"
    eval_lab._atomic_json(plan_path, plan_document)
    plan_sha256 = eval_lab._sha256_file(plan_path)
    hand_sha256 = eval_lab._sha256_file(hand_xml)

    # No worker pool exists yet.  This is the only pre-performance warming and
    # is independent of both evaluator modes.
    prefetch = sequential_static_prefetch(
        selection, hand_xml, expected_hand_sha256=hand_sha256
    )
    prefetch_path = run_root / "static-asset-prefetch-manifest.json"
    eval_lab._atomic_json(prefetch_path, prefetch)
    prefetch_manifest_sha256 = eval_lab._sha256_file(prefetch_path)
    evidence = cold_failure_evidence()

    cfg = {
        "hand_xml": str(hand_xml),
        "obj_mass": args.obj_mass,
        "miu_coef": list(args.miu_coef),
        "trans_thre": args.trans_thre,
        "rot_thre": args.rot_thre,
        "hard": args.hard,
        "skip_pregrasp": args.skip_pregrasp,
    }
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "dexonomy-node-global-eval-static-prefetch-aba-gate",
        "status": "running",
        "script": str(SCRIPT_PATH),
        "script_sha256": eval_lab._sha256_file(SCRIPT_PATH),
        "run_root": str(run_root),
        "selection": str(selection_path),
        "selection_sha256": selection_sha256,
        "static_task_plan": str(plan_path),
        "static_task_plan_sha256": plan_sha256,
        "plan_frozen_before_prefetch": True,
        "static_asset_prefetch_manifest": str(prefetch_path),
        "static_asset_prefetch_manifest_sha256": prefetch_manifest_sha256,
        "prefetch": {key: value for key, value in prefetch.items() if key != "entries"},
        "prefetch_included_in_performance_gate": False,
        "prefetch_executes_evaluator": False,
        "prefetch_worker_count": 1,
        "schedule_uses_same_run_measurements": False,
        "schedule_uses_future_oracle": False,
        "cold_failure_evidence": evidence,
        "maximum_a_drift_fraction": MAXIMUM_A_DRIFT,
        "hardware": r1.base._hardware_snapshot(),
        "cuda_visible_devices_at_launch": cuda_visible_devices_at_launch,
        "gpu_hidden_for_gate": True,
        "topology_contract": {
            "record_count": r1.EXPECTED_RECORD_COUNT,
            "family_count": contract.family_count,
            "independent_pool_workers": contract.independent_pool_workers,
            "node_cpu_budget": contract.node_cpu_budget,
            "global_pool_workers": contract.global_pool_workers,
            "cache_chunk_size": contract.cache_chunk_size,
            "cache_schedule": "pre-prefetch-static-scene-width-lpt",
        },
        "eval_config": cfg,
        "source_revalidations": ["after_sequential_prefetch_before_a1"],
    }
    partial_path = run_root / "report.partial.json"
    eval_lab._atomic_json(partial_path, report)

    a1, a1_summary = r1.base._run_independent_topology(
        records,
        cfg,
        workers_per_family=3 * contract.per_family_n_worker,
    )
    r1._write_signatures(run_root / "a1-result-signatures.json", a1)
    report["a1_independent_fresh"] = a1_summary
    report["a1_error_count"] = sum(result["error"] is not None for result in a1)
    report["source_revalidations"].append(
        _validate_frozen_sources(
            selection,
            selection_path,
            selection_sha256,
            plan_path,
            plan_sha256,
            prefetch,
            stage="after_a1_before_b",
        )
    )
    eval_lab._atomic_json(partial_path, report)

    candidate, b_summary = r1._run_static_global_topology(
        static_tasks,
        records,
        cfg,
        workers=contract.global_pool_workers,
    )
    r1._write_signatures(run_root / "b-result-signatures.json", candidate)
    report["b_node_global_scene_cache"] = b_summary
    report["b_error_count"] = sum(
        result["error"] is not None for result in candidate
    )
    report["source_revalidations"].append(
        _validate_frozen_sources(
            selection,
            selection_path,
            selection_sha256,
            plan_path,
            plan_sha256,
            prefetch,
            stage="after_b_before_a2",
        )
    )
    eval_lab._atomic_json(partial_path, report)

    a2, a2_summary = r1.base._run_independent_topology(
        records,
        cfg,
        workers_per_family=3 * contract.per_family_n_worker,
    )
    r1._write_signatures(run_root / "a2-result-signatures.json", a2)
    report["a2_independent_fresh"] = a2_summary
    report["a2_error_count"] = sum(result["error"] is not None for result in a2)
    report["source_revalidations"].append(
        _validate_frozen_sources(
            selection,
            selection_path,
            selection_sha256,
            plan_path,
            plan_sha256,
            prefetch,
            stage="after_a2_before_full_sha_recheck",
        )
    )
    report["final_prefetch_dependency_sha_recheck"] = verify_prefetch_manifest(
        prefetch, full_sha256=True
    )

    exactness = r1.compare_aba_raw_exact(a1, candidate, a2)
    performance = r1.performance_audit(
        float(a1_summary["wall_seconds"]),
        float(b_summary["wall_seconds"]),
        float(a2_summary["wall_seconds"]),
        minimum_speedup=args.min_speedup,
        maximum_a_drift=MAXIMUM_A_DRIFT,
    )
    report["exactness"] = exactness
    report["performance"] = performance
    report["all_inputs_revalidated"] = True
    report["status"] = (
        "passed"
        if exactness["all_exact"]
        and exactness["all_comparisons_cover_128"]
        and performance["passed"]
        and report["a1_error_count"] == 0
        and report["b_error_count"] == 0
        and report["a2_error_count"] == 0
        else "failed"
    )
    report["finished_unix_seconds"] = time.time()
    eval_lab._atomic_json(run_root / "report.json", report)
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
