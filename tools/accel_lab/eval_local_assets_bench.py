#!/usr/bin/env python3
"""Exact local-asset staging gate for the frozen 256-record eval set.

The fixture contains only the frozen selection's scene files plus referenced
object/hand XML, metadata, meshes, and other file dependencies.  Discovery,
tar creation, extraction, and byte verification are reported separately and
excluded from the hot eval timing.  The only timed eval uses the fixed best
scene-cache configuration (chunk 2, FIFO, 16 workers), with paths rewritten to
the byte-identical job-local files.  Every success/state/control output must
match the warm remote fresh oracle exactly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import socket
import sys
import tarfile
import time
from typing import Any, Iterable, Sequence
import xml.etree.ElementTree as ET


SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_REPO = SCRIPT_PATH.parents[2]
if str(DEFAULT_REPO) not in sys.path:
    sys.path.insert(0, str(DEFAULT_REPO))

import numpy as np

from tools.accel_lab import eval_fastpath_bench as eval_lab


ALLOWED_OUTPUT_RELATIVE = Path("output/optimization/crane5_accel_lab")
SCHEMA_VERSION = 1


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _files_equal(left: Path, right: Path) -> bool:
    if left.stat().st_size != right.stat().st_size:
        return False
    with left.open("rb") as left_stream, right.open("rb") as right_stream:
        while True:
            left_block = left_stream.read(1024 * 1024)
            right_block = right_stream.read(1024 * 1024)
            if left_block != right_block:
                return False
            if not left_block:
                return True


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(_canonical_json_bytes(value))
            stream.write(b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _resolve_inside_repo(repo: Path, base: Path, raw: str) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = base / path
    path = path.resolve()
    try:
        path.relative_to(repo)
    except ValueError as exc:
        raise RuntimeError(f"asset dependency escapes repository: {path}") from exc
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"asset dependency is not a regular file: {path}")
    return path


def _walk_path_values(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(key, str) and key.endswith("_path") and isinstance(child, str):
                yield child
            yield from _walk_path_values(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _walk_path_values(child)


def _compiler_asset_dir(xml_path: Path, compiler: ET.Element | None, kind: str) -> Path:
    if compiler is None:
        return xml_path.parent
    raw = compiler.get(f"{kind}dir") or compiler.get("assetdir") or "."
    return (xml_path.parent / raw).resolve()


def _collect_xml_dependencies(
    repo: Path,
    xml_path: Path,
    dependencies: set[Path],
    visited_xml: set[Path],
) -> None:
    xml_path = _resolve_inside_repo(repo, xml_path.parent, xml_path.name)
    if xml_path in visited_xml:
        return
    visited_xml.add(xml_path)
    dependencies.add(xml_path)
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as exc:
        raise RuntimeError(f"cannot parse XML dependency {xml_path}") from exc
    compiler = root.find("compiler")
    mesh_dir = _compiler_asset_dir(xml_path, compiler, "mesh")
    texture_dir = _compiler_asset_dir(xml_path, compiler, "texture")
    asset_dir = _compiler_asset_dir(xml_path, compiler, "asset")
    for element in root.iter():
        raw = element.get("file")
        if not raw:
            continue
        tag = element.tag.rsplit("}", 1)[-1]
        if tag == "include":
            include = _resolve_inside_repo(repo, xml_path.parent, raw)
            _collect_xml_dependencies(repo, include, dependencies, visited_xml)
        elif tag == "mesh":
            dependencies.add(_resolve_inside_repo(repo, mesh_dir, raw))
        elif tag == "texture":
            dependencies.add(_resolve_inside_repo(repo, texture_dir, raw))
        else:
            dependencies.add(_resolve_inside_repo(repo, asset_dir, raw))


def _collect_urdf_dependencies(repo: Path, urdf_path: Path, dependencies: set[Path]) -> None:
    try:
        root = ET.parse(urdf_path).getroot()
    except ET.ParseError as exc:
        raise RuntimeError(f"cannot parse URDF dependency {urdf_path}") from exc
    for element in root.iter():
        raw = element.get("filename")
        if raw:
            dependencies.add(_resolve_inside_repo(repo, urdf_path.parent, raw))


def _collect_obj_dependencies(repo: Path, obj_path: Path, dependencies: set[Path]) -> None:
    with obj_path.open("r", encoding="utf-8", errors="strict") as stream:
        for line in stream:
            stripped = line.strip()
            if stripped.startswith("mtllib "):
                raw = stripped.split(maxsplit=1)[1]
                dependencies.add(_resolve_inside_repo(repo, obj_path.parent, raw))


def _discover_dependencies(
    repo: Path,
    records: Sequence[dict[str, Any]],
    hand_xml: Path,
) -> list[Path]:
    dependencies: set[Path] = {hand_xml}
    xml_candidates: set[Path] = {hand_xml}
    urdf_candidates: set[Path] = set()
    obj_candidates: set[Path] = set()
    for raw_scene in sorted({str(record["scene_path"]) for record in records}):
        scene_path = _resolve_inside_repo(repo, repo, raw_scene)
        dependencies.add(scene_path)
        loaded = np.load(scene_path, allow_pickle=True)
        try:
            scene = loaded.item()
        finally:
            if hasattr(loaded, "close"):
                loaded.close()
        if not isinstance(scene, dict) or not isinstance(scene.get("scene"), dict):
            raise RuntimeError(f"invalid scene fixture: {scene_path}")
        for raw_dependency in _walk_path_values(scene["scene"]):
            dependency = _resolve_inside_repo(repo, scene_path.parent, raw_dependency)
            dependencies.add(dependency)
            suffix = dependency.suffix.lower()
            if suffix == ".xml":
                xml_candidates.add(dependency)
            elif suffix == ".urdf":
                urdf_candidates.add(dependency)
            elif suffix == ".obj":
                obj_candidates.add(dependency)

    visited_xml: set[Path] = set()
    for xml_path in sorted(xml_candidates):
        _collect_xml_dependencies(repo, xml_path, dependencies, visited_xml)
    for urdf_path in sorted(urdf_candidates):
        _collect_urdf_dependencies(repo, urdf_path, dependencies)
    for obj_path in sorted(obj_candidates | {path for path in dependencies if path.suffix.lower() == ".obj"}):
        _collect_obj_dependencies(repo, obj_path, dependencies)
    return sorted(dependencies, key=lambda path: path.relative_to(repo).as_posix())


def _write_tar(repo: Path, dependencies: Sequence[Path], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.is_symlink():
        raise RuntimeError(f"refusing to overwrite fixture tar: {output}")
    temporary = output.with_name(f".{output.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with tarfile.open(temporary, mode="w", format=tarfile.PAX_FORMAT) as archive:
            for source in dependencies:
                archive.add(
                    source,
                    arcname=source.relative_to(repo).as_posix(),
                    recursive=False,
                )
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()


def _extract_tar_exact(tar_path: Path, destination: Path, expected: set[str]) -> None:
    if destination.exists() or destination.is_symlink():
        raise RuntimeError(f"refusing to reuse local asset destination: {destination}")
    destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(tar_path, mode="r") as archive:
        members = archive.getmembers()
        names = {member.name for member in members}
        if names != expected or len(members) != len(expected):
            raise RuntimeError("tar member set differs from dependency manifest")
        for member in members:
            pure = PurePosixPath(member.name)
            if (
                not member.isfile()
                or pure.is_absolute()
                or ".." in pure.parts
                or "." in pure.parts
            ):
                raise RuntimeError(f"unsafe fixture tar member: {member.name!r}")
            extracted = destination / Path(*pure.parts)
            extracted.parent.mkdir(parents=True, exist_ok=True)
            source_stream = archive.extractfile(member)
            if source_stream is None:
                raise RuntimeError(f"cannot read fixture tar member: {member.name}")
            with source_stream, extracted.open("xb") as output_stream:
                shutil.copyfileobj(source_stream, output_stream, length=1024 * 1024)


def _load_selection(path: Path, repo: Path) -> tuple[Path, list[dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as stream:
        document = json.load(stream)
    if (
        not isinstance(document, dict)
        or document.get("kind") != "dexonomy-eval-fastpath-selection"
        or Path(str(document.get("repo"))).resolve() != repo
        or not isinstance(document.get("records"), list)
    ):
        raise RuntimeError(f"invalid frozen selection: {path}")
    input_root = Path(str(document.get("input_root"))).resolve()
    records = [dict(item) for item in document["records"]]
    if len(records) != 256:
        raise RuntimeError(f"this gate requires the frozen 256 records, got {len(records)}")
    eval_lab._validate_selection(repo, input_root, records, max_records=256)
    return input_root, records


def _load_oracle(
    report_path: Path,
    selection_manifest: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    with report_path.open("r", encoding="utf-8") as stream:
        report = json.load(stream)
    if (
        report.get("kind") != "dexonomy-eval-fastpath-benchmark"
        or report.get("status") != "passed"
        or not report.get("all_exact")
        or report.get("selection_sha256") != _sha256_file(selection_manifest)
    ):
        raise RuntimeError(f"oracle report is not an exact matching run: {report_path}")
    fresh_end = [run for run in report["eval_runs"] if run.get("phase") == "fresh_end_repeat_1"]
    chunk2 = [
        run
        for run in report["eval_runs"]
        if run.get("variant") == "scene_cache_chunk-2_fifo" and run.get("workers") == 16
    ]
    if len(fresh_end) != 1 or len(chunk2) != 1:
        raise RuntimeError("oracle report lacks unique warm fresh-end/chunk2 runs")
    result_path = Path(str(fresh_end[0]["result_path"]))
    if _sha256_file(result_path) != fresh_end[0]["result_sha256"]:
        raise RuntimeError(f"oracle result digest changed: {result_path}")
    with result_path.open("r", encoding="utf-8") as stream:
        result_document = json.load(stream)
    return list(result_document["records"]), fresh_end[0], chunk2[0]


def _compare_to_serialized_oracle(
    oracle: Sequence[dict[str, Any]],
    candidate: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    oracle_by_path = {record["input_relative"]: record for record in oracle}
    candidate_by_path = {
        record["input_relative"]: eval_lab._serializable_result(record)
        for record in candidate
    }
    mismatches: list[dict[str, Any]] = []
    if set(oracle_by_path) != set(candidate_by_path):
        mismatches.append(
            {
                "kind": "path-set",
                "missing": sorted(set(oracle_by_path) - set(candidate_by_path)),
                "extra": sorted(set(candidate_by_path) - set(oracle_by_path)),
            }
        )
    keys = ("input_relative", "success", "state_qpos", "control_qpos", "error")
    for logical in sorted(set(oracle_by_path) & set(candidate_by_path)):
        left = {key: oracle_by_path[logical][key] for key in keys}
        right = {key: candidate_by_path[logical][key] for key in keys}
        if left != right:
            mismatches.append(
                {"kind": "value", "input_relative": logical, "oracle": left, "candidate": right}
            )
    return {
        "exact": not mismatches,
        "record_count": len(candidate),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def _validate_launch(args: argparse.Namespace) -> tuple[Path, Path]:
    repo = args.repo.expanduser().resolve()
    if repo != DEFAULT_REPO or not (repo / "dexonomy").is_dir():
        raise RuntimeError(f"unexpected repository root: {repo}")
    if os.environ.get("SLURM_JOB_ID") != str(args.expected_slurm_job_id):
        raise RuntimeError(
            f"must run in Slurm job {args.expected_slurm_job_id}; "
            f"got {os.environ.get('SLURM_JOB_ID')!r}"
        )
    host = socket.gethostname().split(".", 1)[0]
    if host != args.expected_host:
        raise RuntimeError(f"expected host {args.expected_host}, got {host}")
    if args.workers != 16 or args.cache_chunk_size != 2:
        raise RuntimeError("this bounded gate fixes chunk2/FIFO at 16 workers")
    source_manifest = args.selection_manifest.expanduser().resolve()
    oracle_report = args.oracle_report.expanduser().resolve()
    if not source_manifest.is_file() or not oracle_report.is_file():
        raise RuntimeError("selection manifest and oracle report must exist")
    allowed = (repo / ALLOWED_OUTPUT_RELATIVE).resolve()
    output_root = args.output_root.expanduser().resolve()
    try:
        output_root.relative_to(allowed)
    except ValueError as exc:
        raise RuntimeError(f"output root escapes accel lab: {output_root}") from exc
    if not args.run_id or args.run_id in {".", ".."} or "/" in args.run_id:
        raise RuntimeError(f"unsafe run-id: {args.run_id!r}")
    run_root = output_root / args.run_id
    if run_root.exists() or run_root.is_symlink():
        raise RuntimeError(f"refusing to overwrite run output: {run_root}")
    return repo, run_root


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--selection-manifest", required=True, type=Path)
    parser.add_argument("--oracle-report", required=True, type=Path)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_REPO / ALLOWED_OUTPUT_RELATIVE / "eval_local_assets",
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--cache-chunk-size", type=int, default=2)
    parser.add_argument(
        "--fair-bracket",
        action="store_true",
        help="run remote -> local -> remote with identical chunk2/FIFO/w16 pools",
    )
    parser.add_argument("--expected-slurm-job-id", required=True)
    parser.add_argument("--expected-host", default="crane5")
    parser.add_argument(
        "--hand-xml", type=Path, default=DEFAULT_REPO / "assets/hand/sharpa/right.xml"
    )
    return parser


def _runtime_snapshot() -> dict[str, Any]:
    return {
        "unix_seconds": time.time(),
        "monotonic_seconds": time.monotonic(),
        "load_average_1_5_15": list(os.getloadavg()),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "cpu_affinity_count": len(os.sched_getaffinity(0)),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    repo, run_root = _validate_launch(args)
    selection_manifest = args.selection_manifest.expanduser().resolve()
    oracle_report = args.oracle_report.expanduser().resolve()
    hand_xml = args.hand_xml.expanduser().resolve()
    input_root, records = _load_selection(selection_manifest, repo)
    oracle, warm_fresh, warm_chunk2 = _load_oracle(oracle_report, selection_manifest)
    run_root.mkdir(parents=True, exist_ok=False)
    local_root = Path(f"/tmp/dexonomy_eval_assets_{args.expected_slurm_job_id}_{args.run_id}")
    if local_root.exists() or local_root.is_symlink():
        raise RuntimeError(f"refusing to reuse job-local fixture: {local_root}")

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "dexonomy-eval-local-assets-benchmark",
        "status": "staging",
        "run_root": str(run_root),
        "hardware": {
            "hostname": platform.node(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "python": sys.version,
            "numpy": np.__version__,
        },
        "script_sha256": _sha256_file(SCRIPT_PATH),
        "selection_manifest": str(selection_manifest),
        "selection_manifest_sha256": _sha256_file(selection_manifest),
        "oracle_report": str(oracle_report),
        "oracle_report_sha256": _sha256_file(oracle_report),
        "record_count": len(records),
        "scene_count": len({record["scene_path"] for record in records}),
        "fixed_config": {"variant": "scene_cache_chunk-2_fifo", "workers": 16},
        "fair_bracket_requested": bool(args.fair_bracket),
        "remote_warm_reference": {
            "fair_fresh_end_wall_seconds": warm_fresh["wall_seconds"],
            "same_config_chunk2_wall_seconds": warm_chunk2["wall_seconds"],
        },
    }
    _atomic_json(run_root / "report.partial.json", report)

    try:
        phase = time.perf_counter()
        dependencies = _discover_dependencies(repo, records, hand_xml)
        discovery_seconds = time.perf_counter() - phase
        dependency_manifest = [
            {
                "path": path.relative_to(repo).as_posix(),
                "size": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
            for path in dependencies
        ]
        manifest_path = run_root / "fixture" / "asset-manifest.json"
        _atomic_json(
            manifest_path,
            {
                "schema_version": SCHEMA_VERSION,
                "kind": "dexonomy-eval-local-asset-fixture",
                "repo": str(repo),
                "selection_manifest": str(selection_manifest),
                "files": dependency_manifest,
            },
        )
        tar_path = run_root / "fixture" / "selected-256-assets.tar"
        phase = time.perf_counter()
        _write_tar(repo, dependencies, tar_path)
        tar_build_seconds = time.perf_counter() - phase
        phase = time.perf_counter()
        _extract_tar_exact(
            tar_path,
            local_root,
            {item["path"] for item in dependency_manifest},
        )
        extract_seconds = time.perf_counter() - phase

        phase = time.perf_counter()
        staged_mismatches: list[dict[str, str]] = []
        for item in dependency_manifest:
            source = repo / item["path"]
            local = local_root / item["path"]
            if (
                not local.is_file()
                or local.stat().st_size != item["size"]
                or _sha256_file(local) != item["sha256"]
                or not _files_equal(source, local)
            ):
                staged_mismatches.append(
                    {"path": item["path"], "source": str(source), "local": str(local)}
                )
        verification_seconds = time.perf_counter() - phase
        if staged_mismatches:
            raise RuntimeError(f"staged asset mismatch count: {len(staged_mismatches)}")

        staging = {
            "excluded_from_hot_timing": True,
            "dependency_discovery_seconds": discovery_seconds,
            "tar_build_seconds": tar_build_seconds,
            "tar_extract_seconds": extract_seconds,
            "byte_verification_seconds": verification_seconds,
            "total_staging_seconds": (
                discovery_seconds + tar_build_seconds + extract_seconds + verification_seconds
            ),
            "dependency_count": len(dependencies),
            "dependency_bytes": sum(item["size"] for item in dependency_manifest),
            "all_files_byte_identical": True,
            "mismatch_count": 0,
            "asset_manifest": str(manifest_path),
            "asset_manifest_sha256": _sha256_file(manifest_path),
            "tar": str(tar_path),
            "tar_bytes": tar_path.stat().st_size,
            "tar_sha256": _sha256_file(tar_path),
            "job_local_root": str(local_root),
        }
        report["staging"] = staging
        report["status"] = "evaluating"
        _atomic_json(run_root / "report.partial.json", report)

        local_records: list[dict[str, Any]] = []
        scene_mapping: dict[str, str] = {}
        for record in records:
            original_scene = Path(str(record["scene_path"])).resolve()
            local_scene = local_root / original_scene.relative_to(repo)
            scene_mapping[str(original_scene)] = str(local_scene)
            local_record = dict(record)
            local_record["scene_path"] = str(local_scene)
            local_records.append(local_record)
        local_hand_xml = local_root / hand_xml.relative_to(repo)
        with oracle_report.open("r", encoding="utf-8") as stream:
            remote_eval_cfg = dict(json.load(stream)["eval_config"])
        local_eval_cfg = dict(remote_eval_cfg)
        local_eval_cfg["hand_xml"] = str(local_hand_xml)

        phase_specs: list[tuple[str, Sequence[dict[str, Any]], dict[str, Any]]] = []
        if args.fair_bracket:
            phase_specs.append(("remote_before", records, remote_eval_cfg))
        phase_specs.append(("local", local_records, local_eval_cfg))
        if args.fair_bracket:
            phase_specs.append(("remote_after", records, remote_eval_cfg))

        bracket_runs: list[dict[str, Any]] = []
        for ordinal, (asset_mode, phase_records, phase_cfg) in enumerate(phase_specs):
            before = _runtime_snapshot()
            results, summary = eval_lab._run_eval_mode(
                repo,
                phase_records,
                phase_cfg,
                mode="scene_cache",
                workers=args.workers,
                cache_chunk_size=args.cache_chunk_size,
                cache_schedule="fifo",
                cost_by_record={},
            )
            after = _runtime_snapshot()
            exactness = _compare_to_serialized_oracle(oracle, results)
            summary["asset_mode"] = asset_mode
            summary["bracket_ordinal"] = ordinal
            summary["runtime_before"] = before
            summary["runtime_after"] = after
            summary["record_timing_sums"] = eval_lab._aggregate_record_timings(results)
            summary["error_count"] = sum(result["error"] is not None for result in results)
            summary["success_count"] = sum(result["success"] is True for result in results)
            summary["exactness_to_warm_fresh_oracle"] = exactness
            if asset_mode == "local":
                summary["scene_path_mapping"] = scene_mapping
            result_path = (
                run_root
                / "eval_results"
                / f"{ordinal:03d}-{asset_mode}-chunk2-fifo-workers-016.json"
            )
            _atomic_json(
                result_path,
                {
                    "summary": summary,
                    "records": [
                        eval_lab._serializable_result(result) for result in results
                    ],
                },
            )
            summary["result_path"] = str(result_path)
            summary["result_sha256"] = _sha256_file(result_path)
            bracket_runs.append(summary)
            report["bracket_runs"] = bracket_runs
            _atomic_json(run_root / "report.partial.json", report)

        local_run = next(run for run in bracket_runs if run["asset_mode"] == "local")
        local_wall = float(local_run["wall_seconds"])
        fair_fresh_wall = float(warm_fresh["wall_seconds"])
        if args.fair_bracket:
            remote_runs = [run for run in bracket_runs if run["asset_mode"].startswith("remote_")]
            remote_walls = sorted(float(run["wall_seconds"]) for run in remote_runs)
            remote_wall = (remote_walls[0] + remote_walls[1]) / 2.0
            remote_reference_kind = "same-bracket-two-endpoint-median"
        else:
            remote_runs = []
            remote_walls = [float(warm_chunk2["wall_seconds"])]
            remote_wall = remote_walls[0]
            remote_reference_kind = "prior-warm-run"
        savings = remote_wall - local_wall
        report["local_eval"] = local_run
        report["comparison"] = {
            "remote_reference_kind": remote_reference_kind,
            "remote_endpoint_wall_seconds": remote_walls,
            "remote_median_wall_seconds": remote_wall,
            "local_wall_seconds": local_wall,
            "local_speedup_vs_remote_median": remote_wall / local_wall,
            "local_speedup_vs_prior_fair_remote_fresh_end": fair_fresh_wall / local_wall,
            "seconds_saved_per_256_vs_remote_median": savings,
            "staging_break_even_256_batches": (
                staging["total_staging_seconds"] / savings if savings > 0 else None
            ),
            "staging_amortization_note": (
                "fixture discovery/build/extract/verify is excluded from hot timing; "
                "break-even is reported only when measured hot savings are positive"
            ),
        }
        report["all_exact"] = bool(
            staging["all_files_byte_identical"]
            and all(
                run["exactness_to_warm_fresh_oracle"]["exact"]
                for run in bracket_runs
            )
        )
        report["status"] = "passed" if report["all_exact"] else "failed"
        report["finished_unix_seconds"] = time.time()
        _atomic_json(run_root / "report.json", report)
        return 0 if report["all_exact"] else 2
    except BaseException as exc:
        report["status"] = "error"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        report["finished_unix_seconds"] = time.time()
        _atomic_json(run_root / "report.json", report)
        raise
    finally:
        if local_root.exists() and local_root.is_dir() and local_root.parent == Path("/tmp"):
            shutil.rmtree(local_root)


if __name__ == "__main__":
    raise SystemExit(main())
