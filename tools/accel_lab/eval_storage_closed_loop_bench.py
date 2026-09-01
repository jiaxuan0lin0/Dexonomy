#!/usr/bin/env python3
"""Replay an exact 256-record init->grasp->eval->catalog storage loop.

No optimization or simulation is run.  Completed production markers, exact
symlink targets, and the committed production catalog are used to reconstruct
an immutable truth fixture.  Timed legacy and candidate paths then consume only
that fixture:

legacy: small init files -> individual grasp files -> eval/template symlinks
        -> append-only template catalog -> repeated tree-scan checkpoint counts
candidate: packed init -> grasp result bundle -> eval commit + eligible manifest
           -> bounded ingress materialization -> append-only template catalog
           -> manifest/index checkpoint counts

The bounded ingress step is reported explicitly because the current catalog
publisher accepts filesystem paths rather than result-bundle references.  All
payload/order/bitmap/set/catalog comparisons are bit exact.  Critical atomic
publication crash points are replayed after the hot timing and excluded from it.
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
import time
from typing import Any, Callable, Iterable, Iterator, Sequence


SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_REPO = SCRIPT_PATH.parents[2]
if str(DEFAULT_REPO) not in sys.path:
    sys.path.insert(0, str(DEFAULT_REPO))

import numpy as np

from dexonomy.util.eval_result_bundle import (
    EligibleTemplateManifest,
    EvalCommitBuilder,
    EvalCommitReader,
    create_eligible_template_manifest,
    process_result_bundle_for_eval,
    template_eligible,
)
from dexonomy.util.file_util import load_yaml
from dexonomy.util.grasp_result_bundle import (
    GraspResultBuilder,
    GraspResultBundleReader,
    process_input_bundle,
)
from dexonomy.util.packed_dataset import PackedBundleReader, PackedDatasetManifest
from dexonomy.util.template_catalog import TemplateCatalogReader
from tools.exact_npy_dataset import DATASET_MANIFEST, build_dataset
from tools.template_catalog import publish_template_epoch


ALLOWED_OUTPUT_RELATIVE = Path("output/optimization/crane5_accel_lab")
SCHEMA_VERSION = 1
DEFAULT_EPOCH_ROOT = (
    DEFAULT_REPO
    / "output/production/sharpa_dgn_full_e10_catalog_v3_onegpu"
    / "families/25_26_Sphere_4_Finger/epochs/epoch_00"
)


class GateError(RuntimeError):
    """The source state or an exactness invariant is ambiguous/false."""


class InjectedCrash(RuntimeError):
    pass


class OneShotFault:
    def __init__(self, target: str):
        self.target = target
        self.triggered = False

    def __call__(self, point: str, _context: dict[str, object]) -> None:
        if point == self.target and not self.triggered:
            self.triggered = True
            raise InjectedCrash(point)


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise GateError(message)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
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


def _copy_exact(source: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.is_symlink():
        raise GateError(f"refusing to overwrite fixture/output: {output}")
    temporary = output.with_name(f".{output.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with source.open("rb") as input_stream, temporary.open("xb") as output_stream:
            shutil.copyfileobj(input_stream, output_stream, length=1024 * 1024)
            output_stream.flush()
            os.fsync(output_stream.fileno())
        os.link(temporary, output)
        temporary.unlink()
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_exact(payload: bytes, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.is_symlink():
        raise GateError(f"refusing to overwrite fixture/output: {output}")
    temporary = output.with_name(f".{output.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, output)
        temporary.unlink()
    finally:
        if temporary.exists():
            temporary.unlink()


def _iter_npy(root: Path) -> Iterator[Path]:
    for directory, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            if name.endswith(".npy"):
                yield Path(directory, name)


def _lexists(path: Path) -> bool:
    return os.path.lexists(path)


def _validate_exact_link(link: Path, target: Path, label: str) -> None:
    _require(_lexists(link), f"missing {label}: {link}")
    _require(link.is_symlink(), f"{label} is not a symlink: {link}")
    try:
        resolved = link.resolve(strict=True)
    except FileNotFoundError as exc:
        raise GateError(f"broken {label}: {link}") from exc
    _require(resolved == target.resolve(), f"{label} target mismatch: {link} -> {resolved}")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    _require(isinstance(value, dict), f"JSON root is not an object: {path}")
    return value


def _first_bracket_timestamp(path: Path) -> float:
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            start = line.find("[20")
            if start < 0:
                continue
            wall = line[start + 1 : start + 20]
            try:
                return time.mktime(time.strptime(wall, "%Y-%m-%d %H:%M:%S"))
            except ValueError:
                continue
    raise GateError(f"no leading wall timestamp in production log: {path}")


def _production_scan_scale_evidence(
    epoch_root: Path,
    catalog_path: Path,
    checkpoint_path: Path,
) -> dict[str, Any]:
    init_logs = sorted((epoch_root / "log").glob("init_*/main.log"))
    _require(init_logs, "source has no init main logs")
    init_finish = max(init_logs, key=lambda path: path.stat().st_mtime)
    grasp_main = epoch_root / "log/grasp_admm_0/main.log"
    eval_main = epoch_root / "log/eval_0/main.log"
    grasp_orchestrator = epoch_root / "orchestrator_logs/grasp_barrier.log"
    grasp_marker = epoch_root / "grasp_data/wave_000000/.grasp-complete.json"
    eval_marker = epoch_root / "grasp_data/wave_000000/.eval-complete.json"
    for required in (
        grasp_main,
        eval_main,
        grasp_orchestrator,
        grasp_marker,
        eval_marker,
    ):
        _require(required.is_file(), f"missing production timing evidence: {required}")
    intervals = {
        "init_finish_to_grasp_dispatch": {
            "seconds": _first_bracket_timestamp(grasp_orchestrator)
            - init_finish.stat().st_mtime,
            "start_evidence": str(init_finish.resolve()),
            "end_evidence": str(grasp_orchestrator.resolve()),
            "scans_in_code_path": "_count_npy(init), then _pending_count(init,path_log)",
        },
        "grasp_generation_finish_to_marker": {
            "seconds": grasp_marker.stat().st_mtime - grasp_main.stat().st_mtime,
            "start_evidence": str(grasp_main.resolve()),
            "end_evidence": str(grasp_marker.resolve()),
            "scans_in_code_path": "_pending_count(init,path_log), then _count_npy(grasp wave)",
        },
        "eval_finish_to_marker": {
            "seconds": eval_marker.stat().st_mtime - eval_main.stat().st_mtime,
            "start_evidence": str(eval_main.resolve()),
            "end_evidence": str(eval_marker.resolve()),
            "scans_in_code_path": "_pending_count(grasp,path_log), then _count_npy(grasp wave)",
        },
        "catalog_publish_to_checkpoint_file": {
            "seconds": checkpoint_path.stat().st_mtime - catalog_path.stat().st_mtime,
            "start_evidence": str(catalog_path.resolve()),
            "end_evidence": str(checkpoint_path.resolve()),
            "scans_in_code_path": (
                "four sequential _count_npy walks: init, grasp, success, staged_templates"
            ),
        },
    }
    _require(
        all(item["seconds"] >= 0 for item in intervals.values()),
        f"production scan evidence has negative interval: {intervals}",
    )
    return {
        "pipeline_code": str((DEFAULT_REPO / "tools/run_epoch_pipeline.py").resolve()),
        "intervals": intervals,
        "interpretation": (
            "observed production wall brackets, not isolated scan benchmarks; code audit "
            "identifies the recursive scan calls inside each bracket"
        ),
    }


def _source_state(epoch_root: Path) -> dict[str, Any]:
    family_root = epoch_root.parent.parent
    family_name = family_root.name
    parts = family_name.split("_", 1)
    _require(len(parts) == 2 and parts[0].isdigit(), f"unexpected family root: {family_root}")
    template_name = parts[1]
    checkpoint_path = epoch_root / "checkpoint.json"
    checkpoint = _read_json(checkpoint_path)
    grasp_marker = _read_json(epoch_root / "grasp_data/wave_000000/.grasp-complete.json")
    eval_marker = _read_json(epoch_root / "grasp_data/wave_000000/.eval-complete.json")
    _require(checkpoint.get("status") == "completed", "epoch checkpoint is not completed")
    _require(checkpoint.get("epoch") == 0, "source checkpoint is not Epoch 0")
    counts = checkpoint.get("counts")
    _require(isinstance(counts, dict), "source checkpoint has no counts")
    _require(
        grasp_marker.get("output_count") == counts.get("grasp"),
        "grasp completion count differs from checkpoint",
    )
    _require(
        eval_marker.get("input_count") == counts.get("grasp"),
        "eval completion count differs from grasp count",
    )
    _require(
        counts.get("success") == counts.get("staged_templates"),
        "success/staged template totals differ; eligibility cannot be inferred safely",
    )
    waves = sorted(path.name for path in (epoch_root / "grasp_data").glob("wave_*") if path.is_dir())
    _require(waves == ["wave_000000"], f"source has ambiguous grasp waves: {waves}")

    init_markers = []
    for marker_path in sorted((epoch_root / "stage_markers/init").glob("*.json")):
        marker = _read_json(marker_path)
        if marker.get("template") == template_name:
            init_markers.append((marker_path, marker))
    _require(len(init_markers) == 1, f"expected one completed init marker for {template_name}")
    _require("completed_at" in init_markers[0][1], "selected init marker is not completed")

    eval_config_path = epoch_root / "log/eval_0/.hydra/config.yaml"
    eval_config = load_yaml(str(eval_config_path))
    _require(eval_config.get("tmpl_upd_mode") != "disabled", "template updates were disabled")
    tmpl_max_evo = eval_config.get("tmpl_max_evo")
    _require(type(tmpl_max_evo) is int, "source tmpl_max_evo is not an integer")
    expected_grasp = (epoch_root / "grasp_data/wave_000000").resolve()
    expected_success = (epoch_root / "succ_grasp/wave_000000").resolve()
    expected_staged = (epoch_root / "staged_new_tmpl/waves/wave_000000").resolve()
    _require(
        Path(str(eval_config.get("grasp_dir"))).resolve() == expected_grasp,
        "eval config grasp_dir differs from source wave",
    )
    _require(
        Path(str(eval_config.get("succ_grasp_dir"))).resolve() == expected_success,
        "eval config success directory differs from source",
    )
    _require(
        Path(str(eval_config.get("new_tmpl_dir"))).resolve() == expected_staged,
        "eval config template directory differs from source",
    )

    catalog_path = family_root / str(checkpoint["published_catalog"])
    _require(catalog_path.is_file() and not catalog_path.is_symlink(), "published catalog is missing")
    _require(_sha256_file(catalog_path) == checkpoint["published_catalog_sha256"], "catalog SHA changed")
    with TemplateCatalogReader(catalog_path) as reader:
        _require(reader.catalog_id == checkpoint["published_catalog_id"], "catalog ID changed")
        _require(reader.record_count == counts["published_templates_total"], "catalog count changed")

    catalog_mtime = catalog_path.stat().st_mtime
    checkpoint_mtime = checkpoint_path.stat().st_mtime
    _require(checkpoint_mtime >= catalog_mtime, "checkpoint predates its published catalog")
    production_scan_scale = _production_scan_scale_evidence(
        epoch_root, catalog_path, checkpoint_path
    )

    return {
        "family_root": str(family_root.resolve()),
        "template_name": template_name,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "checkpoint_completed_at_field": checkpoint.get("completed_at"),
        "checkpoint_file_mtime_unix_seconds": checkpoint_mtime,
        "grasp_marker": str((epoch_root / "grasp_data/wave_000000/.grasp-complete.json").resolve()),
        "eval_marker": str((epoch_root / "grasp_data/wave_000000/.eval-complete.json").resolve()),
        "init_marker": str(init_markers[0][0].resolve()),
        "eval_config": str(eval_config_path.resolve()),
        "eval_config_id": _sha256_file(eval_config_path),
        "tmpl_max_evo": tmpl_max_evo,
        "template_updates_enabled": True,
        "catalog": str(catalog_path.resolve()),
        "catalog_id": checkpoint["published_catalog_id"],
        "catalog_file_mtime_unix_seconds": catalog_mtime,
        "catalog_publish_to_checkpoint_file_seconds": checkpoint_mtime - catalog_mtime,
        "catalog_checkpoint_timing_note": (
            "checkpoint.completed_at is evaluated before the four _count_npy calls; "
            "catalog/checkpoint file mtimes bound the complete post-catalog interval"
        ),
        "production_scan_scale_evidence": production_scan_scale,
        "counts": counts,
    }


def _classify_record(epoch_root: Path, init_root: Path, init_path: Path) -> dict[str, Any]:
    _require(init_path.is_file() and not init_path.is_symlink(), f"invalid init record: {init_path}")
    logical = init_path.relative_to(init_root).as_posix()
    grasp = epoch_root / "grasp_data/wave_000000" / logical
    success_link = epoch_root / "succ_grasp/wave_000000" / logical
    eligible_link = epoch_root / "staged_new_tmpl/waves/wave_000000" / logical
    has_grasp = _lexists(grasp)
    if has_grasp:
        _require(grasp.is_file() and not grasp.is_symlink(), f"invalid grasp record: {grasp}")
        eval_success = _lexists(success_link)
        eligible = _lexists(eligible_link)
        if eval_success:
            _validate_exact_link(success_link, grasp, "eval-success link")
        if eligible:
            _validate_exact_link(eligible_link, grasp, "eligible-template link")
        _require(not eligible or eval_success, f"eligible grasp is not eval-success: {logical}")
        category = "eval_success_eligible" if eval_success and eligible else "eval_failure"
        if eval_success and not eligible:
            category = "eval_success_ineligible"
    else:
        _require(not _lexists(success_link), f"no-output init has a success link: {logical}")
        _require(not _lexists(eligible_link), f"no-output init has an eligible link: {logical}")
        eval_success = eligible = False
        category = "no_output"
    return {
        "logical_path": logical,
        "category": category,
        "init_source": str(init_path.resolve()),
        "grasp_source": str(grasp.resolve()) if has_grasp else None,
        "grasp_output": has_grasp,
        "eval_success": eval_success,
        "eligible": eligible,
    }


def _select_truth(
    epoch_root: Path,
    source_state: dict[str, Any],
    quotas: dict[str, int],
) -> tuple[list[dict[str, Any]], int]:
    init_root = epoch_root / "init_data"
    template_root = init_root / source_state["template_name"]
    _require(template_root.is_dir() and not template_root.is_symlink(), "template init root is missing")
    selected: dict[str, list[dict[str, Any]]] = {key: [] for key in quotas}
    scanned = 0
    for path in _iter_npy(template_root):
        scanned += 1
        record = _classify_record(epoch_root, init_root, path)
        category = record["category"]
        if category in selected and len(selected[category]) < quotas[category]:
            selected[category].append(record)
        if all(len(selected[key]) == quotas[key] for key in quotas):
            break
    short = {key: (len(selected[key]), quotas[key]) for key in quotas if len(selected[key]) != quotas[key]}
    _require(not short, f"insufficient unambiguous source states: {short}")
    records = sorted(
        (record for values in selected.values() for record in values),
        key=lambda item: item["logical_path"],
    )
    _require(len(records) == sum(quotas.values()), "selection count mismatch")
    _require(len({record["logical_path"] for record in records}) == len(records), "duplicate selection")
    return records, scanned


def _stage_truth(
    run_root: Path,
    records: list[dict[str, Any]],
    source_state: dict[str, Any],
) -> dict[str, Any]:
    fixture = run_root / "fixture"
    init_fixture = fixture / "init_source"
    grasp_fixture = fixture / "grasp_truth"
    started = time.perf_counter()
    for record in records:
        logical = Path(*PurePosixPath(record["logical_path"]).parts)
        init_output = init_fixture / logical
        _copy_exact(Path(record["init_source"]), init_output)
        record["init_fixture"] = str(init_output)
        record["init_sha256"] = _sha256_file(init_output)
        _require(record["init_sha256"] == _sha256_file(Path(record["init_source"])), "init copy mismatch")
        if record["grasp_output"]:
            grasp_output = grasp_fixture / logical
            _copy_exact(Path(record["grasp_source"]), grasp_output)
            record["grasp_fixture"] = str(grasp_output)
            record["grasp_sha256"] = _sha256_file(grasp_output)
            _require(
                record["grasp_sha256"] == _sha256_file(Path(record["grasp_source"])),
                "grasp truth copy mismatch",
            )
            data = np.load(grasp_output, allow_pickle=True).item()
            _require(isinstance(data, dict), f"grasp payload is not dict: {grasp_output}")
            condition = template_eligible(
                data,
                template_updates_enabled=source_state["template_updates_enabled"],
                tmpl_max_evo=source_state["tmpl_max_evo"],
            )
            _require(
                record["eligible"] == (record["eval_success"] and condition),
                f"source eligible link disagrees with original predicate: {record['logical_path']}",
            )
        else:
            record["grasp_fixture"] = None
            record["grasp_sha256"] = None
    _atomic_json(fixture / "truth.json", {"source_state": source_state, "records": records})
    return {
        "excluded_from_hot_timing": True,
        "seconds": time.perf_counter() - started,
        "init_root": str(init_fixture),
        "grasp_root": str(grasp_fixture),
        "record_count": len(records),
        "grasp_output_count": sum(record["grasp_output"] for record in records),
        "eval_success_count": sum(record["eval_success"] for record in records),
        "eligible_count": sum(record["eligible"] for record in records),
        "truth_manifest": str(fixture / "truth.json"),
        "truth_manifest_sha256": _sha256_file(fixture / "truth.json"),
    }


def _validate_production_catalog(records: list[dict[str, Any]], catalog_path: Path) -> dict[str, Any]:
    selected = {record["logical_path"]: record for record in records}
    found: dict[str, int] = {}
    with TemplateCatalogReader(catalog_path) as reader:
        for ref in reader.iter_refs():
            if ref.logical_path in selected:
                found[ref.logical_path] = ref.global_id
        expected = {record["logical_path"] for record in records if record["eligible"]}
        _require(set(found) == expected, "production catalog membership differs from eligible truth")
        for logical in sorted(found):
            record = selected[logical]
            payload = reader.read_raw(found[logical])
            _require(hashlib.sha256(payload).hexdigest() == record["grasp_sha256"], f"catalog payload mismatch: {logical}")
            record["production_catalog_global_id"] = found[logical]
    return {"exact": True, "matched_count": len(found), "global_ids": found}


def _timed(callable_: Callable[[], Any]) -> tuple[Any, float]:
    started = time.perf_counter()
    value = callable_()
    return value, time.perf_counter() - started


def _legacy_init_read(init_root: Path, records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    expected = {record["logical_path"]: record["init_sha256"] for record in records}
    actual: dict[str, str] = {}
    for path in _iter_npy(init_root):
        logical = path.relative_to(init_root).as_posix()
        actual[logical] = _sha256_file(path)
    _require(actual == expected, "legacy init small-file enumeration differs from truth")
    return {"record_count": len(actual), "all_raw_exact": True}


def _write_legacy_path_log(path: Path, sources: Iterable[Path]) -> int:
    """Write the absolute-path completion log consumed by pipeline _pending_count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("x", encoding="utf-8") as stream:
        for source in sources:
            stream.write(str(source.resolve()))
            stream.write("\n")
            count += 1
    return count


def _legacy_grasp_materialize(
    root: Path,
    records: Sequence[dict[str, Any]],
    init_root: Path,
    path_log: Path,
) -> dict[str, Any]:
    written = 0
    for record in records:
        if not record["grasp_output"]:
            continue
        output = root / Path(*PurePosixPath(record["logical_path"]).parts)
        # Mirror the original per-result small-file publication: create the
        # final file directly and close it.  Do not give legacy the candidate
        # transaction's fsync/hard-link semantics, and do not charge it for
        # fixture durability work performed before hot timing.
        output.parent.mkdir(parents=True, exist_ok=True)
        with Path(record["grasp_fixture"]).open("rb") as source, output.open("xb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
        written += 1
    processed = _write_legacy_path_log(
        path_log,
        (
            init_root / Path(*PurePosixPath(record["logical_path"]).parts)
            for record in records
        ),
    )
    return {
        "processed_count": processed,
        "output_count": written,
        "no_output_count": len(records) - written,
    }


def _legacy_eval_links(
    grasp_root: Path,
    success_root: Path,
    staged_wave: Path,
    records: Sequence[dict[str, Any]],
    path_log: Path,
) -> dict[str, Any]:
    success_count = eligible_count = 0
    for record in records:
        logical = Path(*PurePosixPath(record["logical_path"]).parts)
        source = grasp_root / logical
        if record["eval_success"]:
            output = success_root / logical
            output.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(os.path.relpath(source, output.parent), output)
            success_count += 1
        if record["eligible"]:
            output = staged_wave / logical
            output.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(os.path.relpath(source, output.parent), output)
            eligible_count += 1
    processed = _write_legacy_path_log(
        path_log,
        (
            grasp_root / Path(*PurePosixPath(record["logical_path"]).parts)
            for record in records
            if record["grasp_output"]
        ),
    )
    return {
        "processed_count": processed,
        "eval_success_count": success_count,
        "eligible_count": eligible_count,
    }


def _legacy_catalog_records(staged_wave: Path, grasp_root: Path) -> list[tuple[str, Path]]:
    records: list[tuple[str, Path]] = []
    for path in _iter_npy(staged_wave):
        logical = path.relative_to(staged_wave).as_posix()
        _require(path.is_symlink(), f"legacy staged record is not symlink: {path}")
        source = path.resolve(strict=True)
        expected = (grasp_root / Path(*PurePosixPath(logical).parts)).resolve()
        _require(source == expected, f"legacy staged target mismatch: {path}")
        _sha256_file(source)
        records.append((logical, source))
    return records


def _build_candidate(
    run_root: Path,
    records: Sequence[dict[str, Any]],
    fixture: dict[str, Any],
    source_state: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Path]]:
    root = run_root / "candidate"
    storage = root / "storage"
    packed_root = storage / "packed_input"
    timings: dict[str, Any] = {}
    dataset, seconds = _timed(
        lambda: build_dataset(
            Path(fixture["init_root"]),
            packed_root,
            chunk_records=256,
            verify_new_bundles=True,
        )
    )
    timings["packed_init"] = {"seconds": seconds, "summary": dataset}
    _require(dataset["record_count"] == len(records) and dataset["bundle_count"] == 1, "packed init is not one exact 256 bundle")
    input_manifest = packed_root / DATASET_MANIFEST
    input_bundle = packed_root / dataset["bundles"][0]["path"]

    result_bundle = storage / "grasp/result.dxgr"
    def commit_result() -> dict[str, object]:
        builder = GraspResultBuilder(input_bundle, result_bundle)
        truth = {record["logical_path"]: record for record in records}
        for logical in builder.input_paths:
            record = truth[logical]
            if record["grasp_output"]:
                builder.add_success(logical, Path(record["grasp_fixture"]).read_bytes())
            else:
                builder.add_no_output(logical)
        return builder.commit()
    result_summary, seconds = _timed(commit_result)
    timings["grasp_result_bundle"] = {"seconds": seconds, "summary": result_summary}

    eval_commit = storage / "eval/commit.json"
    def commit_eval() -> dict[str, object]:
        builder = EvalCommitBuilder(
            result_bundle,
            eval_commit,
            eval_config_id=source_state["eval_config_id"],
            template_updates_enabled=True,
            tmpl_max_evo=source_state["tmpl_max_evo"],
        )
        truth = {record["logical_path"]: record for record in records}
        for ref in builder.refs:
            record = truth[ref.logical_path]
            builder.add_outcome(
                ref.logical_path,
                success=record["eval_success"],
                eligible=record["eligible"],
            )
        return builder.commit()
    eval_summary, seconds = _timed(commit_eval)
    timings["eval_commit"] = {"seconds": seconds, "summary": eval_summary}

    eligible_manifest = storage / "eligible.json"
    eligible_summary, seconds = _timed(
        lambda: create_eligible_template_manifest(
            input_manifest,
            [(result_bundle, eval_commit)],
            eligible_manifest,
        )
    )
    timings["eligible_manifest"] = {"seconds": seconds, "summary": eligible_summary}

    ingress_root = root / "catalog_ingress"
    def materialize_ingress() -> list[tuple[str, Path]]:
        manifest = EligibleTemplateManifest(eligible_manifest)
        refs = list(manifest.iter_refs())
        output_records: list[tuple[str, Path]] = []
        with GraspResultBundleReader(result_bundle) as reader:
            for ref in refs:
                output = ingress_root / Path(*PurePosixPath(ref.logical_path).parts)
                _write_exact(reader.read_raw(ref), output)
                output_records.append((ref.logical_path, output))
        return output_records
    ingress_records, seconds = _timed(materialize_ingress)
    timings["catalog_ingress_materialization"] = {
        "seconds": seconds,
        "record_count": len(ingress_records),
        "required_because": "publish_template_epoch currently accepts source paths, not bundle refs",
    }

    catalog_root = root / "catalog"
    catalog_path, seconds = _timed(
        lambda: publish_template_epoch(
            catalog_root,
            0,
            ingress_records,
            chunk_records=8192,
        )
    )
    timings["template_catalog"] = {"seconds": seconds, "catalog": str(catalog_path)}
    timings["total_seconds"] = sum(
        value["seconds"] for value in timings.values() if isinstance(value, dict) and "seconds" in value
    )
    return timings, {
        "input_manifest": input_manifest,
        "input_bundle": input_bundle,
        "result_bundle": result_bundle,
        "eval_commit": eval_commit,
        "eligible_manifest": eligible_manifest,
        "ingress_root": ingress_root,
        "catalog": catalog_path,
    }


def _build_legacy(
    run_root: Path,
    records: Sequence[dict[str, Any]],
    fixture: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Path]]:
    root = run_root / "legacy"
    grasp_root = root / "grasp"
    success_root = root / "succ"
    staged_wave = root / "staged/waves/wave_000000"
    grasp_path_log = root / "log/grasp/path_log.txt"
    eval_path_log = root / "log/eval/path_log.txt"
    init_root = Path(fixture["init_root"])
    timings: dict[str, Any] = {}
    summary, seconds = _timed(lambda: _legacy_init_read(init_root, records))
    timings["small_file_init_enumeration"] = {"seconds": seconds, "summary": summary}
    summary, seconds = _timed(
        lambda: _legacy_grasp_materialize(
            grasp_root, records, init_root, grasp_path_log
        )
    )
    timings["individual_grasp_materialization"] = {"seconds": seconds, "summary": summary}
    summary, seconds = _timed(
        lambda: _legacy_eval_links(
            grasp_root, success_root, staged_wave, records, eval_path_log
        )
    )
    timings["eval_and_eligible_symlinks"] = {"seconds": seconds, "summary": summary}

    def collect_publish() -> tuple[list[tuple[str, Path]], Path]:
        catalog_records = _legacy_catalog_records(staged_wave, grasp_root)
        catalog = publish_template_epoch(
            root / "catalog",
            0,
            catalog_records,
            chunk_records=8192,
        )
        return catalog_records, catalog
    (catalog_records, catalog), seconds = _timed(collect_publish)
    timings["symlink_collect_and_template_catalog"] = {
        "seconds": seconds,
        "record_count": len(catalog_records),
        "catalog": str(catalog),
    }
    timings["total_seconds"] = sum(
        value["seconds"] for value in timings.values() if isinstance(value, dict) and "seconds" in value
    )
    return timings, {
        "init_root": init_root,
        "grasp_root": grasp_root,
        "success_root": success_root,
        "staged_wave": staged_wave,
        "grasp_path_log": grasp_path_log,
        "eval_path_log": eval_path_log,
        "catalog": catalog,
    }


def _bitmap_flags(payload: bytes, count: int) -> tuple[bool, ...]:
    return tuple(bool(payload[index // 8] & (1 << (index % 8))) for index in range(count))


def _pipeline_count_npy(root: Path) -> int:
    """Byte-for-byte control flow of run_epoch_pipeline._count_npy."""
    if not root.is_dir():
        return 0
    count = 0
    for _, _, files in os.walk(root):
        count += sum(name.endswith(".npy") for name in files)
    return count


def _pipeline_pending_count(input_root: Path, log_path: Path) -> int:
    """Control-flow-equivalent bounded replay of pipeline _pending_count."""
    logged: set[str] = set()
    if log_path.is_file():
        with log_path.open("r", encoding="utf-8", errors="replace") as stream:
            logged = {
                os.path.abspath(line.rstrip("\n"))
                for line in stream
                if line.strip()
            }
    pending = 0
    if not input_root.is_dir():
        return pending
    for directory, _, files in os.walk(input_root):
        for name in files:
            if name.endswith(".npy"):
                source = os.path.abspath(os.path.join(directory, name))
                if source not in logged:
                    pending += 1
    return pending


def _legacy_marker_checkpoint_gate(paths: dict[str, Path]) -> dict[str, Any]:
    """Replay every barrier/count tree walk that bundle metadata must replace."""
    operations: list[dict[str, Any]] = []

    def scan(label: str, callable_: Callable[[], int]) -> int:
        value, seconds = _timed(callable_)
        operations.append({"operation": label, "value": value, "seconds": seconds})
        return value

    # These calls preserve the production barrier order.  A deliberately absent
    # path log represents the pre-dispatch state; committed logs represent the
    # post-stage exactly-once state.
    missing_log = paths["grasp_path_log"].with_name("never-created-pre-stage.txt")
    init_count = scan("init_ready._count_npy(init)", lambda: _pipeline_count_npy(paths["init_root"]))
    pre_grasp_pending = scan(
        "pre_grasp._pending_count(init,absent_log)",
        lambda: _pipeline_pending_count(paths["init_root"], missing_log),
    )
    post_grasp_pending = scan(
        "grasp_marker._pending_count(init,grasp_path_log)",
        lambda: _pipeline_pending_count(paths["init_root"], paths["grasp_path_log"]),
    )
    grasp_output_count = scan(
        "grasp_marker._count_npy(grasp)",
        lambda: _pipeline_count_npy(paths["grasp_root"]),
    )
    missing_eval_log = paths["eval_path_log"].with_name("never-created-pre-stage.txt")
    pre_eval_pending = scan(
        "pre_eval._pending_count(grasp,absent_log)",
        lambda: _pipeline_pending_count(paths["grasp_root"], missing_eval_log),
    )
    post_eval_pending = scan(
        "eval_marker._pending_count(grasp,eval_path_log)",
        lambda: _pipeline_pending_count(paths["grasp_root"], paths["eval_path_log"]),
    )
    eval_input_count = scan(
        "eval_marker._count_npy(grasp)",
        lambda: _pipeline_count_npy(paths["grasp_root"]),
    )
    final_init_pending = scan(
        "final_drain._pending_count(init,grasp_path_log)",
        lambda: _pipeline_pending_count(paths["init_root"], paths["grasp_path_log"]),
    )
    final_eval_pending = scan(
        "final_drain._pending_count(grasp,eval_path_log)",
        lambda: _pipeline_pending_count(paths["grasp_root"], paths["eval_path_log"]),
    )
    checkpoint = {
        "init": scan(
            "checkpoint._count_npy(init)",
            lambda: _pipeline_count_npy(paths["init_root"]),
        ),
        "grasp": scan(
            "checkpoint._count_npy(grasp)",
            lambda: _pipeline_count_npy(paths["grasp_root"]),
        ),
        "success": scan(
            "checkpoint._count_npy(success)",
            lambda: _pipeline_count_npy(paths["success_root"]),
        ),
        "staged_templates": scan(
            "checkpoint._count_npy(staged_templates)",
            lambda: _pipeline_count_npy(paths["staged_wave"].parent.parent),
        ),
    }
    semantics = {
        "init_ready_count": init_count,
        "pre_grasp_pending": pre_grasp_pending,
        "post_grasp_pending": post_grasp_pending,
        "grasp_marker_output_count": grasp_output_count,
        "pre_eval_pending": pre_eval_pending,
        "post_eval_pending": post_eval_pending,
        "eval_marker_input_count": eval_input_count,
        "final_init_pending": final_init_pending,
        "final_eval_pending": final_eval_pending,
        "checkpoint_counts": checkpoint,
    }
    return {
        "seconds": sum(item["seconds"] for item in operations),
        "operations": operations,
        "semantics": semantics,
        "algorithm": "production os.walk/_logged_paths control flow over small-file trees",
    }


def _candidate_marker_checkpoint_gate(paths: dict[str, Path]) -> dict[str, Any]:
    """Recover all barrier/checkpoint counts from committed durable metadata."""
    reads: list[dict[str, Any]] = []

    def read(label: str, callable_: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        value, seconds = _timed(callable_)
        reads.append({"metadata": label, "seconds": seconds, "facts": value})
        return value

    def packed_facts() -> dict[str, Any]:
        packed = PackedDatasetManifest(paths["input_manifest"])
        return {
            "record_count": packed.record_count,
            "dataset_id": packed.dataset["dataset_id"],
            "bundle_count": len(packed.bundle_ordinals),
        }

    def result_facts() -> dict[str, Any]:
        with GraspResultBundleReader(paths["result_bundle"]) as reader:
            count = int(reader.index["input_record_count"])
            status = dict(reader.index["status_counts"])
            return {
                "input_record_count": count,
                "processed_bitmap_count": sum(_bitmap_flags(reader.processed_bitmap, count)),
                "output_bitmap_count": sum(_bitmap_flags(reader.output_bitmap, count)),
                "no_output_bitmap_count": sum(_bitmap_flags(reader.no_output_bitmap, count)),
                "status_counts": status,
                "result_bundle_id": reader.index["result_bundle_id"],
            }

    def eval_facts() -> dict[str, Any]:
        reader = EvalCommitReader(paths["eval_commit"])
        count = int(reader.commit["result_output_count"])
        return {
            "result_output_count": count,
            "processed_bitmap_count": sum(_bitmap_flags(reader.processed_bitmap, count)),
            "success_bitmap_count": sum(_bitmap_flags(reader.success_bitmap, count)),
            "failure_bitmap_count": sum(_bitmap_flags(reader.failure_bitmap, count)),
            "eligible_bitmap_count": sum(_bitmap_flags(reader.eligible_bitmap, count)),
            "status_counts": dict(reader.commit["status_counts"]),
            "eval_commit_id": reader.commit["eval_commit_id"],
        }

    def eligible_facts() -> dict[str, Any]:
        manifest = EligibleTemplateManifest(paths["eligible_manifest"])
        return {
            "result_output_count": int(manifest.manifest["result_output_count"]),
            "eval_success_count": int(manifest.manifest["eval_success_count"]),
            "eligible_count": int(manifest.manifest["eligible_count"]),
            "bundle_count": int(manifest.manifest["bundle_count"]),
            "eligible_manifest_id": manifest.manifest["eligible_manifest_id"],
        }

    packed = read("packed_input_manifest", packed_facts)
    result = read("grasp_result_bundle_index", result_facts)
    evaluation = read("eval_commit", eval_facts)
    eligible = read("eligible_manifest", eligible_facts)
    init_count = packed["record_count"]
    grasp_count = result["status_counts"]["output"]
    success_count = evaluation["status_counts"]["eval_success"]
    eligible_count = eligible["eligible_count"]
    semantics = {
        "init_ready_count": init_count,
        "pre_grasp_pending": init_count,
        "post_grasp_pending": init_count - result["processed_bitmap_count"],
        "grasp_marker_output_count": grasp_count,
        "pre_eval_pending": grasp_count,
        "post_eval_pending": grasp_count - evaluation["processed_bitmap_count"],
        "eval_marker_input_count": evaluation["result_output_count"],
        "final_init_pending": init_count - result["processed_bitmap_count"],
        "final_eval_pending": grasp_count - evaluation["processed_bitmap_count"],
        "checkpoint_counts": {
            "init": init_count,
            "grasp": grasp_count,
            "success": success_count,
            "staged_templates": eligible_count,
        },
    }
    return {
        "seconds": sum(item["seconds"] for item in reads),
        "metadata_reads": reads,
        "semantics": semantics,
        "exactly_once_proof": {
            "packed_records_equal_result_inputs": init_count == result["input_record_count"],
            "all_inputs_processed_once": (
                result["processed_bitmap_count"] == init_count
                and result["status_counts"]["processed"] == init_count
            ),
            "grasp_partition_complete": (
                result["output_bitmap_count"] + result["no_output_bitmap_count"] == init_count
                and result["output_bitmap_count"] == result["status_counts"]["output"]
                and result["no_output_bitmap_count"] == result["status_counts"]["no_output"]
            ),
            "all_outputs_evaluated_once": (
                evaluation["processed_bitmap_count"] == grasp_count
                and evaluation["status_counts"]["processed"] == grasp_count
            ),
            "eval_partition_complete": (
                evaluation["success_bitmap_count"] + evaluation["failure_bitmap_count"] == grasp_count
                and evaluation["eligible_bitmap_count"] <= evaluation["success_bitmap_count"]
            ),
            "eligible_manifest_matches_eval": (
                eligible["result_output_count"] == grasp_count
                and eligible["eval_success_count"] == success_count
                and eligible["eligible_count"] == evaluation["status_counts"]["eligible"]
            ),
        },
        "algorithm": (
            "one validation read per durable packed/result/eval/eligible metadata object; "
            "no payload decode and no recursive tree walk"
        ),
    }


def _marker_checkpoint_exact_gate(
    records: Sequence[dict[str, Any]],
    legacy_paths: dict[str, Path],
    candidate_paths: dict[str, Path],
) -> dict[str, Any]:
    legacy = _legacy_marker_checkpoint_gate(legacy_paths)
    candidate = _candidate_marker_checkpoint_gate(candidate_paths)
    expected = {
        "init": len(records),
        "grasp": sum(bool(record["grasp_output"]) for record in records),
        "success": sum(bool(record["eval_success"]) for record in records),
        "staged_templates": sum(bool(record["eligible"]) for record in records),
    }
    _require(
        legacy["semantics"] == candidate["semantics"],
        "candidate marker/checkpoint semantics differ from legacy scans",
    )
    _require(
        legacy["semantics"]["checkpoint_counts"] == expected,
        "legacy checkpoint counts differ from frozen truth",
    )
    proof = candidate["exactly_once_proof"]
    _require(all(proof.values()), f"candidate exactly-once proof failed: {proof}")
    return {
        "all_exact": True,
        "expected_checkpoint_counts": expected,
        "legacy": legacy,
        "candidate": candidate,
        "candidate_speedup": legacy["seconds"] / candidate["seconds"],
        "complexity_note": (
            "legacy work scales with every directory entry on every repeated walk; "
            "candidate work scales with committed manifest/bundle-index metadata. "
            "The 256-record timing does not model large-tree NFS nonlinearity."
        ),
    }


def _catalog_facts(path: Path) -> dict[str, Any]:
    node = _read_json(path)
    with TemplateCatalogReader(path) as reader:
        logical = list(reader.iter_logical_paths())
        return {
            "catalog": str(path),
            "catalog_id": reader.catalog_id,
            "record_count": reader.record_count,
            "logical_paths": logical,
            "catalog_sha256": _sha256_file(path),
            "bundle_ids": [entry["bundle_id"] for entry in node["bundles"]],
            "bundle_payload_sha256": [entry["payload_sha256"] for entry in node["bundles"]],
            "bundle_record_counts": [entry["record_count"] for entry in node["bundles"]],
        }


def _verify_loop(
    records: Sequence[dict[str, Any]],
    candidate: dict[str, Path],
    legacy: dict[str, Path],
) -> dict[str, Any]:
    expected_order = [record["logical_path"] for record in records]
    expected_outputs = [record["logical_path"] for record in records if record["grasp_output"]]
    expected_no_output = tuple(not record["grasp_output"] for record in records)
    expected_success = [record["logical_path"] for record in records if record["eval_success"]]
    expected_eligible = [record["logical_path"] for record in records if record["eligible"]]
    by_path = {record["logical_path"]: record for record in records}

    with PackedBundleReader(candidate["input_bundle"]) as reader:
        _require(list(reader.paths()) == expected_order, "packed init logical order differs")
        for logical in expected_order:
            _require(
                hashlib.sha256(reader.read_raw(logical)).hexdigest() == by_path[logical]["init_sha256"],
                f"packed init raw mismatch: {logical}",
            )

    with GraspResultBundleReader(candidate["result_bundle"]) as reader:
        reader.verify(input_bundle=candidate["input_bundle"], decode=True)
        refs = reader.refs()
        _require([ref.logical_path for ref in refs] == expected_outputs, "grasp bundle output order differs")
        _require(
            _bitmap_flags(reader.no_output_bitmap, len(records)) == expected_no_output,
            "grasp no-output bitmap differs",
        )
        for ref in refs:
            raw = reader.read_raw(ref)
            logical = ref.logical_path
            _require(hashlib.sha256(raw).hexdigest() == by_path[logical]["grasp_sha256"], f"candidate grasp raw mismatch: {logical}")
            legacy_raw = (legacy["grasp_root"] / Path(*PurePosixPath(logical).parts)).read_bytes()
            _require(raw == legacy_raw, f"legacy/candidate grasp bytes differ: {logical}")

    eval_reader = EvalCommitReader(candidate["eval_commit"])
    eval_reader.validate_against_result(candidate["result_bundle"])
    with GraspResultBundleReader(candidate["result_bundle"]) as result_reader:
        refs = result_reader.refs()
        actual_success = [refs[index].logical_path for index in range(len(refs)) if _bitmap_flags(eval_reader.success_bitmap, len(refs))[index]]
    _require(actual_success == expected_success, "eval success bitmap/set differs")
    actual_eligible = [ref.logical_path for ref in eval_reader.eligible_refs(candidate["result_bundle"])]
    _require(actual_eligible == expected_eligible, "eval eligible bitmap/set differs")
    manifest = EligibleTemplateManifest(candidate["eligible_manifest"])
    manifest_refs = [ref.logical_path for ref in manifest.iter_refs()]
    _require(manifest_refs == expected_eligible, "eligible manifest order/set differs")

    legacy_success = [path.relative_to(legacy["success_root"]).as_posix() for path in _iter_npy(legacy["success_root"])]
    legacy_eligible = [path.relative_to(legacy["staged_wave"]).as_posix() for path in _iter_npy(legacy["staged_wave"])]
    _require(legacy_success == expected_success, "legacy success symlink set differs")
    _require(legacy_eligible == expected_eligible, "legacy eligible symlink set differs")

    candidate_catalog = _catalog_facts(candidate["catalog"])
    legacy_catalog = _catalog_facts(legacy["catalog"])
    _require(candidate_catalog["logical_paths"] == expected_eligible, "candidate catalog order differs")
    _require(legacy_catalog["logical_paths"] == expected_eligible, "legacy catalog order differs")
    for key in (
        "catalog_id",
        "record_count",
        "catalog_sha256",
        "bundle_ids",
        "bundle_payload_sha256",
        "bundle_record_counts",
    ):
        _require(candidate_catalog[key] == legacy_catalog[key], f"catalog {key} differs")
    with TemplateCatalogReader(candidate["catalog"]) as candidate_reader, TemplateCatalogReader(legacy["catalog"]) as legacy_reader:
        for global_id, logical in enumerate(expected_eligible):
            left = candidate_reader.read_raw(global_id)
            right = legacy_reader.read_raw(global_id)
            _require(left == right, f"catalog payload differs at {logical}")
            _require(hashlib.sha256(left).hexdigest() == by_path[logical]["grasp_sha256"], f"catalog truth mismatch: {logical}")
    return {
        "all_exact": True,
        "input_record_count": len(records),
        "grasp_output_count": len(expected_outputs),
        "no_output_count": sum(expected_no_output),
        "eval_success_count": len(expected_success),
        "eligible_count": len(expected_eligible),
        "logical_order_exact": True,
        "all_success_payload_raw_exact": True,
        "no_output_bitmap_exact": True,
        "eval_sets_exact": True,
        "eligible_manifest_exact": True,
        "candidate_catalog": candidate_catalog,
        "legacy_catalog": legacy_catalog,
    }


def _hardlink_resource(source: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    os.link(source, output)


def _crash_recovery(
    run_root: Path,
    records: Sequence[dict[str, Any]],
    fixture: dict[str, Any],
    source_state: dict[str, Any],
    clean: dict[str, Path],
) -> dict[str, Any]:
    root = run_root / "crash_recovery"
    truth = {record["logical_path"]: record for record in records}
    reports: list[dict[str, Any]] = []

    dataset_root = root / "dataset_before_manifest/storage"
    fault = OneShotFault("dataset_before_manifest_publish")
    try:
        build_dataset(
            Path(fixture["init_root"]), dataset_root, chunk_records=256, fault_injector=fault
        )
        raise GateError("dataset fault did not fire")
    except InjectedCrash:
        pass
    _require(fault.triggered and not (dataset_root / DATASET_MANIFEST).exists(), "dataset pre-manifest crash state differs")
    _require(any((dataset_root / "bundles").glob("*.dxnp")), "dataset crash left no committed bundle")
    resumed_dataset = build_dataset(
        Path(fixture["init_root"]), dataset_root, chunk_records=256, resume=True
    )
    clean_dataset = PackedDatasetManifest(clean["input_manifest"]).dataset
    _require(resumed_dataset["dataset_id"] == clean_dataset["dataset_id"], "dataset resume ID differs")
    reports.append({"point": fault.target, "recovery": "resume_reuses_committed_bundle", "exact": True})

    def processor(logical: str, _data: dict) -> bytes | None:
        record = truth[logical]
        return Path(record["grasp_fixture"]).read_bytes() if record["grasp_output"] else None

    result_path = root / "result_after_publish/result.dxgr"
    fault = OneShotFault("result_after_publish")
    try:
        process_input_bundle(clean["input_bundle"], result_path, processor, fault_injector=fault)
        raise GateError("result fault did not fire")
    except InjectedCrash:
        pass
    _require(fault.triggered and result_path.is_file(), "result post-publish crash lost commit")
    calls = 0
    def must_not_process(*_args):
        nonlocal calls
        calls += 1
        raise GateError("result resume reran processor")
    resumed_result = process_input_bundle(
        clean["input_bundle"], result_path, must_not_process, resume=True
    )
    with GraspResultBundleReader(clean["result_bundle"]) as reader:
        clean_result_id = reader.index["result_bundle_id"]
    _require(resumed_result["result_bundle_id"] == clean_result_id and calls == 0, "result resume differs")
    reports.append({"point": fault.target, "recovery": "resume_without_processor", "exact": True})

    def evaluator(ref, _data: dict) -> bool:
        return bool(truth[ref.logical_path]["eval_success"])

    eval_path = root / "eval_after_publish/commit.json"
    fault = OneShotFault("eval_after_publish")
    try:
        process_result_bundle_for_eval(
            clean["result_bundle"],
            eval_path,
            evaluator,
            eval_config_id=source_state["eval_config_id"],
            template_updates_enabled=True,
            tmpl_max_evo=source_state["tmpl_max_evo"],
            fault_injector=fault,
        )
        raise GateError("eval fault did not fire")
    except InjectedCrash:
        pass
    _require(fault.triggered and eval_path.is_file(), "eval post-publish crash lost commit")
    eval_calls = 0
    def must_not_evaluate(*_args):
        nonlocal eval_calls
        eval_calls += 1
        raise GateError("eval resume reran evaluator")
    resumed_eval = process_result_bundle_for_eval(
        clean["result_bundle"],
        eval_path,
        must_not_evaluate,
        eval_config_id=source_state["eval_config_id"],
        template_updates_enabled=True,
        tmpl_max_evo=source_state["tmpl_max_evo"],
        resume=True,
    )
    clean_eval_id = EvalCommitReader(clean["eval_commit"]).commit["eval_commit_id"]
    _require(resumed_eval["eval_commit_id"] == clean_eval_id and eval_calls == 0, "eval resume differs")
    reports.append({"point": fault.target, "recovery": "resume_without_evaluator", "exact": True})

    eligible_root = root / "eligible_after_publish/storage"
    resources = {
        f"packed_input/{DATASET_MANIFEST}": clean["input_manifest"],
        "grasp/result.dxgr": clean["result_bundle"],
        "eval/commit.json": clean["eval_commit"],
    }
    packed = PackedDatasetManifest(clean["input_manifest"])
    for entry in packed.dataset["bundles"]:
        resources[f"packed_input/{entry['path']}"] = clean["input_manifest"].parent / entry["path"]
    for relative, source in resources.items():
        _hardlink_resource(source, eligible_root / relative)
    eligible_path = eligible_root / "eligible.json"
    fault = OneShotFault("eligible_manifest_after_publish")
    try:
        create_eligible_template_manifest(
            eligible_root / "packed_input" / DATASET_MANIFEST,
            [(eligible_root / "grasp/result.dxgr", eligible_root / "eval/commit.json")],
            eligible_path,
            fault_injector=fault,
        )
        raise GateError("eligible manifest fault did not fire")
    except InjectedCrash:
        pass
    _require(fault.triggered and eligible_path.is_file(), "eligible manifest crash lost commit")
    recovered_eligible = EligibleTemplateManifest(eligible_path).summary()
    clean_eligible = EligibleTemplateManifest(clean["eligible_manifest"]).summary()
    _require(recovered_eligible["eligible_manifest_id"] == clean_eligible["eligible_manifest_id"], "eligible recovery ID differs")
    reports.append({"point": fault.target, "recovery": "validate_existing_atomic_commit", "exact": True})

    ingress_records = [
        (path.relative_to(clean["ingress_root"]).as_posix(), path)
        for path in _iter_npy(clean["ingress_root"])
    ]
    catalog_root = root / "catalog_after_bundle"
    fault = OneShotFault("after_bundle_publish")
    try:
        publish_template_epoch(catalog_root, 0, ingress_records, chunk_records=8192, fault_injector=fault)
        raise GateError("catalog bundle fault did not fire")
    except InjectedCrash:
        pass
    orphan = catalog_root / "bundles/epoch-000000/bundle-000000.dxnp"
    _require(fault.triggered and orphan.is_file(), "catalog crash left no immutable orphan")
    orphan_sha = _sha256_file(orphan)
    recovered_catalog = publish_template_epoch(catalog_root, 0, ingress_records, chunk_records=8192)
    _require(_sha256_file(orphan) == orphan_sha, "catalog retry rewrote orphan bundle")
    _require(_catalog_facts(recovered_catalog)["catalog_id"] == _catalog_facts(clean["catalog"])["catalog_id"], "catalog recovery ID differs")
    reports.append({"point": fault.target, "recovery": "reuse_verified_orphan_bundle", "exact": True})

    catalog_root = root / "catalog_after_publish"
    fault = OneShotFault("after_catalog_publish")
    try:
        publish_template_epoch(catalog_root, 0, ingress_records, chunk_records=8192, fault_injector=fault)
        raise GateError("catalog publish fault did not fire")
    except InjectedCrash:
        pass
    committed = catalog_root / "catalogs/epoch-000000.json"
    _require(fault.triggered and committed.is_file(), "catalog post-publish crash lost commit")
    before = _sha256_file(committed)
    repeated = publish_template_epoch(catalog_root, 0, ingress_records, chunk_records=8192)
    _require(_sha256_file(repeated) == before, "catalog idempotent retry changed commit")
    reports.append({"point": fault.target, "recovery": "idempotent_catalog_retry", "exact": True})

    return {"all_exact": all(report["exact"] for report in reports), "tests": reports}


def _tree_stats(root: Path) -> dict[str, int]:
    files = symlinks = directories = bytes_ = 0
    for directory, dirnames, filenames in os.walk(root):
        directories += len(dirnames)
        for name in filenames:
            path = Path(directory, name)
            if path.is_symlink():
                symlinks += 1
            else:
                files += 1
                bytes_ += path.stat().st_size
    return {"regular_files": files, "symlinks": symlinks, "directories": directories, "regular_bytes": bytes_}


def _validate_launch(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    repo = args.repo.expanduser().resolve()
    _require(repo == DEFAULT_REPO and (repo / "dexonomy").is_dir(), f"unexpected repo: {repo}")
    _require(os.environ.get("SLURM_JOB_ID") == str(args.expected_slurm_job_id), "wrong/missing Slurm job")
    host = socket.gethostname().split(".", 1)[0]
    _require(host == args.expected_host, f"expected {args.expected_host}, got {host}")
    _require(args.record_count == 256, "closed-loop gate is fixed at 256 records")
    _require(args.eligible_count + args.eval_failure_count + args.no_output_count == 256, "category quotas must sum to 256")
    epoch_root = args.epoch_root.expanduser().resolve()
    _require(epoch_root == DEFAULT_EPOCH_ROOT and epoch_root.is_dir(), f"unexpected epoch root: {epoch_root}")
    allowed = (repo / ALLOWED_OUTPUT_RELATIVE).resolve()
    output_root = args.output_root.expanduser().resolve()
    try:
        output_root.relative_to(allowed)
    except ValueError as exc:
        raise GateError(f"output escapes accel lab: {output_root}") from exc
    _require(args.run_id and args.run_id not in {".", ".."} and "/" not in args.run_id, "unsafe run-id")
    run_root = output_root / args.run_id
    _require(not run_root.exists() and not run_root.is_symlink(), f"refusing overwrite: {run_root}")
    return repo, epoch_root, run_root


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--epoch-root", type=Path, default=DEFAULT_EPOCH_ROOT)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_REPO / ALLOWED_OUTPUT_RELATIVE / "eval_storage_closed_loop",
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--record-count", type=int, default=256)
    parser.add_argument("--eligible-count", type=int, default=86)
    parser.add_argument("--eval-failure-count", type=int, default=85)
    parser.add_argument("--no-output-count", type=int, default=85)
    parser.add_argument("--expected-slurm-job-id", required=True)
    parser.add_argument("--expected-host", default="crane5")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    repo, epoch_root, run_root = _validate_launch(args)
    os.chdir(repo)
    run_root.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "dexonomy-storage-closed-loop-benchmark",
        "status": "truth_discovery",
        "run_root": str(run_root),
        "hardware": {
            "hostname": platform.node(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "load_average_1_5_15": list(os.getloadavg()),
            "python": sys.version,
            "numpy": np.__version__,
        },
        "script_sha256": _sha256_file(SCRIPT_PATH),
        "hot_timing_policy": "one pass, CPU-only, no worker sweep; fixture/verification/crash excluded",
        "scope_guard": {
            "storage_replay_only": True,
            "optimization_or_simulation_recomputed": False,
            "real_epoch_stage_share_measured_here": False,
            "do_not_apply_local_speedups_to_whole_epoch_wall": True,
            "staging_and_build_accounting": (
                "production truth discovery and byte freezing are reported but excluded; "
                "candidate packed-init build and catalog ingress are included in hot chain"
            ),
        },
    }
    _atomic_json(run_root / "report.partial.json", report)
    try:
        truth_started = time.perf_counter()
        source_state = _source_state(epoch_root)
        quotas = {
            "eval_success_eligible": args.eligible_count,
            "eval_failure": args.eval_failure_count,
            "no_output": args.no_output_count,
        }
        records, scanned = _select_truth(epoch_root, source_state, quotas)
        fixture = _stage_truth(run_root, records, source_state)
        production_catalog_gate = _validate_production_catalog(
            records, Path(source_state["catalog"])
        )
        _atomic_json(run_root / "fixture/truth.json", {"source_state": source_state, "records": records})
        fixture["truth_manifest_sha256"] = _sha256_file(run_root / "fixture/truth.json")
        report["truth"] = {
            "excluded_from_hot_timing": True,
            "seconds": time.perf_counter() - truth_started,
            "scanned_init_records": scanned,
            "quotas": quotas,
            "source_state": source_state,
            "fixture": fixture,
            "production_catalog_gate": production_catalog_gate,
        }
        report["status"] = "hot_replay"
        _atomic_json(run_root / "report.partial.json", report)

        legacy_timings, legacy_paths = _build_legacy(run_root, records, fixture)
        candidate_timings, candidate_paths = _build_candidate(
            run_root, records, fixture, source_state
        )
        count_semantics = _marker_checkpoint_exact_gate(
            records, legacy_paths, candidate_paths
        )
        legacy_timings["pipeline_marker_and_checkpoint_scans"] = (
            count_semantics["legacy"]
        )
        candidate_timings["pipeline_marker_and_checkpoint_metadata"] = (
            count_semantics["candidate"]
        )
        legacy_timings["total_seconds"] += count_semantics["legacy"]["seconds"]
        candidate_timings["total_seconds"] += count_semantics["candidate"]["seconds"]
        report["legacy"] = legacy_timings
        report["candidate"] = candidate_timings
        report["marker_checkpoint_exactness"] = count_semantics
        legacy_phases = {
            "init_storage": legacy_timings["small_file_init_enumeration"]["seconds"],
            "grasp_storage": legacy_timings["individual_grasp_materialization"]["seconds"],
            "eval_eligible_storage": legacy_timings["eval_and_eligible_symlinks"]["seconds"],
            "catalog_storage": legacy_timings["symlink_collect_and_template_catalog"]["seconds"],
            "marker_checkpoint_accounting": count_semantics["legacy"]["seconds"],
        }
        candidate_phases = {
            "init_storage": candidate_timings["packed_init"]["seconds"],
            "grasp_storage": candidate_timings["grasp_result_bundle"]["seconds"],
            "eval_eligible_storage": (
                candidate_timings["eval_commit"]["seconds"]
                + candidate_timings["eligible_manifest"]["seconds"]
            ),
            "catalog_storage": (
                candidate_timings["catalog_ingress_materialization"]["seconds"]
                + candidate_timings["template_catalog"]["seconds"]
            ),
            "marker_checkpoint_accounting": count_semantics["candidate"]["seconds"],
        }
        report["hot_comparison"] = {
            "legacy_total_seconds": legacy_timings["total_seconds"],
            "candidate_total_seconds": candidate_timings["total_seconds"],
            "candidate_speedup": legacy_timings["total_seconds"] / candidate_timings["total_seconds"],
            "candidate_catalog_bridge_included": True,
            "marker_and_checkpoint_accounting_included": True,
            "phase_comparison": {
                phase: {
                    "legacy_seconds": legacy_phases[phase],
                    "candidate_seconds": candidate_phases[phase],
                    "candidate_speedup": legacy_phases[phase] / candidate_phases[phase],
                    "legacy_storage_replay_share": legacy_phases[phase] / legacy_timings["total_seconds"],
                    "candidate_storage_replay_share": candidate_phases[phase] / candidate_timings["total_seconds"],
                }
                for phase in legacy_phases
            },
            "interpretation_scope": (
                "shares are within this 256-record storage-only replay, not the real "
                "Epoch0 compute wall; no QP, backward, MuJoCo, or init computation is timed"
            ),
        }
        report["status"] = "exact_verification"
        _atomic_json(run_root / "report.partial.json", report)

        exactness = _verify_loop(records, candidate_paths, legacy_paths)
        report["exactness"] = exactness
        report["tree_stats"] = {
            "legacy": _tree_stats(run_root / "legacy"),
            "candidate": _tree_stats(run_root / "candidate"),
        }
        report["status"] = "crash_recovery"
        _atomic_json(run_root / "report.partial.json", report)
        crash_started = time.perf_counter()
        crash = _crash_recovery(
            run_root, records, fixture, source_state, candidate_paths
        )
        crash["seconds_excluded_from_hot_timing"] = time.perf_counter() - crash_started
        report["crash_recovery"] = crash
        report["all_exact"] = bool(
            exactness["all_exact"]
            and count_semantics["all_exact"]
            and crash["all_exact"]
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


if __name__ == "__main__":
    raise SystemExit(main())
