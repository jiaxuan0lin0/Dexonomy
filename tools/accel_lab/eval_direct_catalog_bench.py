#!/usr/bin/env python3
"""Clean frozen256 A/B for direct eligible-manifest catalog publication."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import socket
import sys
import time
from typing import Any, Sequence


SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dexonomy.util.eval_result_bundle import (
    EligibleTemplateManifest,
    EvalCommitBuilder,
    create_eligible_template_manifest,
)
from dexonomy.util.grasp_result_bundle import (
    GraspResultBuilder,
    GraspResultBundleReader,
)
from tools.accel_lab import eval_storage_closed_loop_bench as base
from tools.accel_lab.eval_direct_eligible_catalog import (
    publish_template_epoch_from_eligible_manifest,
)
from tools.exact_npy_dataset import DATASET_MANIFEST, build_dataset
from tools.template_catalog import publish_template_epoch


SOURCE_RUN = (
    REPO
    / "output/optimization/crane5_accel_lab/eval_storage_closed_loop"
    / "job62495_storage_closed_loop256_r1"
)
SOURCE_REPORT_SHA256 = "8287fa8886482ef05ee8f5b7ae605362f2f879d2a50ceee15ef6482cfc2be41d"
SOURCE_TRUTH_SHA256 = "007bc0d2dd895bb23f1ad26c16ca585c3929616058130807c135771e645686d2"
SMOKE_REPORT = (
    REPO
    / "output/optimization/crane5_accel_lab/eval_direct_catalog_smoke"
    / "job62495_direct_catalog_smoke2_r1.json"
)
SMOKE_REPORT_SHA256 = "b5cca8af50c65eaafb05f044b30917ee8c47d5f1cef5a23da437a6035fa8cb35"


class InjectedCrash(RuntimeError):
    pass


class OneShot:
    def __init__(self, point: str):
        self.point = point
        self.triggered = False

    def __call__(self, point: str, _context: dict[str, object]) -> None:
        if point == self.point and not self.triggered:
            self.triggered = True
            raise InjectedCrash(point)


def require(condition, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha(path: Path) -> str:
    return base._sha256_file(path)


def catalog_content_facts(path: Path) -> dict[str, Any]:
    """Return only catalog content/identity, never its isolation directory."""
    facts = base._catalog_facts(path)
    keys = (
        "catalog_id",
        "catalog_sha256",
        "record_count",
        "logical_paths",
        "bundle_ids",
        "bundle_payload_sha256",
        "bundle_record_counts",
    )
    require(facts["catalog"] == str(path), "catalog helper reported an unexpected path")
    require(set(facts) == {"catalog", *keys}, "catalog helper fields changed")
    return {key: facts[key] for key in keys}


def load_frozen() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    report_path = SOURCE_RUN / "report.json"
    truth_path = SOURCE_RUN / "fixture/truth.json"
    require(sha(report_path) == SOURCE_REPORT_SHA256, "source report changed")
    require(sha(truth_path) == SOURCE_TRUTH_SHA256, "frozen truth changed")
    require(sha(SMOKE_REPORT) == SMOKE_REPORT_SHA256, "smoke report changed")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    smoke = json.loads(SMOKE_REPORT.read_text(encoding="utf-8"))
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    require(report.get("status") == "passed" and report.get("all_exact") is True, "source run not exact")
    require(smoke.get("status") == "passed" and smoke.get("all_exact") is True, "smoke not exact")
    records = truth["records"]
    require(len(records) == 256, "frozen selection is not 256")
    fixture = dict(report["truth"]["fixture"])
    require(Path(fixture["truth_manifest"]).resolve() == truth_path.resolve(), "truth path differs")
    return records, truth["source_state"], fixture


def build_candidate(
    root: Path,
    records: Sequence[dict[str, Any]],
    source_state: dict[str, Any],
    fixture: dict[str, Any],
    *,
    direct: bool,
) -> tuple[dict[str, Any], dict[str, Path]]:
    started_wall = time.perf_counter()
    storage = root / "storage"
    packed_root = storage / "packed_input"
    timings: dict[str, Any] = {}
    dataset, seconds = base._timed(
        lambda: build_dataset(
            Path(fixture["init_root"]),
            packed_root,
            chunk_records=256,
            verify_new_bundles=True,
        )
    )
    timings["packed_init"] = {"seconds": seconds, "summary": dataset}
    require(dataset["record_count"] == 256 and dataset["bundle_count"] == 1, "packed input differs")
    input_manifest = packed_root / DATASET_MANIFEST
    input_bundle = packed_root / dataset["bundles"][0]["path"]

    result_bundle = storage / "grasp/result.dxgr"
    def commit_result():
        builder = GraspResultBuilder(input_bundle, result_bundle)
        truth = {record["logical_path"]: record for record in records}
        for logical in builder.input_paths:
            record = truth[logical]
            if record["grasp_output"]:
                builder.add_success(logical, Path(record["grasp_fixture"]).read_bytes())
            else:
                builder.add_no_output(logical)
        return builder.commit()
    summary, seconds = base._timed(commit_result)
    timings["grasp_result_bundle"] = {"seconds": seconds, "summary": summary}

    eval_commit = storage / "eval/commit.json"
    def commit_eval():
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
    summary, seconds = base._timed(commit_eval)
    timings["eval_commit"] = {"seconds": seconds, "summary": summary}

    eligible = storage / "eligible.json"
    summary, seconds = base._timed(
        lambda: create_eligible_template_manifest(
            input_manifest, [(result_bundle, eval_commit)], eligible
        )
    )
    timings["eligible_manifest"] = {"seconds": seconds, "summary": summary}

    ingress_root = root / "catalog_ingress"
    if direct:
        catalog, seconds = base._timed(
            lambda: publish_template_epoch_from_eligible_manifest(
                root / "catalog", 0, eligible, chunk_records=8192
            )
        )
        timings["direct_bundle_to_catalog"] = {"seconds": seconds, "catalog": str(catalog)}
    else:
        def materialize():
            output_records = []
            manifest = EligibleTemplateManifest(eligible)
            with GraspResultBundleReader(result_bundle) as reader:
                for ref in manifest.iter_refs():
                    output = ingress_root / Path(*PurePosixPath(ref.logical_path).parts)
                    base._write_exact(reader.read_raw(ref), output)
                    output_records.append((ref.logical_path, output))
            return output_records
        ingress_records, seconds = base._timed(materialize)
        timings["catalog_ingress_materialization"] = {"seconds": seconds, "record_count": len(ingress_records)}
        catalog, seconds = base._timed(
            lambda: publish_template_epoch(
                root / "catalog", 0, ingress_records, chunk_records=8192
            )
        )
        timings["template_catalog"] = {"seconds": seconds, "catalog": str(catalog)}

    paths = {
        "input_manifest": input_manifest,
        "input_bundle": input_bundle,
        "result_bundle": result_bundle,
        "eval_commit": eval_commit,
        "eligible_manifest": eligible,
        "ingress_root": ingress_root,
        "catalog": catalog,
    }
    metadata = base._candidate_marker_checkpoint_gate(paths)
    timings["pipeline_marker_and_checkpoint_metadata"] = metadata
    timings["phase_sum_seconds"] = sum(
        value["seconds"]
        for value in timings.values()
        if isinstance(value, dict) and "seconds" in value
    )
    timings["wall_seconds"] = time.perf_counter() - started_wall
    timings["mode"] = "direct" if direct else "ingress"
    return timings, paths


def build_legacy(root: Path, records, fixture):
    started = time.perf_counter()
    timings, paths = base._build_legacy(root, records, fixture)
    gate = base._legacy_marker_checkpoint_gate(paths)
    timings["pipeline_marker_and_checkpoint_scans"] = gate
    timings["phase_sum_seconds"] = timings["total_seconds"] + gate["seconds"]
    timings["wall_seconds"] = time.perf_counter() - started
    return timings, paths


def crash_gate(root: Path, eligible: Path, expected: dict[str, Any]) -> dict[str, Any]:
    tests = []
    for point in ("after_bundle_publish", "after_catalog_publish"):
        target = root / point
        fault = OneShot(point)
        try:
            publish_template_epoch_from_eligible_manifest(
                target, 0, eligible, chunk_records=8192, fault_injector=fault
            )
            raise RuntimeError(f"{point} fault did not fire")
        except InjectedCrash:
            pass
        bundle = target / "bundles/epoch-000000/bundle-000000.dxnp"
        require(fault.triggered and bundle.is_file(), f"{point} lost bundle")
        before = sha(bundle)
        recovered = publish_template_epoch_from_eligible_manifest(
            target, 0, eligible, chunk_records=8192, fault_injector=fault
        )
        require(sha(bundle) == before, f"{point} retry changed bundle")
        require(catalog_content_facts(recovered) == expected, f"{point} recovery differs")
        tests.append({"point": point, "exact": True, "bundle_sha256": before})
    return {"all_exact": True, "tests": tests}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-slurm-job-id", required=True)
    parser.add_argument("--expected-host", default="crane5")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    require(os.environ.get("SLURM_JOB_ID") == args.expected_slurm_job_id, "wrong job")
    require(socket.gethostname().split(".", 1)[0] == args.expected_host, "wrong host")
    require(not os.environ.get("CUDA_VISIBLE_DEVICES"), "benchmark must not see GPUs")
    require("/" not in args.run_id and args.run_id not in {"", ".", ".."}, "unsafe run-id")
    run_root = REPO / "output/optimization/crane5_accel_lab/eval_direct_catalog" / args.run_id
    require(not run_root.exists() and not run_root.is_symlink(), "refusing overwrite")
    run_root.mkdir(parents=True)
    report: dict[str, Any] = {
        "status": "loading_frozen_truth",
        "script_sha256": sha(SCRIPT),
        "publisher_sha256": sha(REPO / "tools/accel_lab/eval_direct_eligible_catalog.py"),
        "source_report_sha256": SOURCE_REPORT_SHA256,
        "smoke_report_sha256": SMOKE_REPORT_SHA256,
        "hardware": {
            "hostname": platform.node(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
    }
    base._atomic_json(run_root / "report.partial.json", report)
    try:
        records, source_state, fixture = load_frozen()
        report["status"] = "clean_bracket"
        base._atomic_json(run_root / "report.partial.json", report)
        a1, a1_paths = build_candidate(run_root / "00_ingress_a1", records, source_state, fixture, direct=False)
        direct, direct_paths = build_candidate(run_root / "01_direct_b", records, source_state, fixture, direct=True)
        a2, a2_paths = build_candidate(run_root / "02_ingress_a2", records, source_state, fixture, direct=False)
        legacy, legacy_paths = build_legacy(run_root / "03_legacy", records, fixture)

        exact_direct = base._verify_loop(records, direct_paths, legacy_paths)
        exact_a1 = base._verify_loop(records, a1_paths, legacy_paths)
        exact_a2 = base._verify_loop(records, a2_paths, legacy_paths)
        catalogs = {
            "ingress_a1": catalog_content_facts(a1_paths["catalog"]),
            "direct_b": catalog_content_facts(direct_paths["catalog"]),
            "ingress_a2": catalog_content_facts(a2_paths["catalog"]),
            "legacy": catalog_content_facts(legacy_paths["catalog"]),
        }
        canonical = catalogs["legacy"]
        require(all(facts == canonical for facts in catalogs.values()), "catalog facts differ")
        physical_catalogs = {
            "ingress_a1": str(a1_paths["catalog"]),
            "direct_b": str(direct_paths["catalog"]),
            "ingress_a2": str(a2_paths["catalog"]),
            "legacy": str(legacy_paths["catalog"]),
        }
        dxnp_paths = {
            name: Path(path).parent.parent / "bundles/epoch-000000/bundle-000000.dxnp"
            for name, path in physical_catalogs.items()
        }
        dxnp_sha256 = {name: sha(path) for name, path in dxnp_paths.items()}
        require(len(set(dxnp_sha256.values())) == 1, "frozen256 DXNP bytes differ")
        direct_semantics = direct["pipeline_marker_and_checkpoint_metadata"]["semantics"]
        require(direct_semantics == legacy["pipeline_marker_and_checkpoint_scans"]["semantics"], "count semantics differ")

        report.update(
            status="crash_recovery",
            runs={"ingress_a1": a1, "direct_b": direct, "ingress_a2": a2, "legacy": legacy},
            exactness={
                "direct": exact_direct,
                "ingress_a1": exact_a1,
                "ingress_a2": exact_a2,
                "catalogs_all_identical": True,
                "catalog_facts": canonical,
                "physical_catalog_paths_differ_as_expected": len(set(physical_catalogs.values())) == 4,
                "physical_catalog_paths": physical_catalogs,
                "dxnp_byte_identical": True,
                "dxnp_sha256": dxnp_sha256,
                "marker_checkpoint_semantics_identical": True,
            },
        )
        base._atomic_json(run_root / "report.partial.json", report)
        crash = crash_gate(run_root / "crash_recovery", direct_paths["eligible_manifest"], canonical)
        ingress_walls = sorted([a1["wall_seconds"], a2["wall_seconds"]])
        ingress_median = sum(ingress_walls) / 2
        comparison = {
            "ingress_endpoint_wall_seconds": [a1["wall_seconds"], a2["wall_seconds"]],
            "ingress_endpoint_median_seconds": ingress_median,
            "direct_wall_seconds": direct["wall_seconds"],
            "direct_vs_ingress_speedup": ingress_median / direct["wall_seconds"],
            "legacy_wall_seconds": legacy["wall_seconds"],
            "direct_vs_legacy_speedup": legacy["wall_seconds"] / direct["wall_seconds"],
            "direct_catalog_seconds": direct["direct_bundle_to_catalog"]["seconds"],
            "ingress_catalog_seconds": [
                a1["catalog_ingress_materialization"]["seconds"] + a1["template_catalog"]["seconds"],
                a2["catalog_ingress_materialization"]["seconds"] + a2["template_catalog"]["seconds"],
            ],
            "order": ["ingress_a1", "direct_b", "ingress_a2", "legacy"],
        }
        report.update(
            status="passed",
            all_exact=True,
            comparison=comparison,
            crash_recovery=crash,
            tree_stats={
                "ingress_a1": base._tree_stats(run_root / "00_ingress_a1"),
                "direct_b": base._tree_stats(run_root / "01_direct_b"),
                "legacy": base._tree_stats(run_root / "03_legacy"),
            },
            finished_unix_seconds=time.time(),
        )
        base._atomic_json(run_root / "report.json", report)
        print(run_root / "report.json", flush=True)
        return 0
    except BaseException as exc:
        report.update(
            status="error",
            error={"type": type(exc).__name__, "message": str(exc)},
            finished_unix_seconds=time.time(),
        )
        base._atomic_json(run_root / "report.json", report)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
