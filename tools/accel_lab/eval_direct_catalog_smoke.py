#!/usr/bin/env python3
"""Two-record job-local exact/crash smoke for direct eligible publication."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import sys
import tempfile
import time


SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np

from dexonomy.util.eval_result_bundle import (
    EvalCommitBuilder,
    create_eligible_template_manifest,
)
from dexonomy.util.grasp_result_bundle import GraspResultBuilder
from dexonomy.util.template_catalog import TemplateCatalogReader
from tools.accel_lab.eval_direct_eligible_catalog import (
    publish_template_epoch_from_eligible_manifest,
)
from tools.exact_npy_dataset import DATASET_MANIFEST, build_dataset
from tools.template_catalog import publish_template_epoch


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
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def npy_bytes(index: int, kind: str) -> bytes:
    stream = io.BytesIO()
    np.save(
        stream,
        {
            "smoke_index": index,
            "kind": kind,
            "array": np.arange(12, dtype=np.float64).reshape(3, 4) + index,
        },
        allow_pickle=True,
    )
    return stream.getvalue()


def catalog_facts(path: Path) -> dict:
    with TemplateCatalogReader(path) as reader:
        paths = list(reader.iter_logical_paths())
        payload_sha = [hashlib.sha256(reader.read_raw(i)).hexdigest() for i in range(len(reader))]
        node = json.loads(path.read_text(encoding="utf-8"))
        return {
            "catalog_id": reader.catalog_id,
            "catalog_sha256": sha(path),
            "record_count": reader.record_count,
            "paths": paths,
            "payload_sha256": payload_sha,
            "bundle_ids": [entry["bundle_id"] for entry in node["bundles"]],
            "bundle_payload_sha256": [entry["payload_sha256"] for entry in node["bundles"]],
        }


def atomic_report(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, separators=(",", ":"))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-slurm-job-id", required=True)
    parser.add_argument("--expected-host", default="crane5")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    require(os.environ.get("SLURM_JOB_ID") == args.expected_slurm_job_id, "wrong job")
    require(socket.gethostname().split(".", 1)[0] == args.expected_host, "wrong host")
    require(not os.environ.get("CUDA_VISIBLE_DEVICES"), "smoke must not see a GPU")
    require("/" not in args.run_id and args.run_id not in {"", ".", ".."}, "unsafe run-id")
    output = (
        REPO
        / "output/optimization/crane5_accel_lab/eval_direct_catalog_smoke"
        / f"{args.run_id}.json"
    )
    require(not output.exists() and not output.is_symlink(), "refusing overwrite")
    scratch = Path(tempfile.mkdtemp(prefix="dexonomy-direct-catalog-smoke-", dir="/tmp"))
    report = {
        "status": "running",
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
        "scratch": str(scratch),
        "script_sha256": sha(SCRIPT),
    }
    started = time.perf_counter()
    try:
        source = scratch / "source"
        logical_paths = [
            "smoke_template/scene_000000/record_000000.npy",
            "smoke_template/scene_000001/record_000001.npy",
        ]
        init_raw = [npy_bytes(index, "init") for index in range(2)]
        grasp_raw = [npy_bytes(index, "grasp") for index in range(2)]
        for logical, payload in zip(logical_paths, init_raw):
            path = source / logical
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        packed_root = scratch / "state/packed"
        dataset = build_dataset(source, packed_root, chunk_records=2, verify_new_bundles=True)
        input_manifest = packed_root / DATASET_MANIFEST
        input_bundle = packed_root / dataset["bundles"][0]["path"]
        result_bundle = scratch / "state/grasp/result.dxgr"
        result = GraspResultBuilder(input_bundle, result_bundle)
        for logical, payload in zip(logical_paths, grasp_raw):
            result.add_success(logical, payload)
        result.commit()
        eval_commit = scratch / "state/eval/commit.json"
        evaluation = EvalCommitBuilder(
            result_bundle,
            eval_commit,
            eval_config_id="0" * 64,
            template_updates_enabled=True,
            tmpl_max_evo=10,
        )
        for logical in logical_paths:
            evaluation.add_outcome(logical, success=True, eligible=True)
        evaluation.commit()
        eligible = scratch / "state/eligible.json"
        create_eligible_template_manifest(
            input_manifest, [(result_bundle, eval_commit)], eligible
        )

        ingress = scratch / "ingress"
        path_records = []
        for logical, payload in zip(logical_paths, grasp_raw):
            path = ingress / logical
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            path_records.append((logical, path))
        baseline = publish_template_epoch(
            scratch / "baseline_catalog", 0, path_records, chunk_records=2
        )
        direct = publish_template_epoch_from_eligible_manifest(
            scratch / "direct_catalog", 0, eligible, chunk_records=2
        )
        baseline_facts = catalog_facts(baseline)
        direct_facts = catalog_facts(direct)
        require(baseline_facts == direct_facts, "direct catalog facts differ")
        baseline_bundle = baseline.parent.parent / "bundles/epoch-000000/bundle-000000.dxnp"
        direct_bundle = direct.parent.parent / "bundles/epoch-000000/bundle-000000.dxnp"
        require(baseline_bundle.read_bytes() == direct_bundle.read_bytes(), "DXNP bytes differ")

        crash_reports = []
        root = scratch / "crash_after_bundle"
        fault = OneShot("after_bundle_publish")
        try:
            publish_template_epoch_from_eligible_manifest(
                root, 0, eligible, chunk_records=2, fault_injector=fault
            )
            raise RuntimeError("bundle fault did not fire")
        except InjectedCrash:
            pass
        orphan = root / "bundles/epoch-000000/bundle-000000.dxnp"
        require(fault.triggered and orphan.is_file(), "bundle crash lost orphan")
        orphan_sha = sha(orphan)
        recovered = publish_template_epoch_from_eligible_manifest(
            root, 0, eligible, chunk_records=2, fault_injector=fault
        )
        require(sha(orphan) == orphan_sha, "bundle retry rewrote orphan")
        require(catalog_facts(recovered) == baseline_facts, "bundle recovery differs")
        crash_reports.append({"point": fault.point, "exact": True})

        root = scratch / "crash_after_catalog"
        fault = OneShot("after_catalog_publish")
        try:
            publish_template_epoch_from_eligible_manifest(
                root, 0, eligible, chunk_records=2, fault_injector=fault
            )
            raise RuntimeError("catalog fault did not fire")
        except InjectedCrash:
            pass
        committed = root / "catalogs/epoch-000000.json"
        require(fault.triggered and committed.is_file(), "catalog crash lost commit")
        committed_sha = sha(committed)
        recovered = publish_template_epoch_from_eligible_manifest(
            root, 0, eligible, chunk_records=2, fault_injector=fault
        )
        require(sha(recovered) == committed_sha, "catalog retry changed commit")
        require(catalog_facts(recovered) == baseline_facts, "catalog recovery differs")
        crash_reports.append({"point": fault.point, "exact": True})

        report.update(
            status="passed",
            all_exact=True,
            record_count=2,
            catalog=direct_facts,
            dxnp_sha256=sha(direct_bundle),
            dxnp_byte_identical=True,
            crash_recovery=crash_reports,
            seconds=time.perf_counter() - started,
        )
        atomic_report(output, report)
        print(output, flush=True)
        return 0
    except BaseException as exc:
        report.update(
            status="error",
            all_exact=False,
            error={"type": type(exc).__name__, "message": str(exc)},
            seconds=time.perf_counter() - started,
        )
        atomic_report(output, report)
        raise
    finally:
        shutil.rmtree(scratch)


if __name__ == "__main__":
    raise SystemExit(main())
