#!/usr/bin/env python3
"""CPU-only gate for exact node-local staging of MuJoCo mesh/XML assets.

The production cold path opens roughly one hundred small hand/object files per
scene.  Under many spawned workers those NFS reads dominate model and mesh
initialization.  This lab gate bundles the original bytes once, extracts them
into a temporary node-local mirror, and still invokes the unmodified MuJoCo
compiler.  It compares every public model array and a changing real Sharpa
trajectory against the direct-NFS oracle.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from dexonomy.sim import HandCfg, MuJoCo_OptCfg, MuJoCo_OptEnv
from tools.accel_lab import grasp_geometry_reuse_cpu_gate as reuse
from tools.exact_npy_pack import PackReader, create_bundle_from_records


ALLOWED_OUTPUT_ROOT = (
    REPOSITORY / "output" / "optimization" / "crane5_accel_lab"
)
HAND_ROOT = REPOSITORY / "assets" / "hand" / "sharpa"
HAND_MESH_ROOT = (
    REPOSITORY / "third_party" / "mujoco_menagerie" / "sharpa_wave" / "assets" / "right"
)
ORIGINAL_TEMPLATES = HAND_ROOT / "init_tmpl"


class GateError(RuntimeError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GateError(message)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument("--outer", type=int, default=10)
    parser.add_argument("--compile-repeats", type=int, default=5)
    return parser.parse_args()


def _fresh_output(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    _require(ALLOWED_OUTPUT_ROOT.resolve() in resolved.parents, "output escapes lab root")
    _require(resolved.name.startswith("grasp_asset_stage_cpu"), "bad output name")
    _require(not resolved.exists() and not resolved.is_symlink(), "output exists")
    resolved.mkdir(parents=True)
    return resolved


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _snapshot_templates() -> dict[str, Any]:
    paths = sorted(ORIGINAL_TEMPLATES.glob("*.npy"))
    digest = hashlib.sha256(b"DEXONOMY-SHARPA-ORIGINAL-33-V1\0")
    for path in paths:
        digest.update(path.name.encode())
        digest.update(bytes.fromhex(_sha256(path)))
    return {"count": len(paths), "sha256": digest.hexdigest()}


def _object_root(record: dict[str, Any]) -> Path:
    obj_cfg = next(iter(record["scene"]["scene"].values()))
    xml_path = (REPOSITORY / obj_cfg["xml_path"]).resolve()
    _require(xml_path.is_file(), f"missing object XML: {xml_path}")
    root = xml_path.parent.parent
    _require(REPOSITORY in root.parents, f"object root escapes repository: {root}")
    return root


def _asset_files(record: dict[str, Any]) -> tuple[list[Path], dict[str, Any]]:
    object_root = _object_root(record)
    hand_files = sorted(
        path for path in HAND_ROOT.rglob("*")
        if path.is_file() and not path.is_symlink() and ORIGINAL_TEMPLATES not in path.parents
    )
    hand_files.extend(
        sorted(
            path for path in HAND_MESH_ROOT.rglob("*")
            if path.is_file() and not path.is_symlink()
        )
    )
    object_files = sorted(
        path for path in object_root.rglob("*")
        if path.is_file() and not path.is_symlink()
    )
    files = hand_files + object_files
    _require(len(files) == len(set(files)), "duplicate staged file")
    return files, {
        "hand_file_count": len(hand_files),
        "hand_bytes": sum(path.stat().st_size for path in hand_files),
        "object_file_count": len(object_files),
        "object_bytes": sum(path.stat().st_size for path in object_files),
        "object_root": str(object_root),
    }


def _rewrite_scene_paths(scene: dict[str, Any], mirror: Path) -> dict[str, Any]:
    staged = copy.deepcopy(scene)

    def visit(value: Any) -> None:
        if not isinstance(value, dict):
            return
        for key, item in tuple(value.items()):
            if isinstance(item, dict):
                visit(item)
            elif key.endswith("_path") and isinstance(item, str):
                source = (REPOSITORY / item).resolve()
                try:
                    relative = source.relative_to(REPOSITORY)
                except ValueError as error:
                    raise GateError(f"scene path escapes repository: {source}") from error
                candidate = mirror / relative
                if candidate.is_file():
                    value[key] = str(candidate)

    visit(staged)
    return staged


def _extract_bundle(bundle: Path, mirror: Path) -> dict[str, Any]:
    started = time.perf_counter()
    bytes_written = 0
    hashes = {}
    with PackReader(bundle, use_mmap=True) as reader:
        paths = reader.paths()
        for logical in paths:
            raw = reader.read_raw(logical)
            destination = mirror / logical
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as stream:
                stream.write(raw)
            bytes_written += len(raw)
            hashes[logical] = hashlib.sha256(raw).hexdigest()
    return {
        "seconds": time.perf_counter() - started,
        "record_count": len(paths),
        "bytes_written": bytes_written,
        "sha256": hashes,
    }


def _new_staged_env(record: dict[str, Any], mirror: Path) -> MuJoCo_OptEnv:
    return MuJoCo_OptEnv(
        HandCfg(
            xml_path=str(mirror / HAND_ROOT.relative_to(REPOSITORY) / "right.xml"),
            freejoint=True,
        ),
        _rewrite_scene_paths(record["scene"], mirror),
        MuJoCo_OptCfg(obj_margin=0.045),
    )


def _trajectory_gate(
    direct: MuJoCo_OptEnv,
    staged: MuJoCo_OptEnv,
    record: dict[str, Any],
    outer: int,
) -> dict[str, Any]:
    direct_local = reuse._reset_for_record(direct, record)
    staged_local = reuse._reset_for_record(staged, record)
    _require(reuse._array_equal(direct_local, staged_local), "initial local contacts")
    direct_plan = reuse._projection_plan(direct, record["data"]["hand_cbody"])
    staged_plan = reuse._projection_plan(staged, record["data"]["hand_cbody"])
    compared_bytes = 0
    for step in range(outer):
        direct_local, staged_local, state = reuse._compare_step(
            direct,
            staged,
            record,
            direct_local,
            staged_local,
            direct_plan,
            staged_plan,
            step,
        )
        compared_bytes += int(state["compared_bytes"])
    direct_contacts = direct.get_contacts(0.045)
    staged_contacts = staged.get_contacts(0.045)
    _require(reuse._nested_equal(direct_contacts, staged_contacts), "final contacts")
    state = reuse._compare_mjdata(direct._data, staged._data)
    _require(state["equal"], f"final state: {state}")
    return {
        "raw_exact": True,
        "outer": outer,
        "substeps": outer * 10,
        "checkpoints": outer + 1,
        "compared_mjdata_bytes": compared_bytes + int(state["compared_bytes"]),
        "final_qpos_sha256": reuse._array_digest(direct._data.qpos),
    }


def _compile_timing(record: dict[str, Any], mirror: Path, repeats: int) -> dict:
    repeats = max(3, repeats)
    direct = []
    staged = []
    # Interleave direct/staged blocks so a slow NFS period cannot favor one side.
    for index in range(repeats + 1):
        started = time.perf_counter()
        value = reuse._new_env(record)
        direct_elapsed = time.perf_counter() - started
        del value
        started = time.perf_counter()
        value = _new_staged_env(record, mirror)
        staged_elapsed = time.perf_counter() - started
        del value
        if index:
            direct.append(direct_elapsed)
            staged.append(staged_elapsed)
    direct_median = float(statistics.median(direct))
    staged_median = float(statistics.median(staged))
    return {
        "repeats": repeats,
        "direct_seconds": direct,
        "staged_seconds": staged,
        "direct_median_seconds": direct_median,
        "staged_median_seconds": staged_median,
        "staged_speedup": direct_median / staged_median,
        "interpretation": (
            "isolated warm-cache timing; production value comes from avoiding the "
            "observed concurrent NFS small-file storm"
        ),
    }


def main() -> int:
    args = _arguments()
    _require(1 <= args.outer <= 20, "outer must be 1..20")
    output = _fresh_output(args.artifact_root)
    templates_before = _snapshot_templates()
    production_sources = [
        REPOSITORY / "dexonomy/sim/mujoco_env.py",
        REPOSITORY / "dexonomy/op/gen_grasp_admm.py",
    ]
    source_before = {
        str(path.relative_to(REPOSITORY)): _sha256(path) for path in production_sources
    }
    record = reuse._load_records()["B"]
    files, asset_summary = _asset_files(record)
    bundle = output / "exact-assets.dxnp"
    bundle_summary = create_bundle_from_records(
        ((path.relative_to(REPOSITORY).as_posix(), path) for path in files),
        bundle,
    )

    local_parent = Path("/dev/shm") if Path("/dev/shm").is_dir() else output
    with tempfile.TemporaryDirectory(
        prefix="dexonomy-grasp-assets-", dir=local_parent
    ) as temporary:
        mirror = Path(temporary)
        extraction = _extract_bundle(bundle, mirror)
        direct = reuse._new_env(record)
        staged = _new_staged_env(record, mirror)
        raw_model_compare = reuse._model_array_compare(direct._model, staged._model)
        _require(
            raw_model_compare["mismatches"] == ["mesh_pathadr"],
            f"compiled dynamics model mismatch: {raw_model_compare}",
        )
        model_compare = {
            **raw_model_compare,
            "all_public_arrays_raw_equal": False,
            "dynamics_arrays_raw_equal": True,
            "excluded_non_dynamics_path_metadata": {
                "mesh_pathadr": (
                    "byte offsets into the stored absolute source-path table differ "
                    "because the node-local prefix has a different string length; "
                    "MuJoCo does not use them after mesh compilation"
                )
            },
        }
        trajectory = _trajectory_gate(direct, staged, record, args.outer)
        timing = _compile_timing(record, mirror, args.compile_repeats)

    source_after = {
        str(path.relative_to(REPOSITORY)): _sha256(path) for path in production_sources
    }
    templates_after = _snapshot_templates()
    _require(source_before == source_after, "production sources changed")
    _require(templates_before == templates_after, "original templates changed")

    production = reuse._production_evidence()
    report = {
        "schema": "dexonomy-grasp-asset-stage-cpu-gate-v1",
        "passed": True,
        "decision": "promote_exact_asset_bundle_to_small_concurrent_node_local_gpu_gate",
        "cpu_only": True,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "record": {
            "path": str(record["path"]),
            "sha256": record["sha256"],
            "nc": record["nc"],
            "scene_path": record["scene_path"],
        },
        "assets": asset_summary,
        "bundle": bundle_summary,
        "node_local_extraction": extraction,
        "compiled_model": model_compare,
        "trajectory": trajectory,
        "timing": timing,
        "production_evidence": {
            "source": production["source"],
            "counts": production["counts"],
            "per_input_worker_seconds": production["per_input_worker_seconds"],
            "observed_reason": (
                "24 cold scene workers spent 87.283 worker-s in mesh loading and "
                "126.448 worker-s in MuJoCo init while 306/330 later requests hit caches"
            ),
        },
        "next_gate": {
            "scope": "one H100, one scene, two B=2 pairs, no production edit",
            "A": "direct repository asset paths",
            "B": "one exact bundle read/extract to node-local path before worker spawn",
            "sequence": "A/B/A; all four records run 100 ADMM steps",
            "exactness": (
                "model arrays, every ADMM boundary, final contacts/classification, "
                "and every serialized NPY leaf raw exact"
            ),
            "performance": (
                "measure worker spawn + cold model/mesh init and whole pair; promote "
                "only if whole pair is >=2% faster and cold init >=5x"
            ),
        },
        "limits": {
            "component_only": True,
            "does_not_cache": [
                "MjData or any ADMM state",
                "mesh query results",
                "MuJoCo steps or contacts",
            ],
            "amdahl": production["amdahl"],
        },
        "immutability": {
            "original_templates": templates_after,
            "production_sources": source_after,
            "input": record["sha256"],
        },
    }
    report_path = output / "report.json"
    temporary = report_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temporary.replace(report_path)
    print(json.dumps({"passed": True, "report": str(report_path)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
