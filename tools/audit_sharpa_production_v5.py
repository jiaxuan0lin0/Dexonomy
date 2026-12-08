#!/usr/bin/env python3
"""Read-only preflight for the frozen Sharpa v5 production campaign."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence
import xml.etree.ElementTree as ET


REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# These are loaded only after every live source byte has passed PINNED_FILES.
# The auditor must never execute a changed production module in order to decide
# whether that same module is trustworthy.
epoch_runner: Any = None
shard_v5: Any = None
template_catalog: Any = None


EXPECTED_RUNTIME_AGGREGATE = (
    "a4ee03cea288d543e2ff8a95634f84b3e73728811ed38e8075aa72b14498b491"
)
EXPECTED_SHARPA_CLOSURE_AGGREGATE = (
    "707469a613a460175f9a8c47380bbe109280abb51de8b3ed0d8312b887607dd8"
)
EXPECTED_TEMPLATE_AGGREGATE = (
    "e3663d794459893dc6be0b8871de5bc5e291275f8b09f62714a498204a8503cf"
)
EXPECTED_RUNTIME_FILES = 63
EXPECTED_SHARPA_CLOSURE_FILES = 56
EXPECTED_SHARPA_CLOSURE_BYTES = 6_361_666
EXPECTED_SHARPA_MESH_FILES = 54
EXPECTED_TEMPLATE_FILES = 33
OLD_RUNNER_SHA256 = "be7ac8c0fe2835bbac6c990baaa8e409d2825317bd02e958f95c23ac048299d6"
INIT_LOCAL_RUNNER_SHA256 = "84717825669a2d1e78d64a333bf173d770dc3c15db43c028275b9e767353a7d7"
CURRENT_RUNNER_SHA256 = "40d63552c75b80cb44208a225eea357c4c3101851fced9bb61e0d3adff7cdf10"
DEXRUN_PATH = Path("~/miniconda3/envs/dexonomy-gpu/bin/dexrun")
EXPECTED_DEXRUN_SHA256 = "564f3f89d696a6142c3b22d78634419e886ab6bd2d57af668e46dc87f74ca759"
CAMPAIGN = REPO / "output/production/sharpa_dgn_full_e10_catalog_v3_onegpu"
BOOTSTRAP_CAMPAIGN = REPO / "output/production/sharpa_dgn_full_e10_independent_r1"
TEMPLATE_ROOT = REPO / "assets/hand/sharpa/init_tmpl"
EXPECTED_COMPLETED_EPOCH_ZERO = frozenset({0, 2, 3, 5, 6, 7, 8, 10, 24, 25})

PROFILES: dict[str, dict[str, Any]] = {
    "crane0": {
        "templates": tuple(range(16, 24)),
        "init_workers": 12,
        "eval_workers": 12,
        "grasp_workers": 12,
    },
    "crane2": {
        "templates": (*range(5, 10), *range(13, 16)),
        "init_workers": 24,
        "eval_workers": 24,
        "grasp_workers": 16,
    },
    "crane5": {
        "templates": (24, 25),
        "init_workers": 28,
        "eval_workers": 28,
        "grasp_workers": 24,
    },
    "crane6": {
        "templates": (*range(0, 5), *range(10, 13)),
        "init_workers": 14,
        "eval_workers": 14,
        "grasp_workers": 12,
    },
}

PINNED_FILES = {
    "tools/run_sharpa_template_supervisor_v5.sh": "a3022fcd645138487931b78d86552ceea74b355e92c28e9eba1beb861a5e7504",
    "tools/run_template_parallel_queue.py": "e5995c3d32edfff1e26ac47b55d476f9c10cd7f6047452d2f162edfe06d63490",
    "tools/run_epoch_pipeline_family_dispatch_v5.py": "55064d7bdf8ce68231fe5930810ecc305169184ec8d6dce9767428fc022f3546",
    "tools/run_epoch_pipeline_family_shard_v5.py": "46f75bb3d143d282e3e4999ff17bfa563727cb62262b3a560ba7063ee92856a8",
    "tools/run_epoch_pipeline_family_dispatch_v4.py": "69e5f52b0591c49bd9e3b033e37b08890d9781e697a8254d89768ef20e12aaba",
    "tools/run_epoch_pipeline_family_shard_v4.py": "dae8d86d5a4f277dd63c923c6749ac6ba8f39a0fb1fe8a710ba92ed2dddc1beb",
    "tools/run_epoch_pipeline_family_dispatch.py": "8f14bc20a4c158684a4326a3cd1f56dc772a5d9c7831e41112334aa0f0fc18cc",
    "tools/run_epoch_pipeline_family_shard.py": "4509668656fc7847a813d9e01227d6df0e92079fb80f77dbc9d184b2123c1481",
    "tools/run_epoch_pipeline.py": CURRENT_RUNNER_SHA256,
    "tools/run_with_cuda_mps_v4.sh": "27ef945a5ce53a6411a486e2633100521829406b50aa8eb37de14231ef79c64e",
    "tools/run_with_cuda_mps.sh": "36a9d9d4a0b613a0f87366ea8c2736c6cfbec1ed7f85f441b5f06d4f310e29cc",
    "tools/exact_npy_pack.py": "94a6b34b85806063b756e55faf4843440f4c8cd5b3782d24f707ee8cfd350654",
    "tools/exact_npy_dataset.py": "5e0aacc3caf33c9769eb6084b4f815967159f9fcac7801546563c33fb8a9512c",
    "tools/template_catalog.py": "b6480193c6d6ae388a3c72715c2e7b21c1ecd96e99bc5ed3d15a4a7b5598a0e0",
    "output/optimization/production_resume_validation/mps_spawn_cuda_warp_smoke.py": "ef26e62958f61e4b5712b11caf57ab76f0d18641f48ad1ef2f870b3af0db487d",
}


class AuditError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise AuditError(f"pinned path is not a regular file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_pinned_modules() -> None:
    global epoch_runner, shard_v5, template_catalog
    epoch_runner = importlib.import_module("tools.run_epoch_pipeline")
    shard_v5 = importlib.import_module("tools.run_epoch_pipeline_family_shard_v5")
    template_catalog = importlib.import_module("dexonomy.util.template_catalog")
    if shard_v5.PRE_PACKED_RUNNER_SHA256 != OLD_RUNNER_SHA256:
        raise AuditError("loaded v5 predecessor runner identity changed")
    if shard_v5.INIT_LOCAL_PACKED_RUNNER_SHA256 != INIT_LOCAL_RUNNER_SHA256:
        raise AuditError("loaded v5 init-local runner identity changed")
    if shard_v5.CURRENT_PACKED_RUNNER_SHA256 != CURRENT_RUNNER_SHA256:
        raise AuditError("loaded v5 current runner identity changed")
    if shard_v5.EXPECTED_DEXRUN_SHA256 != EXPECTED_DEXRUN_SHA256:
        raise AuditError("loaded v5 dexrun identity changed")


def _regular_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise AuditError(f"JSON path is absent or unsafe: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AuditError(f"JSON document is not an object: {path}")
    return value


def _sha256sum_aggregate(root: Path, paths: Sequence[Path]) -> str:
    """Match ``sort | xargs sha256sum | sha256sum`` with relative paths."""

    outer = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.relative_to(root).as_posix()):
        if path.is_symlink() or not path.is_file():
            raise AuditError(f"aggregate input is absent or unsafe: {path}")
        relative = path.relative_to(root).as_posix()
        outer.update(f"{_sha256(path)}  {relative}\n".encode())
    return outer.hexdigest()


def _runtime_aggregate(root: Path) -> tuple[str, int]:
    package = root / "dexonomy"
    if package.is_symlink() or not package.is_dir():
        raise AuditError(f"runtime package root is absent or unsafe: {package}")
    paths = tuple(
        path
        for path in package.rglob("*")
        if path.is_file() and path.suffix in {".py", ".yaml"}
    )
    return _sha256sum_aggregate(root, paths), len(paths)


def _sharpa_closure_aggregate(
    root: Path, *, exact_snapshot_layout: bool
) -> tuple[str, int, int]:
    """Hash the XML, skeleton and every mesh actually referenced by Sharpa."""

    hand_root = root / "assets/hand/sharpa"
    mesh_root = (
        root / "third_party/mujoco_menagerie/sharpa_wave/assets/right"
    )
    for directory in (hand_root, mesh_root):
        if directory.is_symlink() or not directory.is_dir():
            raise AuditError(f"Sharpa closure directory is absent or unsafe: {directory}")
    xml_path = hand_root / "right.xml"
    skeleton_path = hand_root / "skeleton.yaml"
    for path in (xml_path, skeleton_path):
        if path.is_symlink() or not path.is_file():
            raise AuditError(f"Sharpa closure input is absent or unsafe: {path}")

    references: list[str] = []
    for mesh in ET.parse(xml_path).iter("mesh"):
        raw = mesh.get("file")
        if raw is None:
            raise AuditError("Sharpa XML mesh lacks a file reference")
        relative = Path(raw)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise AuditError(f"unsafe Sharpa mesh reference: {raw!r}")
        references.append(relative.as_posix())
    if (
        len(references) != EXPECTED_SHARPA_MESH_FILES
        or len(set(references)) != EXPECTED_SHARPA_MESH_FILES
    ):
        raise AuditError("Sharpa XML mesh reference closure changed")

    mesh_paths = [mesh_root / reference for reference in references]
    for path in mesh_paths:
        if path.is_symlink() or not path.is_file():
            raise AuditError(f"Sharpa mesh is absent or unsafe: {path}")
    if exact_snapshot_layout:
        actual_meshes = {
            path.relative_to(mesh_root).as_posix()
            for path in mesh_root.rglob("*")
            if path.is_file()
        }
        if actual_meshes != set(references):
            raise AuditError("frozen Sharpa mesh closure has extra or missing files")
        actual_hand_files = {
            path.relative_to(hand_root).as_posix()
            for path in hand_root.rglob("*")
            if path.is_file()
        }
        if actual_hand_files != {"right.xml", "skeleton.yaml"}:
            raise AuditError("frozen Sharpa hand closure has extra or missing files")

    paths = [xml_path, skeleton_path, *mesh_paths]
    payload_bytes = sum(path.stat().st_size for path in paths)
    return _sha256sum_aggregate(root, paths), len(paths), payload_bytes


def _audit_read_only_snapshot(snapshot_root: Path) -> None:
    if snapshot_root.is_symlink() or not snapshot_root.is_dir():
        raise AuditError("runtime snapshot root is absent or unsafe")
    for path in (snapshot_root, *snapshot_root.rglob("*")):
        if path.is_symlink():
            raise AuditError(f"runtime snapshot contains a symlink: {path}")
        if path.stat().st_mode & 0o222:
            raise AuditError(f"runtime snapshot entry is writable: {path}")


def _template_aggregate() -> tuple[str, int]:
    if TEMPLATE_ROOT.is_symlink() or not TEMPLATE_ROOT.is_dir():
        raise AuditError("original Sharpa template root is absent or unsafe")
    paths = tuple(TEMPLATE_ROOT.glob("*.npy"))
    return _sha256sum_aggregate(REPO, paths), len(paths)


def _profile_owner(ordinal: int) -> tuple[str, dict[str, Any]]:
    owners = [
        (name, profile)
        for name, profile in PROFILES.items()
        if ordinal in profile["templates"]
    ]
    if len(owners) != 1:
        raise AuditError(f"family {ordinal} has {len(owners)} production owners")
    return owners[0]


def _family_root(ordinal: int) -> Path:
    matches = tuple((CAMPAIGN / "families").glob(f"{ordinal:02d}_*"))
    if len(matches) != 1 or matches[0].is_symlink() or not matches[0].is_dir():
        raise AuditError(f"family {ordinal} root is absent, duplicate, or unsafe")
    return matches[0]


def _audit_profile_partition() -> None:
    flattened = [
        ordinal
        for profile in PROFILES.values()
        for ordinal in profile["templates"]
    ]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(range(26)):
        raise AuditError("v5 profile mappings must be a disjoint exact cover of 0..25")


def _audit_marker(marker: dict[str, Any], ordinal: int) -> None:
    _owner, profile = _profile_owner(ordinal)
    execution = marker.get("execution")
    expected = {
        "all_gpus": [0],
        "init_gpus": [0],
        "grasp_gpus": [0],
        "init_workers": profile["init_workers"],
        "eval_workers": profile["eval_workers"],
        "processes_per_grasp_gpu": profile["grasp_workers"],
        "stage_mode": "barrier_all_gpus",
        "grasp_profile": epoch_runner.PRODUCTION_GRASP_PROFILE,
    }
    if not isinstance(execution, dict) or any(
        execution.get(key) != value for key, value in expected.items()
    ):
        raise AuditError(f"family {ordinal} resume topology differs from its v5 profile")
    if any(
        marker.get(key) != value
        for key, value in (
            ("epochs", 10),
            ("n_cfg", 0),
            ("admm_steps", 100),
            ("template_update_mode", "hybrid"),
            ("template_feedback", "append_only_exact_catalog_v1"),
        )
    ):
        raise AuditError(f"family {ordinal} scientific marker differs")


def _audit_checkpoints(run_root: Path, ordinal: int) -> list[int]:
    completed: list[int] = []
    saw_incomplete = False
    for epoch in range(10):
        checkpoint_path = run_root / "epochs" / f"epoch_{epoch:02d}" / "checkpoint.json"
        if not checkpoint_path.exists() and not checkpoint_path.is_symlink():
            saw_incomplete = True
            continue
        checkpoint = _regular_json(checkpoint_path)
        if checkpoint.get("status") != "completed":
            saw_incomplete = True
            continue
        if saw_incomplete or completed != list(range(epoch)):
            raise AuditError(f"family {ordinal} has a non-contiguous completed epoch {epoch}")
        try:
            catalog = _audit_catalog_metadata(
                epoch_runner._catalog_path(run_root, epoch), expected_epoch=epoch
            )
        except Exception as exc:
            raise AuditError(
                f"family {ordinal} completed epoch {epoch} catalog is invalid: {exc}"
            ) from exc
        if (
            checkpoint.get("published_catalog_id") != catalog.get("catalog_id")
            or checkpoint.get("published_catalog_sha256") != catalog.get("sha256")
        ):
            raise AuditError(
                f"family {ordinal} completed epoch {epoch} checkpoint/catalog differs"
            )
        summary_raw = checkpoint.get("epoch_storage_summary")
        summary_sha = checkpoint.get("epoch_storage_summary_sha256")
        if (summary_raw is None) != (summary_sha is None):
            raise AuditError(f"family {ordinal} storage summary identity is partial")
        if summary_raw is not None:
            summary = run_root / str(summary_raw)
            if _sha256(summary) != summary_sha:
                raise AuditError(
                    f"family {ordinal} completed epoch {epoch} storage summary differs"
                )
        completed.append(epoch)
    # This pre-deployment boundary is a monotonic lower bound.  A supervisor
    # restarted after later epochs complete must accept every newly validated
    # contiguous checkpoint and continue from it.
    if ordinal in EXPECTED_COMPLETED_EPOCH_ZERO and 0 not in completed:
        raise AuditError(f"family {ordinal} lost its verified Epoch 0 boundary")
    return completed


def _audit_catalog_metadata(path: Path, *, expected_epoch: int) -> dict[str, Any]:
    """Validate the immutable catalog JSON chain without reopening payloads.

    Launch admission needs to prove checkpoint/catalog identity, not re-read
    every historical bundle index before every family process.  The normal
    runtime still validates a bundle when it consumes that bundle.
    """
    requested = path.expanduser()
    if requested.is_symlink() or not requested.is_file():
        raise AuditError(f"catalog is absent or unsafe: {requested}")
    current = requested.resolve()
    if current.parent.name != "catalogs":
        raise AuditError(f"catalog is outside a catalogs directory: {current}")
    root = current.parent.parent.resolve()
    backwards: list[tuple[Path, dict[str, Any]]] = []
    visited: set[Path] = set()
    while True:
        if current in visited:
            raise AuditError(f"catalog chain cycle: {current}")
        visited.add(current)
        value = template_catalog._validate_catalog_node(
            template_catalog._read_catalog(current), current
        )
        epoch = int(value["epoch"])
        expected_path = root / "catalogs" / f"epoch-{epoch:06d}.json"
        if current != expected_path.resolve():
            raise AuditError(f"catalog filename/epoch mismatch: {current}")
        backwards.append((current, value))
        if epoch == 0:
            break
        previous = root / str(value["previous_catalog"])
        if previous.is_symlink() or not previous.is_file():
            raise AuditError(f"previous catalog is absent or unsafe: {previous}")
        current = previous.resolve()

    nodes = tuple(reversed(backwards))
    running_total = 0
    next_global_id = 0
    previous_value: dict[str, Any] | None = None
    for position, (_node_path, value) in enumerate(nodes):
        if value["epoch"] != position:
            raise AuditError(f"catalog chain skips epoch {position}")
        if previous_value is not None and (
            value["previous_catalog_id"] != previous_value["catalog_id"]
        ):
            raise AuditError(f"catalog previous identity mismatch at epoch {position}")
        running_total += int(value["delta_record_count"])
        if value["total_record_count"] != running_total:
            raise AuditError(f"catalog cumulative count mismatch at epoch {position}")
        for entry in value["bundles"]:
            if entry["first_global_id"] != next_global_id:
                raise AuditError(f"catalog global ID gap at epoch {position}")
            next_global_id = int(entry["last_global_id"]) + 1
        previous_value = value
    final = nodes[-1][1]
    if final["epoch"] != expected_epoch or next_global_id != running_total:
        raise AuditError("catalog final epoch or global ID total differs")
    return {
        "catalog_id": final["catalog_id"],
        "sha256": _sha256(requested),
        "total_record_count": final["total_record_count"],
    }


def _audit_family(ordinal: int) -> dict[str, Any]:
    run_root = _family_root(ordinal)
    manifest_path = run_root / shard_v5.SHARD_MANIFEST
    manifest = _regular_json(manifest_path)
    selected = [
        row
        for row in manifest.get("families", [])
        if isinstance(row, dict) and row.get("selected") is True
    ]
    if len(selected) != 1 or selected[0].get("ordinal") != ordinal:
        raise AuditError(f"family {ordinal} shard selection differs")
    frozen = manifest.get("frozen_runner")
    if not isinstance(frozen, dict) or frozen.get("sha256") != OLD_RUNNER_SHA256:
        raise AuditError(f"family {ordinal} shard is not frozen to the audited old runner")
    requested = copy.deepcopy(manifest)
    requested["frozen_runner"]["sha256"] = CURRENT_RUNNER_SHA256
    if not shard_v5._storage_upgrade_manifest_compatible(manifest, requested):
        raise AuditError(f"family {ordinal} fails the strict v5 runner compatibility edge")

    claim_path = CAMPAIGN / ".whole-family-claims" / f"family_{ordinal:02d}.json"
    claim = _regular_json(claim_path)
    if (
        claim.get("ordinal") != ordinal
        or claim.get("run_root") != str(run_root.resolve())
        or claim.get("family_shard_manifest_sha256") != _sha256(manifest_path)
    ):
        raise AuditError(f"family {ordinal} campaign claim differs from its shard")
    _audit_marker(_regular_json(run_root / ".epoch-pipeline.json"), ordinal)
    completed = _audit_checkpoints(run_root, ordinal)
    owner, _profile = _profile_owner(ordinal)
    return {"ordinal": ordinal, "owner": owner, "completed_epochs": completed}


def _audit_snapshot_import(snapshot_root: Path) -> str:
    expected = (snapshot_root / "dexonomy/main.py").resolve()
    environment = os.environ.copy()
    environment.update(
        {
            "PYTHONPATH": str(snapshot_root.resolve()),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    command = [
        sys.executable,
        "-c",
        (
            "import importlib.util; "
            "s=importlib.util.find_spec('dexonomy.main'); "
            "assert s and s.origin; print(s.origin)"
        ),
    ]
    result = subprocess.run(
        command,
        cwd="/tmp",
        env=environment,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        raise AuditError(f"snapshot import lookup failed: {result.stderr.strip()}")
    observed = Path(result.stdout.strip()).resolve()
    if observed != expected:
        raise AuditError(f"dexonomy.main resolves outside snapshot: {observed} != {expected}")
    return str(observed)


def audit(profile: str, snapshot_root: Path) -> dict[str, Any]:
    _audit_profile_partition()
    if profile not in PROFILES:
        raise AuditError(f"unknown v5 profile: {profile}")
    for relative, expected in PINNED_FILES.items():
        actual = _sha256(REPO / relative)
        if actual != expected:
            raise AuditError(
                f"pinned production source changed: {relative} {actual} != {expected}"
            )
    dexrun_digest = _sha256(DEXRUN_PATH)
    if dexrun_digest != EXPECTED_DEXRUN_SHA256:
        raise AuditError(
            f"pinned dexrun changed: {dexrun_digest} != {EXPECTED_DEXRUN_SHA256}"
        )
    snapshot_root = snapshot_root.resolve()
    _audit_read_only_snapshot(snapshot_root)
    live_digest, live_count = _runtime_aggregate(REPO)
    snapshot_digest, snapshot_count = _runtime_aggregate(snapshot_root)
    live_sharpa = _sharpa_closure_aggregate(REPO, exact_snapshot_layout=False)
    snapshot_sharpa = _sharpa_closure_aggregate(
        snapshot_root, exact_snapshot_layout=True
    )
    template_digest, template_count = _template_aggregate()
    if (live_digest, live_count) != (
        EXPECTED_RUNTIME_AGGREGATE,
        EXPECTED_RUNTIME_FILES,
    ):
        raise AuditError("live Dexonomy runtime aggregate changed")
    if (snapshot_digest, snapshot_count) != (live_digest, live_count):
        raise AuditError("read-only runtime snapshot differs from the verified live runtime")
    expected_sharpa = (
        EXPECTED_SHARPA_CLOSURE_AGGREGATE,
        EXPECTED_SHARPA_CLOSURE_FILES,
        EXPECTED_SHARPA_CLOSURE_BYTES,
    )
    if live_sharpa != expected_sharpa:
        raise AuditError("live Sharpa runtime asset closure changed")
    if snapshot_sharpa != live_sharpa:
        raise AuditError("frozen Sharpa runtime asset closure differs from live inputs")
    if (template_digest, template_count) != (
        EXPECTED_TEMPLATE_AGGREGATE,
        EXPECTED_TEMPLATE_FILES,
    ):
        raise AuditError("original 33 Sharpa templates changed")
    if BOOTSTRAP_CAMPAIGN.is_symlink() or not BOOTSTRAP_CAMPAIGN.is_dir():
        raise AuditError("bootstrap campaign root is absent or unsafe")
    _load_pinned_modules()
    families = [_audit_family(ordinal) for ordinal in range(26)]
    # Families 26--32 are now owned by the separately pinned crane7 profile.
    # Resolve their optional roots here to retain the duplicate/symlink checks,
    # but do not make another node's launch depend on rescanning their state.
    crane7_roots = [
        ordinal for ordinal in range(26, 33) if _family_root_optional(ordinal)
    ]
    import_origin = _audit_snapshot_import(snapshot_root)
    return {
        "schema": "dexonomy-sharpa-production-v5-read-only-audit",
        "profile": profile,
        "profile_templates": list(PROFILES[profile]["templates"]),
        "runtime_aggregate": live_digest,
        "runtime_files": live_count,
        "snapshot_root": str(snapshot_root),
        "snapshot_import_origin": import_origin,
        "sharpa_closure_aggregate": live_sharpa[0],
        "sharpa_closure_files": live_sharpa[1],
        "sharpa_closure_bytes": live_sharpa[2],
        "template_aggregate": template_digest,
        "template_files": template_count,
        "families": families,
        "crane7_family_roots": crane7_roots,
        "passed": True,
    }


def _family_root_optional(ordinal: int) -> bool:
    return any((CAMPAIGN / "families").glob(f"{ordinal:02d}_*"))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--profile", choices=tuple(PROFILES), required=True)
    parser.add_argument("--snapshot-root", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        print(json.dumps(audit(args.profile, args.snapshot_root), indent=2, sort_keys=True))
        return 0
    except (AuditError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
