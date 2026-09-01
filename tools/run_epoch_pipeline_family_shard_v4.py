#!/usr/bin/env python3
"""Versioned whole-family wrapper with strict interrupted-bootstrap recovery.

This module reuses the already-audited shard format so existing v3/v4 families
remain resumable.  It changes only tightly bounded runtime/storage edges:

* grasp stages use ``run_with_cuda_mps_v4.sh``;
* a missing shard manifest may be reconstructed only for a fully validated,
  imported Epoch 0 bootstrap that has no evidence of later execution.
* the one known pre-packed-storage runner may resume through the current
  storage-only upgrade when every frozen semantic field is otherwise equal.

All publications use create-or-equal commits.  No existing manifest, claim,
checkpoint, catalog, marker, or template payload is replaced.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Sequence

try:
    from tools import run_epoch_pipeline as epoch_runner
    from tools import run_epoch_pipeline_family_shard as legacy
except ModuleNotFoundError as exc:
    if exc.name != "tools":
        raise
    import run_epoch_pipeline as epoch_runner  # type: ignore[no-redef]
    import run_epoch_pipeline_family_shard as legacy  # type: ignore[no-redef]


SHARD_MANIFEST = legacy.SHARD_MANIFEST
SYNTHETIC_MARKER_KIND = legacy.SYNTHETIC_MARKER_KIND
FamilyShardError = legacy.FamilyShardError
parse_family_ids = legacy.parse_family_ids
_canonical_selection = legacy._canonical_selection
_family_records = legacy._family_records
_regular_json = legacy._regular_json

MPS_WRAPPER_NAME = "run_with_cuda_mps_v4.sh"
RECOVERY_PROTOCOL = "strict_imported_epoch0_missing_manifest_recovery_v4"
_FROZEN_GRASP_COMMAND = epoch_runner._grasp_command
PACKED_STORAGE_PREDECESSOR_RUNNER_SHA256 = frozenset(
    {"be7ac8c0fe2835bbac6c990baaa8e409d2825317bd02e958f95c23ac048299d6"}
)


def _grasp_command_v4(*args: object, **kwargs: object) -> list[str]:
    """Build the frozen grasp command, replacing only its MPS entry point."""
    command = _FROZEN_GRASP_COMMAND(*args, **kwargs)
    runner_args = kwargs.get("args")
    if runner_args is None or not hasattr(runner_args, "repo"):
        raise FamilyShardError("v4 grasp command did not receive runner arguments")
    repo = Path(str(runner_args.repo)).expanduser().resolve()
    legacy_wrapper = (repo / "tools" / "run_with_cuda_mps.sh").resolve()
    if not command or Path(command[0]).resolve() != legacy_wrapper:
        raise FamilyShardError(
            "frozen runner MPS command shape changed; refusing an unreviewed v4 patch"
        )
    v4_wrapper = repo / "tools" / MPS_WRAPPER_NAME
    if not v4_wrapper.is_file() or not os.access(v4_wrapper, os.X_OK):
        raise FamilyShardError(f"CUDA MPS v4 wrapper is missing or not executable: {v4_wrapper}")
    command[0] = str(v4_wrapper)
    return command


def _install_v4_grasp_runtime() -> object:
    current = epoch_runner._grasp_command
    if current is not _FROZEN_GRASP_COMMAND:
        raise FamilyShardError(
            "frozen grasp command was already modified; refusing stacked runtime patches"
        )
    epoch_runner._grasp_command = _grasp_command_v4
    return current


def _restore_grasp_runtime(previous: object) -> None:
    if epoch_runner._grasp_command is _grasp_command_v4:
        epoch_runner._grasp_command = previous  # type: ignore[assignment]


def _missing(path: Path, *, label: str) -> None:
    if path.exists() or path.is_symlink():
        raise FamilyShardError(f"{label} must be absent for manifest recovery: {path}")


def _validate_catalog_inventory(run_root: Path) -> None:
    catalogs = run_root / epoch_runner.TEMPLATE_CATALOG_DIRNAME / "catalogs"
    if catalogs.is_symlink() or not catalogs.is_dir():
        raise FamilyShardError(f"bootstrap catalog directory is unsafe: {catalogs}")
    entries = sorted(path.name for path in catalogs.iterdir())
    if entries != ["epoch-000000.json"]:
        raise FamilyShardError(
            "manifest recovery requires exactly the imported Epoch 0 catalog"
        )
    bundles = run_root / epoch_runner.TEMPLATE_CATALOG_DIRNAME / "bundles"
    if bundles.is_symlink() or not bundles.is_dir():
        raise FamilyShardError(f"bootstrap bundle directory is unsafe: {bundles}")
    bundle_epochs = sorted(path.name for path in bundles.iterdir())
    if bundle_epochs != ["epoch-000000"]:
        raise FamilyShardError(
            "manifest recovery found bundle data outside imported Epoch 0"
        )


def _validate_no_epoch_execution_after_bootstrap(run_root: Path) -> None:
    epoch_zero = run_root / "epochs" / "epoch_00"
    if epoch_zero.is_symlink() or not epoch_zero.is_dir():
        raise FamilyShardError(f"imported Epoch 0 directory is unsafe: {epoch_zero}")
    epoch_zero_files = {
        path.relative_to(epoch_zero)
        for path in epoch_zero.rglob("*")
        if path.is_file() or path.is_symlink()
    }
    if epoch_zero_files != {Path("checkpoint.json")}:
        raise FamilyShardError(
            "manifest recovery found Epoch 0 execution artifacts beyond its checkpoint"
        )
    for epoch_id in range(1, epoch_runner.TOTAL_EPOCHS):
        epoch_root = run_root / "epochs" / f"epoch_{epoch_id:02d}"
        if epoch_root.is_symlink():
            raise FamilyShardError(f"later epoch directory is a symlink: {epoch_root}")
        if epoch_root.exists() and any(epoch_root.iterdir()):
            raise FamilyShardError(
                f"manifest recovery found evidence of Epoch {epoch_id} execution"
            )
    _missing(run_root / "checkpoint.json", label="final family checkpoint")


def _validate_missing_manifest_recovery(
    *,
    run_root: Path,
    campaign_root: Path | None,
    selected_ids: Sequence[int],
    family_records: list[dict[str, object]],
    runner_marker: object,
) -> None:
    """Prove this is the narrow crash window after an Epoch 0 import.

    ``epoch_runner._prepare_run(..., resume=True)`` has already validated the
    frozen runner marker, original-template hash guard, bootstrap source
    identity, and the imported catalog/checkpoint.  These checks independently
    bind the recovery to one family and reject evidence of any later work.
    """
    if len(selected_ids) != 1:
        raise FamilyShardError(
            "missing-manifest recovery requires exactly one selected family"
        )
    if not isinstance(runner_marker, dict):
        raise FamilyShardError("frozen runner marker is invalid during recovery")
    bootstrap = runner_marker.get("bootstrap_epoch0")
    if not isinstance(bootstrap, dict) or bootstrap.get("kind") != (
        "dexonomy_snapshot_epoch0_bootstrap_v1"
    ):
        raise FamilyShardError(
            "a missing manifest is recoverable only after a trusted Epoch 0 bootstrap"
        )
    selected = [record for record in family_records if bool(record["selected"])]
    if len(selected) != 1 or any(
        bootstrap.get(key) != selected[0][record_key]
        for key, record_key in (
            ("source_family", "name"),
        )
    ):
        raise FamilyShardError("bootstrap family does not match the selected family")

    verification_path = run_root / "bootstrap" / "source-epoch0-content-verified.json"
    verification = _regular_json(
        verification_path, label="bootstrap source content verification"
    )
    if verification != {
        "kind": "dexonomy_snapshot_epoch0_content_verification_v1",
        "source": bootstrap,
    }:
        raise FamilyShardError("bootstrap content-verification marker differs")

    checkpoint_path = run_root / "epochs" / "epoch_00" / "checkpoint.json"
    checkpoint = _regular_json(checkpoint_path, label="imported Epoch 0 checkpoint")
    expected_checkpoint = {
        "status": "completed",
        "epoch": 0,
        "admm_steps": 100,
        "stage_mode": "barrier_all_gpus",
        "template_update_mode": "hybrid",
        "template_feedback": "append_only_exact_catalog_v1",
        "migration": bootstrap,
    }
    if not isinstance(checkpoint, dict) or any(
        checkpoint.get(key) != value for key, value in expected_checkpoint.items()
    ):
        raise FamilyShardError("imported Epoch 0 checkpoint is not recovery-compatible")

    catalog_path = epoch_runner._catalog_path(run_root, 0)
    expected_catalog_relative = str(catalog_path.relative_to(run_root))
    if checkpoint.get("published_catalog") != expected_catalog_relative:
        raise FamilyShardError("imported Epoch 0 checkpoint names a different catalog")
    catalog = epoch_runner._validate_catalog(catalog_path, expected_epoch=0)
    source_count = bootstrap.get("source_template_count")
    counts = checkpoint.get("counts")
    if (
        not isinstance(source_count, int)
        or source_count <= 0
        or not isinstance(counts, dict)
        or counts.get("published_templates_total") != source_count
        or checkpoint.get("published_templates_delta") != source_count
        or checkpoint.get("published_templates_total") != source_count
        or catalog.get("delta_record_count") != source_count
        or catalog.get("total_record_count") != source_count
        or checkpoint.get("published_catalog_id") != catalog.get("catalog_id")
        or checkpoint.get("published_catalog_sha256") != catalog.get("sha256")
    ):
        raise FamilyShardError("imported Epoch 0 checkpoint/catalog identity differs")

    _validate_catalog_inventory(run_root)
    _validate_no_epoch_execution_after_bootstrap(run_root)
    if campaign_root is not None:
        claim = (
            campaign_root
            / ".whole-family-claims"
            / f"family_{int(selected[0]['ordinal']):02d}.json"
        )
        _missing(claim, label="campaign family claim")


def _storage_upgrade_manifest_compatible(
    existing: object,
    requested: dict[str, object],
) -> bool:
    """Allow only the audited old-runner -> packed-storage resume edge.

    The immutable shard manifest is intentionally not rewritten.  Its old SHA
    continues to bind family claims and synthetic markers; this predicate only
    acknowledges that the current runner changes storage placement/commit, not
    the ten-epoch compute/catalog contract.
    """
    if not isinstance(existing, dict):
        return False
    old_frozen = existing.get("frozen_runner")
    new_frozen = requested.get("frozen_runner")
    marker = existing.get("runner_parameters")
    if (
        not isinstance(old_frozen, dict)
        or not isinstance(new_frozen, dict)
        or old_frozen.get("sha256")
        not in PACKED_STORAGE_PREDECESSOR_RUNNER_SHA256
        or old_frozen.get("path") != new_frozen.get("path")
        or not isinstance(new_frozen.get("sha256"), str)
        or not isinstance(marker, dict)
    ):
        return False
    old_without_runner = dict(existing)
    new_without_runner = dict(requested)
    old_without_runner.pop("frozen_runner", None)
    new_without_runner.pop("frozen_runner", None)
    if old_without_runner != new_without_runner:
        return False
    execution = marker.get("execution")
    initialization = marker.get("initialization")
    return bool(
        marker.get("version") == epoch_runner.MARKER_VERSION
        and marker.get("pipeline_signature")
        == (
            "dexonomy_epoch_pipeline_v5:barrier_all_gpus:catalog_v1:"
            f"{epoch_runner.PRODUCTION_GRASP_PROFILE}"
        )
        and marker.get("epochs") == epoch_runner.TOTAL_EPOCHS == 10
        and marker.get("admm_steps") == 100
        and marker.get("template_update_mode") == "hybrid"
        and marker.get("template_feedback") == "append_only_exact_catalog_v1"
        and isinstance(execution, dict)
        and execution.get("stage_mode") == "barrier_all_gpus"
        and execution.get("grasp_profile") == epoch_runner.PRODUCTION_GRASP_PROFILE
        and isinstance(initialization, dict)
        and initialization.get("deterministic_catalog") is True
        and initialization.get("deterministic_seed") == 12
    )


def prepare_family_shard(
    runner_args: object,
    *,
    selected_ids: Sequence[int],
    campaign_root_raw: str | None,
) -> tuple[Path, list[dict[str, object]]]:
    """Prepare/resume a v3-compatible shard with narrow v4 recovery."""
    repo = Path(str(runner_args.repo)).expanduser().resolve()
    runner_path = Path(epoch_runner.__file__).resolve()
    expected_runner_path = (repo / "tools" / "run_epoch_pipeline.py").resolve()
    if runner_path != expected_runner_path:
        raise FamilyShardError(
            f"imported frozen runner does not belong to --repo: {runner_path} != "
            f"{expected_runner_path}"
        )
    campaign_root = (
        None
        if campaign_root_raw is None
        else epoch_runner._resolve_from(repo, campaign_root_raw)
    )
    repo, run_root, template_dir, hashes, _ = epoch_runner._prepare_run(runner_args)
    family_records = legacy._family_records(hashes, selected_ids)
    runner_marker_path = run_root / ".epoch-pipeline.json"
    runner_marker = legacy._regular_json(
        runner_marker_path, label="frozen runner marker"
    )
    bootstrap = (
        runner_marker.get("bootstrap_epoch0")
        if isinstance(runner_marker, dict)
        else None
    )
    if bootstrap is not None:
        selected_records = [
            record for record in family_records if bool(record["selected"])
        ]
        if (
            not isinstance(bootstrap, dict)
            or len(selected_records) != 1
            or bootstrap.get("source_family") != selected_records[0]["name"]
        ):
            raise FamilyShardError(
                "an Epoch 0 bootstrap must select exactly its matching source family"
            )
    payload = legacy._manifest_payload(
        run_root=run_root,
        template_dir=template_dir,
        selected_ids=selected_ids,
        family_records=family_records,
        runner_marker=runner_marker,
        campaign_root=campaign_root,
        runner_path=runner_path,
    )
    manifest_path = run_root / SHARD_MANIFEST
    if runner_args.resume:
        if not manifest_path.exists() and not manifest_path.is_symlink():
            _validate_missing_manifest_recovery(
                run_root=run_root,
                campaign_root=campaign_root,
                selected_ids=selected_ids,
                family_records=family_records,
                runner_marker=runner_marker,
            )
            epoch_runner._atomic_json_create_equal(manifest_path, payload)
            print(
                f"Recovered missing whole-family manifest via {RECOVERY_PROTOCOL}: "
                f"{manifest_path}",
                flush=True,
            )
        else:
            existing = legacy._regular_json(
                manifest_path, label="whole-family shard manifest"
            )
            if existing != payload and not _storage_upgrade_manifest_compatible(
                existing, payload
            ):
                raise FamilyShardError(
                    "resume family selection, runner hash, template hashes, campaign, "
                    "or runner parameters do not match the existing shard manifest"
                )
    else:
        epoch_runner._atomic_json_create_equal(manifest_path, payload)
    manifest_sha256 = legacy._sha256(manifest_path)
    if campaign_root is not None:
        legacy._claim_selected_families(
            campaign_root=campaign_root,
            run_root=run_root,
            family_records=family_records,
            manifest_sha256=manifest_sha256,
        )
    legacy._install_and_validate_synthetic_markers(
        run_root=run_root,
        family_records=family_records,
        init_gpus=runner_args.init_gpus,
        manifest_sha256=manifest_sha256,
    )
    return run_root, family_records


def _parse_wrapper_args(
    argv: Sequence[str] | None,
) -> tuple[object, list[str]]:
    return legacy._parse_wrapper_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        wrapper_args, runner_argv = _parse_wrapper_args(argv)
        runner_args = epoch_runner.parse_args(runner_argv)
        was_resume = bool(runner_args.resume)
        run_root, records = prepare_family_shard(
            runner_args,
            selected_ids=wrapper_args.families,
            campaign_root_raw=wrapper_args.campaign_root,
        )
        selected = [record for record in records if bool(record["selected"])]
        print(
            "Prepared v4 whole-family shard "
            f"{_canonical_selection(wrapper_args.families)} at {run_root}: "
            + ", ".join(
                f"{record['ordinal']}={record['name']}" for record in selected
            ),
            flush=True,
        )
        forwarded = list(runner_argv)
        if not was_resume:
            forwarded.append("--resume")
        previous = _install_v4_grasp_runtime()
        try:
            return epoch_runner.main(forwarded)
        finally:
            _restore_grasp_runtime(previous)
    except (epoch_runner.PipelineError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
