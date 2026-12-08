#!/usr/bin/env python3
"""Strict v5 boundary for the audited v4 whole-family recovery protocol.

The scientific pipeline, create-or-equal recovery rules, immutable shard and
claim formats, and allocation-local MPS behavior remain those of v4.  V5 adds
one narrower source-upgrade rule: an existing shard frozen to the single
audited pre-packed runner is compatible only with the exact current packed
runner.  Neither manifest nor claim is rewritten by that compatibility edge.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Sequence

try:
    from tools import run_epoch_pipeline as epoch_runner
    from tools import run_epoch_pipeline_family_shard_v4 as v4
    from tools import template_catalog as _eager_template_catalog
except ModuleNotFoundError as exc:
    if exc.name != "tools":
        raise
    import run_epoch_pipeline as epoch_runner  # type: ignore[no-redef]
    import run_epoch_pipeline_family_shard_v4 as v4  # type: ignore[no-redef]
    import template_catalog as _eager_template_catalog  # type: ignore[no-redef]


SHARD_MANIFEST = v4.SHARD_MANIFEST
SYNTHETIC_MARKER_KIND = v4.SYNTHETIC_MARKER_KIND
FamilyShardError = v4.FamilyShardError
parse_family_ids = v4.parse_family_ids
_canonical_selection = v4._canonical_selection
_family_records = v4._family_records
_regular_json = v4._regular_json
MPS_WRAPPER_NAME = v4.MPS_WRAPPER_NAME
RECOVERY_PROTOCOL = v4.RECOVERY_PROTOCOL

PRE_PACKED_RUNNER_SHA256 = (
    "be7ac8c0fe2835bbac6c990baaa8e409d2825317bd02e958f95c23ac048299d6"
)
INIT_LOCAL_PACKED_RUNNER_SHA256 = (
    "84717825669a2d1e78d64a333bf173d770dc3c15db43c028275b9e767353a7d7"
)
CURRENT_PACKED_RUNNER_SHA256 = (
    "40d63552c75b80cb44208a225eea357c4c3101851fced9bb61e0d3adff7cdf10"
)
EXPECTED_MPS_WRAPPER_SHA256 = (
    "27ef945a5ce53a6411a486e2633100521829406b50aa8eb37de14231ef79c64e"
)
EXPECTED_DEXRUN_PATH = Path(
    "~/miniconda3/envs/dexonomy-gpu/bin/dexrun"
)
EXPECTED_DEXRUN_SHA256 = (
    "564f3f89d696a6142c3b22d78634419e886ab6bd2d57af668e46dc87f74ca759"
)
PACKED_STORAGE_PREDECESSOR_RUNNER_SHA256 = frozenset(
    {PRE_PACKED_RUNNER_SHA256, INIT_LOCAL_PACKED_RUNNER_SHA256}
)
PACKED_STORAGE_REQUESTED_RUNNER_SHA256 = frozenset(
    {CURRENT_PACKED_RUNNER_SHA256}
)

_FROZEN_GRASP_COMMAND = epoch_runner._grasp_command
_FROZEN_RUN_STAGE = epoch_runner._run_stage
_FROZEN_V4_STORAGE_COMPATIBILITY = v4._storage_upgrade_manifest_compatible


def _frozen_runner_sha256(value: object) -> str | None:
    if not isinstance(value, dict):
        return None
    frozen = value.get("frozen_runner")
    if not isinstance(frozen, dict):
        return None
    digest = frozen.get("sha256")
    return digest if isinstance(digest, str) else None


def _storage_upgrade_manifest_compatible(
    existing: object,
    requested: dict[str, object],
) -> bool:
    """Allow either audited storage predecessor to the local-stage runner."""

    if (
        _frozen_runner_sha256(existing)
        not in PACKED_STORAGE_PREDECESSOR_RUNNER_SHA256
        or _frozen_runner_sha256(requested) != CURRENT_PACKED_RUNNER_SHA256
        or not isinstance(existing, dict)
    ):
        return False
    # Reuse every v4 structural/scientific equality gate after normalizing
    # only the predecessor identity that v4 itself pins to its first storage
    # migration.  V5's checks above remain the sole authority for both audited
    # predecessor hashes and the exact requested runner.
    normalized_existing = dict(existing)
    frozen = existing.get("frozen_runner")
    if not isinstance(frozen, dict):
        return False
    normalized_existing["frozen_runner"] = dict(
        frozen, sha256=PRE_PACKED_RUNNER_SHA256
    )
    return _FROZEN_V4_STORAGE_COMPATIBILITY(normalized_existing, requested)


def _install_v5_storage_compatibility() -> object:
    current = v4._storage_upgrade_manifest_compatible
    if current is not _FROZEN_V4_STORAGE_COMPATIBILITY:
        raise FamilyShardError(
            "v4 storage compatibility was already modified; refusing stacked patches"
        )
    v4._storage_upgrade_manifest_compatible = _storage_upgrade_manifest_compatible
    return current


def _restore_v4_storage_compatibility(previous: object) -> None:
    if v4._storage_upgrade_manifest_compatible is not (
        _storage_upgrade_manifest_compatible
    ):
        raise FamilyShardError(
            "v5 storage compatibility changed while installed; refusing unsafe restore"
        )
    v4._storage_upgrade_manifest_compatible = previous  # type: ignore[assignment]


def prepare_family_shard(
    runner_args: object,
    *,
    selected_ids: Sequence[int],
    campaign_root_raw: str | None,
):
    """Run the v4 preparation protocol with only the strict v5 SHA edge."""

    previous = _install_v5_storage_compatibility()
    try:
        return v4.prepare_family_shard(
            runner_args,
            selected_ids=selected_ids,
            campaign_root_raw=campaign_root_raw,
        )
    finally:
        _restore_v4_storage_compatibility(previous)


def _grasp_command_v5(*args: object, **kwargs: object) -> list[str]:
    """Retain v4 science and re-pin its external shell at every grasp stage."""

    command = v4._grasp_command_v4(*args, **kwargs)
    if not command:
        raise FamilyShardError("v5 grasp command is empty")
    wrapper_input = Path(command[0]).expanduser()
    if wrapper_input.is_symlink() or not wrapper_input.is_file():
        raise FamilyShardError(
            f"v5 MPS wrapper is absent or unsafe: {wrapper_input}"
        )
    wrapper = wrapper_input.resolve()
    digest = hashlib.sha256(wrapper.read_bytes()).hexdigest()
    if digest != EXPECTED_MPS_WRAPPER_SHA256:
        raise FamilyShardError(
            f"v5 MPS wrapper SHA changed: {digest} != {EXPECTED_MPS_WRAPPER_SHA256}"
        )
    return command


def _verify_stage_dexrun(command: Sequence[str]) -> None:
    """Pin the live console entry point immediately before every stage exec."""

    if not command:
        raise FamilyShardError("v5 stage command is empty")
    dexrun_index = 1 if Path(command[0]).name == MPS_WRAPPER_NAME else 0
    if len(command) <= dexrun_index:
        raise FamilyShardError("v5 stage command has no dexrun entry point")
    candidate = Path(command[dexrun_index]).expanduser()
    if candidate.is_symlink() or not candidate.is_file():
        raise FamilyShardError(f"v5 dexrun is absent or unsafe: {candidate}")
    resolved = candidate.resolve()
    if resolved != EXPECTED_DEXRUN_PATH:
        raise FamilyShardError(
            f"v5 dexrun path changed: {resolved} != {EXPECTED_DEXRUN_PATH}"
        )
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    if digest != EXPECTED_DEXRUN_SHA256:
        raise FamilyShardError(
            f"v5 dexrun SHA changed: {digest} != {EXPECTED_DEXRUN_SHA256}"
        )


def _run_stage_v5(command: list[str], **kwargs: object) -> object:
    _verify_stage_dexrun(command)
    return _FROZEN_RUN_STAGE(command, **kwargs)


def _install_v5_grasp_runtime() -> object:
    current = epoch_runner._grasp_command
    if current is not _FROZEN_GRASP_COMMAND:
        raise FamilyShardError(
            "frozen grasp command was already modified; refusing stacked patches"
        )
    epoch_runner._grasp_command = _grasp_command_v5
    return current


def _restore_grasp_runtime(previous: object) -> None:
    if epoch_runner._grasp_command is not _grasp_command_v5:
        raise FamilyShardError(
            "v5 grasp command changed while installed; refusing unsafe restore"
        )
    epoch_runner._grasp_command = previous  # type: ignore[assignment]


def _install_v5_stage_runtime() -> object:
    current = epoch_runner._run_stage
    if current is not _FROZEN_RUN_STAGE:
        raise FamilyShardError(
            "frozen stage runner was already modified; refusing stacked patches"
        )
    epoch_runner._run_stage = _run_stage_v5
    return current


def _restore_stage_runtime(previous: object) -> None:
    if epoch_runner._run_stage is not _run_stage_v5:
        raise FamilyShardError(
            "v5 stage runner changed while installed; refusing unsafe restore"
        )
    epoch_runner._run_stage = previous  # type: ignore[assignment]


def _parse_wrapper_args(
    argv: Sequence[str] | None,
) -> tuple[object, list[str]]:
    return v4._parse_wrapper_args(argv)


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
            "Prepared v5 whole-family shard "
            f"{_canonical_selection(wrapper_args.families)} at {run_root}: "
            + ", ".join(
                f"{record['ordinal']}={record['name']}" for record in selected
            ),
            flush=True,
        )
        forwarded = list(runner_argv)
        if not was_resume:
            forwarded.append("--resume")
        previous_grasp = _install_v5_grasp_runtime()
        try:
            previous_stage = _install_v5_stage_runtime()
            try:
                return epoch_runner.main(forwarded)
            finally:
                _restore_stage_runtime(previous_stage)
        finally:
            _restore_grasp_runtime(previous_grasp)
    except (epoch_runner.PipelineError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
