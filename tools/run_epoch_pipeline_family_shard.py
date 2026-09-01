#!/usr/bin/env python3
"""Run an independently submitted, whole-family Sharpa epoch shard.

External family IDs are zero-based numeric-prefix order: ID 0 is
``1_Large_Diameter``, ID 1 is ``2_Small_Diameter``, ..., and ID 32 is
``33_Inferior_Pincer``.  The frozen epoch runner still receives its complete
lexicographically sorted 33-family list.  Deterministic synthetic completion
markers suppress only unselected families, preserving the frozen runner's
internal indices, log IDs, and round-robin GPU assignment.

Each shard has its own run root and advances its selected families through all
ten epochs.  Shards may be submitted separately and need not form a complete
33-family cover.  An optional shared campaign root atomically rejects duplicate
family claims without requiring unclaimed families to be present.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Sequence

try:
    from tools import run_epoch_pipeline as epoch_runner
except ModuleNotFoundError as exc:
    if exc.name != "tools":
        raise
    import run_epoch_pipeline as epoch_runner  # type: ignore[no-redef]


SHARD_MANIFEST = ".whole-family-shard.json"
SHARD_MANIFEST_VERSION = 1
SHARD_KIND = "dexonomy_whole_family_epoch_shard_v1"
SYNTHETIC_MARKER_KIND = "dexonomy_unselected_family_init_marker_v1"
CLAIM_KIND = "dexonomy_whole_family_campaign_claim_v1"


class FamilyShardError(epoch_runner.PipelineError):
    """A family selection, shard manifest, or claim validation failure."""


def parse_family_ids(raw: str) -> tuple[int, ...]:
    """Parse an inclusive expression such as ``0-10`` or ``0-3,8,12-16``."""
    selected: set[int] = set()
    if not raw.strip():
        raise argparse.ArgumentTypeError("family selection must not be empty")
    for token in raw.split(","):
        token = token.strip()
        if not token:
            raise argparse.ArgumentTypeError("family selection contains an empty item")
        if "-" in token:
            pieces = token.split("-")
            if len(pieces) != 2 or not all(piece.isdigit() for piece in pieces):
                raise argparse.ArgumentTypeError(f"invalid family range: {token!r}")
            first, last = (int(piece) for piece in pieces)
            if first > last:
                raise argparse.ArgumentTypeError(
                    f"family range must be ascending: {token!r}"
                )
            values = range(first, last + 1)
        else:
            if not token.isdigit():
                raise argparse.ArgumentTypeError(f"invalid family ID: {token!r}")
            values = (int(token),)
        for value in values:
            if value < 0 or value >= epoch_runner.EXPECTED_TEMPLATE_COUNT:
                raise argparse.ArgumentTypeError(
                    f"family ID {value} is outside 0-"
                    f"{epoch_runner.EXPECTED_TEMPLATE_COUNT - 1}"
                )
            if value in selected:
                raise argparse.ArgumentTypeError(f"duplicate family ID: {value}")
            selected.add(value)
    return tuple(sorted(selected))


def _canonical_selection(values: Sequence[int]) -> str:
    ranges: list[str] = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = value
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(ranges)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _regular_json(path: Path, *, label: str) -> object:
    if path.is_symlink() or not path.is_file():
        raise FamilyShardError(f"{label} is not a regular file: {path}")
    try:
        with path.open("r", encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise FamilyShardError(f"cannot read {label}: {path}: {exc}") from exc


def _family_records(
    template_hashes: dict[str, str], selected_ids: Sequence[int]
) -> list[dict[str, object]]:
    internal_names = [Path(filename).stem for filename in sorted(template_hashes)]
    internal_index = {name: index for index, name in enumerate(internal_names)}
    by_prefix: dict[int, tuple[str, str]] = {}
    for filename, digest in template_hashes.items():
        name = Path(filename).stem
        prefix, separator, _ = name.partition("_")
        if not separator or not prefix.isdigit():
            raise FamilyShardError(
                f"template name lacks a numeric family prefix: {filename!r}"
            )
        numeric_prefix = int(prefix)
        if numeric_prefix in by_prefix:
            raise FamilyShardError(f"duplicate numeric family prefix: {numeric_prefix}")
        by_prefix[numeric_prefix] = (name, digest)
    expected_prefixes = set(range(1, epoch_runner.EXPECTED_TEMPLATE_COUNT + 1))
    if set(by_prefix) != expected_prefixes:
        raise FamilyShardError("template numeric prefixes are not exactly 1 through 33")
    selected = set(selected_ids)
    return [
        {
            "ordinal": prefix - 1,
            "numeric_prefix": prefix,
            "name": by_prefix[prefix][0],
            "filename": f"{by_prefix[prefix][0]}.npy",
            "internal_index": internal_index[by_prefix[prefix][0]],
            "sha256": by_prefix[prefix][1],
            "selected": prefix - 1 in selected,
        }
        for prefix in range(1, epoch_runner.EXPECTED_TEMPLATE_COUNT + 1)
    ]


def _manifest_payload(
    *,
    run_root: Path,
    template_dir: Path,
    selected_ids: Sequence[int],
    family_records: list[dict[str, object]],
    runner_marker: object,
    campaign_root: Path | None,
    runner_path: Path,
) -> dict[str, object]:
    return {
        "version": SHARD_MANIFEST_VERSION,
        "kind": SHARD_KIND,
        "run_root": str(run_root),
        "campaign_root": None if campaign_root is None else str(campaign_root),
        "epochs": epoch_runner.TOTAL_EPOCHS,
        "family_id_basis": "zero_based_numeric_template_prefix_v1",
        "selection": _canonical_selection(selected_ids),
        "selected_ordinals": list(selected_ids),
        "unselected_families": "synthetic_init_completion_markers_v1",
        "template_dir": str(template_dir),
        "families": family_records,
        "frozen_runner": {
            "path": str(runner_path),
            "sha256": _sha256(runner_path),
        },
        "runner_parameters": runner_marker,
        "resume_protocol": "wrapper_manifest_and_synthetic_markers_strict_v1",
    }


def _synthetic_payload(
    *, epoch_id: int, record: dict[str, object], gpu: int, manifest_sha256: str
) -> dict[str, object]:
    return {
        "version": 1,
        "epoch": epoch_id,
        "template_index": record["internal_index"],
        "template": record["name"],
        "gpu": gpu,
        "kind": SYNTHETIC_MARKER_KIND,
        "family_ordinal": record["ordinal"],
        "family_shard_manifest_sha256": manifest_sha256,
    }


def _validate_real_selected_marker(
    marker_path: Path,
    payload: object,
    *,
    epoch_id: int,
    record: dict[str, object],
    gpu: int,
) -> None:
    if not isinstance(payload, dict):
        raise FamilyShardError(f"selected-family init marker is invalid: {marker_path}")
    if payload.get("kind") == SYNTHETIC_MARKER_KIND:
        raise FamilyShardError(
            f"selected family has a synthetic exclusion marker: {marker_path}"
        )
    expected = {
        "version": 1,
        "epoch": epoch_id,
        "template_index": record["internal_index"],
        "template": record["name"],
        "gpu": gpu,
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise FamilyShardError(f"selected-family init marker mismatch: {marker_path}")
    if set(payload) != {*expected, "completed_at"} or not isinstance(
        payload.get("completed_at"), (int, float)
    ):
        raise FamilyShardError(
            f"selected-family marker is not a frozen-runner completion: {marker_path}"
        )


def _validate_durable_selected_init_completion(
    *,
    run_root: Path,
    epoch_id: int,
    checkpoint: dict[str, object],
) -> None:
    """Replace scratch-only real markers with the durable packed commit proof."""
    epoch_root = run_root / "epochs" / f"epoch_{epoch_id:02d}"
    runner_marker = _regular_json(
        run_root / ".epoch-pipeline.json", label="frozen runner marker"
    )
    if not isinstance(runner_marker, dict):
        raise FamilyShardError("frozen runner marker is invalid")
    template_dir_raw = runner_marker.get("template_dir")
    if not isinstance(template_dir_raw, str) or not Path(template_dir_raw).is_absolute():
        raise FamilyShardError("frozen runner marker has no absolute template directory")
    template_dir = Path(template_dir_raw).expanduser().resolve()
    packed_manifest = epoch_runner._validate_committed_epoch_packed_init_dataset(
        epoch_root=epoch_root,
        run_root=run_root,
        template_dir=template_dir,
    )
    if packed_manifest is None:
        raise FamilyShardError(
            f"completed epoch lacks durable packed init commit: {epoch_root}"
        )
    expected_summary = epoch_runner._storage_summary_path(epoch_root)
    try:
        summary_relative = expected_summary.resolve().relative_to(run_root.resolve())
    except ValueError as exc:
        raise FamilyShardError("epoch storage summary escapes family root") from exc
    if checkpoint.get("epoch_storage_summary") != summary_relative.as_posix():
        raise FamilyShardError("completed checkpoint names a different storage summary")
    if expected_summary.is_symlink() or not expected_summary.is_file():
        raise FamilyShardError(f"epoch storage summary is missing/unsafe: {expected_summary}")
    if checkpoint.get("epoch_storage_summary_sha256") != epoch_runner._sha256(
        expected_summary
    ):
        raise FamilyShardError("completed checkpoint storage summary SHA mismatch")
    summary = _regular_json(expected_summary, label="epoch storage summary")
    if not isinstance(summary, dict):
        raise FamilyShardError("epoch storage summary is invalid")
    packed = summary.get("packed_init")
    counts = summary.get("counts")
    checkpoint_counts = checkpoint.get("counts")
    dataset = epoch_runner.ExactNpyDataset(packed_manifest)
    if (
        checkpoint.get("epoch") != epoch_id
        or checkpoint.get("admm_steps") != 100
        or checkpoint.get("stage_mode") != "barrier_all_gpus"
        or not isinstance(packed, dict)
        or packed.get("path")
        != packed_manifest.resolve().relative_to(epoch_root.resolve()).as_posix()
        or packed.get("sha256") != epoch_runner._sha256(packed_manifest)
        or packed.get("dataset_id") != dataset.dataset["dataset_id"]
        or packed.get("bundle_count") != dataset.dataset["bundle_count"]
        or packed.get("record_count") != dataset.record_count
        or not isinstance(counts, dict)
        or counts.get("init") != dataset.record_count
        or not isinstance(checkpoint_counts, dict)
        or checkpoint_counts.get("init") != dataset.record_count
    ):
        raise FamilyShardError("durable selected-family init completion differs")


def _install_and_validate_synthetic_markers(
    *,
    run_root: Path,
    family_records: list[dict[str, object]],
    init_gpus: Sequence[int],
    manifest_sha256: str,
) -> None:
    if not init_gpus:
        raise FamilyShardError("the frozen runner has no initialization GPUs")
    expected_names = {
        f"template_{int(record['internal_index']):02d}.json"
        for record in family_records
    }
    for epoch_id in range(epoch_runner.TOTAL_EPOCHS):
        marker_dir = (
            run_root / "epochs" / f"epoch_{epoch_id:02d}" / "stage_markers" / "init"
        )
        if marker_dir.is_symlink() or (marker_dir.exists() and not marker_dir.is_dir()):
            raise FamilyShardError(f"init marker directory is invalid: {marker_dir}")
        marker_dir.mkdir(parents=True, exist_ok=True)
        unexpected = {
            path.name for path in marker_dir.iterdir() if path.name not in expected_names
        }
        if unexpected:
            raise FamilyShardError(
                f"unexpected init marker entries in {marker_dir}: "
                f"{', '.join(sorted(unexpected))}"
            )
        epoch_checkpoint = run_root / "epochs" / f"epoch_{epoch_id:02d}" / "checkpoint.json"
        checkpoint_completed = False
        checkpoint_imported_epoch0 = False
        if epoch_checkpoint.exists() or epoch_checkpoint.is_symlink():
            checkpoint = _regular_json(epoch_checkpoint, label="epoch checkpoint")
            checkpoint_completed = (
                isinstance(checkpoint, dict) and checkpoint.get("status") == "completed"
            )
            checkpoint_imported_epoch0 = bool(
                epoch_id == 0
                and checkpoint_completed
                and isinstance(checkpoint, dict)
                and isinstance(checkpoint.get("migration"), dict)
                and checkpoint["migration"].get("kind")
                == "dexonomy_snapshot_epoch0_bootstrap_v1"
            )
        durable_completion_validated = False
        for record in family_records:
            internal_index = int(record["internal_index"])
            gpu = int(init_gpus[internal_index % len(init_gpus)])
            marker_path = marker_dir / f"template_{internal_index:02d}.json"
            if bool(record["selected"]):
                if marker_path.exists() or marker_path.is_symlink():
                    payload = _regular_json(marker_path, label="selected-family init marker")
                    _validate_real_selected_marker(
                        marker_path,
                        payload,
                        epoch_id=epoch_id,
                        record=record,
                        gpu=gpu,
                    )
                elif checkpoint_completed:
                    if checkpoint_imported_epoch0:
                        migration = checkpoint.get("migration")
                        if (
                            not isinstance(migration, dict)
                            or migration.get("source_family") != record["name"]
                        ):
                            raise FamilyShardError(
                                "imported Epoch 0 family does not match selected family"
                            )
                        # A catalog bootstrap reuses a fully validated source
                        # Epoch 0 without pretending its init subprocess ran in
                        # the new directory.  The migration checkpoint/catalog
                        # identity is validated by the runner before this point.
                        continue
                    if not durable_completion_validated:
                        _validate_durable_selected_init_completion(
                            run_root=run_root,
                            epoch_id=epoch_id,
                            checkpoint=checkpoint,
                        )
                        durable_completion_validated = True
                    continue
                continue
            synthetic = _synthetic_payload(
                epoch_id=epoch_id,
                record=record,
                gpu=gpu,
                manifest_sha256=manifest_sha256,
            )
            epoch_runner._atomic_json_create_equal(marker_path, synthetic)


def _claim_selected_families(
    *,
    campaign_root: Path,
    run_root: Path,
    family_records: list[dict[str, object]],
    manifest_sha256: str,
) -> None:
    claim_root = campaign_root / ".whole-family-claims"
    if claim_root.is_symlink() or (claim_root.exists() and not claim_root.is_dir()):
        raise FamilyShardError(f"campaign claim root is invalid: {claim_root}")
    claim_root.mkdir(parents=True, exist_ok=True)
    claims: list[tuple[Path, dict[str, object]]] = []
    for record in family_records:
        if not bool(record["selected"]):
            continue
        payload = {
            "version": 1,
            "kind": CLAIM_KIND,
            "ordinal": record["ordinal"],
            "name": record["name"],
            "internal_index": record["internal_index"],
            "template_sha256": record["sha256"],
            "run_root": str(run_root),
            "family_shard_manifest_sha256": manifest_sha256,
        }
        path = claim_root / f"family_{int(record['ordinal']):02d}.json"
        if path.exists() or path.is_symlink():
            existing = _regular_json(path, label="campaign family claim")
            if existing != payload:
                raise FamilyShardError(
                    f"family {record['ordinal']} ({record['name']}) is already claimed: {path}"
                )
        claims.append((path, payload))
    for path, payload in claims:
        epoch_runner._atomic_json_create_equal(path, payload)


def prepare_family_shard(
    runner_args: argparse.Namespace,
    *,
    selected_ids: Sequence[int],
    campaign_root_raw: str | None,
) -> tuple[Path, list[dict[str, object]]]:
    """Prepare or strictly resume a shard before entering the frozen runner."""
    repo = Path(runner_args.repo).expanduser().resolve()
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
    family_records = _family_records(hashes, selected_ids)
    runner_marker_path = run_root / ".epoch-pipeline.json"
    runner_marker = _regular_json(runner_marker_path, label="frozen runner marker")
    bootstrap = (
        runner_marker.get("bootstrap_epoch0")
        if isinstance(runner_marker, dict)
        else None
    )
    if bootstrap is not None:
        selected_records = [record for record in family_records if bool(record["selected"])]
        if (
            not isinstance(bootstrap, dict)
            or len(selected_records) != 1
            or bootstrap.get("source_family") != selected_records[0]["name"]
        ):
            raise FamilyShardError(
                "an Epoch 0 bootstrap must select exactly its matching source family"
            )
    payload = _manifest_payload(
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
        existing = _regular_json(manifest_path, label="whole-family shard manifest")
        if existing != payload:
            raise FamilyShardError(
                "resume family selection, runner hash, template hashes, campaign, or "
                "runner parameters do not match the existing shard manifest"
            )
    else:
        epoch_runner._atomic_json_create_equal(manifest_path, payload)
    manifest_sha256 = _sha256(manifest_path)
    if campaign_root is not None:
        _claim_selected_families(
            campaign_root=campaign_root,
            run_root=run_root,
            family_records=family_records,
            manifest_sha256=manifest_sha256,
        )
    _install_and_validate_synthetic_markers(
        run_root=run_root,
        family_records=family_records,
        init_gpus=runner_args.init_gpus,
        manifest_sha256=manifest_sha256,
    )
    return run_root, family_records


def _parse_wrapper_args(
    argv: Sequence[str] | None,
) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "Select independent whole Sharpa families and forward every other "
            "argument to the frozen 10-epoch runner. Family IDs are zero-based "
            "numeric prefixes, not the runner's lexicographic indices."
        ),
        add_help=True,
        allow_abbrev=False,
        epilog=(
            "Example: --families 0-3,8,12-16 --run-root output/shard-a "
            "--n-cfg 0 --gpus 0,1 --dexrun /path/to/dexrun"
        ),
    )
    parser.add_argument(
        "--families",
        required=True,
        type=parse_family_ids,
        help="inclusive family IDs, e.g. 0-10 or 0-3,8,12-16",
    )
    parser.add_argument(
        "--campaign-root",
        help=(
            "optional shared directory for atomic duplicate-family claims; "
            "families not selected by any shard remain allowed"
        ),
    )
    wrapper_args, runner_argv = parser.parse_known_args(argv)
    return wrapper_args, runner_argv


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
            "Prepared whole-family shard "
            f"{_canonical_selection(wrapper_args.families)} at {run_root}: "
            + ", ".join(
                f"{record['ordinal']}={record['name']}"
                for record in selected
            ),
            flush=True,
        )
        # Preparation creates the frozen runner's base markers on a new shard.
        # Enter it through its own strict resume path in both new and resumed runs.
        forwarded = list(runner_argv)
        if not was_resume:
            forwarded.append("--resume")
        return epoch_runner.main(forwarded)
    except (epoch_runner.PipelineError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
