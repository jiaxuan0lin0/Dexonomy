#!/usr/bin/env python3
"""Sequentially dispatch independent single-family Sharpa epoch runs.

An invocation may list any external zero-based family IDs, but an ID is only a
work-list item: every family is passed to the whole-family shard wrapper alone
and owns ``CAMPAIGN/families/NN_NAME``.  It can therefore be resumed on another
node without coupling its checkpoint or template evolution to other IDs from
the original dispatch invocation.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterator, Sequence

try:
    from tools import run_epoch_pipeline as epoch_runner
    from tools import run_epoch_pipeline_family_shard as family_shard
except ModuleNotFoundError as exc:
    if exc.name != "tools":
        raise
    import run_epoch_pipeline as epoch_runner  # type: ignore[no-redef]
    import run_epoch_pipeline_family_shard as family_shard  # type: ignore[no-redef]


class FamilyDispatchError(epoch_runner.PipelineError):
    """A dispatcher layout, lock, resume, or child-run failure."""


def _contains_option(argv: Sequence[str], option: str) -> bool:
    return any(value == option or value.startswith(f"{option}=") for value in argv)


def _parse_args(
    argv: Sequence[str] | None,
) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "Run arbitrary numeric Sharpa family IDs one at a time, each with an "
            "independent stable run root and checkpoint. All remaining options "
            "are forwarded to the frozen epoch runner."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--families",
        required=True,
        type=family_shard.parse_family_ids,
        help="inclusive external IDs, e.g. 0-4 or 0-3,8,12-16",
    )
    parser.add_argument(
        "--campaign-root",
        required=True,
        help="shared campaign root containing families/, claims, and locks",
    )
    parser.add_argument(
        "--bootstrap-campaign-root",
        help=(
            "read-only earlier campaign: a selected family with a matching "
            "families/NN_NAME root bootstraps its completed Epoch 0"
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "accepted for persistent job scripts; existing family roots are "
            "strictly resumed automatically and missing roots start normally"
        ),
    )
    dispatch_args, runner_argv = parser.parse_known_args(argv)
    if _contains_option(runner_argv, "--run-root"):
        parser.error(
            "--run-root is owned by the dispatcher; use --campaign-root and each "
            "family will receive campaign/families/NN_NAME"
        )
    return dispatch_args, runner_argv


def _resolve_campaign(repo: Path, raw: str) -> Path:
    return epoch_runner._resolve_from(repo, raw)


def _lexical_absolute(repo: Path, raw: str) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = repo / path
    return Path(os.path.abspath(path))


def _reject_symlink_components(path: Path, *, label: str) -> None:
    """Reject an existing symlink anywhere along an absolute campaign path."""
    if not path.is_absolute():
        raise FamilyDispatchError(f"{label} is not absolute: {path}")
    current = Path(path.anchor)
    for component in path.parts[1:]:
        current /= component
        if current.is_symlink():
            raise FamilyDispatchError(f"{label} must not traverse a symlink: {current}")


def _safe_campaign_path(
    repo: Path, raw: str, *, label: str, must_exist: bool
) -> Path:
    lexical = _lexical_absolute(repo, raw)
    _reject_symlink_components(lexical, label=label)
    if must_exist and not lexical.exists():
        raise FamilyDispatchError(f"{label} does not exist: {lexical}")
    if lexical.exists() and not lexical.is_dir():
        raise FamilyDispatchError(f"{label} is not a directory: {lexical}")
    return lexical.resolve()


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _validate_separate_campaigns(campaign_root: Path, bootstrap_root: Path) -> None:
    if campaign_root == bootstrap_root:
        raise FamilyDispatchError(
            "new and bootstrap campaign roots must be different: "
            f"{campaign_root}"
        )
    if _is_within(campaign_root, bootstrap_root) or _is_within(
        bootstrap_root, campaign_root
    ):
        raise FamilyDispatchError(
            "new and bootstrap campaign roots must not be nested: "
            f"{campaign_root} ; {bootstrap_root}"
        )


def _bootstrap_family_root(
    bootstrap_campaign_root: Path | None, record: dict[str, object]
) -> Path | None:
    if bootstrap_campaign_root is None:
        return None
    source = _family_root(bootstrap_campaign_root, record)
    _reject_symlink_components(source, label="bootstrap family root")
    if not source.exists():
        return None
    if not source.is_dir():
        raise FamilyDispatchError(f"bootstrap family root is not a directory: {source}")
    return source.resolve()


def _with_bootstrap_source(
    runner_argv: Sequence[str], source: Path | None
) -> list[str]:
    if source is None:
        return list(runner_argv)
    if _contains_option(runner_argv, "--bootstrap-epoch0-family-root"):
        raise FamilyDispatchError(
            "--bootstrap-epoch0-family-root is owned by "
            "--bootstrap-campaign-root for family dispatch"
        )
    return [*runner_argv, "--bootstrap-epoch0-family-root", str(source)]


def _selected_records(
    runner_args: argparse.Namespace, selected_ids: Sequence[int]
) -> list[dict[str, object]]:
    repo = Path(runner_args.repo).expanduser().resolve()
    template_dir = epoch_runner._resolve_from(repo, runner_args.template_dir)
    hashes = epoch_runner._template_hashes(template_dir)
    records = family_shard._family_records(hashes, selected_ids)
    return [record for record in records if bool(record["selected"])]


def _family_root(campaign_root: Path, record: dict[str, object]) -> Path:
    ordinal = int(record["ordinal"])
    name = str(record["name"])
    if Path(name).name != name or name in {".", ".."}:
        raise FamilyDispatchError(f"unsafe family name: {name!r}")
    return campaign_root / "families" / f"{ordinal:02d}_{name}"


@contextlib.contextmanager
def _family_lock(campaign_root: Path, record: dict[str, object]) -> Iterator[None]:
    lock_root = campaign_root / ".whole-family-locks"
    if lock_root.is_symlink() or (lock_root.exists() and not lock_root.is_dir()):
        raise FamilyDispatchError(f"family lock root is invalid: {lock_root}")
    lock_root.mkdir(parents=True, exist_ok=True)
    lock_path = lock_root / f"family_{int(record['ordinal']):02d}.lock"
    descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise FamilyDispatchError(
                f"family {record['ordinal']} ({record['name']}) is already running; "
                f"lock is held: {lock_path}"
            ) from exc
        yield
    finally:
        os.close(descriptor)


def _runner_argv_for_family(
    runner_argv: Sequence[str], run_root: Path, *, resume: bool
) -> list[str]:
    result = ["--run-root", str(run_root), *runner_argv]
    if resume:
        result.append("--resume")
    return result


def _strictly_prepare_existing(
    *,
    runner_argv: Sequence[str],
    run_root: Path,
    campaign_root: Path,
    ordinal: int,
) -> argparse.Namespace:
    args = epoch_runner.parse_args(
        _runner_argv_for_family(runner_argv, run_root, resume=True)
    )
    family_shard.prepare_family_shard(
        args,
        selected_ids=(ordinal,),
        campaign_root_raw=str(campaign_root),
    )
    return args


def _completed_family_is_valid(run_root: Path) -> bool:
    final_checkpoint_path = run_root / "checkpoint.json"
    if not final_checkpoint_path.exists() and not final_checkpoint_path.is_symlink():
        return False
    final_checkpoint = family_shard._regular_json(
        final_checkpoint_path, label="family final checkpoint"
    )
    if not isinstance(final_checkpoint, dict):
        raise FamilyDispatchError(
            f"family final checkpoint is invalid: {final_checkpoint_path}"
        )
    if final_checkpoint.get("status") != "completed":
        return False
    if final_checkpoint.get("epochs") != epoch_runner.TOTAL_EPOCHS:
        raise FamilyDispatchError(
            f"family final checkpoint has the wrong epoch count: {final_checkpoint_path}"
        )
    final_catalog: dict[str, object] | None = None
    for epoch_id in range(epoch_runner.TOTAL_EPOCHS):
        epoch_checkpoint_path = (
            run_root / "epochs" / f"epoch_{epoch_id:02d}" / "checkpoint.json"
        )
        checkpoint = family_shard._regular_json(
            epoch_checkpoint_path, label="family epoch checkpoint"
        )
        if not isinstance(checkpoint, dict) or checkpoint.get("status") != "completed":
            raise FamilyDispatchError(
                f"completed family has an incomplete epoch checkpoint: "
                f"{epoch_checkpoint_path}"
            )
        if checkpoint.get("epoch") != epoch_id:
            raise FamilyDispatchError(
                f"family epoch checkpoint ID mismatch: {epoch_checkpoint_path}"
            )
        catalog_path = epoch_runner._catalog_path(run_root, epoch_id)
        catalog = epoch_runner._validate_catalog(
            catalog_path, expected_epoch=epoch_id
        )
        if (
            checkpoint.get("published_catalog_id") != catalog["catalog_id"]
            or checkpoint.get("published_catalog_sha256") != catalog["sha256"]
        ):
            raise FamilyDispatchError(
                f"family epoch checkpoint/catalog identity mismatch: {catalog_path}"
            )
        final_catalog = catalog
    assert final_catalog is not None
    final_catalog_path = epoch_runner._catalog_path(
        run_root, epoch_runner.TOTAL_EPOCHS - 1
    )
    expected_relative_catalog = str(final_catalog_path.relative_to(run_root))
    if (
        final_checkpoint.get("published_catalog") != expected_relative_catalog
        or final_checkpoint.get("published_catalog_id")
        != final_catalog["catalog_id"]
        or final_checkpoint.get("published_catalog_sha256")
        != final_catalog["sha256"]
    ):
        raise FamilyDispatchError(
            f"family final checkpoint/catalog mismatch: {final_checkpoint_path}"
        )
    return True


def _wrapper_command(
    *,
    wrapper_path: Path,
    runner_argv: Sequence[str],
    campaign_root: Path,
    run_root: Path,
    ordinal: int,
    resume: bool,
) -> list[str]:
    command = [
        sys.executable,
        str(wrapper_path),
        "--families",
        str(ordinal),
        "--campaign-root",
        str(campaign_root),
        "--run-root",
        str(run_root),
        *runner_argv,
    ]
    if resume:
        command.append("--resume")
    return command


def dispatch(
    *,
    selected_ids: Sequence[int],
    campaign_root_raw: str,
    runner_argv: Sequence[str],
    bootstrap_campaign_root_raw: str | None = None,
) -> int:
    if bootstrap_campaign_root_raw is not None and _contains_option(
        runner_argv, "--bootstrap-epoch0-family-root"
    ):
        raise FamilyDispatchError(
            "--bootstrap-epoch0-family-root is owned by "
            "--bootstrap-campaign-root for family dispatch"
        )
    wrapper_path = Path(family_shard.__file__).resolve()
    repo_hint = Path(epoch_runner.__file__).resolve().parents[1]
    placeholder_root = repo_hint / ".family-dispatch-argument-check"
    base_args = epoch_runner.parse_args(
        ["--run-root", str(placeholder_root), *runner_argv]
    )
    repo = Path(base_args.repo).expanduser().resolve()
    expected_wrapper = repo / "tools" / "run_epoch_pipeline_family_shard.py"
    if wrapper_path != expected_wrapper.resolve():
        raise FamilyDispatchError(
            f"imported family wrapper does not belong to --repo: {wrapper_path} != "
            f"{expected_wrapper.resolve()}"
        )
    campaign_root = _safe_campaign_path(
        repo, campaign_root_raw, label="campaign root", must_exist=False
    )
    bootstrap_campaign_root = None
    if bootstrap_campaign_root_raw is not None:
        bootstrap_campaign_root = _safe_campaign_path(
            repo,
            bootstrap_campaign_root_raw,
            label="bootstrap campaign root",
            must_exist=True,
        )
        _validate_separate_campaigns(campaign_root, bootstrap_campaign_root)
    campaign_root.mkdir(parents=True, exist_ok=True)
    records = _selected_records(base_args, selected_ids)
    for record in records:
        ordinal = int(record["ordinal"])
        run_root = _family_root(campaign_root, record)
        _reject_symlink_components(run_root, label="family run root")
        family_runner_argv = _with_bootstrap_source(
            runner_argv, _bootstrap_family_root(bootstrap_campaign_root, record)
        )
        with _family_lock(campaign_root, record):
            resume = run_root.exists() or run_root.is_symlink()
            if run_root.is_symlink() or (resume and not run_root.is_dir()):
                raise FamilyDispatchError(f"family run root is invalid: {run_root}")
            if resume:
                _strictly_prepare_existing(
                    runner_argv=family_runner_argv,
                    run_root=run_root,
                    campaign_root=campaign_root,
                    ordinal=ordinal,
                )
                if _completed_family_is_valid(run_root):
                    print(
                        f"Family {ordinal}={record['name']}: complete, skipping {run_root}",
                        flush=True,
                    )
                    continue
            print(
                f"Family {ordinal}={record['name']}: "
                f"{'resuming' if resume else 'starting'} {run_root}",
                flush=True,
            )
            result = subprocess.run(
                _wrapper_command(
                    wrapper_path=wrapper_path,
                    runner_argv=family_runner_argv,
                    campaign_root=campaign_root,
                    run_root=run_root,
                    ordinal=ordinal,
                    resume=resume,
                ),
                cwd=repo,
                check=False,
            )
            if result.returncode != 0:
                print(
                    f"Family {ordinal}={record['name']} stopped with exit "
                    f"{result.returncode}; preserved for per-family resume",
                    file=sys.stderr,
                    flush=True,
                )
                return result.returncode
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args, runner_argv = _parse_args(argv)
        return dispatch(
            selected_ids=args.families,
            campaign_root_raw=args.campaign_root,
            runner_argv=runner_argv,
            bootstrap_campaign_root_raw=args.bootstrap_campaign_root,
        )
    except (epoch_runner.PipelineError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
