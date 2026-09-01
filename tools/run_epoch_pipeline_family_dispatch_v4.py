#!/usr/bin/env python3
"""Versioned dispatcher for ``run_epoch_pipeline_family_shard_v4.py``.

Campaign path, lock, claim, completion, and bootstrap-source semantics are
delegated to the frozen audited dispatcher.  Only the selected wrapper and its
strict preparation function are versioned here.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Sequence

try:
    from tools import run_epoch_pipeline as epoch_runner
    from tools import run_epoch_pipeline_family_dispatch as legacy_dispatch
    from tools import run_epoch_pipeline_family_shard_v4 as family_shard_v4
except ModuleNotFoundError as exc:
    if exc.name != "tools":
        raise
    import run_epoch_pipeline as epoch_runner  # type: ignore[no-redef]
    import run_epoch_pipeline_family_dispatch as legacy_dispatch  # type: ignore[no-redef]
    import run_epoch_pipeline_family_shard_v4 as family_shard_v4  # type: ignore[no-redef]


FamilyDispatchError = legacy_dispatch.FamilyDispatchError
_parse_args = legacy_dispatch._parse_args
_completed_family_is_valid = legacy_dispatch._completed_family_is_valid


def _strictly_prepare_existing(
    *,
    runner_argv: Sequence[str],
    run_root: Path,
    campaign_root: Path,
    ordinal: int,
) -> object:
    args = epoch_runner.parse_args(
        legacy_dispatch._runner_argv_for_family(
            runner_argv, run_root, resume=True
        )
    )
    family_shard_v4.prepare_family_shard(
        args,
        selected_ids=(ordinal,),
        campaign_root_raw=str(campaign_root),
    )
    return args


def _wrapper_command(
    *,
    wrapper_path: Path,
    runner_argv: Sequence[str],
    campaign_root: Path,
    run_root: Path,
    ordinal: int,
    resume: bool,
) -> list[str]:
    return legacy_dispatch._wrapper_command(
        wrapper_path=wrapper_path,
        runner_argv=runner_argv,
        campaign_root=campaign_root,
        run_root=run_root,
        ordinal=ordinal,
        resume=resume,
    )


def dispatch(
    *,
    selected_ids: Sequence[int],
    campaign_root_raw: str,
    runner_argv: Sequence[str],
    bootstrap_campaign_root_raw: str | None = None,
) -> int:
    if bootstrap_campaign_root_raw is not None and legacy_dispatch._contains_option(
        runner_argv, "--bootstrap-epoch0-family-root"
    ):
        raise FamilyDispatchError(
            "--bootstrap-epoch0-family-root is owned by "
            "--bootstrap-campaign-root for family dispatch"
        )
    wrapper_path = Path(family_shard_v4.__file__).resolve()
    repo_hint = Path(epoch_runner.__file__).resolve().parents[1]
    placeholder_root = repo_hint / ".family-dispatch-v4-argument-check"
    base_args = epoch_runner.parse_args(
        ["--run-root", str(placeholder_root), *runner_argv]
    )
    repo = Path(base_args.repo).expanduser().resolve()
    expected_wrapper = repo / "tools" / "run_epoch_pipeline_family_shard_v4.py"
    if wrapper_path != expected_wrapper.resolve():
        raise FamilyDispatchError(
            f"imported v4 family wrapper does not belong to --repo: {wrapper_path} "
            f"!= {expected_wrapper.resolve()}"
        )
    campaign_root = legacy_dispatch._safe_campaign_path(
        repo, campaign_root_raw, label="campaign root", must_exist=False
    )
    bootstrap_campaign_root = None
    if bootstrap_campaign_root_raw is not None:
        bootstrap_campaign_root = legacy_dispatch._safe_campaign_path(
            repo,
            bootstrap_campaign_root_raw,
            label="bootstrap campaign root",
            must_exist=True,
        )
        legacy_dispatch._validate_separate_campaigns(
            campaign_root, bootstrap_campaign_root
        )
    campaign_root.mkdir(parents=True, exist_ok=True)
    records = legacy_dispatch._selected_records(base_args, selected_ids)
    for record in records:
        ordinal = int(record["ordinal"])
        run_root = legacy_dispatch._family_root(campaign_root, record)
        legacy_dispatch._reject_symlink_components(
            run_root, label="family run root"
        )
        family_runner_argv = legacy_dispatch._with_bootstrap_source(
            runner_argv,
            legacy_dispatch._bootstrap_family_root(
                bootstrap_campaign_root, record
            ),
        )
        with legacy_dispatch._family_lock(campaign_root, record):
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
                        f"Family {ordinal}={record['name']}: complete, skipping "
                        f"{run_root}",
                        flush=True,
                    )
                    continue
            print(
                f"Family {ordinal}={record['name']}: "
                f"{'resuming' if resume else 'starting'} v4 {run_root}",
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
                    f"{result.returncode}; preserved for per-family v4 resume",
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
