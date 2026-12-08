#!/usr/bin/env python3
"""Resume a pinned v5 family shard with a four-GPU CUDA MPS grasp lane."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Sequence

try:
    from tools import run_epoch_pipeline as epoch_runner
    from tools import run_epoch_pipeline_family_shard_v5 as v5
except ModuleNotFoundError as exc:
    if exc.name != "tools":
        raise
    import run_epoch_pipeline as epoch_runner  # type: ignore[no-redef]
    import run_epoch_pipeline_family_shard_v5 as v5  # type: ignore[no-redef]


WRAPPER_NAME = "run_with_cuda_mps_multigpu_v1.sh"
WRAPPER_SHA256 = "0145d949b0caed5520664e4abb63ad04f7d71d09e331623a86a1ee0c9124effb"


def _pinned_wrapper(repo: Path) -> Path:
    wrapper = repo / "tools" / WRAPPER_NAME
    if wrapper.is_symlink() or not wrapper.is_file():
        raise v5.FamilyShardError(f"multi-GPU MPS wrapper is absent or unsafe: {wrapper}")
    digest = hashlib.sha256(wrapper.read_bytes()).hexdigest()
    if digest != WRAPPER_SHA256:
        raise v5.FamilyShardError(
            f"multi-GPU MPS wrapper SHA changed: {digest} != {WRAPPER_SHA256}"
        )
    return wrapper


def _grasp_command_multigpu(*args: object, **kwargs: object) -> list[str]:
    command = v5._grasp_command_v5(*args, **kwargs)
    runner_args = kwargs.get("args")
    if runner_args is None or tuple(runner_args.grasp_gpus) != (0, 1, 2, 3):
        raise v5.FamilyShardError("multi-GPU grasp requires GPUs 0,1,2,3")
    wrapper = _pinned_wrapper(Path(str(runner_args.repo)).expanduser().resolve())
    command[0] = str(wrapper)
    return command


def _run_stage_multigpu(command: list[str], **kwargs: object) -> object:
    if command and Path(command[0]).name == WRAPPER_NAME:
        wrapper = _pinned_wrapper(Path(command[0]).resolve().parents[1])
        if Path(command[0]).resolve() != wrapper.resolve():
            raise v5.FamilyShardError("multi-GPU MPS wrapper path changed")
        pinned_v4 = wrapper.parent / v5.MPS_WRAPPER_NAME
        v5._verify_stage_dexrun([str(pinned_v4), *command[1:]])
    else:
        v5._verify_stage_dexrun(command)
    return v5._FROZEN_RUN_STAGE(command, **kwargs)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        wrapper_args, runner_argv = v5._parse_wrapper_args(argv)
        runner_args = epoch_runner.parse_args(runner_argv)
        if not runner_args.resume:
            raise v5.FamilyShardError("multi-GPU recovery requires --resume")
        _pinned_wrapper(Path(str(runner_args.repo)).expanduser().resolve())
        run_root, records = v5.prepare_family_shard(
            runner_args,
            selected_ids=wrapper_args.families,
            campaign_root_raw=wrapper_args.campaign_root,
        )
        selected = [record for record in records if bool(record["selected"])]
        print(
            "Prepared multi-GPU v5 whole-family shard "
            f"{v5._canonical_selection(wrapper_args.families)} at {run_root}: "
            + ", ".join(
                f"{record['ordinal']}={record['name']}" for record in selected
            ),
            flush=True,
        )
        if epoch_runner._grasp_command is not v5._FROZEN_GRASP_COMMAND:
            raise v5.FamilyShardError("frozen grasp command changed")
        if epoch_runner._run_stage is not v5._FROZEN_RUN_STAGE:
            raise v5.FamilyShardError("frozen stage runner changed")
        epoch_runner._grasp_command = _grasp_command_multigpu
        epoch_runner._run_stage = _run_stage_multigpu
        try:
            return epoch_runner.main(list(runner_argv))
        finally:
            if (
                epoch_runner._grasp_command is not _grasp_command_multigpu
                or epoch_runner._run_stage is not _run_stage_multigpu
            ):
                raise v5.FamilyShardError("multi-GPU runtime changed while installed")
            epoch_runner._grasp_command = v5._FROZEN_GRASP_COMMAND
            epoch_runner._run_stage = v5._FROZEN_RUN_STAGE
    except (epoch_runner.PipelineError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
