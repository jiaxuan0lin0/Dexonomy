#!/usr/bin/env python3
"""Local-code boundary for the unchanged v5 whole-family scientific runner.

The immutable Python modules are imported from the verified node-local launch
bundle, while ``--repo``, cwd, Hydra arguments, templates, checkpoints,
campaign claims, and outputs retain their original NFS paths and formats.  The
shard manifest records the historical logical NFS runner path while hashing the
byte-identical local runner copy; immediately before subprocess execution only,
the logical dexrun entry point is executed by the admitted node-local Python.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
from typing import Sequence

try:
    from tools import run_epoch_pipeline as epoch_runner
    from tools import run_epoch_pipeline_family_shard_v5 as v5
except ModuleNotFoundError as exc:
    if exc.name != "tools":
        raise
    import run_epoch_pipeline as epoch_runner  # type: ignore[no-redef]
    import run_epoch_pipeline_family_shard_v5 as v5  # type: ignore[no-redef]


SHARD_MANIFEST = v5.SHARD_MANIFEST
FamilyShardError = v5.FamilyShardError
CURRENT_PACKED_RUNNER_SHA256 = v5.CURRENT_PACKED_RUNNER_SHA256
_FROZEN_GRASP_COMMAND = epoch_runner._grasp_command
_FROZEN_RUN_STAGE = epoch_runner._run_stage
EXPECTED_LOCAL_DEXRUN_BODY_SHA256 = (
    "4c2321af7e5cfa2de6ad7de298e4ff8e7008638a614dfa456dcad0424e319978"
)
EXPECTED_LOCAL_DEXRUN_SHEBANG = b"#!/usr/bin/env python"
LOGICAL_REPO = Path(".")
LEGACY_ENV_ROOT = Path("~/miniconda3/envs/dexonomy-gpu")


def _local_code_root() -> Path:
    raw = os.environ.get("DEXONOMY_V6_LOCAL_CODE_ROOT", "")
    if not raw:
        raise FamilyShardError("DEXONOMY_V6_LOCAL_CODE_ROOT is absent")
    root_input = Path(raw).expanduser()
    if root_input.is_symlink() or not root_input.is_dir():
        raise FamilyShardError(f"v6 local code root is absent or unsafe: {root_input}")
    root = root_input.resolve()
    if not str(root).startswith("/tmp/"):
        raise FamilyShardError(f"v6 local code root is not job-local: {root}")
    return root


def _sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise FamilyShardError(f"v6 local runner is absent or unsafe: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _local_environment_root() -> Path:
    raw = os.environ.get("DEXONOMY_V6_LOCAL_ENV_ROOT", "")
    if not raw:
        raise FamilyShardError("DEXONOMY_V6_LOCAL_ENV_ROOT is absent")
    root_input = Path(raw).expanduser()
    if root_input.is_symlink() or not root_input.is_dir():
        raise FamilyShardError(f"v6 local environment root is absent or unsafe: {root_input}")
    root = root_input.resolve()
    if not str(root).startswith("/tmp/"):
        raise FamilyShardError(f"v6 local environment root is not job-local: {root}")
    return root


def _contained_regular_target(path: Path, *, root: Path, label: str) -> Path:
    try:
        target = path.resolve(strict=True)
        target.relative_to(root)
    except (OSError, ValueError) as exc:
        raise FamilyShardError(f"v6 local {label} escapes or is absent: {path}") from exc
    if not target.is_file() or not os.access(target, os.X_OK):
        raise FamilyShardError(f"v6 local {label} is not executable: {target}")
    return target


def _validated_local_runtime() -> tuple[Path, Path]:
    root = _local_environment_root()
    python_target = _contained_regular_target(
        root / "bin/python", root=root, label="Python"
    )
    if Path(sys.executable).resolve() != python_target or Path(sys.prefix).resolve() != root:
        raise FamilyShardError(
            "v6 dispatcher is not executing through the admitted local Python prefix"
        )
    if os.environ.get("PYTHONHOME"):
        raise FamilyShardError("PYTHONHOME is set at the v6 local runtime boundary")
    if os.environ.get("CONDA_PREFIX") != str(root):
        raise FamilyShardError("CONDA_PREFIX does not bind the admitted local environment")
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    if not path_entries or Path(path_entries[0]).resolve() != (root / "bin").resolve():
        raise FamilyShardError("PATH does not lead with the admitted local environment")
    legacy_prefix = str(LEGACY_ENV_ROOT)
    if any(legacy_prefix in entry for entry in sys.path):
        raise FamilyShardError("legacy NFS environment is present in sys.path")
    maps = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
    if legacy_prefix in maps:
        raise FamilyShardError("legacy NFS environment is present in process mappings")

    dexrun = root / "bin/dexrun"
    if dexrun.is_symlink() or not dexrun.is_file() or not os.access(dexrun, os.X_OK):
        raise FamilyShardError(f"v6 local dexrun is absent or unsafe: {dexrun}")
    content = dexrun.read_bytes()
    first_line, separator, body = content.partition(b"\n")
    if separator != b"\n" or first_line != EXPECTED_LOCAL_DEXRUN_SHEBANG:
        raise FamilyShardError(
            "v6 local dexrun shebang differs from the packed console entry point"
        )
    body_sha = hashlib.sha256(body).hexdigest()
    if body_sha != EXPECTED_LOCAL_DEXRUN_BODY_SHA256:
        raise FamilyShardError(
            f"v6 local dexrun body SHA changed: {body_sha} != "
            f"{EXPECTED_LOCAL_DEXRUN_BODY_SHA256}"
        )
    return root / "bin/python", dexrun


def _run_stage_local(command: list[str], **kwargs: object) -> object:
    """Execute the frozen command through the byte-identical local console body.

    The runner and all persistent markers continue to carry the historical NFS
    dexrun path.  Only the final subprocess argument is changed after verifying
    both the logical path and the relocated console-script/Python identities.
    """

    if not command:
        raise FamilyShardError("v6 stage command is empty")
    dexrun_index = 1 if Path(command[0]).name == v5.MPS_WRAPPER_NAME else 0
    if len(command) <= dexrun_index:
        raise FamilyShardError("v6 stage command has no dexrun entry point")
    logical = Path(command[dexrun_index]).expanduser()
    if not logical.is_absolute() or logical != v5.EXPECTED_DEXRUN_PATH:
        raise FamilyShardError(
            f"v6 logical dexrun path changed: {logical} != {v5.EXPECTED_DEXRUN_PATH}"
        )
    local_python, local_dexrun = _validated_local_runtime()
    original_repo = kwargs.get("repo")
    if not isinstance(original_repo, Path) or original_repo != LOGICAL_REPO:
        raise FamilyShardError(
            f"v6 logical stage repo changed: {original_repo} != {LOGICAL_REPO}"
        )

    # Preserve the frozen cwd and every Hydra override byte-for-byte.  Scene
    # paths are part of deterministic seeds and partial-resume sample keys, so
    # even an equivalent absolute asset path would change scientific identity.
    local_command = list(command)
    local_command[dexrun_index : dexrun_index + 1] = [
        str(local_python),
        str(local_dexrun),
    ]
    return _FROZEN_RUN_STAGE(local_command, **kwargs)


def _install_local_stage_runtime() -> object:
    current = epoch_runner._run_stage
    if current is not _FROZEN_RUN_STAGE:
        raise FamilyShardError("stage runner was modified before the v6 local boundary")
    epoch_runner._run_stage = _run_stage_local
    return current


def _restore_local_stage_runtime(previous: object) -> None:
    if epoch_runner._run_stage is not _run_stage_local:
        raise FamilyShardError("v6 local stage runner changed while installed")
    epoch_runner._run_stage = previous  # type: ignore[assignment]


def _grasp_command_local(*args: object, **kwargs: object) -> list[str]:
    command = v5.v4._FROZEN_GRASP_COMMAND(*args, **kwargs)
    runner_args = kwargs.get("args")
    if runner_args is None or not hasattr(runner_args, "repo"):
        raise FamilyShardError("v6 grasp command did not receive runner arguments")
    repo = Path(str(runner_args.repo)).expanduser().resolve()
    logical_legacy_wrapper = (repo / "tools/run_with_cuda_mps.sh").resolve()
    if not command or Path(command[0]).resolve() != logical_legacy_wrapper:
        raise FamilyShardError("frozen MPS command shape changed at the v6 local boundary")
    local_wrapper = _local_code_root() / "tools/run_with_cuda_mps_v4.sh"
    digest = _sha256(local_wrapper)
    if digest != v5.EXPECTED_MPS_WRAPPER_SHA256:
        raise FamilyShardError(
            f"v6 local MPS wrapper SHA changed: {digest} != "
            f"{v5.EXPECTED_MPS_WRAPPER_SHA256}"
        )
    command[0] = str(local_wrapper)
    return command


def _install_local_grasp_runtime() -> object:
    current = epoch_runner._grasp_command
    if current is not _FROZEN_GRASP_COMMAND:
        raise FamilyShardError("grasp command was modified before the v6 local boundary")
    epoch_runner._grasp_command = _grasp_command_local
    return current


def _restore_local_grasp_runtime(previous: object) -> None:
    if epoch_runner._grasp_command is not _grasp_command_local:
        raise FamilyShardError("v6 local grasp command changed while installed")
    epoch_runner._grasp_command = previous  # type: ignore[assignment]


def prepare_family_shard(
    runner_args: object,
    *,
    selected_ids: Sequence[int],
    campaign_root_raw: str | None,
):
    local_root = _local_code_root()
    local_runner = Path(epoch_runner.__file__).resolve()
    expected_local_runner = (local_root / "tools/run_epoch_pipeline.py").resolve()
    if local_runner != expected_local_runner:
        raise FamilyShardError(
            f"imported runner is not the verified local copy: "
            f"{local_runner} != {expected_local_runner}"
        )
    local_runner_sha = _sha256(local_runner)
    if local_runner_sha != CURRENT_PACKED_RUNNER_SHA256:
        raise FamilyShardError(
            f"v6 local runner SHA changed: {local_runner_sha} != "
            f"{CURRENT_PACKED_RUNNER_SHA256}"
        )

    repo = Path(str(runner_args.repo)).expanduser().resolve()
    logical_runner = (repo / "tools/run_epoch_pipeline.py").absolute()
    campaign_root = (
        None
        if campaign_root_raw is None
        else epoch_runner._resolve_from(repo, campaign_root_raw)
    )
    repo, run_root, template_dir, hashes, _ = epoch_runner._prepare_run(runner_args)
    family_records = v5.v4.legacy._family_records(hashes, selected_ids)
    runner_marker_path = run_root / ".epoch-pipeline.json"
    runner_marker = v5.v4.legacy._regular_json(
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

    payload = v5.v4.legacy._manifest_payload(
        run_root=run_root,
        template_dir=template_dir,
        selected_ids=selected_ids,
        family_records=family_records,
        runner_marker=runner_marker,
        campaign_root=campaign_root,
        runner_path=local_runner,
    )
    frozen = payload.get("frozen_runner")
    if not isinstance(frozen, dict) or frozen.get("sha256") != local_runner_sha:
        raise FamilyShardError("v6 local runner manifest identity differs")
    frozen["path"] = str(logical_runner)

    manifest_path = run_root / SHARD_MANIFEST
    if runner_args.resume:
        if not manifest_path.exists() and not manifest_path.is_symlink():
            v5.v4._validate_missing_manifest_recovery(
                run_root=run_root,
                campaign_root=campaign_root,
                selected_ids=selected_ids,
                family_records=family_records,
                runner_marker=runner_marker,
            )
            epoch_runner._atomic_json_create_equal(manifest_path, payload)
            print(
                "Recovered missing whole-family manifest via "
                f"{v5.RECOVERY_PROTOCOL}: {manifest_path}",
                flush=True,
            )
        else:
            existing = v5.v4.legacy._regular_json(
                manifest_path, label="whole-family shard manifest"
            )
            if existing != payload and not v5._storage_upgrade_manifest_compatible(
                existing, payload
            ):
                raise FamilyShardError(
                    "resume family selection, runner hash, template hashes, campaign, "
                    "or runner parameters do not match the existing shard manifest"
                )
    else:
        epoch_runner._atomic_json_create_equal(manifest_path, payload)
    manifest_sha256 = v5.v4.legacy._sha256(manifest_path)
    if campaign_root is not None:
        v5.v4.legacy._claim_selected_families(
            campaign_root=campaign_root,
            run_root=run_root,
            family_records=family_records,
            manifest_sha256=manifest_sha256,
        )
    v5.v4.legacy._install_and_validate_synthetic_markers(
        run_root=run_root,
        family_records=family_records,
        init_gpus=runner_args.init_gpus,
        manifest_sha256=manifest_sha256,
    )
    return run_root, family_records


def main(argv: Sequence[str] | None = None) -> int:
    try:
        wrapper_args, runner_argv = v5._parse_wrapper_args(argv)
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
            f"{v5._canonical_selection(wrapper_args.families)} at {run_root}: "
            + ", ".join(
                f"{record['ordinal']}={record['name']}" for record in selected
            ),
            flush=True,
        )
        forwarded = list(runner_argv)
        if not was_resume:
            forwarded.append("--resume")
        previous_grasp = _install_local_grasp_runtime()
        try:
            previous_stage = _install_local_stage_runtime()
            try:
                return epoch_runner.main(forwarded)
            finally:
                _restore_local_stage_runtime(previous_stage)
        finally:
            _restore_local_grasp_runtime(previous_grasp)
    except (epoch_runner.PipelineError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
