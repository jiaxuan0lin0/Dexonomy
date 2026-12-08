#!/usr/bin/env python3
"""Run Dexonomy ADMM as ten deterministic append-only template-catalog rounds.

Epoch ``e`` initializes only from the immutable catalog through epoch
``e - 1``.  The barrier schedule packs init bytes once, commits grasp/eval
outcomes as immutable bundle metadata, and feeds its eligible manifest directly
to the next catalog delta.  The unchanged compute writers remain byte-for-byte
audited at the bridge; checkpoint/resume/publication no longer rebuild their
small-file trees.  Historical bundles are never recopied or rehashed, and
changing stage timing cannot expose same-epoch templates.

The 33 original templates are immutable and guarded by SHA256.  Each epoch has
an isolated data directory so resume and drain checks do not rescan completed
epochs.

Two execution schedules are available.  ``barrier_all_gpus`` is the production
schedule: all GPUs initialize their fixed round-robin template assignments,
then all GPUs run ADMM, then evaluation runs.  ``streaming_disjoint`` retains
the older overlapping schedule with disjoint init and ADMM GPU sets.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import queue
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path, PurePosixPath
from typing import Iterable, Sequence

try:
    from tools.production.exact_npy_dataset import (
        BUILD_MARKER as EXACT_NPY_BUILD_MARKER,
        DATASET_MANIFEST as EXACT_NPY_DATASET_MANIFEST,
        ExactNpyDataset,
        PackError as ExactNpyPackError,
        build_dataset as build_exact_npy_dataset,
    )
    from tools.production.exact_npy_pack import PackReader as ExactNpyPackReader
except ModuleNotFoundError as exc:
    # Direct ``python tools/production/run_epoch_pipeline.py`` execution puts tools/ on
    # sys.path rather than the repository root.
    if exc.name != "tools":
        raise
    from exact_npy_dataset import (  # type: ignore[no-redef]
        BUILD_MARKER as EXACT_NPY_BUILD_MARKER,
        DATASET_MANIFEST as EXACT_NPY_DATASET_MANIFEST,
        ExactNpyDataset,
        PackError as ExactNpyPackError,
        build_dataset as build_exact_npy_dataset,
    )
    from exact_npy_pack import PackReader as ExactNpyPackReader  # type: ignore[no-redef]


TOTAL_EPOCHS = 10
EXPECTED_TEMPLATE_COUNT = 33
MARKER_VERSION = 5
SNAPSHOT_VERSION = 1
CATALOG_FEEDBACK_VERSION = 1
GRASP_LOG_ID = 0
EVAL_LOG_ID = 0
PACKED_INIT_CHUNK_RECORDS = 8192
PACKED_INIT_DIRNAME = "packed_init_data"
PACKED_INIT_SOURCE_MANIFEST = "source-manifest.json"
PACKED_INIT_SOURCE_DIGEST_DOMAIN = b"DEXONOMY-EPOCH-INIT-TREE-V1\0"
INIT_SCRATCH_NAMESPACE = "dexonomy-init-v1"
INIT_SCRATCH_OWNER = ".dexonomy-init-owner.json"
INIT_SCRATCH_OWNER_VERSION = 1
INIT_SYNTHETIC_MARKER_KIND = "dexonomy_unselected_family_init_marker_v1"
# Refuse to start another local small-file stage when the node root disk is
# already close to exhaustion.  Slurm does not advertise/reserve TmpDisk on
# the production cranes, so this is an infrastructure guard rather than part
# of the scientific/resume identity.
LOCAL_SCRATCH_MIN_FREE_BYTES = 64 * 1024**3
LOCAL_SCRATCH_MIN_FREE_INODES = 1_000_000
# Unknown filesystems are rejected.  tmpfs/ramfs are deliberately absent: a
# full init epoch can be large and the production fast path is specifically a
# node-local block-device path, not an unbounded memory-backed substitute.
LOCAL_INIT_SCRATCH_FILESYSTEMS = frozenset(
    {"ext2", "ext3", "ext4", "xfs", "btrfs", "zfs"}
)
TEMPLATE_CATALOG_DIRNAME = "template_catalog"
STORAGE_COMMIT_DIRNAME = "storage_commits"
STORAGE_SUMMARY_NAME = "epoch-storage-summary.json"
ELIGIBLE_MANIFEST_NAME = "eligible-template-manifest.json"
STORAGE_SCHEMA_VERSION = 1
EVAL_TMPL_MAX_EVO = 2
def eval_config_id(hand: str = "sharpa") -> str:
    """Identity of the eval stage's fixed config; ``sharpa`` gives the historical value."""
    return hashlib.sha256(
        b"DEXONOMY-EPOCH-EVAL-V1\0hand=" + hand.encode() + b"\0skip_traj=true\0"
        b"tmpl_upd_mode=hybrid\0tmpl_max_evo=2\0"
    ).hexdigest()


# Module-level so every commit builder/validator reads it at call time;
# tools/production/run_family.py sets it to eval_config_id(<run hand>) before any stage.
EVAL_CONFIG_ID = eval_config_id("sharpa")

# This is the exact, cumulatively validated Sharpa CUDA production path.  The
# runner deliberately does not expose backend switches for these values: a
# resume marker can therefore identify one execution profile instead of a
# collection of loosely compatible tuning combinations.
PRODUCTION_GRASP_PROFILE = "sharpa_exact_scene_local_mps_v1"
FIXED_GRASP_OVERRIDES = {
    "op.grasp.worker_pool_mode": "isolated_per_gpu",
    "op.grasp.mesh_query_backend": "warp_raw",
    "op.grasp.mesh_task_schedule": "scene_local",
    "op.grasp.scene_test_target_tasks_per_worker": "0",
    "op.grasp.mujoco_model_backend": "scene_cache",
    "op.grasp.mujoco_model_cache_size": "1",
    "op.grasp.qp_backend": "clarabel_cpu",
    "op.grasp.runtime_backend": "exact_cache",
    "op.grasp.substep": "10",
    "op.grasp.step_obj": "1",
    "op.grasp.step_hand": "1",
    "op.grasp.rho_admm": "1e3",
    "op.grasp.lr_obj": "2e-4",
}


class PipelineError(RuntimeError):
    """A validation, stage, or integrity failure."""


def _csv_gpus(raw: str) -> tuple[int, ...]:
    try:
        values = tuple(int(value.strip()) for value in raw.split(",") if value.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("GPU ids must be comma-separated integers") from exc
    if not values or any(value < 0 for value in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("GPU ids must be unique non-negative integers")
    return values


def _key_value(raw: str) -> tuple[str, str]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError("override must be KEY=VALUE")
    key, value = raw.split("=", 1)
    if not key or not value:
        raise argparse.ArgumentTypeError("override must have a non-empty key and value")
    return key, value


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run up to 10 deterministic snapshot epochs with init -> "
            "grasp_admm -> eval, fixed 100-step ADMM, epoch-boundary template "
            "publication, and resumable atomic barriers."
        )
    )
    parser.add_argument("--run-root", required=True, help="new isolated output root")
    parser.add_argument(
        "--n-cfg",
        required=True,
        type=int,
        help="scene configs per template per epoch; 0 means all matching configs",
    )
    parser.add_argument(
        "--gpus",
        required=True,
        type=_csv_gpus,
        help="all allocated visible GPU ids, e.g. 0,1",
    )
    parser.add_argument(
        "--stage-mode",
        choices=("barrier_all_gpus", "streaming_disjoint"),
        default="barrier_all_gpus",
        help=(
            "stage schedule: production barrier mode reuses every --gpus GPU for "
            "both init and ADMM; streaming mode requires disjoint stage GPU sets"
        ),
    )
    parser.add_argument(
        "--init-gpus",
        type=_csv_gpus,
        help="dedicated initialization GPUs (default: first id from --gpus)",
    )
    parser.add_argument(
        "--grasp-gpus",
        type=_csv_gpus,
        help="dedicated ADMM GPUs (default: remaining ids from --gpus)",
    )
    parser.add_argument(
        "--repo",
        default=str(Path(__file__).resolve().parents[2]),
        help="Dexonomy repository root",
    )
    parser.add_argument(
        "--template-dir",
        default="assets/hand/sharpa/init_tmpl",
        help="immutable original template directory, relative to --repo by default",
    )
    parser.add_argument(
        "--dexrun",
        default=os.environ.get("DEXONOMY_DEXRUN", "dexrun"),
        help="dexrun executable (use the dexonomy-gpu environment executable)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume an existing marker-v5 append-only-catalog run",
    )
    parser.add_argument(
        "--bootstrap-epoch0-family-root",
        help=(
            "read-only source family run whose fully completed snapshot Epoch 0 "
            "is imported into a new catalog run; partial later epochs are ignored"
        ),
    )
    parser.add_argument("--init-workers", type=int, default=4)
    parser.add_argument("--eval-workers", type=int, default=4)
    parser.add_argument("--processes-per-grasp-gpu", type=int, default=1)
    parser.add_argument(
        "--epoch-limit",
        type=int,
        default=TOTAL_EPOCHS,
        help=(
            "operational upper bound on completed epochs; it does not alter the "
            "stored ten-epoch scientific/resume identity"
        ),
    )
    parser.add_argument("--mesh-cache-size", type=int, default=32)
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    parser.add_argument(
        "--grasp-override",
        action="append",
        default=[],
        type=_key_value,
        metavar="KEY=VALUE",
        help=(
            "replace a non-profile diagnostic grasp override; repeat as needed. "
            "The validated CUDA/MPS, scheduler, cache, QP, and fixed-step profile "
            "cannot be changed"
        ),
    )
    args = parser.parse_args(argv)

    if args.n_cfg < 0:
        parser.error("--n-cfg must be >= 0")
    for name in ("init_workers", "eval_workers", "processes_per_grasp_gpu", "mesh_cache_size"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive")
    if not 1 <= args.epoch_limit <= TOTAL_EPOCHS:
        parser.error(f"--epoch-limit must be between 1 and {TOTAL_EPOCHS}")
    requested_init_gpus = args.init_gpus
    requested_grasp_gpus = args.grasp_gpus
    if args.stage_mode == "barrier_all_gpus":
        if requested_init_gpus is not None or requested_grasp_gpus is not None:
            parser.error(
                "--init-gpus and --grasp-gpus are only valid with "
                "--stage-mode streaming_disjoint; barrier mode always uses all --gpus"
            )
        args.init_gpus = args.gpus
        args.grasp_gpus = args.gpus
    else:
        if len(args.gpus) < 2:
            parser.error(
                "streaming mode requires at least two GPUs with disjoint stage roles"
            )
        args.init_gpus = requested_init_gpus or (args.gpus[0],)
        args.grasp_gpus = requested_grasp_gpus or tuple(args.gpus[1:])
        all_gpus = set(args.gpus)
        if not set(args.init_gpus).issubset(all_gpus):
            parser.error("--init-gpus must be a subset of --gpus")
        if not set(args.grasp_gpus).issubset(all_gpus):
            parser.error("--grasp-gpus must be a subset of --gpus")
        if set(args.init_gpus).intersection(args.grasp_gpus):
            parser.error("initialization and ADMM GPUs must be disjoint during streaming")
        if set(args.init_gpus).union(args.grasp_gpus) != all_gpus:
            parser.error("every id in --gpus must be assigned to init or grasp")

    protected = {
        "save_dir",
        "init_dir",
        "grasp_dir",
        "succ_grasp_dir",
        "debug_dir",
        "new_tmpl_dir",
        "tmpl_upd_mode",
        "op.grasp.device",
        "op.grasp.gpus",
        "op.grasp.process_per_gpu",
        "op.grasp.packed_input_manifest",
        "op.grasp.worker_pool_mode",
        "op.grasp.step",
        "op.grasp.mesh_cache_size",
        *FIXED_GRASP_OVERRIDES,
    }
    duplicate_keys: set[str] = set()
    seen_keys: set[str] = set()
    for key, _ in args.grasp_override:
        canonical_key = key.lstrip("+~")
        if canonical_key == "op.grasp" or canonical_key in protected:
            parser.error(f"--grasp-override cannot change protected key {key!r}")
        if canonical_key in seen_keys:
            duplicate_keys.add(canonical_key)
        seen_keys.add(canonical_key)
    if duplicate_keys:
        parser.error(f"duplicate grasp override(s): {', '.join(sorted(duplicate_keys))}")
    return args


def _resolve_from(base: Path, raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _template_hashes(template_dir: Path) -> dict[str, str]:
    template_paths = sorted(template_dir.glob("*.npy"))
    if len(template_paths) != EXPECTED_TEMPLATE_COUNT:
        raise PipelineError(
            f"expected {EXPECTED_TEMPLATE_COUNT} original .npy templates in {template_dir}, "
            f"found {len(template_paths)}"
        )
    return {path.name: _sha256(path) for path in template_paths}


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp_path, path)


def _atomic_json_create_equal(path: Path, payload: object) -> None:
    """Atomically create ``path`` without replacing an existing commit.

    A restart may observe an identical commit and reuse it.  Any different,
    symlinked, or non-regular destination is a hard conflict.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    def validate_existing() -> bool:
        if not path.exists() and not path.is_symlink():
            return False
        if path.is_symlink() or not path.is_file():
            raise PipelineError(f"committed JSON is not a regular file: {path}")
        if _read_json(path) != payload:
            raise PipelineError(f"committed JSON differs from requested payload: {path}")
        return True

    if validate_existing():
        return
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if not validate_existing():
                raise PipelineError(f"failed to publish committed JSON: {path}")
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_symlink(target: Path, link_path: Path) -> None:
    """Atomically point ``link_path`` at ``target`` using a relative symlink."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = link_path.with_name(
        f".{link_path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    )
    os.symlink(os.path.relpath(target, link_path.parent), tmp_path)
    os.replace(tmp_path, link_path)


def _read_json(path: Path) -> object:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _safe_relative_path(raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise PipelineError(f"unsafe snapshot relative path: {raw!r}")
    if path.suffix != ".npy":
        raise PipelineError(f"snapshot entry is not an .npy file: {raw!r}")
    return path


def _snapshot_path(run_root: Path, epoch_id: int) -> Path:
    name = "baseline" if epoch_id < 0 else f"epoch_{epoch_id:02d}"
    return run_root / "template_snapshots" / name


def _snapshot_manifest_path(snapshot_path: Path) -> Path:
    return snapshot_path / "manifest.json"


def _load_snapshot_manifest(snapshot_path: Path) -> dict[str, object]:
    manifest_path = _snapshot_manifest_path(snapshot_path)
    if not manifest_path.is_file():
        raise PipelineError(f"snapshot manifest is missing: {manifest_path}")
    manifest = _read_json(manifest_path)
    if not isinstance(manifest, dict) or manifest.get("version") != SNAPSHOT_VERSION:
        raise PipelineError(f"invalid snapshot manifest: {manifest_path}")
    entries = manifest.get("entries")
    if not isinstance(entries, dict):
        raise PipelineError(f"snapshot entries are invalid: {manifest_path}")
    for relative, metadata in entries.items():
        _safe_relative_path(relative)
        if not isinstance(metadata, dict):
            raise PipelineError(f"invalid metadata for snapshot entry {relative!r}")
        if metadata.get("payload") != relative:
            raise PipelineError(f"non-canonical payload target for {relative!r}")
        digest = metadata.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise PipelineError(f"invalid SHA256 for snapshot entry {relative!r}")
    return manifest


def _validate_snapshot(
    snapshot_path: Path,
    run_root: Path,
    *,
    verify_content: bool = False,
) -> dict[str, object]:
    manifest = _load_snapshot_manifest(snapshot_path)
    entries = manifest["entries"]
    assert isinstance(entries, dict)
    payload_root = run_root / "template_payload"
    for relative, metadata in entries.items():
        assert isinstance(relative, str) and isinstance(metadata, dict)
        relative_path = _safe_relative_path(relative)
        payload_path = payload_root / relative_path
        snapshot_link = snapshot_path / relative_path
        if not snapshot_link.is_symlink():
            raise PipelineError(f"snapshot entry is not a symlink: {snapshot_link}")
        try:
            resolved_link = snapshot_link.resolve(strict=True)
            resolved_payload = payload_path.resolve(strict=True)
        except FileNotFoundError as exc:
            raise PipelineError(f"broken snapshot link or payload: {snapshot_link}") from exc
        if resolved_link != resolved_payload:
            raise PipelineError(
                f"snapshot target mismatch for {relative!r}: "
                f"{resolved_link} != {resolved_payload}"
            )
        if verify_content and _sha256(payload_path) != metadata["sha256"]:
            raise PipelineError(f"snapshot payload content mismatch for {relative!r}")
    return manifest


def _active_snapshot(run_root: Path) -> Path:
    published = run_root / "published_new_tmpl"
    if not published.is_symlink():
        raise PipelineError(f"published template root is not a symlink: {published}")
    try:
        active = published.resolve(strict=True)
    except FileNotFoundError as exc:
        raise PipelineError(f"published template root is broken: {published}") from exc
    snapshots_root = (run_root / "template_snapshots").resolve()
    try:
        active.relative_to(snapshots_root)
    except ValueError as exc:
        raise PipelineError(f"published template root escapes snapshot storage: {active}") from exc
    _validate_snapshot(active, run_root)
    return active


def _activate_snapshot(run_root: Path, snapshot_path: Path) -> None:
    _validate_snapshot(snapshot_path, run_root)
    _atomic_symlink(snapshot_path, run_root / "published_new_tmpl")
    if _active_snapshot(run_root) != snapshot_path.resolve():
        raise PipelineError(f"failed to activate template snapshot: {snapshot_path}")


def _initialize_publication(run_root: Path, *, resume: bool) -> None:
    baseline = _snapshot_path(run_root, -1)
    if not baseline.exists():
        if resume:
            raise PipelineError(f"baseline template snapshot is missing: {baseline}")
        baseline.mkdir(parents=True, exist_ok=False)
        _atomic_json(
            _snapshot_manifest_path(baseline),
            {
                "version": SNAPSHOT_VERSION,
                "through_epoch": -1,
                "previous": None,
                "entries": {},
            },
        )
    _validate_snapshot(baseline, run_root)
    published = run_root / "published_new_tmpl"
    if resume:
        _active_snapshot(run_root)
    else:
        if published.exists() or published.is_symlink():
            raise PipelineError(f"unexpected published template path: {published}")
        _activate_snapshot(run_root, baseline)


def _assert_template_guard(template_dir: Path, expected: dict[str, str]) -> None:
    current = _template_hashes(template_dir)
    if current != expected:
        changed = sorted(set(current).symmetric_difference(expected))
        changed.extend(
            name for name in sorted(set(current).intersection(expected)) if current[name] != expected[name]
        )
        raise PipelineError(f"original template SHA256 guard failed: {', '.join(changed)}")


def _resolve_executable(raw: str) -> str:
    if os.sep in raw:
        candidate = Path(raw).expanduser().resolve()
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            raise PipelineError(f"dexrun executable is unavailable: {candidate}")
        return str(candidate)
    resolved = shutil.which(raw)
    if resolved is None:
        raise PipelineError(
            f"cannot find {raw!r}; activate dexonomy-gpu or pass its dexrun via --dexrun"
        )
    return resolved


def _count_npy(root: Path) -> int:
    if not root.is_dir():
        return 0
    count = 0
    for _, _, files in os.walk(root):
        count += sum(name.endswith(".npy") for name in files)
    return count


def _logged_paths(log_path: Path) -> set[str]:
    if not log_path.is_file():
        return set()
    with log_path.open("r", encoding="utf-8", errors="replace") as stream:
        return {os.path.abspath(line.rstrip("\n")) for line in stream if line.strip()}


def _pending_count(input_root: Path, log_path: Path) -> int:
    logged = _logged_paths(log_path)
    pending = 0
    if not input_root.is_dir():
        return pending
    for directory, _, files in os.walk(input_root):
        for name in files:
            if name.endswith(".npy"):
                path = os.path.abspath(os.path.join(directory, name))
                if path not in logged:
                    pending += 1
    return pending


def _gpu_list(gpus: Iterable[int]) -> str:
    return "[" + ",".join(str(gpu) for gpu in gpus) + "]"


def _run_stage(
    command: list[str],
    *,
    repo: Path,
    log_path: Path,
    label: str,
    environment: dict[str, str],
) -> dict[str, object]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {label}\n")
        stream.write(shlex.join(command) + "\n")
        stream.flush()
        result = subprocess.run(
            command,
            cwd=repo,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode != 0:
        raise PipelineError(
            f"stage {label} exited with {result.returncode}; see {log_path}"
        )


def _init_command(
    dexrun: str,
    *,
    epoch_root: Path,
    new_tmpl_dir: Path,
    template_name: str,
    template_index: int,
    epoch_id: int,
    gpu: int,
    n_cfg: int,
    n_worker: int,
    template_catalog_path: Path | None = None,
) -> list[str]:
    command = [
        dexrun,
        "op=init",
        "hand=sharpa",
        f"save_dir={epoch_root}",
        f"new_tmpl_dir={new_tmpl_dir}",
        "skip_done=true",
        "strict_worker_errors=true",
        "+tmpl_snapshot_deterministic=true",
        "+tmpl_snapshot_seed=12",
        "tmpl_upd_mode=hybrid",
        f"tmpl_name={template_name}",
        f"log_id={1000 + template_index}",
        f"init_gpu=[{gpu}]",
        f"n_worker={n_worker}",
        "op.epoch=1",
        f"op.epoch_offset={epoch_id}",
        f"op.object.n_cfg={n_cfg}",
    ]
    if template_catalog_path is not None:
        command.append(f"+tmpl_catalog_path={template_catalog_path}")
    return command


def _base_grasp_overrides(args: argparse.Namespace) -> dict[str, str]:
    overrides = {
        **FIXED_GRASP_OVERRIDES,
        "op.grasp.mesh_cache_size": str(args.mesh_cache_size),
    }
    overrides.update(dict(args.grasp_override))
    return overrides


def _grasp_command(
    dexrun: str,
    *,
    epoch_root: Path,
    wave_grasp_dir: Path,
    wave_debug_dir: Path,
    args: argparse.Namespace,
    stage_gpus: Sequence[int] | None = None,
    packed_input_manifest: Path | None = None,
) -> list[str]:
    grasp_gpus = tuple(stage_gpus) if stage_gpus is not None else args.grasp_gpus
    command = [
        dexrun,
        "op=grasp_admm",
        "hand=sharpa",
        f"save_dir={epoch_root}",
        f"grasp_dir={wave_grasp_dir}",
        f"debug_dir={wave_debug_dir}",
        "skip_done=true",
        "strict_worker_errors=true",
        "tmpl_upd_mode=hybrid",
        f"log_id={GRASP_LOG_ID}",
        "op.grasp.device=cuda",
        f"op.grasp.gpus={_gpu_list(grasp_gpus)}",
        f"op.grasp.process_per_gpu={args.processes_per_grasp_gpu}",
        "op.grasp.step=100",
    ]
    if packed_input_manifest is not None:
        command.append(
            f"op.grasp.packed_input_manifest={packed_input_manifest.resolve()}"
        )
    command.extend(f"{key}={value}" for key, value in _base_grasp_overrides(args).items())
    mps_wrapper = (
        Path(args.repo).expanduser().resolve() / "tools" / "production" / "run_with_cuda_mps.sh"
    )
    command.insert(0, str(mps_wrapper))
    return command


def _eval_command(
    dexrun: str,
    *,
    epoch_root: Path,
    wave_grasp_dir: Path,
    wave_succ_dir: Path,
    wave_debug_dir: Path,
    new_tmpl_dir: Path,
    n_worker: int,
) -> list[str]:
    return [
        dexrun,
        "op=eval",
        "hand=sharpa",
        f"save_dir={epoch_root}",
        f"grasp_dir={wave_grasp_dir}",
        f"succ_grasp_dir={wave_succ_dir}",
        f"debug_dir={wave_debug_dir}",
        f"new_tmpl_dir={new_tmpl_dir}",
        "skip_done=true",
        "strict_worker_errors=true",
        "skip_traj=true",
        "tmpl_upd_mode=hybrid",
        f"tmpl_max_evo={EVAL_TMPL_MAX_EVO}",
        f"n_worker={n_worker}",
        f"log_id={EVAL_LOG_ID}",
    ]


def _run_init_epoch(
    *,
    args: argparse.Namespace,
    dexrun: str,
    repo: Path,
    epoch_root: Path,
    new_tmpl_dir: Path,
    template_names: list[str],
    epoch_id: int,
    environment: dict[str, str],
    stop_event: threading.Event,
    stage_gpus: Sequence[int] | None = None,
    template_catalog_path: Path | None = None,
    log_epoch_root: Path | None = None,
) -> None:
    """Run one whole-template init barrier.

    ``epoch_root`` is the stage's physical output/marker root.  Barrier
    production passes an owned job-local root here and a persistent
    ``log_epoch_root`` so NPY candidates and completion markers cannot leak to
    shared storage while diagnostic logs remain durable.  The streaming
    compatibility schedule keeps both roots identical.
    """
    log_root = epoch_root if log_epoch_root is None else log_epoch_root
    init_gpus = tuple(stage_gpus) if stage_gpus is not None else args.init_gpus
    if not init_gpus:
        raise PipelineError("initialization requires at least one GPU")
    assignments: dict[int, list[tuple[int, str]]] = {gpu: [] for gpu in init_gpus}
    for index, name in enumerate(template_names):
        gpu = init_gpus[index % len(init_gpus)]
        assignments[gpu].append((index, name))
    first_error: list[BaseException] = []
    error_lock = threading.Lock()

    def worker(gpu: int) -> None:
        for template_index, template_name in assignments[gpu]:
            if stop_event.is_set():
                return
            try:
                completion_marker = (
                    epoch_root
                    / "stage_markers"
                    / "init"
                    / f"template_{template_index:02d}.json"
                )
                if completion_marker.is_file():
                    completed = _read_json(completion_marker)
                    expected = {
                        "version": 1,
                        "epoch": epoch_id,
                        "template_index": template_index,
                        "template": template_name,
                        "gpu": gpu,
                    }
                    if not isinstance(completed, dict) or any(
                        completed.get(key) != value for key, value in expected.items()
                    ):
                        raise PipelineError(
                            f"init completion marker mismatch: {completion_marker}"
                        )
                    continue
                command = _init_command(
                    dexrun,
                    epoch_root=epoch_root,
                    new_tmpl_dir=new_tmpl_dir,
                    template_name=template_name,
                    template_index=template_index,
                    epoch_id=epoch_id,
                    gpu=gpu,
                    n_cfg=args.n_cfg,
                    n_worker=args.init_workers,
                    template_catalog_path=template_catalog_path,
                )
                _run_stage(
                    command,
                    repo=repo,
                    log_path=log_root
                    / "orchestrator_logs"
                    / f"init_{template_index:02d}.log",
                    label=f"epoch {epoch_id} init {template_name} gpu {gpu}",
                    environment=environment,
                )
                _atomic_json(
                    completion_marker,
                    {
                        "version": 1,
                        "epoch": epoch_id,
                        "template_index": template_index,
                        "template": template_name,
                        "gpu": gpu,
                        "completed_at": time.time(),
                    },
                )
            except BaseException as exc:
                with error_lock:
                    if not first_error:
                        first_error.append(exc)
                stop_event.set()
                return

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(init_gpus)) as pool:
        futures = [pool.submit(worker, gpu) for gpu in init_gpus]
        for future in futures:
            future.result()
    if first_error:
        raise first_error[0]


def _wave_id(path: Path) -> int:
    try:
        return int(path.name.split("_", 1)[1])
    except (IndexError, ValueError) as exc:
        raise PipelineError(f"invalid wave directory: {path}") from exc


def _existing_waves(epoch_root: Path) -> list[Path]:
    grasp_root = epoch_root / "grasp_data"
    if not grasp_root.is_dir():
        return []
    return sorted(
        (path for path in grasp_root.glob("wave_*") if path.is_dir()),
        key=_wave_id,
    )


def _collect_staged_templates(epoch_root: Path) -> dict[str, tuple[Path, str]]:
    """Return logical relative path -> (resolved source, SHA256).

    Wave directory names are deliberately removed from the logical path.  Equal
    records produced in multiple waves deduplicate through their content hash;
    unequal records at one logical path are a hard correctness failure.
    """
    staged_waves = epoch_root / "staged_new_tmpl" / "waves"
    if not staged_waves.is_dir():
        return {}
    grasp_root = (epoch_root / "grasp_data").resolve()
    candidates: dict[str, list[Path]] = {}
    wave_paths = sorted(
        (path for path in staged_waves.glob("wave_*") if path.is_dir()),
        key=_wave_id,
    )
    for wave_path in wave_paths:
        for staged_path in sorted(wave_path.rglob("*.npy")):
            relative_path = staged_path.relative_to(wave_path)
            relative = relative_path.as_posix()
            _safe_relative_path(relative)
            if not staged_path.is_symlink():
                raise PipelineError(f"staged template is not a symlink: {staged_path}")
            try:
                source_path = staged_path.resolve(strict=True)
            except FileNotFoundError as exc:
                raise PipelineError(f"broken staged template link: {staged_path}") from exc
            try:
                source_relative = source_path.relative_to(grasp_root)
            except ValueError as exc:
                raise PipelineError(
                    f"staged template target escapes epoch grasp data: {staged_path}"
                ) from exc
            if (
                len(source_relative.parts) < 2
                or source_relative.parts[0] != wave_path.name
                or Path(*source_relative.parts[1:]) != relative_path
            ):
                raise PipelineError(
                    f"staged template target/logical-path mismatch: "
                    f"{staged_path} -> {source_path}"
                )
            candidates.setdefault(relative, []).append(source_path)

    normalized: dict[str, tuple[Path, str]] = {}
    for relative in sorted(candidates):
        sources = sorted(candidates[relative], key=lambda path: path.as_posix())
        source_hashes = [(source, _sha256(source)) for source in sources]
        distinct_hashes = {digest for _, digest in source_hashes}
        if len(distinct_hashes) != 1:
            detail = ", ".join(
                f"{source}:{digest}" for source, digest in source_hashes
            )
            raise PipelineError(
                f"staged template conflict at {relative!r}; content/target differs: {detail}"
            )
        normalized[relative] = source_hashes[0]
    return normalized


def _materialize_payload(source_path: Path, payload_path: Path, digest: str) -> None:
    if payload_path.exists() or payload_path.is_symlink():
        if payload_path.is_symlink() or not payload_path.is_file():
            raise PipelineError(f"template payload is not a regular file: {payload_path}")
        if _sha256(payload_path) != digest:
            raise PipelineError(
                f"template payload conflict at {payload_path}; content differs"
            )
        return

    payload_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = payload_path.with_name(
        f".{payload_path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    )
    try:
        with source_path.open("rb") as source, tmp_path.open("xb") as destination:
            shutil.copyfileobj(source, destination, length=1024 * 1024)
            destination.flush()
            os.fsync(destination.fileno())
        if _sha256(tmp_path) != digest:
            raise PipelineError(f"copied template payload failed SHA256: {payload_path}")
        os.replace(tmp_path, payload_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _publish_epoch_snapshot(run_root: Path, epoch_id: int) -> dict[str, object]:
    """Build and atomically activate the deterministic snapshot through epoch e."""
    epoch_root = run_root / "epochs" / f"epoch_{epoch_id:02d}"
    previous_snapshot = _snapshot_path(run_root, epoch_id - 1)
    previous_manifest = _validate_snapshot(previous_snapshot, run_root)
    if previous_manifest.get("through_epoch") != epoch_id - 1:
        raise PipelineError(
            f"previous snapshot epoch mismatch: expected {epoch_id - 1}, "
            f"got {previous_manifest.get('through_epoch')}"
        )
    previous_entries = previous_manifest["entries"]
    assert isinstance(previous_entries, dict)
    staged = _collect_staged_templates(epoch_root)

    merged_entries: dict[str, dict[str, str]] = {
        relative: dict(metadata)
        for relative, metadata in previous_entries.items()
        if isinstance(relative, str) and isinstance(metadata, dict)
    }
    for relative in sorted(staged):
        source_path, digest = staged[relative]
        if relative in merged_entries:
            previous_digest = merged_entries[relative].get("sha256")
            if previous_digest != digest:
                raise PipelineError(
                    f"published template conflict at {relative!r}; "
                    f"{previous_digest} != {digest}"
                )
            continue
        merged_entries[relative] = {"sha256": digest, "payload": relative}

    payload_root = run_root / "template_payload"
    for relative in sorted(staged):
        source_path, digest = staged[relative]
        _materialize_payload(source_path, payload_root / _safe_relative_path(relative), digest)

    manifest: dict[str, object] = {
        "version": SNAPSHOT_VERSION,
        "through_epoch": epoch_id,
        "previous": previous_snapshot.name,
        "entries": {relative: merged_entries[relative] for relative in sorted(merged_entries)},
    }
    final_snapshot = _snapshot_path(run_root, epoch_id)
    snapshots_root = final_snapshot.parent
    snapshots_root.mkdir(parents=True, exist_ok=True)
    if final_snapshot.exists():
        existing_manifest = _validate_snapshot(final_snapshot, run_root)
        if existing_manifest != manifest:
            raise PipelineError(
                f"existing snapshot conflicts with deterministic rebuild: {final_snapshot}"
            )
    else:
        tmp_snapshot = Path(
            tempfile.mkdtemp(prefix=f".epoch_{epoch_id:02d}.", dir=snapshots_root)
        )
        try:
            for relative in sorted(merged_entries):
                relative_path = _safe_relative_path(relative)
                snapshot_link = tmp_snapshot / relative_path
                payload_path = payload_root / relative_path
                if not payload_path.is_file() or payload_path.is_symlink():
                    raise PipelineError(f"missing canonical template payload: {payload_path}")
                if _sha256(payload_path) != merged_entries[relative]["sha256"]:
                    raise PipelineError(f"canonical payload changed: {payload_path}")
                snapshot_link.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(os.path.relpath(payload_path, snapshot_link.parent), snapshot_link)
            _atomic_json(_snapshot_manifest_path(tmp_snapshot), manifest)
            os.rename(tmp_snapshot, final_snapshot)
        finally:
            if tmp_snapshot.exists():
                shutil.rmtree(tmp_snapshot)

    _validate_snapshot(final_snapshot, run_root, verify_content=True)
    _activate_snapshot(run_root, final_snapshot)
    return manifest


def _catalog_root(run_root: Path) -> Path:
    return run_root / TEMPLATE_CATALOG_DIRNAME


def _catalog_path(run_root: Path, epoch_id: int) -> Path:
    if epoch_id < 0:
        raise PipelineError("the original-only baseline has no evolved-template catalog")
    return _catalog_root(run_root) / "catalogs" / f"epoch-{epoch_id:06d}.json"


def _validate_catalog(
    catalog_path: Path,
    *,
    expected_epoch: int | None = None,
) -> dict[str, object]:
    """Validate a complete immutable catalog chain and return bounded metadata."""
    try:
        from dexonomy.util.template_catalog import (
            TemplateCatalogError,
            TemplateCatalogReader,
        )

        with TemplateCatalogReader(catalog_path) as reader:
            if expected_epoch is not None and reader.epoch != expected_epoch:
                raise PipelineError(
                    f"template catalog epoch mismatch: expected {expected_epoch}, "
                    f"got {reader.epoch}"
                )
            node = _read_json(catalog_path)
            if not isinstance(node, dict):
                raise PipelineError(f"invalid template catalog metadata: {catalog_path}")
            return {
                "path": str(catalog_path.resolve()),
                "epoch": reader.epoch,
                "catalog_id": reader.catalog_id,
                "delta_record_count": node.get("delta_record_count"),
                "total_record_count": reader.record_count,
                "bundle_count": node.get("bundle_count"),
                "sha256": _sha256(catalog_path),
            }
    except PipelineError:
        raise
    except (OSError, ValueError, TemplateCatalogError) as exc:
        raise PipelineError(f"invalid template catalog {catalog_path}: {exc}") from exc


def _catalog_for_init(run_root: Path, epoch_id: int) -> Path | None:
    """Return the frozen catalog visible to one epoch (none for original-only e0)."""
    if epoch_id == 0:
        return None
    path = _catalog_path(run_root, epoch_id - 1)
    _validate_catalog(path, expected_epoch=epoch_id - 1)
    return path.resolve()


def _publish_epoch_catalog(
    run_root: Path,
    epoch_id: int,
    *,
    eligible_manifest: Path | None = None,
) -> dict[str, object]:
    """Append exactly this epoch's successful templates without rewriting history."""
    try:
        from dexonomy.util.template_catalog import TemplateCatalogError
        from dexonomy.util.eval_result_bundle import (
            EligibleTemplateManifest,
            EvalResultError,
        )
        from dexonomy.util.grasp_result_bundle import GraspResultError
        try:
            from tools.production.template_catalog import (
                publish_template_epoch,
                publish_template_epoch_from_eligible_manifest,
            )
        except ModuleNotFoundError as exc:
            if exc.name != "tools":
                raise
            from template_catalog import (  # type: ignore[no-redef]
                publish_template_epoch,
                publish_template_epoch_from_eligible_manifest,
            )

        epoch_root = run_root / "epochs" / f"epoch_{epoch_id:02d}"
        previous_catalog = (
            None if epoch_id == 0 else _catalog_path(run_root, epoch_id - 1)
        )
        if eligible_manifest is not None:
            eligible_manifest = eligible_manifest.expanduser().resolve()
            if eligible_manifest != _eligible_manifest_path(epoch_root).resolve():
                raise PipelineError(
                    f"eligible manifest is not the epoch commit: {eligible_manifest}"
                )
            eligible = EligibleTemplateManifest(eligible_manifest)
            expected_delta = int(eligible.summary()["eligible_count"])
            catalog_path = publish_template_epoch_from_eligible_manifest(
                _catalog_root(run_root),
                epoch_id,
                eligible_manifest,
                previous_catalog=previous_catalog,
                chunk_records=8192,
            )
        else:
            # streaming_disjoint has not yet proved a bundle-level multi-wave
            # commit.  Preserve its original symlink/catalog semantics.
            staged = _collect_staged_templates(epoch_root)
            records = (
                (relative, staged[relative][0])
                for relative in sorted(staged)
            )
            expected_delta = len(staged)
            catalog_path = publish_template_epoch(
                _catalog_root(run_root),
                epoch_id,
                records,
                previous_catalog=previous_catalog,
                chunk_records=8192,
            )
        summary = _validate_catalog(catalog_path, expected_epoch=epoch_id)
        if summary["delta_record_count"] != expected_delta:
            raise PipelineError(
                f"epoch {epoch_id} catalog delta count mismatch: "
                f"{summary['delta_record_count']} != {expected_delta}"
            )
        return summary
    except PipelineError:
        raise
    except (
        OSError,
        ValueError,
        TemplateCatalogError,
        EvalResultError,
        GraspResultError,
    ) as exc:
        raise PipelineError(
            f"failed to publish append-only template catalog for epoch {epoch_id}: {exc}"
        ) from exc


def _bootstrap_source_descriptor(
    source_root: Path,
    *,
    args: argparse.Namespace,
    expected_template_hashes: dict[str, str],
) -> dict[str, object]:
    """Validate the immutable metadata for one trusted, completed old Epoch 0."""
    if source_root.is_symlink() or not source_root.is_dir():
        raise PipelineError(
            f"Epoch 0 bootstrap source is not a normal family directory: {source_root}"
        )
    source_marker_path = source_root / ".epoch-pipeline.json"
    source_hashes_path = source_root / "original-template-sha256.json"
    source_checkpoint_path = source_root / "epochs" / "epoch_00" / "checkpoint.json"
    for label, path in (
        ("pipeline marker", source_marker_path),
        ("original-template guard", source_hashes_path),
        ("Epoch 0 checkpoint", source_checkpoint_path),
    ):
        if path.is_symlink() or not path.is_file():
            raise PipelineError(f"bootstrap source {label} is missing or unsafe: {path}")

    source_marker = _read_json(source_marker_path)
    source_hashes = _read_json(source_hashes_path)
    source_checkpoint = _read_json(source_checkpoint_path)
    if source_hashes != expected_template_hashes:
        raise PipelineError("bootstrap source original-template guard differs from this run")
    if not isinstance(source_marker, dict) or any(
        source_marker.get(key) != expected
        for key, expected in (
            ("epochs", TOTAL_EPOCHS),
            ("n_cfg", args.n_cfg),
            ("admm_steps", 100),
            ("template_update_mode", "hybrid"),
            ("template_feedback", "deterministic_epoch_snapshot_v1"),
        )
    ):
        raise PipelineError("bootstrap source was not produced by the trusted snapshot profile")
    source_execution = source_marker.get("execution")
    if not isinstance(source_execution, dict) or any(
        source_execution.get(key) != expected
        for key, expected in (
            ("stage_mode", "barrier_all_gpus"),
            ("grasp_profile", PRODUCTION_GRASP_PROFILE),
            ("grasp_worker_pool_mode", "isolated_per_gpu"),
            ("grasp_mps", True),
        )
    ):
        raise PipelineError("bootstrap source execution profile is incompatible")
    if source_marker.get("grasp_overrides") != _base_grasp_overrides(args):
        raise PipelineError("bootstrap source grasp overrides differ from this run")
    if not isinstance(source_checkpoint, dict) or any(
        source_checkpoint.get(key) != expected
        for key, expected in (
            ("status", "completed"),
            ("epoch", 0),
            ("admm_steps", 100),
            ("stage_mode", "barrier_all_gpus"),
            ("template_update_mode", "hybrid"),
            ("template_feedback", "deterministic_epoch_snapshot_v1"),
        )
    ):
        raise PipelineError("bootstrap source Epoch 0 is not a completed trusted checkpoint")

    snapshot = _snapshot_path(source_root, 0)
    manifest = _validate_snapshot(snapshot, source_root)
    if manifest.get("through_epoch") != 0:
        raise PipelineError("bootstrap source snapshot is not through Epoch 0")
    manifest_hash = _sha256(_snapshot_manifest_path(snapshot))
    if source_checkpoint.get("published_manifest_sha256") != manifest_hash:
        raise PipelineError("bootstrap source checkpoint/snapshot identity mismatch")
    entries = manifest.get("entries")
    if not isinstance(entries, dict) or not entries:
        raise PipelineError("bootstrap source Epoch 0 contains no evolved templates")
    family_names = {
        _safe_relative_path(relative).parts[0]
        for relative in entries
        if isinstance(relative, str)
    }
    if len(family_names) != 1:
        raise PipelineError(
            "bootstrap source must be one independent family, got "
            + ", ".join(sorted(family_names))
        )
    counts = source_checkpoint.get("counts")
    if not isinstance(counts, dict) or counts.get("published_templates_total") != len(entries):
        raise PipelineError("bootstrap source Epoch 0 template counts are inconsistent")
    return {
        "kind": "dexonomy_snapshot_epoch0_bootstrap_v1",
        "source_family_root": str(source_root.resolve()),
        "source_family": next(iter(family_names)),
        "source_pipeline_marker_sha256": _sha256(source_marker_path),
        "source_epoch_checkpoint_sha256": _sha256(source_checkpoint_path),
        "source_snapshot_manifest_sha256": manifest_hash,
        "source_template_count": len(entries),
    }


def _bootstrap_epoch0_catalog(
    run_root: Path,
    source_root: Path,
    descriptor: dict[str, object],
) -> None:
    """Import only a completed old Epoch 0; never read or copy partial Epoch 1."""
    checkpoint_path = run_root / "epochs" / "epoch_00" / "checkpoint.json"
    if checkpoint_path.exists() or checkpoint_path.is_symlink():
        if checkpoint_path.is_symlink() or not checkpoint_path.is_file():
            raise PipelineError(f"imported Epoch 0 checkpoint is unsafe: {checkpoint_path}")
        checkpoint = _read_json(checkpoint_path)
        if not isinstance(checkpoint, dict) or checkpoint.get("migration") != descriptor:
            raise PipelineError("existing Epoch 0 checkpoint conflicts with bootstrap source")
        catalog = _validate_catalog(_catalog_path(run_root, 0), expected_epoch=0)
        if (
            checkpoint.get("published_catalog_id") != catalog["catalog_id"]
            or checkpoint.get("published_catalog_sha256") != catalog["sha256"]
            or catalog["total_record_count"] != descriptor["source_template_count"]
        ):
            raise PipelineError("existing imported Epoch 0 catalog/checkpoint mismatch")
        return

    snapshot = _snapshot_path(source_root, 0)
    verification_marker = run_root / "bootstrap" / "source-epoch0-content-verified.json"
    verification_payload = {
        "kind": "dexonomy_snapshot_epoch0_content_verification_v1",
        "source": descriptor,
    }
    if verification_marker.exists() or verification_marker.is_symlink():
        if (
            verification_marker.is_symlink()
            or not verification_marker.is_file()
            or _read_json(verification_marker) != verification_payload
        ):
            raise PipelineError("bootstrap source content-verification marker conflicts")
    # Until the imported checkpoint commits, every retry rechecks source bytes
    # against the old manifest.  This prevents an interrupted migration from
    # accepting a payload mutation after an earlier verification marker.
    manifest = _validate_snapshot(snapshot, source_root, verify_content=True)
    if not verification_marker.exists():
        _atomic_json_create_equal(verification_marker, verification_payload)

    entries = manifest["entries"]
    assert isinstance(entries, dict)

    def source_records():
        payload_root = (source_root / "template_payload").resolve()
        for relative in sorted(entries):
            relative_path = _safe_relative_path(relative)
            payload_path = source_root / "template_payload" / relative_path
            if payload_path.is_symlink() or not payload_path.is_file():
                raise PipelineError(
                    f"bootstrap template payload is not a regular file: {payload_path}"
                )
            source = payload_path.resolve(strict=True)
            try:
                source.relative_to(payload_root)
            except ValueError as exc:
                raise PipelineError(
                    f"bootstrap template payload escapes its root: {payload_path}"
                ) from exc
            yield relative, source

    try:
        from dexonomy.util.template_catalog import TemplateCatalogError
        try:
            from tools.production.template_catalog import publish_template_epoch
        except ModuleNotFoundError as exc:
            if exc.name != "tools":
                raise
            from template_catalog import publish_template_epoch  # type: ignore[no-redef]

        catalog_path = publish_template_epoch(
            _catalog_root(run_root),
            0,
            source_records(),
            previous_catalog=None,
            chunk_records=8192,
        )
    except (OSError, ValueError, TemplateCatalogError) as exc:
        raise PipelineError(f"cannot import old Epoch 0 into template catalog: {exc}") from exc
    catalog = _validate_catalog(catalog_path, expected_epoch=0)
    if (
        catalog["delta_record_count"] != len(entries)
        or catalog["total_record_count"] != len(entries)
    ):
        raise PipelineError("imported Epoch 0 catalog count differs from source snapshot")

    source_checkpoint = _read_json(
        source_root / "epochs" / "epoch_00" / "checkpoint.json"
    )
    assert isinstance(source_checkpoint, dict)
    _atomic_json_create_equal(
        checkpoint_path,
        {
            "status": "completed",
            "epoch": 0,
            "completed_at": source_checkpoint.get("completed_at"),
            "counts": source_checkpoint.get("counts"),
            "admm_steps": 100,
            "stage_mode": "barrier_all_gpus",
            "template_update_mode": "hybrid",
            "template_feedback": "append_only_exact_catalog_v1",
            "published_catalog": str(catalog_path.relative_to(run_root)),
            "published_catalog_id": catalog["catalog_id"],
            "published_catalog_sha256": catalog["sha256"],
            "published_templates_delta": catalog["delta_record_count"],
            "published_templates_total": catalog["total_record_count"],
            "migration": descriptor,
        },
    )


def _run_streaming_epoch(
    *,
    args: argparse.Namespace,
    dexrun: str,
    repo: Path,
    run_root: Path,
    epoch_id: int,
    template_names: list[str],
    environment: dict[str, str],
    template_catalog_path: Path | None = None,
) -> None:
    epoch_root = run_root / "epochs" / f"epoch_{epoch_id:02d}"
    epoch_root.mkdir(parents=True, exist_ok=True)
    published_tmpl_dir = run_root / "published_new_tmpl"
    _active_snapshot(run_root)
    staged_tmpl_root = epoch_root / "staged_new_tmpl" / "waves"
    staged_tmpl_root.mkdir(parents=True, exist_ok=True)
    init_root = epoch_root / "init_data"
    grasp_path_log = epoch_root / "log" / f"grasp_admm_{GRASP_LOG_ID}" / "path_log.txt"
    eval_path_log = epoch_root / "log" / f"eval_{EVAL_LOG_ID}" / "path_log.txt"
    stop_event = threading.Event()
    init_done = threading.Event()
    wave_queue: queue.Queue[Path | None] = queue.Queue()

    existing_waves = _existing_waves(epoch_root)
    incomplete_waves = [
        wave for wave in existing_waves if not (wave / ".grasp-complete.json").is_file()
    ]
    if len(incomplete_waves) > 1:
        raise PipelineError(
            f"epoch {epoch_id} has more than one incomplete grasp wave: {incomplete_waves}"
        )
    reusable_wave = incomplete_waves[0] if incomplete_waves else None
    next_wave_id = 0 if not existing_waves else _wave_id(existing_waves[-1]) + 1
    if reusable_wave is not None and _pending_count(init_root, grasp_path_log) == 0:
        # The operation writes its path log only after all workers have joined.  A
        # missing marker with no pending input is therefore the narrow crash window
        # between a completed dexrun and the orchestrator marker write.
        _atomic_json(
            reusable_wave / ".grasp-complete.json",
            {
                "epoch": epoch_id,
                "completed_at": time.time(),
                "output_count": _count_npy(reusable_wave),
                "recovered_from_path_log": True,
            },
        )
        reusable_wave = None
    for wave in existing_waves:
        if (wave / ".grasp-complete.json").is_file() and not (
            wave / ".eval-complete.json"
        ).is_file():
            wave_queue.put(wave)

    def init_task() -> None:
        try:
            _run_init_epoch(
                args=args,
                dexrun=dexrun,
                repo=repo,
                epoch_root=epoch_root,
                new_tmpl_dir=published_tmpl_dir,
                template_names=template_names,
                epoch_id=epoch_id,
                environment=environment,
                stop_event=stop_event,
                template_catalog_path=template_catalog_path,
            )
        except BaseException:
            stop_event.set()
            raise
        finally:
            init_done.set()

    def grasp_task() -> None:
        nonlocal reusable_wave, next_wave_id
        call_count = 0
        try:
            while not stop_event.is_set():
                pending = _pending_count(init_root, grasp_path_log)
                if pending == 0:
                    if init_done.is_set():
                        return
                    stop_event.wait(args.poll_seconds)
                    continue

                if reusable_wave is not None:
                    wave = reusable_wave
                    reusable_wave = None
                else:
                    wave = epoch_root / "grasp_data" / f"wave_{next_wave_id:06d}"
                    next_wave_id += 1
                wave.mkdir(parents=True, exist_ok=True)
                command = _grasp_command(
                    dexrun,
                    epoch_root=epoch_root,
                    wave_grasp_dir=wave,
                    wave_debug_dir=epoch_root / "debug" / wave.name,
                    args=args,
                )
                _run_stage(
                    command,
                    repo=repo,
                    log_path=epoch_root / "orchestrator_logs" / f"grasp_{call_count:06d}.log",
                    label=f"epoch {epoch_id} grasp wave {wave.name}",
                    environment=environment,
                )
                _atomic_json(
                    wave / ".grasp-complete.json",
                    {
                        "epoch": epoch_id,
                        "completed_at": time.time(),
                        "output_count": _count_npy(wave),
                    },
                )
                wave_queue.put(wave)
                call_count += 1
        except BaseException:
            stop_event.set()
            raise
        finally:
            wave_queue.put(None)

    def eval_task() -> None:
        call_count = 0
        try:
            while True:
                wave = wave_queue.get()
                try:
                    if wave is None:
                        return
                    if stop_event.is_set():
                        return
                    command = _eval_command(
                        dexrun,
                        epoch_root=epoch_root,
                        wave_grasp_dir=wave,
                        wave_succ_dir=epoch_root / "succ_grasp" / wave.name,
                        wave_debug_dir=epoch_root / "eval_debug" / wave.name,
                        new_tmpl_dir=staged_tmpl_root / wave.name,
                        n_worker=args.eval_workers,
                    )
                    _run_stage(
                        command,
                        repo=repo,
                        log_path=epoch_root / "orchestrator_logs" / f"eval_{call_count:06d}.log",
                        label=f"epoch {epoch_id} eval wave {wave.name}",
                        environment=environment,
                    )
                    _atomic_json(
                        wave / ".eval-complete.json",
                        {
                            "epoch": epoch_id,
                            "completed_at": time.time(),
                            "input_count": _count_npy(wave),
                        },
                    )
                    call_count += 1
                finally:
                    wave_queue.task_done()
        except BaseException:
            stop_event.set()
            raise

    tasks = (init_task, grasp_task, eval_task)
    errors: list[BaseException] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futures = [pool.submit(task) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except BaseException as exc:
                stop_event.set()
                errors.append(exc)
    if errors:
        raise errors[0]

    init_count = _count_npy(init_root)
    if init_count == 0:
        raise PipelineError(
            f"epoch {epoch_id} initialization completed without producing any candidates"
        )
    remaining_init = _pending_count(init_root, grasp_path_log)
    remaining_eval = 0
    for wave in _existing_waves(epoch_root):
        remaining_eval += _pending_count(wave, eval_path_log)
    if remaining_init or remaining_eval:
        raise PipelineError(
            f"epoch {epoch_id} drain failed: {remaining_init} init and {remaining_eval} grasp "
            "records remain unconsumed"
        )


def _completion_marker_matches(
    marker_path: Path,
    expected: dict[str, object],
) -> bool:
    """Return false for a missing marker and reject a mismatched marker."""
    if not marker_path.is_file():
        return False
    completed = _read_json(marker_path)
    if not isinstance(completed, dict) or any(
        completed.get(key) != value for key, value in expected.items()
    ):
        raise PipelineError(f"stage completion marker mismatch: {marker_path}")
    return True


def _decode_mountinfo_path(raw: str) -> str:
    # mountinfo uses octal escaping for the four characters that can make its
    # whitespace-delimited format ambiguous.
    return (
        raw.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def _mount_filesystem_type(path: Path) -> tuple[str, Path]:
    """Return the longest mountpoint and filesystem type for ``path``."""
    resolved = path.resolve(strict=True)
    matches: list[tuple[int, str, Path]] = []
    try:
        lines = Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise PipelineError("cannot audit local init scratch mountinfo") from exc
    for line in lines:
        fields = line.split()
        try:
            separator = fields.index("-")
            mountpoint = Path(_decode_mountinfo_path(fields[4])).resolve(strict=True)
            filesystem_type = fields[separator + 1]
        except (IndexError, OSError, ValueError):
            continue
        try:
            resolved.relative_to(mountpoint)
        except ValueError:
            continue
        matches.append((len(mountpoint.parts), filesystem_type, mountpoint))
    if not matches:
        raise PipelineError(f"cannot identify init scratch filesystem: {resolved}")
    _, filesystem_type, mountpoint = max(matches, key=lambda value: value[0])
    return filesystem_type, mountpoint


def _assert_no_symlink_components(path: Path) -> None:
    if not path.is_absolute():
        raise PipelineError(f"init scratch path must be absolute: {path}")
    current = Path(path.anchor)
    for component in path.parts[1:]:
        if component in ("", ".", ".."):
            raise PipelineError(f"init scratch path is not canonical: {path}")
        current /= component
        try:
            metadata = os.lstat(current)
        except FileNotFoundError:
            raise PipelineError(f"init scratch path does not exist: {current}")
        if stat.S_ISLNK(metadata.st_mode):
            raise PipelineError(f"init scratch path contains a symlink: {current}")


def _safe_slurm_job_component(raw: object) -> str:
    job_id = str(raw or "").strip()
    if (
        not job_id
        or len(job_id) > 128
        or any(not (character.isalnum() or character in "._-") for character in job_id)
    ):
        raise PipelineError("barrier init requires a safe non-empty SLURM_JOB_ID")
    return job_id


def _validated_init_scratch_base(
    environment: dict[str, str],
) -> tuple[Path, str, str]:
    job_id = _safe_slurm_job_component(environment.get("SLURM_JOB_ID"))
    raw_base = environment.get("SLURM_TMPDIR") or "/tmp"
    candidate = Path(raw_base).expanduser()
    if not candidate.is_absolute() or ".." in candidate.parts:
        raise PipelineError(f"unsafe init scratch base: {candidate}")
    _assert_no_symlink_components(candidate)
    base = candidate.resolve(strict=True)
    if not base.is_dir():
        raise PipelineError(f"init scratch base is not a directory: {base}")
    filesystem_type, mountpoint = _mount_filesystem_type(base)
    if filesystem_type not in LOCAL_INIT_SCRATCH_FILESYSTEMS:
        raise PipelineError(
            "init scratch must be on a recognized node-local block filesystem; "
            f"found {filesystem_type!r} mounted at {mountpoint}"
        )
    return base, filesystem_type, job_id


def _assert_local_scratch_headroom(path: Path, *, stage: str) -> None:
    """Fail before a small-file stage can endanger the node root filesystem."""
    try:
        filesystem = os.statvfs(path)
    except OSError as exc:
        raise PipelineError(f"cannot inspect local scratch capacity for {stage}: {path}") from exc
    available_bytes = filesystem.f_bavail * filesystem.f_frsize
    available_inodes = filesystem.f_favail
    if available_bytes < LOCAL_SCRATCH_MIN_FREE_BYTES:
        raise PipelineError(
            f"local scratch has only {available_bytes / 1024**3:.1f} GiB free before "
            f"{stage}; require at least {LOCAL_SCRATCH_MIN_FREE_BYTES / 1024**3:.0f} GiB"
        )
    if available_inodes < LOCAL_SCRATCH_MIN_FREE_INODES:
        raise PipelineError(
            f"local scratch has only {available_inodes} free inodes before {stage}; "
            f"require at least {LOCAL_SCRATCH_MIN_FREE_INODES}"
        )


def _ensure_private_scratch_directory(path: Path) -> None:
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        pass
    try:
        metadata = os.lstat(path)
    except OSError as exc:
        raise PipelineError(f"cannot inspect init scratch directory: {path}") from exc
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or stat.S_ISLNK(metadata.st_mode)
        or metadata.st_uid != os.getuid()
        or stat.S_IMODE(metadata.st_mode) & 0o077
    ):
        raise PipelineError(
            f"init scratch directory must be private, real, and user-owned: {path}"
        )


def _scratch_stage_temp_name(name: str, *, marker: bool) -> bool:
    if not name.startswith(".") or not name.endswith(".tmp"):
        return False
    body = name[1 : -len(".tmp")]
    committed, separator, token = body.rpartition(".")
    if (
        not separator
        or not token
        or any(not (character.isalnum() or character in "_-") for character in token)
    ):
        return False
    if marker:
        return bool(
            committed.startswith("template_")
            and committed.endswith(".json")
            and len(committed) == len("template_00.json")
            and committed[len("template_") : len("template_") + 2].isdigit()
        )
    return committed.endswith(".npy") and len(committed) > len(".npy")


def _unlink_owned_scratch_temp(path: Path) -> None:
    try:
        metadata = os.lstat(path)
    except OSError as exc:
        raise PipelineError(f"cannot inspect init scratch temporary: {path}") from exc
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid():
        raise PipelineError(f"init scratch temporary is unsafe: {path}")
    path.unlink()
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _clean_owned_init_scratch_temps(
    scratch_root: Path,
    owner: dict[str, object],
) -> None:
    owner_path = scratch_root / INIT_SCRATCH_OWNER
    if (
        owner_path.is_symlink()
        or not owner_path.is_file()
        or _read_json(owner_path) != owner
    ):
        raise PipelineError(f"cannot clean unowned init scratch: {scratch_root}")
    marker_root = scratch_root / "stage_markers" / "init"
    if marker_root.is_dir() and not marker_root.is_symlink():
        for path in list(marker_root.iterdir()):
            if _scratch_stage_temp_name(path.name, marker=True):
                _unlink_owned_scratch_temp(path)
    init_root = scratch_root / "init_data"
    if init_root.is_dir() and not init_root.is_symlink():
        for directory, _directories, filenames in os.walk(
            init_root, topdown=True, followlinks=False
        ):
            for name in filenames:
                if _scratch_stage_temp_name(name, marker=False):
                    _unlink_owned_scratch_temp(Path(directory) / name)


def _prepare_init_scratch(
    *,
    environment: dict[str, str],
    run_root: Path,
    epoch_root: Path,
    epoch_id: int,
) -> tuple[Path, dict[str, object]]:
    """Create/reopen the exact owned job-local root for one init epoch."""
    base, filesystem_type, job_id = _validated_init_scratch_base(environment)
    run_root = run_root.expanduser().resolve()
    epoch_root = epoch_root.expanduser().resolve()
    run_token = hashlib.sha256(str(run_root).encode("utf-8")).hexdigest()[:24]
    components = (
        f"{INIT_SCRATCH_NAMESPACE}-uid-{os.getuid()}",
        f"job-{job_id}",
        f"run-{run_token}",
        f"epoch-{epoch_id:02d}",
    )
    current = base
    for component in components:
        current /= component
        _ensure_private_scratch_directory(current)
    scratch_root = current.resolve(strict=True)
    for protected in (run_root, epoch_root):
        for first, second in ((scratch_root, protected), (protected, scratch_root)):
            try:
                second.relative_to(first)
            except ValueError:
                continue
            raise PipelineError(
                f"init scratch overlaps persistent pipeline storage: {first} and {second}"
            )
    owner = {
        "version": INIT_SCRATCH_OWNER_VERSION,
        "kind": "dexonomy_job_local_init_scratch_owner",
        "uid": os.getuid(),
        "slurm_job_id": job_id,
        "run_root": str(run_root),
        "run_token": run_token,
        "epoch": epoch_id,
        "persistent_epoch_root": str(epoch_root),
        "scratch_base": str(base),
        "scratch_root": str(scratch_root),
        "filesystem_type": filesystem_type,
    }
    _atomic_json_create_equal(scratch_root / INIT_SCRATCH_OWNER, owner)
    _clean_owned_init_scratch_temps(scratch_root, owner)
    return scratch_root, owner


def _probe_owned_init_scratch(
    *,
    environment: dict[str, str],
    run_root: Path,
    epoch_root: Path,
    epoch_id: int,
) -> tuple[Path, dict[str, object]] | None:
    """Find, but never create, the current job's exact owned scratch root."""
    try:
        base, filesystem_type, job_id = _validated_init_scratch_base(environment)
    except PipelineError:
        # A complete persistent pack is independently resumable.  Missing or
        # changed scratch metadata must not turn cleanup into a dependency.
        return None
    run_root = run_root.expanduser().resolve()
    epoch_root = epoch_root.expanduser().resolve()
    run_token = hashlib.sha256(str(run_root).encode("utf-8")).hexdigest()[:24]
    scratch_root = (
        base
        / f"{INIT_SCRATCH_NAMESPACE}-uid-{os.getuid()}"
        / f"job-{job_id}"
        / f"run-{run_token}"
        / f"epoch-{epoch_id:02d}"
    )
    if not scratch_root.exists() and not scratch_root.is_symlink():
        return None
    try:
        _assert_no_symlink_components(scratch_root)
    except PipelineError:
        return None
    current = base
    for component in scratch_root.relative_to(base).parts:
        current /= component
        try:
            metadata = os.lstat(current)
        except OSError:
            return None
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid != os.getuid()
            or stat.S_IMODE(metadata.st_mode) & 0o077
        ):
            return None
    resolved = scratch_root.resolve()
    owner = {
        "version": INIT_SCRATCH_OWNER_VERSION,
        "kind": "dexonomy_job_local_init_scratch_owner",
        "uid": os.getuid(),
        "slurm_job_id": job_id,
        "run_root": str(run_root),
        "run_token": run_token,
        "epoch": epoch_id,
        "persistent_epoch_root": str(epoch_root),
        "scratch_base": str(base),
        "scratch_root": str(resolved),
        "filesystem_type": filesystem_type,
    }
    owner_path = resolved / INIT_SCRATCH_OWNER
    if owner_path.is_symlink() or not owner_path.is_file():
        return None
    try:
        if _read_json(owner_path) != owner:
            return None
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        return None
    return resolved, owner


def _cleanup_init_scratch(
    scratch_root: Path,
    owner: dict[str, object],
) -> None:
    """Delete only the exact root whose immutable owner claim still matches."""
    scratch_root = scratch_root.expanduser().resolve(strict=True)
    owner_path = scratch_root / INIT_SCRATCH_OWNER
    if (
        owner.get("version") != INIT_SCRATCH_OWNER_VERSION
        or owner.get("kind") != "dexonomy_job_local_init_scratch_owner"
        or owner.get("uid") != os.getuid()
        or owner.get("scratch_root") != str(scratch_root)
        or owner_path.is_symlink()
        or not owner_path.is_file()
        or _read_json(owner_path) != owner
    ):
        raise PipelineError(f"refusing to clean unowned init scratch: {scratch_root}")
    base = Path(str(owner.get("scratch_base", ""))).expanduser().resolve(strict=True)
    expected = (
        base
        / f"{INIT_SCRATCH_NAMESPACE}-uid-{os.getuid()}"
        / f"job-{_safe_slurm_job_component(owner.get('slurm_job_id'))}"
        / f"run-{owner.get('run_token')}"
        / f"epoch-{int(owner.get('epoch')):02d}"
    ).resolve(strict=True)
    if expected != scratch_root:
        raise PipelineError(f"init scratch owner/path mismatch: {scratch_root}")
    shutil.rmtree(scratch_root)
    directory_fd = os.open(scratch_root.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _read_init_completion_markers(
    *,
    marker_root: Path,
    template_names: Sequence[str],
    epoch_id: int,
    init_gpus: Sequence[int],
) -> dict[int, dict[str, object]]:
    if not marker_root.exists() and not marker_root.is_symlink():
        return {}
    if marker_root.is_symlink() or not marker_root.is_dir():
        raise PipelineError(f"init marker root is unsafe: {marker_root}")
    expected_names = {
        f"template_{index:02d}.json" for index in range(len(template_names))
    }
    entries = list(marker_root.iterdir())
    unexpected = sorted(path.name for path in entries if path.name not in expected_names)
    if unexpected:
        raise PipelineError(
            f"unexpected init marker entries in {marker_root}: {', '.join(unexpected)}"
        )
    markers: dict[int, dict[str, object]] = {}
    for index, template_name in enumerate(template_names):
        marker_path = marker_root / f"template_{index:02d}.json"
        if not marker_path.exists() and not marker_path.is_symlink():
            continue
        if marker_path.is_symlink() or not marker_path.is_file():
            raise PipelineError(f"init marker is not a regular file: {marker_path}")
        payload = _read_json(marker_path)
        gpu = int(init_gpus[index % len(init_gpus)])
        expected = {
            "version": 1,
            "epoch": epoch_id,
            "template_index": index,
            "template": template_name,
            "gpu": gpu,
        }
        if not isinstance(payload, dict) or any(
            payload.get(key) != value for key, value in expected.items()
        ):
            raise PipelineError(f"init completion marker mismatch: {marker_path}")
        synthetic = payload.get("kind") == INIT_SYNTHETIC_MARKER_KIND
        if synthetic:
            if "completed_at" in payload:
                raise PipelineError(f"synthetic init marker is invalid: {marker_path}")
        elif not isinstance(payload.get("completed_at"), (int, float)):
            raise PipelineError(f"real init marker lacks completion time: {marker_path}")
        markers[index] = payload
    return markers


def _regular_file_sha256_no_follow(path: Path) -> str:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise PipelineError(f"cannot safely open init record: {path}") from exc
    digest = hashlib.sha256()
    with os.fdopen(descriptor, "rb") as stream:
        metadata = os.fstat(stream.fileno())
        if not stat.S_ISREG(metadata.st_mode):
            raise PipelineError(f"init record is not a regular file: {path}")
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy_init_tree_create_equal(source_root: Path, destination_root: Path) -> None:
    """Read-only migrate a legacy tree into private scratch without overwrite."""
    source_before = _strict_init_tree_manifest(source_root, allow_empty=True)
    destination_root.mkdir(parents=True, exist_ok=True)
    for source in sorted(source_root.rglob("*.npy")):
        relative = source.relative_to(source_root)
        destination = destination_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() or destination.is_symlink():
            if (
                destination.is_symlink()
                or not destination.is_file()
                or _regular_file_sha256_no_follow(destination)
                != _regular_file_sha256_no_follow(source)
            ):
                raise PipelineError(
                    f"legacy init replay conflicts with job-local scratch: {destination}"
                )
            continue
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
        )
        temporary = Path(temporary_name)
        try:
            try:
                source_descriptor = os.open(
                    source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                )
            except OSError as exc:
                os.close(descriptor)
                raise PipelineError(
                    f"cannot safely copy legacy init input: {source}"
                ) from exc
            with os.fdopen(source_descriptor, "rb") as input_stream, os.fdopen(
                descriptor, "wb"
            ) as output_stream:
                if not stat.S_ISREG(os.fstat(input_stream.fileno()).st_mode):
                    raise PipelineError(f"legacy init input is not regular: {source}")
                shutil.copyfileobj(input_stream, output_stream, 1024 * 1024)
                output_stream.flush()
                os.fsync(output_stream.fileno())
            try:
                os.link(temporary, destination)
            except FileExistsError:
                if (
                    destination.is_symlink()
                    or not destination.is_file()
                    or _regular_file_sha256_no_follow(destination)
                    != _regular_file_sha256_no_follow(temporary)
                ):
                    raise PipelineError(
                        f"legacy init replay raced with different output: {destination}"
                    )
            temporary.unlink()
        finally:
            if temporary.exists():
                temporary.unlink()
    source_after = _strict_init_tree_manifest(source_root, allow_empty=True)
    if source_after != source_before:
        raise PipelineError("legacy init tree changed during read-only scratch migration")


def _init_tree_templates_with_records(source_root: Path) -> set[str]:
    """Return top-level template names after a strict, symlink-free audit."""
    if not source_root.exists() and not source_root.is_symlink():
        return set()
    _strict_init_tree_manifest(source_root, allow_empty=True)
    templates: set[str] = set()
    for path in source_root.rglob("*.npy"):
        relative = path.relative_to(source_root)
        if len(relative.parts) < 2:
            raise PipelineError(f"init record lacks a template directory: {path}")
        templates.add(relative.parts[0])
    return templates


def _strict_init_tree_manifest(
    source_root: Path,
    *,
    allow_empty: bool = False,
    logical_root: Path | None = None,
) -> dict[str, object]:
    """Return a bounded-memory content manifest for one completed init tree.

    Every directory entry is accounted for.  Symlinks and non-NPY files are
    rejected instead of being silently omitted by the pack writer.
    """
    if source_root.is_symlink() or not source_root.is_dir():
        raise PipelineError(
            f"completed init source is not a real directory: {source_root}"
        )
    digest = hashlib.sha256(PACKED_INIT_SOURCE_DIGEST_DOMAIN)
    record_count = 0
    payload_bytes = 0

    def visit(directory: Path) -> None:
        nonlocal record_count, payload_bytes
        try:
            with os.scandir(directory) as scanner:
                entries = sorted(scanner, key=lambda entry: entry.name)
        except OSError as exc:
            raise PipelineError(f"cannot scan completed init tree: {directory}") from exc
        for entry in entries:
            source = Path(entry.path)
            if entry.is_symlink():
                raise PipelineError(f"completed init tree contains a symlink: {source}")
            if entry.is_dir(follow_symlinks=False):
                visit(source)
                continue
            if not entry.name.endswith(".npy"):
                raise PipelineError(f"completed init tree contains an extra file: {source}")
            if not entry.is_file(follow_symlinks=False):
                raise PipelineError(f"init record is not a regular file: {source}")

            relative = source.relative_to(source_root).as_posix()
            relative_bytes = relative.encode("utf-8")
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
            try:
                descriptor = os.open(source, flags)
            except OSError as exc:
                raise PipelineError(f"cannot open init record safely: {source}") from exc
            content_digest = hashlib.sha256()
            with os.fdopen(descriptor, "rb") as stream:
                source_stat = os.fstat(stream.fileno())
                if not stat.S_ISREG(source_stat.st_mode) or source_stat.st_size < 1:
                    raise PipelineError(
                        f"init record must be a non-empty regular file: {source}"
                    )
                while True:
                    block = stream.read(1024 * 1024)
                    if not block:
                        break
                    content_digest.update(block)
            digest.update(len(relative_bytes).to_bytes(4, "little"))
            digest.update(relative_bytes)
            digest.update(source_stat.st_size.to_bytes(8, "little"))
            digest.update(content_digest.digest())
            record_count += 1
            payload_bytes += source_stat.st_size

    visit(source_root)
    if record_count == 0 and not allow_empty:
        raise PipelineError(f"completed init tree has no NPY records: {source_root}")
    return {
        "algorithm": "sha256-path-size-content-v1",
        "root": str(source_root if logical_root is None else logical_root),
        "record_count": record_count,
        "payload_bytes": payload_bytes,
        "sha256": digest.hexdigest(),
    }


def _packed_init_temp_name(name: str, *, bundle: bool) -> bool:
    if bundle:
        prefix = ".bundle-"
        if not name.startswith(prefix) or len(name) <= len(prefix) + 6:
            return False
        ordinal = name[len(prefix) : len(prefix) + 6]
        remainder = name[len(prefix) + 6 :]
        if not ordinal.isdigit() or not remainder.startswith(".dxnp."):
            return False
        token = remainder[len(".dxnp.") : -len(".tmp")]
    else:
        token = ""
        for committed_name in (
            EXACT_NPY_BUILD_MARKER,
            EXACT_NPY_DATASET_MANIFEST,
            PACKED_INIT_SOURCE_MANIFEST,
        ):
            prefix = f".{committed_name}."
            if name.startswith(prefix) and name.endswith(".tmp"):
                token = name[len(prefix) : -len(".tmp")]
                break
    return bool(
        name.endswith(".tmp")
        and token
        and all(character.isalnum() or character in "_-" for character in token)
    )


def _unlink_owned_packed_temp(path: Path) -> None:
    try:
        metadata = os.lstat(path)
    except OSError as exc:
        raise PipelineError(f"cannot inspect packed-init temporary: {path}") from exc
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid():
        raise PipelineError(f"packed-init temporary is unsafe: {path}")
    path.unlink()
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _clean_packed_init_crash_temps(packed_root: Path) -> None:
    """Remove only strict mkstemp names left before an atomic publication."""
    for path in list(packed_root.iterdir()):
        if _packed_init_temp_name(path.name, bundle=False):
            _unlink_owned_packed_temp(path)
    bundle_root = packed_root / "bundles"
    if bundle_root.is_dir() and not bundle_root.is_symlink():
        for path in list(bundle_root.iterdir()):
            if _packed_init_temp_name(path.name, bundle=True):
                _unlink_owned_packed_temp(path)


def _assert_packed_init_root_layout(packed_root: Path) -> None:
    """Reject unowned or symlinked entries in the private packed-init root."""
    if not packed_root.exists() and not packed_root.is_symlink():
        return
    if packed_root.is_symlink() or not packed_root.is_dir():
        raise PipelineError(f"packed init root is not a real directory: {packed_root}")
    _clean_packed_init_crash_temps(packed_root)
    allowed = {
        EXACT_NPY_BUILD_MARKER,
        EXACT_NPY_DATASET_MANIFEST,
        PACKED_INIT_SOURCE_MANIFEST,
        "bundles",
    }
    with os.scandir(packed_root) as scanner:
        entries = list(scanner)
    for entry in entries:
        path = Path(entry.path)
        if entry.is_symlink():
            raise PipelineError(f"packed init root contains a symlink: {path}")
        if entry.name not in allowed:
            raise PipelineError(f"packed init root contains an extra entry: {path}")
        if entry.name == "bundles" and not entry.is_dir(follow_symlinks=False):
            raise PipelineError(f"packed bundle root is not a directory: {path}")
        if entry.name != "bundles" and not entry.is_file(follow_symlinks=False):
            raise PipelineError(f"packed init metadata is not a regular file: {path}")


def _packed_init_content_manifest(
    dataset: ExactNpyDataset,
    *,
    logical_root: Path,
) -> dict[str, object]:
    """Reconstruct the exact source-tree identity from committed raw records."""
    digest = hashlib.sha256(PACKED_INIT_SOURCE_DIGEST_DOMAIN)
    record_count = 0
    payload_bytes = 0
    previous: str | None = None
    for logical_path, payload in dataset.iter_raw(verify_crc=True):
        relative = _safe_relative_path(logical_path)
        if len(relative.parts) < 2:
            raise PipelineError(
                f"packed init record lacks a template directory: {logical_path!r}"
            )
        canonical = relative.as_posix()
        if previous is not None and canonical <= previous:
            raise PipelineError("packed init logical order is not strictly increasing")
        previous = canonical
        relative_bytes = canonical.encode("utf-8")
        digest.update(len(relative_bytes).to_bytes(4, "little"))
        digest.update(relative_bytes)
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(hashlib.sha256(payload).digest())
        record_count += 1
        payload_bytes += len(payload)
    if record_count == 0:
        raise PipelineError("committed packed init dataset has no records")
    return {
        "algorithm": "sha256-path-size-content-v1",
        "root": str(logical_root),
        "record_count": record_count,
        "payload_bytes": payload_bytes,
        "sha256": digest.hexdigest(),
    }


def _packed_init_source_payload(
    *,
    manifest_path: Path,
    dataset_manifest: dict[str, object],
    source_manifest: dict[str, object],
) -> dict[str, object]:
    return {
        "version": 1,
        "kind": "dexonomy_epoch_packed_init_source_manifest",
        "chunk_records": PACKED_INIT_CHUNK_RECORDS,
        "source": source_manifest,
        "dataset": {
            "manifest": EXACT_NPY_DATASET_MANIFEST,
            "manifest_sha256": _sha256(manifest_path),
            "dataset_id": dataset_manifest["dataset_id"],
            "bundle_count": dataset_manifest["bundle_count"],
            "record_count": dataset_manifest["record_count"],
            "payload_bytes": dataset_manifest["payload_bytes"],
        },
        "deep_verification": {
            # The dataset manifest is published only after every bundle has
            # been checked against its source.  Reconstructing this bridge
            # after a post-manifest crash therefore preserves the same proof
            # without requiring the ephemeral source tree to survive.
            "source_byte_equal": True,
            "decoded": False,
            "bundle_count": dataset_manifest["bundle_count"],
            "record_count": dataset_manifest["record_count"],
            "payload_bytes": dataset_manifest["payload_bytes"],
        },
    }


def _validate_packed_init_source_payload(
    value: object,
    *,
    manifest_path: Path,
    dataset_manifest: dict[str, object],
    logical_root: Path,
) -> dict[str, object]:
    if not isinstance(value, dict):
        raise PipelineError("packed init source commit is not a JSON object")
    source = value.get("source")
    if (
        not isinstance(source, dict)
        or set(source)
        != {"algorithm", "root", "record_count", "payload_bytes", "sha256"}
        or source.get("algorithm") != "sha256-path-size-content-v1"
        or source.get("root") != str(logical_root)
        or source.get("record_count") != dataset_manifest.get("record_count")
        or source.get("payload_bytes") != dataset_manifest.get("payload_bytes")
        or not isinstance(source.get("sha256"), str)
        or len(str(source["sha256"])) != 64
        or any(character not in "0123456789abcdef" for character in str(source["sha256"]))
    ):
        raise PipelineError("packed init source content identity is invalid")
    expected = _packed_init_source_payload(
        manifest_path=manifest_path,
        dataset_manifest=dataset_manifest,
        source_manifest=source,
    )
    if value != expected:
        raise PipelineError("packed init source commit differs from dataset commit")
    return source


def _validate_committed_epoch_packed_init_dataset(
    *,
    epoch_root: Path,
    run_root: Path,
    template_dir: Path,
) -> Path | None:
    """Validate/recover a complete durable pack without reading its source."""
    epoch_root = epoch_root.expanduser().resolve()
    run_root = run_root.expanduser().resolve()
    template_dir = template_dir.expanduser().resolve()
    logical_root = (epoch_root / "init_data").resolve()
    packed_root_raw = epoch_root / PACKED_INIT_DIRNAME
    if packed_root_raw.is_symlink():
        raise PipelineError(f"packed init root must not be a symlink: {packed_root_raw}")
    packed_root = packed_root_raw.resolve()
    if packed_root in (run_root, template_dir):
        raise PipelineError(
            "packed init root cannot target the run root or original template directory"
        )
    try:
        epoch_root.relative_to(run_root)
        packed_root.relative_to(run_root)
    except ValueError as exc:
        raise PipelineError("epoch and packed init roots must be inside the run root") from exc
    for first, second in ((packed_root, template_dir), (template_dir, packed_root)):
        try:
            second.relative_to(first)
        except ValueError:
            continue
        raise PipelineError(
            f"packed init paths overlap protected storage: {first} and {second}"
        )

    _assert_packed_init_root_layout(packed_root)
    manifest_path = packed_root / EXACT_NPY_DATASET_MANIFEST
    source_manifest_path = packed_root / PACKED_INIT_SOURCE_MANIFEST
    if source_manifest_path.exists() or source_manifest_path.is_symlink():
        if source_manifest_path.is_symlink() or not source_manifest_path.is_file():
            raise PipelineError(
                f"packed init source commit is unsafe: {source_manifest_path}"
            )
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise PipelineError("packed init source commit exists without dataset commit")
    if not manifest_path.exists() and not manifest_path.is_symlink():
        return None
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise PipelineError(f"packed init manifest is unsafe: {manifest_path}")
    marker_path = packed_root / EXACT_NPY_BUILD_MARKER
    if marker_path.is_symlink() or not marker_path.is_file():
        raise PipelineError(f"packed init build marker is missing/unsafe: {marker_path}")
    expected_marker = {
        "schema_version": 1,
        "kind": "dexonomy_exact_npy_dataset_build",
        "source_root": str(logical_root),
        "chunk_records": PACKED_INIT_CHUNK_RECORDS,
    }
    if _read_json(marker_path) != expected_marker:
        raise PipelineError(f"packed init build marker mismatch: {marker_path}")
    try:
        dataset = ExactNpyDataset(manifest_path)
        dataset_manifest = dataset.dataset
        if (
            dataset_manifest.get("source_root") != str(logical_root)
            or dataset_manifest.get("chunk_records") != PACKED_INIT_CHUNK_RECORDS
        ):
            raise PipelineError("committed packed init configuration mismatch")
        expected_bundle_names = {
            Path(str(entry["path"])).name for entry in dataset_manifest["bundles"]
        }
        bundle_root = packed_root / "bundles"
        if bundle_root.is_symlink() or not bundle_root.is_dir():
            raise PipelineError(f"packed init bundle root is unsafe: {bundle_root}")
        actual_bundle_names: set[str] = set()
        for bundle_path in bundle_root.iterdir():
            if bundle_path.is_symlink() or not bundle_path.is_file():
                raise PipelineError(f"packed init bundle is unsafe: {bundle_path}")
            actual_bundle_names.add(bundle_path.name)
        if actual_bundle_names != expected_bundle_names:
            raise PipelineError("packed init committed bundle set differs from manifest")
        for entry in dataset_manifest["bundles"]:
            bundle_path = packed_root / str(entry["path"])
            if bundle_path.stat().st_size != entry["bundle_bytes"]:
                raise PipelineError(f"packed init bundle size changed: {bundle_path}")
            # Parse and authenticate only the compressed footer/index.  This
            # catches same-size metadata replacement without touching the
            # historical payload pages; record CRC remains checked on consume.
            with ExactNpyPackReader(bundle_path, use_mmap=True) as reader:
                summary = reader.summary()
                paths = reader.paths()
            expected_summary = {
                "bundle_id": entry["bundle_id"],
                "record_count": entry["record_count"],
                "payload_bytes": entry["payload_bytes"],
                "payload_sha256": entry["payload_sha256"],
                "bundle_bytes": entry["bundle_bytes"],
                "first_path": entry["first_path"],
                "last_path": entry["last_path"],
            }
            if any(summary.get(key) != value for key, value in expected_summary.items()):
                raise PipelineError(f"packed init bundle index changed: {bundle_path}")
            if (
                not paths
                or paths[0] != entry["first_path"]
                or paths[-1] != entry["last_path"]
                or len(paths) != entry["record_count"]
                or any(current <= previous for previous, current in zip(paths, paths[1:]))
            ):
                raise PipelineError(f"packed init bundle paths changed: {bundle_path}")
    except ExactNpyPackError as exc:
        raise PipelineError(f"invalid committed packed init dataset: {exc}") from exc
    if source_manifest_path.is_file():
        try:
            source_payload = _read_json(source_manifest_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise PipelineError(
                f"cannot read packed init source commit: {source_manifest_path}"
            ) from exc
        _validate_packed_init_source_payload(
            source_payload,
            manifest_path=manifest_path,
            dataset_manifest=dataset_manifest,
            logical_root=logical_root,
        )
    else:
        # Narrow crash recovery: the dataset manifest is the exact builder's
        # durable commit.  Reconstruct its source bridge once from CRC-checked
        # raw records, then all later resumes are metadata-only.
        try:
            packed_source = _packed_init_content_manifest(
                dataset,
                logical_root=logical_root,
            )
        except ExactNpyPackError as exc:
            raise PipelineError(f"invalid committed packed init dataset: {exc}") from exc
        if (
            dataset.record_count != packed_source["record_count"]
            or dataset_manifest.get("payload_bytes") != packed_source["payload_bytes"]
        ):
            raise PipelineError("packed init committed totals do not match raw records")
        _atomic_json_create_equal(
            source_manifest_path,
            _packed_init_source_payload(
                manifest_path=manifest_path,
                dataset_manifest=dataset_manifest,
                source_manifest=packed_source,
            ),
        )
    _assert_packed_init_root_layout(packed_root)
    return manifest_path.resolve()


def _build_epoch_packed_init_dataset(
    *,
    epoch_root: Path,
    run_root: Path,
    template_dir: Path,
    source_root: Path | None = None,
    fault_injector=None,
) -> Path:
    """Build/reuse one exact durable dataset from physical or legacy input.

    The persisted logical source remains ``epoch_root/init_data`` even when
    bytes are physically produced on local NVMe.  This lets an interrupted
    bundle build validate and reuse commits after a new job recreates the same
    deterministic source under a different scratch path.
    """
    epoch_root = Path(epoch_root).expanduser().resolve()
    run_root = Path(run_root).expanduser().resolve()
    template_dir = Path(template_dir).expanduser().resolve()
    committed = _validate_committed_epoch_packed_init_dataset(
        epoch_root=epoch_root,
        run_root=run_root,
        template_dir=template_dir,
    )
    if committed is not None:
        return committed

    logical_root = (epoch_root / "init_data").resolve()
    physical_raw = logical_root if source_root is None else Path(source_root)
    if physical_raw.is_symlink():
        raise PipelineError(f"epoch init source must not be a symlink: {physical_raw}")
    physical_root = physical_raw.expanduser().resolve()
    packed_root = (epoch_root / PACKED_INIT_DIRNAME).resolve()
    if physical_root == template_dir:
        raise PipelineError("original template directory cannot be used as epoch init input")
    for first, second in (
        (packed_root, physical_root),
        (physical_root, packed_root),
        (physical_root, template_dir),
        (template_dir, physical_root),
    ):
        try:
            second.relative_to(first)
        except ValueError:
            continue
        raise PipelineError(
            f"packed init paths overlap protected/source storage: {first} and {second}"
        )

    _assert_packed_init_root_layout(packed_root)
    source_before = _strict_init_tree_manifest(
        physical_root,
        logical_root=logical_root,
    )
    try:
        dataset_manifest = build_exact_npy_dataset(
            physical_root,
            packed_root,
            chunk_records=PACKED_INIT_CHUNK_RECORDS,
            logical_source_root=logical_root,
            resume=True,
            fault_injector=fault_injector,
            verify_new_bundles=True,
        )
        manifest_path = packed_root / EXACT_NPY_DATASET_MANIFEST
        dataset = ExactNpyDataset(manifest_path)
        deep_verification = dataset.verify(source_root=physical_root, decode=False)
    except ExactNpyPackError as exc:
        raise PipelineError(f"exact packed init stage failed: {exc}") from exc

    source_after = _strict_init_tree_manifest(
        physical_root,
        logical_root=logical_root,
    )
    if source_after != source_before:
        raise PipelineError("completed init tree changed while it was being packed")
    if (
        dataset_manifest.get("source_root") != str(logical_root)
        or dataset_manifest.get("chunk_records") != PACKED_INIT_CHUNK_RECORDS
        or dataset.record_count != source_before["record_count"]
        or dataset_manifest.get("payload_bytes") != source_before["payload_bytes"]
        or deep_verification.get("record_count") != source_before["record_count"]
        or deep_verification.get("payload_bytes") != source_before["payload_bytes"]
        or deep_verification.get("source_byte_equal") is not True
    ):
        raise PipelineError("packed init manifest/deep verification totals do not match")

    source_payload = _packed_init_source_payload(
        manifest_path=manifest_path,
        dataset_manifest=dataset_manifest,
        source_manifest=source_before,
    )
    _atomic_json_create_equal(
        packed_root / PACKED_INIT_SOURCE_MANIFEST,
        source_payload,
    )
    validated = _validate_committed_epoch_packed_init_dataset(
        epoch_root=epoch_root,
        run_root=run_root,
        template_dir=template_dir,
    )
    if validated is None:
        raise PipelineError("packed init commit disappeared after publication")
    return validated


def _storage_commit_root(epoch_root: Path) -> Path:
    return epoch_root / STORAGE_COMMIT_DIRNAME


def _eligible_manifest_path(epoch_root: Path) -> Path:
    # create_eligible_template_manifest intentionally confines every referenced
    # resource below output.parent.  Keeping this commit at the epoch root lets
    # it bind the packed init, result, and eval commits without symlinks.
    return epoch_root / ELIGIBLE_MANIFEST_NAME


def _storage_summary_path(epoch_root: Path) -> Path:
    return epoch_root / STORAGE_SUMMARY_NAME


def _packed_bundle_path(packed, entry: dict) -> Path:
    path = (packed.dataset_manifest_path.parent / entry["path"]).resolve()
    expected_root = (packed.dataset_manifest_path.parent / "bundles").resolve()
    try:
        path.relative_to(expected_root)
    except ValueError as exc:
        raise PipelineError(f"packed input bundle escapes its root: {path}") from exc
    if path.is_symlink() or not path.is_file():
        raise PipelineError(f"packed input bundle is missing/unsafe: {path}")
    return path


def _assert_commit_directory(
    directory: Path,
    expected_names: set[str],
    *,
    label: str,
) -> None:
    if not directory.exists() and not directory.is_symlink():
        return
    if directory.is_symlink() or not directory.is_dir():
        raise PipelineError(f"{label} commit root is not a real directory: {directory}")
    for entry in os.scandir(directory):
        if entry.name.startswith(".") and entry.name.endswith(".tmp"):
            # A SIGKILL can leave an unlinked builder temporary.  It is never
            # interpreted as committed state and is not removed automatically.
            continue
        if entry.name not in expected_names:
            raise PipelineError(f"unexpected {label} commit entry: {entry.path}")
        if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
            raise PipelineError(f"unsafe {label} commit entry: {entry.path}")


def _read_regular_bytes(path: Path, *, label: str) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise PipelineError(f"cannot open {label} safely: {path}") from exc
    try:
        source_stat = os.fstat(descriptor)
        if not stat.S_ISREG(source_stat.st_mode) or source_stat.st_size < 1:
            raise PipelineError(f"{label} is not a non-empty regular file: {path}")
        blocks: list[bytes] = []
        remaining = source_stat.st_size
        while remaining:
            block = os.read(descriptor, min(1024 * 1024, remaining))
            if not block:
                raise PipelineError(f"short read from {label}: {path}")
            blocks.append(block)
            remaining -= len(block)
        return b"".join(blocks)
    finally:
        os.close(descriptor)


def _packed_pending_count(packed_manifest: Path, logical_root: Path, log_path: Path) -> int:
    """Compatibility-only path-log audit without walking the old init tree."""
    try:
        from dexonomy.util.packed_dataset import PackedDatasetManifest, PackedInputError

        packed = PackedDatasetManifest(packed_manifest)
        logged = _logged_paths(log_path)
        return sum(
            os.path.abspath(
                logical_root.joinpath(*PurePosixPath(ref.logical_path).parts)
            )
            not in logged
            for ref in packed.iter_record_refs()
        )
    except (OSError, ValueError, PackedInputError) as exc:
        raise PipelineError(f"cannot audit packed grasp path log: {exc}") from exc


def _result_pending_count(
    result_commits: Sequence[dict[str, object]],
    wave: Path,
    log_path: Path,
) -> int:
    """Compatibility-only eval path-log audit over immutable result metadata."""
    try:
        from dexonomy.util.grasp_result_bundle import (
            GraspResultBundleReader,
            GraspResultError,
        )

        logged = _logged_paths(log_path)
        pending = 0
        for item in result_commits:
            with GraspResultBundleReader(Path(str(item["result_bundle"]))) as reader:
                reader.verify(decode=False)
                for ref in reader.refs():
                    logical = wave.joinpath(*PurePosixPath(ref.logical_path).parts)
                    if os.path.abspath(logical) not in logged:
                        pending += 1
        return pending
    except (OSError, ValueError, GraspResultError) as exc:
        raise PipelineError(f"cannot audit packed eval path log: {exc}") from exc


def _grasp_result_commits_complete(
    *, epoch_root: Path, packed_manifest: Path
) -> list[dict[str, object]] | None:
    """Return fully verified commits, or None when the set is merely incomplete."""
    try:
        from dexonomy.util.grasp_result_bundle import (
            GraspResultBundleReader,
            GraspResultError,
        )
        from dexonomy.util.packed_dataset import PackedDatasetManifest, PackedInputError

        packed = PackedDatasetManifest(packed_manifest)
        root = _storage_commit_root(epoch_root) / "grasp"
        expected_names = {
            f"result-{ordinal:06d}.dxgr" for ordinal in packed.bundle_ordinals
        }
        _assert_commit_directory(root, expected_names, label="grasp result")
        paths = [root / f"result-{ordinal:06d}.dxgr" for ordinal in packed.bundle_ordinals]
        if any(not path.exists() and not path.is_symlink() for path in paths):
            return None
        summaries: list[dict[str, object]] = []
        for ordinal, result_path in zip(packed.bundle_ordinals, paths):
            if result_path.is_symlink() or not result_path.is_file():
                raise PipelineError(f"unsafe grasp result commit: {result_path}")
            entry = packed.dataset["bundles"][ordinal]
            input_bundle = _packed_bundle_path(packed, entry)
            with GraspResultBundleReader(result_path) as reader:
                summary = reader.verify(input_bundle=input_bundle, decode=False)
            summaries.append(dict(summary, ordinal=ordinal, input_bundle=str(input_bundle)))
        return summaries
    except PipelineError:
        raise
    except (OSError, ValueError, GraspResultError, PackedInputError) as exc:
        raise PipelineError(f"invalid grasp result commit set: {exc}") from exc


def _build_grasp_result_commits(
    *,
    epoch_root: Path,
    packed_manifest: Path,
    wave: Path,
    fault_injector=None,
) -> list[dict[str, object]]:
    """Commit the legacy grasp tree once, preserving every successful NPY byte."""
    try:
        from dexonomy.util.grasp_result_bundle import (
            GraspResultBuilder,
            GraspResultBundleReader,
            GraspResultError,
        )
        from dexonomy.util.packed_dataset import PackedDatasetManifest, PackedInputError

        packed = PackedDatasetManifest(packed_manifest)
        root = _storage_commit_root(epoch_root) / "grasp"
        root.mkdir(parents=True, exist_ok=True)
        expected_names = {
            f"result-{ordinal:06d}.dxgr" for ordinal in packed.bundle_ordinals
        }
        _assert_commit_directory(root, expected_names, label="grasp result")
        summaries: list[dict[str, object]] = []
        for ordinal in packed.bundle_ordinals:
            entry = packed.dataset["bundles"][ordinal]
            input_bundle = _packed_bundle_path(packed, entry)
            result_path = root / f"result-{ordinal:06d}.dxgr"
            if result_path.exists() or result_path.is_symlink():
                if result_path.is_symlink() or not result_path.is_file():
                    raise PipelineError(f"unsafe grasp result commit: {result_path}")
                with GraspResultBundleReader(result_path) as reader:
                    summary = reader.verify(input_bundle=input_bundle, decode=False)
            else:
                builder = GraspResultBuilder(input_bundle, result_path)
                for logical_path in builder.input_paths:
                    source = wave.joinpath(*PurePosixPath(logical_path).parts)
                    if os.path.lexists(source):
                        payload = _read_regular_bytes(source, label="legacy grasp output")
                        builder.add_success(logical_path, payload)
                    else:
                        builder.add_no_output(logical_path)
                summary = builder.commit(fault_injector=fault_injector)
                with GraspResultBundleReader(result_path) as reader:
                    reader.verify(input_bundle=input_bundle, decode=False)
            summaries.append(dict(summary, ordinal=ordinal, input_bundle=str(input_bundle)))

        input_count = sum(int(item["input_record_count"]) for item in summaries)
        output_count = sum(int(item["output_count"]) for item in summaries)
        no_output_count = sum(int(item["no_output_count"]) for item in summaries)
        if input_count != packed.record_count or output_count + no_output_count != input_count:
            raise PipelineError("grasp result commit coverage/count mismatch")
        # This is the sole source-tree audit while bridging the unchanged
        # grasp writer into immutable commits.  It is not used for stage
        # control or checkpoint counts, and it never repeats after commit.
        if _count_npy(wave) != output_count:
            raise PipelineError("grasp tree contains outputs outside packed commits")
        _assert_commit_directory(root, expected_names, label="grasp result")
        return summaries
    except PipelineError:
        raise
    except (OSError, ValueError, GraspResultError, PackedInputError) as exc:
        raise PipelineError(f"cannot build grasp result commits: {exc}") from exc


def _materialize_grasp_result_commits(
    result_commits: Sequence[dict[str, object]],
    destination: Path,
) -> None:
    """Rebuild only the current epoch's successful grasps on local scratch.

    This is the cross-allocation resume bridge: durable result bundles remain
    on shared storage, while the unchanged evaluator receives its legacy tree
    on the current node.  Exact-byte resume rejects a stale or divergent local
    file instead of silently overwriting it.
    """
    try:
        from dexonomy.util.grasp_result_bundle import (
            GraspResultError,
            materialize_successes,
        )

        expected = 0
        for item in result_commits:
            summary = materialize_successes(
                Path(str(item["result_bundle"])), destination, resume=True
            )
            output_count = int(item["output_count"])
            if int(summary["output_count"]) != output_count:
                raise PipelineError("materialized grasp result count mismatch")
            expected += output_count
        if _count_npy(destination) != expected:
            raise PipelineError("local grasp tree contains outputs outside result commits")
    except PipelineError:
        raise
    except (OSError, ValueError, GraspResultError) as exc:
        raise PipelineError(f"cannot materialize local grasp results: {exc}") from exc


def _validated_legacy_link(link: Path, expected_target: Path, *, label: str) -> bool:
    if not os.path.lexists(link):
        return False
    if not link.is_symlink():
        raise PipelineError(f"{label} is not a symlink: {link}")
    try:
        resolved = link.resolve(strict=True)
        expected = expected_target.resolve(strict=True)
    except FileNotFoundError as exc:
        raise PipelineError(f"broken {label}: {link}") from exc
    if resolved != expected:
        raise PipelineError(f"{label} target mismatch: {link} -> {resolved}")
    return True


def _eval_commits_complete(
    *,
    epoch_root: Path,
    packed_manifest: Path,
    result_commits: Sequence[dict[str, object]],
) -> tuple[list[dict[str, object]], dict[str, object]] | None:
    try:
        from dexonomy.util.eval_result_bundle import (
            EligibleTemplateManifest,
            EvalCommitReader,
            EvalResultError,
        )
        from dexonomy.util.grasp_result_bundle import GraspResultError

        eval_root = _storage_commit_root(epoch_root) / "eval"
        expected_names = {
            f"eval-{int(item['ordinal']):06d}.json" for item in result_commits
        }
        _assert_commit_directory(eval_root, expected_names, label="eval")
        eval_paths = [
            eval_root / f"eval-{int(item['ordinal']):06d}.json"
            for item in result_commits
        ]
        eligible_path = _eligible_manifest_path(epoch_root)
        if (
            any(not path.exists() and not path.is_symlink() for path in eval_paths)
            or (not eligible_path.exists() and not eligible_path.is_symlink())
        ):
            return None
        summaries: list[dict[str, object]] = []
        for item, eval_path in zip(result_commits, eval_paths):
            if eval_path.is_symlink() or not eval_path.is_file():
                raise PipelineError(f"unsafe eval commit: {eval_path}")
            reader = EvalCommitReader(eval_path)
            reader.validate_against_result(
                Path(str(item["result_bundle"])),
                eval_config_id=EVAL_CONFIG_ID,
                template_updates_enabled=True,
                tmpl_max_evo=EVAL_TMPL_MAX_EVO,
            )
            summaries.append(dict(reader.summary(), ordinal=int(item["ordinal"])))
        if eligible_path.is_symlink() or not eligible_path.is_file():
            raise PipelineError(f"unsafe eligible manifest: {eligible_path}")
        eligible = EligibleTemplateManifest(eligible_path)
        yielded = sum(1 for _logical_path, _payload in eligible.iter_raw())
        eligible_summary = eligible.summary()
        if yielded != eligible_summary["eligible_count"]:
            raise PipelineError("eligible manifest raw-record count mismatch")
        if eligible.manifest["packed_input_manifest_sha256"] != _sha256(packed_manifest):
            raise PipelineError("eligible manifest targets another packed input")
        return summaries, eligible_summary
    except PipelineError:
        raise
    except (OSError, ValueError, EvalResultError, GraspResultError) as exc:
        raise PipelineError(f"invalid eval/eligible commit set: {exc}") from exc


def _build_eval_storage_commits(
    *,
    epoch_root: Path,
    packed_manifest: Path,
    wave: Path,
    result_commits: Sequence[dict[str, object]],
    success_root: Path | None = None,
    staged_root: Path | None = None,
    fault_injector=None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Commit eval bitmaps and eligible refs from the unchanged legacy outputs."""
    try:
        from dexonomy.util.eval_result_bundle import (
            EligibleTemplateManifest,
            EvalCommitBuilder,
            EvalCommitReader,
            EvalResultError,
            create_eligible_template_manifest,
        )
        from dexonomy.util.grasp_result_bundle import (
            GraspResultBundleReader,
            GraspResultError,
        )

        eval_root = _storage_commit_root(epoch_root) / "eval"
        eval_root.mkdir(parents=True, exist_ok=True)
        expected_names = {
            f"eval-{int(item['ordinal']):06d}.json" for item in result_commits
        }
        _assert_commit_directory(eval_root, expected_names, label="eval")
        if success_root is None:
            success_root = epoch_root / "succ_grasp" / wave.name
        if staged_root is None:
            staged_root = epoch_root / "staged_new_tmpl" / "waves" / wave.name
        eval_summaries: list[dict[str, object]] = []
        result_eval_pairs: list[tuple[Path, Path]] = []
        for item in result_commits:
            ordinal = int(item["ordinal"])
            result_path = Path(str(item["result_bundle"]))
            eval_path = eval_root / f"eval-{ordinal:06d}.json"
            if eval_path.exists() or eval_path.is_symlink():
                if eval_path.is_symlink() or not eval_path.is_file():
                    raise PipelineError(f"unsafe eval commit: {eval_path}")
                reader = EvalCommitReader(eval_path)
                reader.validate_against_result(
                    result_path,
                    eval_config_id=EVAL_CONFIG_ID,
                    template_updates_enabled=True,
                    tmpl_max_evo=EVAL_TMPL_MAX_EVO,
                )
                summary = reader.summary()
            else:
                builder = EvalCommitBuilder(
                    result_path,
                    eval_path,
                    eval_config_id=EVAL_CONFIG_ID,
                    template_updates_enabled=True,
                    tmpl_max_evo=EVAL_TMPL_MAX_EVO,
                )
                for ref in builder.refs:
                    parts = PurePosixPath(ref.logical_path).parts
                    expected_target = wave.joinpath(*parts)
                    success = _validated_legacy_link(
                        success_root.joinpath(*parts),
                        expected_target,
                        label="legacy successful-grasp link",
                    )
                    eligible = _validated_legacy_link(
                        staged_root.joinpath(*parts),
                        expected_target,
                        label="legacy eligible-template link",
                    )
                    builder.add_outcome(
                        ref.logical_path, success=success, eligible=eligible
                    )
                summary = builder.commit(fault_injector=fault_injector)
                reader = EvalCommitReader(eval_path)
                reader.validate_against_result(
                    result_path,
                    eval_config_id=EVAL_CONFIG_ID,
                    template_updates_enabled=True,
                    tmpl_max_evo=EVAL_TMPL_MAX_EVO,
                )
            eval_summaries.append(dict(summary, ordinal=ordinal))
            result_eval_pairs.append((result_path, eval_path))

        output_count = sum(int(item["output_count"]) for item in result_commits)
        evaluated_count = sum(int(item["result_output_count"]) for item in eval_summaries)
        success_count = sum(int(item["eval_success_count"]) for item in eval_summaries)
        eligible_count = sum(int(item["eligible_count"]) for item in eval_summaries)
        if evaluated_count != output_count or not (
            eligible_count <= success_count <= evaluated_count
        ):
            raise PipelineError("eval commit coverage/count mismatch")
        # As above, these are one-time source audits for the still-legacy eval
        # writer.  Durable resume/checkpoint/catalog paths use only metadata.
        if _count_npy(success_root) != success_count:
            raise PipelineError("success tree contains outputs outside eval commits")
        if _count_npy(staged_root) != eligible_count:
            raise PipelineError("staged tree contains outputs outside eval commits")

        eligible_path = _eligible_manifest_path(epoch_root)
        if eligible_path.exists() or eligible_path.is_symlink():
            if eligible_path.is_symlink() or not eligible_path.is_file():
                raise PipelineError(f"unsafe eligible manifest: {eligible_path}")
        else:
            create_eligible_template_manifest(
                packed_manifest,
                result_eval_pairs,
                eligible_path,
                fault_injector=fault_injector,
            )
        eligible = EligibleTemplateManifest(eligible_path)
        yielded = sum(1 for _logical_path, _payload in eligible.iter_raw())
        eligible_summary = eligible.summary()
        if (
            yielded != eligible_count
            or eligible_summary["result_output_count"] != evaluated_count
            or eligible_summary["eval_success_count"] != success_count
            or eligible_summary["eligible_count"] != eligible_count
        ):
            raise PipelineError("eligible manifest totals differ from eval commits")
        _assert_commit_directory(eval_root, expected_names, label="eval")
        return eval_summaries, eligible_summary
    except PipelineError:
        raise
    except (OSError, ValueError, EvalResultError, GraspResultError) as exc:
        raise PipelineError(f"cannot build eval/eligible commits: {exc}") from exc


def _commit_epoch_storage_summary(
    *,
    epoch_root: Path,
    packed_manifest: Path,
    result_commits: Sequence[dict[str, object]],
    eval_commits: Sequence[dict[str, object]],
    eligible_summary: dict[str, object],
) -> dict[str, object]:
    try:
        from dexonomy.util.packed_dataset import PackedDatasetManifest, PackedInputError

        packed = PackedDatasetManifest(packed_manifest)
        grasp_count = sum(int(item["output_count"]) for item in result_commits)
        success_count = sum(int(item["eval_success_count"]) for item in eval_commits)
        eligible_count = int(eligible_summary["eligible_count"])
        if (
            sum(int(item["input_record_count"]) for item in result_commits)
            != packed.record_count
            or sum(int(item["result_output_count"]) for item in eval_commits)
            != grasp_count
            or int(eligible_summary["result_output_count"]) != grasp_count
            or int(eligible_summary["eval_success_count"]) != success_count
            or sum(int(item["eligible_count"]) for item in eval_commits)
            != eligible_count
        ):
            raise PipelineError("epoch storage summary coverage mismatch")

        def relative(path: Path) -> str:
            try:
                return path.resolve().relative_to(epoch_root.resolve()).as_posix()
            except ValueError as exc:
                raise PipelineError(f"storage resource escapes epoch: {path}") from exc

        result_entries = [
            {
                "ordinal": int(item["ordinal"]),
                "path": relative(Path(str(item["result_bundle"]))),
                "sha256": _sha256(Path(str(item["result_bundle"]))),
                "result_bundle_id": item["result_bundle_id"],
                "input_bundle_id": item["input_bundle_id"],
                "input_record_count": int(item["input_record_count"]),
                "output_count": int(item["output_count"]),
                "no_output_count": int(item["no_output_count"]),
                "payload_sha256": item["payload_sha256"],
            }
            for item in result_commits
        ]
        eval_entries = [
            {
                "ordinal": int(item["ordinal"]),
                "path": relative(Path(str(item["eval_commit"]))),
                "sha256": _sha256(Path(str(item["eval_commit"]))),
                "eval_commit_id": item["eval_commit_id"],
                "result_bundle_id": item["result_bundle_id"],
                "result_output_count": int(item["result_output_count"]),
                "eval_success_count": int(item["eval_success_count"]),
                "eval_failure_count": int(item["eval_failure_count"]),
                "eligible_count": int(item["eligible_count"]),
            }
            for item in eval_commits
        ]
        eligible_path = Path(str(eligible_summary["eligible_manifest"]))
        summary: dict[str, object] = {
            "schema_version": STORAGE_SCHEMA_VERSION,
            "kind": "dexonomy_epoch_storage_commits",
            "packed_init": {
                "path": relative(packed_manifest),
                "sha256": _sha256(packed_manifest),
                "dataset_id": packed.dataset["dataset_id"],
                "bundle_count": len(packed.bundle_ordinals),
                "record_count": packed.record_count,
            },
            "grasp_results": result_entries,
            "eval_commits": eval_entries,
            "eligible": {
                "path": relative(eligible_path),
                "sha256": _sha256(eligible_path),
                "eligible_manifest_id": eligible_summary["eligible_manifest_id"],
                "bundle_count": int(eligible_summary["bundle_count"]),
                "result_output_count": int(eligible_summary["result_output_count"]),
                "eval_success_count": int(eligible_summary["eval_success_count"]),
                "eligible_count": eligible_count,
            },
            "counts": {
                "init": packed.record_count,
                "grasp": grasp_count,
                "success": success_count,
                "staged_templates": eligible_count,
            },
            "exactly_once": {
                "packed_input_bundle_count": len(packed.bundle_ordinals),
                "grasp_result_bundle_count": len(result_entries),
                "eval_commit_count": len(eval_entries),
                "eligible_manifest_count": 1,
            },
        }
        _atomic_json_create_equal(_storage_summary_path(epoch_root), summary)
        committed = _read_json(_storage_summary_path(epoch_root))
        if committed != summary:
            raise PipelineError("epoch storage summary changed after commit")
        return summary
    except PipelineError:
        raise
    except (OSError, ValueError, PackedInputError) as exc:
        raise PipelineError(f"cannot commit epoch storage summary: {exc}") from exc


def _run_barrier_epoch(
    *,
    args: argparse.Namespace,
    dexrun: str,
    repo: Path,
    run_root: Path,
    epoch_id: int,
    template_names: list[str],
    environment: dict[str, str],
    template_dir: Path,
    expected_template_hashes: dict[str, str],
    template_catalog_path: Path | None = None,
) -> dict[str, object]:
    """Run one strict init -> ADMM -> eval barrier using every allocated GPU.

    Init, grasp, success, evaluation staging, debug output, and operation path
    logs are job-local replay state.  Only exact packed input, grasp/eval
    commits, compact stage markers, and the storage summary are durable.  A
    same-allocation retry reuses exact local files; a later allocation rebuilds
    evaluator input from the immutable grasp result bundles.
    """
    epoch_root = run_root / "epochs" / f"epoch_{epoch_id:02d}"
    epoch_root.mkdir(parents=True, exist_ok=True)
    published_tmpl_dir = run_root / "published_new_tmpl"
    _active_snapshot(run_root)
    legacy_init_root = epoch_root / "init_data"
    persistent_wave = epoch_root / "grasp_data" / "wave_000000"
    persistent_wave.mkdir(parents=True, exist_ok=True)
    legacy_grasp_path_log = (
        epoch_root / "log" / f"grasp_admm_{GRASP_LOG_ID}" / "path_log.txt"
    )
    legacy_eval_path_log = (
        epoch_root / "log" / f"eval_{EVAL_LOG_ID}" / "path_log.txt"
    )
    legacy_success_root = epoch_root / "succ_grasp" / persistent_wave.name
    legacy_staged_root = (
        epoch_root / "staged_new_tmpl" / "waves" / persistent_wave.name
    )
    scratch_root: Path | None = None
    scratch_owner: dict[str, object] | None = None

    def ensure_scratch(stage: str) -> Path:
        nonlocal scratch_root, scratch_owner
        if scratch_root is None or scratch_owner is None or not scratch_root.is_dir():
            scratch_root, scratch_owner = _prepare_init_scratch(
                environment=environment,
                run_root=run_root,
                epoch_root=epoch_root,
                epoch_id=epoch_id,
            )
        _assert_local_scratch_headroom(scratch_root, stage=stage)
        return scratch_root

    def local_stage_paths(stage: str) -> tuple[Path, Path, Path, Path, Path, Path]:
        root = ensure_scratch(stage)
        wave = root / "grasp_data" / persistent_wave.name
        return (
            root,
            wave,
            root / "debug" / persistent_wave.name,
            root / "succ_grasp" / persistent_wave.name,
            root / "eval_debug" / persistent_wave.name,
            root / "staged_new_tmpl" / "waves" / persistent_wave.name,
        )

    def guard_original_templates() -> None:
        _assert_template_guard(template_dir, expected_template_hashes)

    # Barrier 1: a complete persistent pack is the sole durable init commit.
    # It resumes without scratch or a source tree.  Otherwise legacy v4 trees
    # are read-only migration inputs; every fresh/replayed writer targets one
    # private job-local epoch root and only exact bundles cross to shared FS.
    guard_original_templates()
    packed_manifest = _validate_committed_epoch_packed_init_dataset(
        epoch_root=epoch_root,
        run_root=run_root,
        template_dir=template_dir,
    )
    if packed_manifest is not None:
        owned_scratch = _probe_owned_init_scratch(
            environment=environment,
            run_root=run_root,
            epoch_root=epoch_root,
            epoch_id=epoch_id,
        )
        if owned_scratch is not None:
            scratch_root, scratch_owner = owned_scratch
    if packed_manifest is None:
        persistent_marker_root = epoch_root / "stage_markers" / "init"
        persistent_markers = _read_init_completion_markers(
            marker_root=persistent_marker_root,
            template_names=template_names,
            epoch_id=epoch_id,
            init_gpus=args.gpus,
        )
        if legacy_init_root.is_symlink() or (
            legacy_init_root.exists() and not legacy_init_root.is_dir()
        ):
            raise PipelineError(f"legacy init root is unsafe: {legacy_init_root}")
        # A full legacy marker set means every old command completed.  Some
        # commands legitimately produce zero records, so the complete set is
        # packed under the original semantics.  The per-template payload gate
        # below applies only to an incomplete marker set being seeded into a
        # replay scratch tree.
        use_complete_legacy = (
            len(persistent_markers) == len(template_names)
            and legacy_init_root.is_dir()
        )
        if use_complete_legacy:
            packed_manifest = _build_epoch_packed_init_dataset(
                epoch_root=epoch_root,
                run_root=run_root,
                template_dir=template_dir,
                source_root=legacy_init_root,
            )
        else:
            local_root = ensure_scratch(f"epoch {epoch_id} init")
            scratch_init_root = local_root / "init_data"
            if legacy_init_root.is_dir():
                _copy_init_tree_create_equal(legacy_init_root, scratch_init_root)
            scratch_templates_with_records = _init_tree_templates_with_records(
                scratch_init_root
            )
            scratch_marker_root = local_root / "stage_markers" / "init"
            for marker_index, marker_payload in persistent_markers.items():
                if (
                    marker_payload.get("kind") != INIT_SYNTHETIC_MARKER_KIND
                    and template_names[marker_index]
                    not in scratch_templates_with_records
                ):
                    continue
                _atomic_json_create_equal(
                    scratch_marker_root / f"template_{marker_index:02d}.json",
                    marker_payload,
                )
            _run_init_epoch(
                args=args,
                dexrun=dexrun,
                repo=repo,
                epoch_root=local_root,
                log_epoch_root=epoch_root,
                new_tmpl_dir=published_tmpl_dir,
                template_names=template_names,
                epoch_id=epoch_id,
                environment=environment,
                stop_event=threading.Event(),
                stage_gpus=args.gpus,
                template_catalog_path=template_catalog_path,
            )
            completed_scratch_markers = _read_init_completion_markers(
                marker_root=scratch_marker_root,
                template_names=template_names,
                epoch_id=epoch_id,
                init_gpus=args.gpus,
            )
            if len(completed_scratch_markers) != len(template_names):
                raise PipelineError("job-local init barrier lacks completion markers")
            guard_original_templates()
            packed_manifest = _build_epoch_packed_init_dataset(
                epoch_root=epoch_root,
                run_root=run_root,
                template_dir=template_dir,
                source_root=scratch_init_root,
            )
    guard_original_templates()
    assert packed_manifest is not None
    try:
        from dexonomy.util.packed_dataset import PackedDatasetManifest, PackedInputError

        init_count = PackedDatasetManifest(packed_manifest).record_count
    except (OSError, ValueError, PackedInputError) as exc:
        raise PipelineError(f"invalid packed init commit: {exc}") from exc
    if init_count == 0:
        raise PipelineError(
            f"epoch {epoch_id} initialization completed without producing any candidates"
        )

    # Barrier 2: all GPUs are reused by ADMM.  The tiny marker and immutable
    # result bundles are persistent; the high-cardinality output tree and its
    # operation path log stay on the compute node.
    grasp_marker = persistent_wave / ".grasp-complete.json"
    grasp_expected = {
        "version": 1,
        "stage_mode": "barrier_all_gpus",
        "epoch": epoch_id,
        "gpus": list(args.gpus),
    }
    grasp_complete = _completion_marker_matches(grasp_marker, grasp_expected)
    result_commits = _grasp_result_commits_complete(
        epoch_root=epoch_root,
        packed_manifest=packed_manifest,
    )
    if grasp_complete:
        if result_commits is None:
            # One-time, read-only migration of an already completed legacy
            # tree.  Subsequent resumes use only the immutable commit set.
            result_commits = _build_grasp_result_commits(
                epoch_root=epoch_root,
                packed_manifest=packed_manifest,
                wave=persistent_wave,
            )
        marker = _read_json(grasp_marker)
        committed_output_count = sum(
            int(item["output_count"]) for item in result_commits
        )
        if (
            isinstance(marker, dict)
            and "output_count" in marker
            and marker["output_count"] != committed_output_count
        ):
            raise PipelineError("legacy grasp marker/result commit count mismatch")
    else:
        commit_recovery = result_commits is not None
        recovered = commit_recovery
        legacy_recovery = False
        local_recovery = False
        result_source: Path | None = None
        if result_commits is None and legacy_grasp_path_log.is_file():
            remaining_init = _packed_pending_count(
                packed_manifest, legacy_init_root, legacy_grasp_path_log
            )
            if remaining_init == 0:
                recovered = True
                legacy_recovery = True
                result_source = persistent_wave
        if (
            result_commits is None
            and not recovered
            and scratch_root is not None
            and scratch_root.is_dir()
        ):
            local_wave = scratch_root / "grasp_data" / persistent_wave.name
            local_grasp_path_log = (
                scratch_root
                / "log"
                / f"grasp_admm_{GRASP_LOG_ID}"
                / "path_log.txt"
            )
            if local_grasp_path_log.is_file():
                remaining_init = _packed_pending_count(
                    packed_manifest,
                    scratch_root / "init_data",
                    local_grasp_path_log,
                )
                if remaining_init == 0:
                    recovered = True
                    local_recovery = True
                    result_source = local_wave
        if not recovered:
            (
                local_root,
                local_wave,
                local_wave_debug,
                _local_success,
                _local_eval_debug,
                _local_staged,
            ) = local_stage_paths(f"epoch {epoch_id} grasp")
            local_wave.mkdir(parents=True, exist_ok=True)
            command = _grasp_command(
                dexrun,
                epoch_root=local_root,
                wave_grasp_dir=local_wave,
                wave_debug_dir=local_wave_debug,
                args=args,
                stage_gpus=args.gpus,
                packed_input_manifest=packed_manifest,
            )
            _run_stage(
                command,
                repo=repo,
                log_path=epoch_root / "orchestrator_logs" / "grasp_barrier.log",
                label=f"epoch {epoch_id} all-GPU grasp barrier",
                environment=environment,
            )
            local_grasp_path_log = (
                local_root
                / "log"
                / f"grasp_admm_{GRASP_LOG_ID}"
                / "path_log.txt"
            )
            remaining_init = _packed_pending_count(
                packed_manifest, local_root / "init_data", local_grasp_path_log
            )
            if remaining_init:
                raise PipelineError(
                    f"local grasp barrier left {remaining_init} input records unconsumed"
                )
            result_source = local_wave
        if result_commits is None:
            if result_source is None:
                raise PipelineError("grasp completion has no auditable output tree")
            result_commits = _build_grasp_result_commits(
                epoch_root=epoch_root,
                packed_manifest=packed_manifest,
                wave=result_source,
            )
        output_count = sum(int(item["output_count"]) for item in result_commits)
        _atomic_json(
            grasp_marker,
            {
                **grasp_expected,
                "completed_at": time.time(),
                "packed_dataset_id": PackedDatasetManifest(
                    packed_manifest
                ).dataset["dataset_id"],
                "result_bundle_ids": [
                    item["result_bundle_id"] for item in result_commits
                ],
                "output_count": output_count,
                "recovered_from_commits": commit_recovery,
                "recovered_from_path_log": legacy_recovery,
                "recovered_from_local_scratch": local_recovery,
            },
        )
    assert result_commits is not None
    guard_original_templates()

    # Barrier 3: evaluation receives a local materialization of the immutable
    # result bundles.  Success and eligible symlink forests remain local and
    # are collapsed into compact eval commits before scratch cleanup.
    eval_marker = persistent_wave / ".eval-complete.json"
    eval_expected = {
        "version": 1,
        "stage_mode": "barrier_all_gpus",
        "epoch": epoch_id,
        "wave": persistent_wave.name,
    }
    eval_complete = _completion_marker_matches(eval_marker, eval_expected)
    complete_eval = _eval_commits_complete(
        epoch_root=epoch_root,
        packed_manifest=packed_manifest,
        result_commits=result_commits,
    )
    if eval_complete:
        if complete_eval is None:
            complete_eval = _build_eval_storage_commits(
                epoch_root=epoch_root,
                packed_manifest=packed_manifest,
                wave=persistent_wave,
                result_commits=result_commits,
                success_root=legacy_success_root,
                staged_root=legacy_staged_root,
            )
        eval_commits, eligible_summary = complete_eval
        marker = _read_json(eval_marker)
        evaluated_count = sum(
            int(item["result_output_count"]) for item in eval_commits
        )
        if (
            isinstance(marker, dict)
            and "input_count" in marker
            and marker["input_count"] != evaluated_count
        ):
            raise PipelineError("legacy eval marker/commit input count mismatch")
    else:
        commit_recovery = complete_eval is not None
        recovered = commit_recovery
        legacy_recovery = False
        local_recovery = False
        eval_source: tuple[Path, Path, Path] | None = None
        if complete_eval is None and legacy_eval_path_log.is_file():
            remaining_eval = _result_pending_count(
                result_commits, persistent_wave, legacy_eval_path_log
            )
            if remaining_eval == 0:
                recovered = True
                legacy_recovery = True
                eval_source = (
                    persistent_wave,
                    legacy_success_root,
                    legacy_staged_root,
                )
        if (
            complete_eval is None
            and not recovered
            and scratch_root is not None
            and scratch_root.is_dir()
        ):
            local_wave = scratch_root / "grasp_data" / persistent_wave.name
            local_eval_path_log = (
                scratch_root / "log" / f"eval_{EVAL_LOG_ID}" / "path_log.txt"
            )
            if local_eval_path_log.is_file():
                _materialize_grasp_result_commits(result_commits, local_wave)
                remaining_eval = _result_pending_count(
                    result_commits, local_wave, local_eval_path_log
                )
                if remaining_eval == 0:
                    recovered = True
                    local_recovery = True
                    eval_source = (
                        local_wave,
                        scratch_root / "succ_grasp" / persistent_wave.name,
                        scratch_root
                        / "staged_new_tmpl"
                        / "waves"
                        / persistent_wave.name,
                    )
        if not recovered:
            (
                local_root,
                local_wave,
                _local_grasp_debug,
                local_success,
                local_eval_debug,
                local_staged,
            ) = local_stage_paths(f"epoch {epoch_id} eval")
            _materialize_grasp_result_commits(result_commits, local_wave)
            command = _eval_command(
                dexrun,
                epoch_root=local_root,
                wave_grasp_dir=local_wave,
                wave_succ_dir=local_success,
                wave_debug_dir=local_eval_debug,
                new_tmpl_dir=local_staged,
                n_worker=args.eval_workers,
            )
            _run_stage(
                command,
                repo=repo,
                log_path=epoch_root / "orchestrator_logs" / "eval_barrier.log",
                label=f"epoch {epoch_id} eval barrier",
                environment=environment,
            )
            local_eval_path_log = (
                local_root / "log" / f"eval_{EVAL_LOG_ID}" / "path_log.txt"
            )
            remaining_eval = _result_pending_count(
                result_commits, local_wave, local_eval_path_log
            )
            if remaining_eval:
                raise PipelineError(
                    f"local eval barrier left {remaining_eval} grasp records unconsumed"
                )
            eval_source = (local_wave, local_success, local_staged)
        if complete_eval is None:
            if eval_source is None:
                raise PipelineError("eval completion has no auditable local output trees")
            eval_wave, eval_success, eval_staged = eval_source
            complete_eval = _build_eval_storage_commits(
                epoch_root=epoch_root,
                packed_manifest=packed_manifest,
                wave=eval_wave,
                result_commits=result_commits,
                success_root=eval_success,
                staged_root=eval_staged,
            )
        eval_commits, eligible_summary = complete_eval
        evaluated_count = sum(
            int(item["result_output_count"]) for item in eval_commits
        )
        _atomic_json(
            eval_marker,
            {
                **eval_expected,
                "completed_at": time.time(),
                "eval_commit_ids": [item["eval_commit_id"] for item in eval_commits],
                "eligible_manifest_id": eligible_summary["eligible_manifest_id"],
                "input_count": evaluated_count,
                "recovered_from_commits": commit_recovery,
                "recovered_from_path_log": legacy_recovery,
                "recovered_from_local_scratch": local_recovery,
            },
        )
    guard_original_templates()
    storage_summary = _commit_epoch_storage_summary(
        epoch_root=epoch_root,
        packed_manifest=packed_manifest,
        result_commits=result_commits,
        eval_commits=eval_commits,
        eligible_summary=eligible_summary,
    )
    if scratch_root is not None and scratch_owner is not None:
        _cleanup_init_scratch(scratch_root, scratch_owner)
    return storage_summary


def _prepare_run(
    args: argparse.Namespace,
) -> tuple[Path, Path, Path, dict[str, str], list[str]]:
    repo = Path(args.repo).expanduser().resolve()
    if not (repo / "dexonomy" / "main.py").is_file():
        raise PipelineError(f"not a Dexonomy repository: {repo}")
    mps_wrapper = repo / "tools" / "production" / "run_with_cuda_mps.sh"
    if not mps_wrapper.is_file() or not os.access(mps_wrapper, os.X_OK):
        raise PipelineError(f"CUDA MPS wrapper is missing or not executable: {mps_wrapper}")
    template_dir = _resolve_from(repo, args.template_dir)
    if not template_dir.is_dir():
        raise PipelineError(f"template directory does not exist: {template_dir}")
    run_root = _resolve_from(repo, args.run_root)

    if run_root == repo or run_root == template_dir:
        raise PipelineError("--run-root cannot be the repository or original template directory")
    try:
        template_dir.relative_to(run_root)
    except ValueError:
        pass
    else:
        raise PipelineError("--run-root cannot contain the original template directory")
    try:
        run_root.relative_to(template_dir)
    except ValueError:
        pass
    else:
        raise PipelineError("--run-root cannot be inside the original template directory")

    current_hashes = _template_hashes(template_dir)
    template_names = [Path(name).stem for name in sorted(current_hashes)]
    marker_path = run_root / ".epoch-pipeline.json"
    hash_path = run_root / "original-template-sha256.json"
    bootstrap_source = (
        None
        if args.bootstrap_epoch0_family_root is None
        else _resolve_from(repo, args.bootstrap_epoch0_family_root)
    )
    bootstrap_descriptor = None
    if bootstrap_source is not None:
        if bootstrap_source in (repo, template_dir, run_root):
            raise PipelineError("Epoch 0 bootstrap source overlaps a protected path")
        for outer, inner in (
            (bootstrap_source, run_root),
            (run_root, bootstrap_source),
        ):
            try:
                inner.relative_to(outer)
            except ValueError:
                continue
            raise PipelineError("bootstrap source and destination family roots must be disjoint")
        if args.resume and marker_path.is_file():
            existing_marker = _read_json(marker_path)
            if not isinstance(existing_marker, dict):
                raise PipelineError(f"invalid run marker: {marker_path}")
            stored_bootstrap = existing_marker.get("bootstrap_epoch0")
            if (
                not isinstance(stored_bootstrap, dict)
                or stored_bootstrap.get("source_family_root")
                != str(bootstrap_source.resolve())
            ):
                raise PipelineError("resume bootstrap source differs from the stored run marker")
            bootstrap_descriptor = stored_bootstrap
        else:
            bootstrap_descriptor = _bootstrap_source_descriptor(
                bootstrap_source,
                args=args,
                expected_template_hashes=current_hashes,
            )
    marker_payload = {
        "version": MARKER_VERSION,
        "pipeline_signature": (
            f"dexonomy_epoch_pipeline_v5:{args.stage_mode}:catalog_v1:"
            f"{PRODUCTION_GRASP_PROFILE}"
        ),
        "epochs": TOTAL_EPOCHS,
        "n_cfg": args.n_cfg,
        "repo": str(repo),
        "dexrun": _resolve_executable(args.dexrun),
        "template_dir": str(template_dir),
        "template_count": len(template_names),
        "admm_steps": 100,
        "template_update_mode": "hybrid",
        "template_feedback": "append_only_exact_catalog_v1",
        "same_epoch_template_visibility": False,
        "published_template_catalog": TEMPLATE_CATALOG_DIRNAME,
        "bootstrap_epoch0": bootstrap_descriptor,
        "execution": {
            "stage_mode": args.stage_mode,
            "stage_protocol": (
                "strict_init_grasp_eval_barrier_v1"
                if args.stage_mode == "barrier_all_gpus"
                else "streaming_disjoint_v1"
            ),
            "all_gpus": list(args.gpus),
            "init_gpus": list(args.init_gpus),
            "grasp_gpus": list(args.grasp_gpus),
            "init_workers": args.init_workers,
            "eval_workers": args.eval_workers,
            "processes_per_grasp_gpu": args.processes_per_grasp_gpu,
            "grasp_profile": PRODUCTION_GRASP_PROFILE,
            "grasp_worker_pool_mode": "isolated_per_gpu",
            "grasp_mps": True,
            "grasp_mps_scope": "job_private",
            "scene_task_unit": "whole_scene",
            "mesh_cache_size": args.mesh_cache_size,
            "poll_seconds": args.poll_seconds,
        },
        "initialization": {
            "deterministic_catalog": True,
            "deterministic_seed": 12,
            "resume_protocol": "whole_template_exact_recompute_v1",
            "template_population": "original_plus_complete_cumulative_catalog_v1",
            "legacy_buffer_limit_applies": False,
            "gpu_assignment": "round_robin_template_index_v1",
            "gpu_scope": (
                "all_gpus"
                if args.stage_mode == "barrier_all_gpus"
                else "dedicated_init_gpus"
            ),
        },
        "grasp_overrides": _base_grasp_overrides(args),
    }

    if args.resume:
        if not marker_path.is_file() or not hash_path.is_file():
            raise PipelineError(f"resume requested but run markers are missing from {run_root}")
        if _read_json(marker_path) != marker_payload:
            raise PipelineError("resume configuration does not match the existing run marker")
        stored_hashes = _read_json(hash_path)
        if not isinstance(stored_hashes, dict):
            raise PipelineError(f"invalid template hash manifest: {hash_path}")
        _assert_template_guard(template_dir, stored_hashes)
        current_hashes = stored_hashes
    else:
        if run_root.exists() and any(run_root.iterdir()):
            raise PipelineError(
                f"run root is not empty: {run_root}; choose a new path or pass --resume"
            )
        run_root.mkdir(parents=True, exist_ok=True)
        _atomic_json(hash_path, current_hashes)
        _atomic_json(marker_path, marker_payload)

    _initialize_publication(run_root, resume=args.resume)

    catalog_root = _catalog_root(run_root)
    if catalog_root.is_symlink() or (catalog_root.exists() and not catalog_root.is_dir()):
        raise PipelineError(f"template catalog root is unsafe: {catalog_root}")
    if bootstrap_source is not None:
        assert isinstance(bootstrap_descriptor, dict)
        _bootstrap_epoch0_catalog(run_root, bootstrap_source, bootstrap_descriptor)

    return repo, run_root, template_dir, current_hashes, template_names


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    expected_hashes: dict[str, str] | None = None
    template_dir: Path | None = None
    run_root: Path | None = None
    active_epoch: int | None = None
    active_epoch_was_started = False
    exit_code = 1
    try:
        dexrun = _resolve_executable(args.dexrun)
        repo, run_root, template_dir, expected_hashes, template_names = _prepare_run(args)
        environment = os.environ.copy()
        environment.update(
            {
                "PYTHONUNBUFFERED": "1",
                "PYTHONNOUSERSITE": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
            }
        )
        print(
            f"Starting append-only-catalog pipeline through epoch "
            f"{args.epoch_limit - 1} of the fixed {TOTAL_EPOCHS}-epoch identity: "
            f"stage_mode={args.stage_mode}, init GPUs={args.init_gpus}, "
            f"grasp GPUs={args.grasp_gpus}, n_cfg={args.n_cfg}",
            flush=True,
        )

        for epoch_id in range(args.epoch_limit):
            active_epoch = epoch_id
            active_epoch_was_started = False
            epoch_root = run_root / "epochs" / f"epoch_{epoch_id:02d}"
            checkpoint_path = epoch_root / "checkpoint.json"
            if checkpoint_path.is_file():
                checkpoint = _read_json(checkpoint_path)
                if isinstance(checkpoint, dict) and checkpoint.get("status") == "completed":
                    completed_catalog = _validate_catalog(
                        _catalog_path(run_root, epoch_id),
                        expected_epoch=epoch_id,
                    )
                    if (
                        checkpoint.get("published_catalog_id")
                        != completed_catalog["catalog_id"]
                        or checkpoint.get("published_catalog_sha256")
                        != completed_catalog["sha256"]
                    ):
                        raise PipelineError(
                            f"epoch {epoch_id} checkpoint/catalog identity mismatch"
                        )
                    print(f"Epoch {epoch_id}: completed checkpoint found, skipping", flush=True)
                    continue

            # Resolve the immutable e-1 catalog once.  Publication of e cannot
            # change the concrete path visible to any unfinished initializer.
            template_catalog_path = _catalog_for_init(run_root, epoch_id)
            _activate_snapshot(run_root, _snapshot_path(run_root, -1))
            _atomic_json(
                checkpoint_path,
                {"status": "running", "epoch": epoch_id, "started_at": time.time()},
            )
            active_epoch_was_started = True
            print(f"Epoch {epoch_id}: {args.stage_mode} stages started", flush=True)
            epoch_storage: dict[str, object] | None = None
            if args.stage_mode == "barrier_all_gpus":
                epoch_storage = _run_barrier_epoch(
                    args=args,
                    dexrun=dexrun,
                    repo=repo,
                    run_root=run_root,
                    epoch_id=epoch_id,
                    template_names=template_names,
                    environment=environment,
                    template_dir=template_dir,
                    expected_template_hashes=expected_hashes,
                    template_catalog_path=template_catalog_path,
                )
            else:
                _run_streaming_epoch(
                    args=args,
                    dexrun=dexrun,
                    repo=repo,
                    run_root=run_root,
                    epoch_id=epoch_id,
                    template_names=template_names,
                    environment=environment,
                    template_catalog_path=template_catalog_path,
                )
            _assert_template_guard(template_dir, expected_hashes)
            if epoch_storage is not None:
                published_catalog = _publish_epoch_catalog(
                    run_root,
                    epoch_id,
                    eligible_manifest=_eligible_manifest_path(epoch_root),
                )
            else:
                published_catalog = _publish_epoch_catalog(run_root, epoch_id)
            published_catalog_path = _catalog_path(run_root, epoch_id)
            if epoch_storage is not None:
                committed_counts = epoch_storage.get("counts")
                if not isinstance(committed_counts, dict):
                    raise PipelineError("epoch storage summary has no committed counts")
                stage_counts = {
                    key: int(committed_counts[key])
                    for key in ("init", "grasp", "success", "staged_templates")
                }
            else:
                # Compatibility path for the unconverted multi-wave streaming
                # schedule only.  Barrier production never reaches these scans.
                stage_counts = {
                    "init": _count_npy(epoch_root / "init_data"),
                    "grasp": _count_npy(epoch_root / "grasp_data"),
                    "success": _count_npy(epoch_root / "succ_grasp"),
                    "staged_templates": _count_npy(
                        epoch_root / "staged_new_tmpl"
                    ),
                }
            _atomic_json(
                checkpoint_path,
                {
                    "status": "completed",
                    "epoch": epoch_id,
                    "completed_at": time.time(),
                    "counts": {
                        **stage_counts,
                        "published_templates_delta": published_catalog[
                            "delta_record_count"
                        ],
                        "published_templates_total": published_catalog[
                            "total_record_count"
                        ],
                    },
                    "admm_steps": 100,
                    "stage_mode": args.stage_mode,
                    "template_update_mode": "hybrid",
                    "template_feedback": "append_only_exact_catalog_v1",
                    "published_catalog": str(
                        published_catalog_path.relative_to(run_root)
                    ),
                    "published_catalog_id": published_catalog["catalog_id"],
                    "published_catalog_sha256": published_catalog["sha256"],
                    **(
                        {
                            "epoch_storage_summary": str(
                                _storage_summary_path(epoch_root).relative_to(run_root)
                            ),
                            "epoch_storage_summary_sha256": _sha256(
                                _storage_summary_path(epoch_root)
                            ),
                            "eligible_manifest_id": epoch_storage["eligible"][
                                "eligible_manifest_id"
                            ],
                        }
                        if epoch_storage is not None
                        else {}
                    ),
                },
            )
            active_epoch_was_started = False
            print(f"Epoch {epoch_id}: drained and checkpointed", flush=True)

        active_epoch = None
        _assert_template_guard(template_dir, expected_hashes)
        if args.epoch_limit == TOTAL_EPOCHS:
            final_catalog_path = _catalog_path(run_root, TOTAL_EPOCHS - 1)
            final_catalog = _validate_catalog(
                final_catalog_path, expected_epoch=TOTAL_EPOCHS - 1
            )
            _atomic_json(
                run_root / "checkpoint.json",
                {
                    "status": "completed",
                    "epochs": TOTAL_EPOCHS,
                    "completed_at": time.time(),
                    "admm_steps": 100,
                    "stage_mode": args.stage_mode,
                    "template_update_mode": "hybrid",
                    "template_feedback": "append_only_exact_catalog_v1",
                    "published_catalog": str(final_catalog_path.relative_to(run_root)),
                    "published_catalog_id": final_catalog["catalog_id"],
                    "published_catalog_sha256": final_catalog["sha256"],
                    "published_templates_total": final_catalog["total_record_count"],
                },
            )
            print(f"All {TOTAL_EPOCHS} epochs completed: {run_root}", flush=True)
        else:
            print(
                f"Operational target reached: {args.epoch_limit} completed epochs; "
                "the ten-epoch resume identity remains unchanged.",
                flush=True,
            )
        exit_code = 0
    except Exception as exc:
        if run_root is not None and active_epoch is not None and active_epoch_was_started:
            _atomic_json(
                run_root / "epochs" / f"epoch_{active_epoch:02d}" / "checkpoint.json",
                {
                    "status": "failed",
                    "epoch": active_epoch,
                    "failed_at": time.time(),
                    "error": str(exc),
                },
            )
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
    finally:
        if template_dir is not None and expected_hashes is not None:
            try:
                _assert_template_guard(template_dir, expected_hashes)
            except BaseException as guard_error:
                print(f"FATAL: {guard_error}", file=sys.stderr, flush=True)
                exit_code = 2
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
