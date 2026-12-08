#!/usr/bin/env python3
"""Run or resume one Sharpa template family on any set of GPUs.

    python tools/production/run_family.py --run-root <family dir> --family 32 --epoch-limit 5
    python tools/production/run_family.py ... --gpus 1,3          # only two of the visible GPUs

Every epoch is the same strict init -> grasp_admm -> eval barrier on the
append-only template catalog as ``tools/production/run_epoch_pipeline.py``, whose packed
init, grasp-result, eval and catalog commits are reused unchanged.  What is
different is execution:

* ``--gpus`` picks any subset of the visible GPUs, and a resume may use a
  different GPU set or process counts.  The scientific identity stored in
  ``.epoch-pipeline.json`` (templates, n_cfg, ADMM profile, catalog chain) is
  still checked strictly; only its ``execution`` record is free to change.
* Init of the family runs as batch-interleaved shards on every GPU
  (``op.object.batch_shard_*``).  Batch membership and all seeds are
  unchanged, so the records equal those of one unsharded process.
* Process counts follow the CPU/GPU allocation, and one CUDA MPS daemon
  serves all GPU stages.
* High-cardinality files (init records, grasp outputs, eval links, path logs)
  live on node-local scratch that survives a restart on the same node, and
  grasp/eval checkpoint their progress there.  Shared storage only receives
  packed bundles and small JSON commits.

Run it inside ``tools/production/run_node_local.sh`` so that Python, assets and code are
also read from local disk (see ``slurm/dexonomy_family.sbatch``).
"""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import glob
import hashlib
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

try:
    from tools.production import run_epoch_pipeline as ep
except ModuleNotFoundError as exc:
    if exc.name != "tools":
        raise
    import run_epoch_pipeline as ep  # type: ignore[no-redef]


RUNNER = "run_family_v1"
DEFAULT_EPOCH_LIMIT = 5
WAVE = "wave_000000"
DEFAULT_HAND = "sharpa"
DEFAULT_OBJECT_SET = "DGN_5k"
SCENE_CFG_GLOB = "assets/object/DGN_5k/scene_cfg/**/floating/*.npy"


def scene_cfg_glob(object_set: str) -> str:
    return f"assets/object/{object_set}/scene_cfg/**/floating/*.npy"
INIT_RECORDS_PER_SCENE = 10  # op.filter.general.n_final; progress estimate only
MPS_MAX_CLIENTS_PER_GPU = 48
PROGRESS_SECONDS = 300.0
STOP_GRACE_SECONDS = 90.0
# Marker fields that describe scheduling rather than science.
EXECUTION_ONLY_INIT_KEYS = ("gpu_assignment", "gpu_scope")


class Stop(BaseException):
    """SIGTERM/SIGINT received; stages were asked to stop and keep their work.

    A ``BaseException`` so no ``except Exception`` on the way can swallow it.
    """


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


# --------------------------------------------------------------------------- #
# Arguments and execution plan
# --------------------------------------------------------------------------- #


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or resume one Sharpa template family on any GPU set.",
    )
    parser.add_argument("--run-root", required=True, help="family run directory (new or existing)")
    parser.add_argument(
        "--family",
        required=True,
        type=int,
        help="zero-based family id: 0 = 1_Large_Diameter, ..., 32 = 33_Inferior_Pincer",
    )
    parser.add_argument(
        "--epoch-limit",
        type=int,
        default=DEFAULT_EPOCH_LIMIT,
        help=f"stop after this many completed epochs (default {DEFAULT_EPOCH_LIMIT})",
    )
    parser.add_argument(
        "--n-cfg",
        type=int,
        help="scene configs per epoch, 0 = all (required for a new run; checked on resume)",
    )
    parser.add_argument(
        "--gpus",
        default="all",
        help="'all' or comma-separated indices into the visible GPUs (CUDA_VISIBLE_DEVICES)",
    )
    parser.add_argument("--cpus", type=int, help="CPU budget (default: this process's affinity)")
    parser.add_argument("--init-procs-per-gpu", type=int, default=2)
    parser.add_argument("--init-loader-workers", type=int, help="DataLoader workers per init shard")
    parser.add_argument("--grasp-procs-per-gpu", type=int)
    parser.add_argument("--eval-workers", type=int, help="eval n_worker (the pool runs 3x this)")
    parser.add_argument(
        "--scene-window",
        type=int,
        default=4096,
        help="scenes per grasp scheduling window; larger windows idle less at window ends",
    )
    parser.add_argument(
        "--grasp-gpu-mem-mb",
        type=int,
        help="per-process MPS device-memory cap for grasp workers (default: share 92%% of a GPU)",
    )
    parser.add_argument("--no-mps", action="store_true", help="run GPU stages without CUDA MPS")
    parser.add_argument(
        "--scratch-base",
        help="node-local scratch base (default: $SLURM_TMPDIR or /tmp; must be a local disk)",
    )
    parser.add_argument("--keep-scratch", action="store_true", help="keep local files of finished epochs")
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument(
        "--hand",
        default=DEFAULT_HAND,
        help="hand config (dexonomy/config/hand/<hand>.yaml); part of the run identity",
    )
    parser.add_argument(
        "--object-set",
        default=DEFAULT_OBJECT_SET,
        help="object set under assets/object/ (scene_cfg/**/floating/*.npy); part of the run identity",
    )
    parser.add_argument(
        "--grasp-override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra grasp_admm override (e.g. op.grasp.cdist=0); part of the run identity",
    )
    parser.add_argument(
        "--template-dir",
        help="original templates (default: assets/hand/<hand>/init_tmpl)",
    )
    parser.add_argument("--dexrun", default=os.environ.get("DEXONOMY_DEXRUN", "dexrun"))
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="validate the run and print the execution plan without running anything",
    )
    args = parser.parse_args(argv)
    if args.template_dir is None:
        args.template_dir = f"assets/hand/{args.hand}/init_tmpl"
    extra = {}
    for item in args.grasp_override:
        key, sep, value = item.partition("=")
        if not sep or not key.startswith("op.grasp.") or not value:
            parser.error(f"--grasp-override needs op.grasp.KEY=VALUE, got {item!r}")
        if key in ep.FIXED_GRASP_OVERRIDES or key == "op.grasp.mesh_cache_size":
            parser.error(f"--grasp-override may not change the fixed production key {key}")
        extra[key] = value
    args.grasp_override = extra
    if not 1 <= args.epoch_limit <= ep.TOTAL_EPOCHS:
        parser.error(f"--epoch-limit must be between 1 and {ep.TOTAL_EPOCHS}")
    if not 0 <= args.family < ep.EXPECTED_TEMPLATE_COUNT:
        parser.error(f"--family must be between 0 and {ep.EXPECTED_TEMPLATE_COUNT - 1}")
    if args.n_cfg is not None and args.n_cfg < 0:
        parser.error("--n-cfg must be >= 0")
    for name in (
        "cpus",
        "init_procs_per_gpu",
        "init_loader_workers",
        "grasp_procs_per_gpu",
        "eval_workers",
        "scene_window",
        "grasp_gpu_mem_mb",
    ):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    return args


@dataclasses.dataclass(frozen=True)
class Plan:
    physical_gpus: tuple[str, ...]  # CUDA_VISIBLE_DEVICES entries for the selected GPUs
    cpus: int
    gpu_mem_mb: int
    init_procs_per_gpu: int
    init_loader_workers: int
    grasp_procs_per_gpu: int
    grasp_gpu_mem_mb: int
    eval_workers: int
    scene_window: int
    mps: bool

    @property
    def gpu_count(self) -> int:
        return len(self.physical_gpus)

    @property
    def logical_gpus(self) -> tuple[int, ...]:
        # Stage processes see exactly the selected GPUs, renumbered 0..n-1.
        return tuple(range(self.gpu_count))

    @property
    def init_shards(self) -> int:
        return self.gpu_count * self.init_procs_per_gpu

    def record(self) -> dict[str, object]:
        return {
            "runner": RUNNER,
            "host": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "node_local_env": os.environ.get("DEXONOMY_NODE_LOCAL_ENV"),
            "node_local_assets": os.environ.get("DEXONOMY_NODE_LOCAL_ASSETS"),
            **dataclasses.asdict(self),
            "init_shards": self.init_shards,
            "grasp_processes": self.gpu_count * self.grasp_procs_per_gpu,
            "eval_processes": 3 * self.eval_workers,
        }


def _visible_gpus() -> list[str]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is not None:
        entries = [entry.strip() for entry in raw.split(",") if entry.strip()]
        if entries and all(entry.isdigit() for entry in entries):
            return entries
        if entries:
            raise ep.PipelineError(f"unsupported CUDA_VISIBLE_DEVICES={raw!r}")
        return []
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _gpu_memory_mb() -> int:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    values = [int(line.strip()) for line in result.stdout.splitlines() if line.strip().isdigit()]
    if result.returncode != 0 or not values:
        raise ep.PipelineError("cannot query GPU memory with nvidia-smi")
    return min(values)


def make_plan(args: argparse.Namespace) -> Plan:
    visible = _visible_gpus()
    if not visible:
        raise ep.PipelineError("no visible GPU; request GPUs from Slurm (--gres=gpu:N)")
    if args.gpus.strip().lower() == "all":
        selected = list(visible)
    else:
        try:
            indices = [int(item) for item in args.gpus.split(",") if item.strip()]
        except ValueError as exc:
            raise ep.PipelineError(f"invalid --gpus {args.gpus!r}") from exc
        if not indices or len(set(indices)) != len(indices):
            raise ep.PipelineError("--gpus must list unique indices")
        bad = [index for index in indices if not 0 <= index < len(visible)]
        if bad:
            raise ep.PipelineError(
                f"--gpus {bad} outside the {len(visible)} visible GPUs "
                f"(CUDA_VISIBLE_DEVICES={','.join(visible)})"
            )
        selected = [visible[index] for index in indices]
    gpu_count = len(selected)
    cpus = args.cpus or len(os.sched_getaffinity(0))
    gpu_mem_mb = _gpu_memory_mb()

    init_procs = args.init_procs_per_gpu
    shards = gpu_count * init_procs
    loader = args.init_loader_workers or max(2, min(8, (cpus - shards) // max(1, shards)))
    # Grasp workers are mostly single-threaded CPU processes (MuJoCo, Clarabel)
    # that use the GPU for mesh queries and small graphs: size them by CPUs.
    grasp = args.grasp_procs_per_gpu or max(1, min(32, (cpus - 8) // gpu_count))
    if not args.no_mps and max(grasp, init_procs) > MPS_MAX_CLIENTS_PER_GPU:
        raise ep.PipelineError(f"CUDA MPS allows at most {MPS_MAX_CLIENTS_PER_GPU} clients per GPU")
    grasp_mem = args.grasp_gpu_mem_mb or int(gpu_mem_mb * 0.92 / grasp)
    eval_workers = args.eval_workers or max(1, cpus // 3)
    return Plan(
        physical_gpus=tuple(selected),
        cpus=cpus,
        gpu_mem_mb=gpu_mem_mb,
        init_procs_per_gpu=init_procs,
        init_loader_workers=loader,
        grasp_procs_per_gpu=grasp,
        grasp_gpu_mem_mb=grasp_mem,
        eval_workers=eval_workers,
        scene_window=args.scene_window,
        mps=not args.no_mps,
    )


# --------------------------------------------------------------------------- #
# Run identity
# --------------------------------------------------------------------------- #


@dataclasses.dataclass
class Run:
    repo: Path
    run_root: Path
    template_dir: Path
    template_hashes: dict[str, str]
    template_names: list[str]
    family: dict[str, object]
    marker: dict[str, object]
    dexrun: str
    campaign_root: Path | None

    @property
    def template(self) -> str:
        return str(self.family["name"])

    @property
    def template_index(self) -> int:
        return int(self.family["internal_index"])

    @property
    def n_cfg(self) -> int:
        return int(self.marker["n_cfg"])

    @property
    def hand(self) -> str:
        return str(self.marker.get("hand", DEFAULT_HAND))

    @property
    def object_set(self) -> str:
        return str(self.marker.get("object_set", DEFAULT_OBJECT_SET))

    def stage_command(self, command: list[str]) -> list[str]:
        """A run_epoch_pipeline stage command for this run's hand and object set."""
        command = [f"hand={self.hand}" if part == "hand=sharpa" else part for part in command]
        if command.count(f"hand={self.hand}") != 1:
            raise ep.PipelineError(f"stage command does not name the hand exactly once: {command}")
        if self.object_set != DEFAULT_OBJECT_SET and "op=init" in command:
            command.append(f"op.object.cfg_path={self.repo / scene_cfg_glob(self.object_set)}")
        return command

    def epoch_root(self, epoch: int) -> Path:
        return self.run_root / "epochs" / f"epoch_{epoch:02d}"


def family_record(template_hashes: dict[str, str], ordinal: int) -> dict[str, object]:
    """Family ``k`` is the template whose numeric prefix is ``k + 1``."""
    internal = [Path(name).stem for name in sorted(template_hashes)]
    for index, name in enumerate(internal):
        prefix, _, _ = name.partition("_")
        if prefix.isdigit() and int(prefix) == ordinal + 1:
            return {
                "ordinal": ordinal,
                "name": name,
                "internal_index": index,
                "sha256": template_hashes[f"{name}.npy"],
            }
    raise ep.PipelineError(f"no template with numeric prefix {ordinal + 1}")


def identity_view(marker: dict[str, object]) -> dict[str, object]:
    """The marker without fields that only describe how stages were scheduled."""
    view = {key: value for key, value in marker.items() if key != "execution"}
    initialization = dict(view.get("initialization") or {})
    for key in EXECUTION_ONLY_INIT_KEYS:
        initialization.pop(key, None)
    view["initialization"] = initialization
    return view


def build_marker(
    *,
    n_cfg: int,
    repo: Path,
    dexrun: str,
    template_dir: Path,
    plan: Plan | None,
    hand: str = DEFAULT_HAND,
    object_set: str = DEFAULT_OBJECT_SET,
    extra_grasp_overrides: dict[str, str] | None = None,
) -> dict[str, object]:
    """Marker in the run_epoch_pipeline v5 schema (other tools keep reading it).

    ``hand``, ``object_set`` and extra grasp overrides are recorded only when they differ from
    the original Sharpa/DGN production, so earlier markers keep their exact identity.
    """
    marker = {
        "version": ep.MARKER_VERSION,
        "pipeline_signature": (
            f"dexonomy_epoch_pipeline_v5:barrier_all_gpus:catalog_v1:{ep.PRODUCTION_GRASP_PROFILE}"
        ),
        "epochs": ep.TOTAL_EPOCHS,
        "n_cfg": n_cfg,
        "repo": str(repo),
        "dexrun": dexrun,
        "template_dir": str(template_dir),
        "template_count": ep.EXPECTED_TEMPLATE_COUNT,
        "admm_steps": 100,
        "template_update_mode": "hybrid",
        "template_feedback": "append_only_exact_catalog_v1",
        "same_epoch_template_visibility": False,
        "published_template_catalog": ep.TEMPLATE_CATALOG_DIRNAME,
        "bootstrap_epoch0": None,
        "execution": None if plan is None else plan.record(),
        "initialization": {
            "deterministic_catalog": True,
            "deterministic_seed": 12,
            "resume_protocol": "whole_template_exact_recompute_v1",
            "template_population": "original_plus_complete_cumulative_catalog_v1",
            "legacy_buffer_limit_applies": False,
            "gpu_assignment": "batch_interleaved_shards_v1",
            "gpu_scope": "all_gpus",
        },
        "grasp_overrides": {
            **ep.FIXED_GRASP_OVERRIDES,
            "op.grasp.mesh_cache_size": "32",
            **(extra_grasp_overrides or {}),
        },
    }
    if hand != DEFAULT_HAND:
        marker["hand"] = hand
    if object_set != DEFAULT_OBJECT_SET:
        marker["object_set"] = object_set
    return marker


def _check_family_selection(run_root: Path, family: dict[str, object]) -> Path | None:
    """Return the campaign root of a legacy whole-family shard, if any."""
    legacy = run_root / ".whole-family-shard.json"
    selection = run_root / ".family-selection.json"
    if legacy.is_file():
        manifest = ep._read_json(legacy)
        records = manifest.get("families") if isinstance(manifest, dict) else None
        if (
            not isinstance(records, list)
            or manifest.get("selected_ordinals") != [family["ordinal"]]
            or len(records) != ep.EXPECTED_TEMPLATE_COUNT
        ):
            raise ep.PipelineError(f"{legacy} does not select exactly family {family['ordinal']}")
        record = records[int(family["ordinal"])]
        if record.get("name") != family["name"] or record.get("sha256") != family["sha256"]:
            raise ep.PipelineError(f"{legacy} names a different template for this family")
        campaign = manifest.get("campaign_root")
        return Path(campaign) if campaign else None
    if selection.is_file():
        stored = ep._read_json(selection)
        if not isinstance(stored, dict) or any(
            stored.get(key) != family[key] for key in ("ordinal", "name", "sha256")
        ):
            raise ep.PipelineError(f"{selection} selects a different family")
        return None
    raise ep.PipelineError(f"{run_root} has no family selection record")


def prepare_run(args: argparse.Namespace, plan: Plan | None) -> Run:
    repo = Path(args.repo).expanduser().resolve()
    if not (repo / "dexonomy" / "main.py").is_file():
        raise ep.PipelineError(f"not a Dexonomy repository: {repo}")
    template_dir = ep._resolve_from(repo, args.template_dir)
    run_root = ep._resolve_from(repo, args.run_root)
    for protected in (repo, template_dir):
        if run_root == protected or protected.is_relative_to(run_root):
            raise ep.PipelineError(f"--run-root overlaps protected path {protected}")
    hashes = ep._template_hashes(template_dir)
    family = family_record(hashes, args.family)
    dexrun = ep._resolve_executable(args.dexrun)
    marker_path = run_root / ".epoch-pipeline.json"
    hash_path = run_root / "original-template-sha256.json"

    if marker_path.is_file():
        stored = ep._read_json(marker_path)
        if not isinstance(stored, dict):
            raise ep.PipelineError(f"invalid run marker: {marker_path}")
        if args.n_cfg is not None and args.n_cfg != stored.get("n_cfg"):
            raise ep.PipelineError(f"--n-cfg {args.n_cfg} differs from the run's n_cfg {stored.get('n_cfg')}")
        expected = build_marker(
            n_cfg=int(stored.get("n_cfg", -1)),
            repo=repo,
            dexrun=dexrun,
            template_dir=template_dir,
            plan=None,
            hand=args.hand,
            object_set=args.object_set,
            extra_grasp_overrides=args.grasp_override,
        )
        expected["bootstrap_epoch0"] = stored.get("bootstrap_epoch0")
        got, want = identity_view(stored), identity_view(expected)
        if got != want:
            differing = sorted(key for key in set(got) | set(want) if got.get(key) != want.get(key))
            raise ep.PipelineError(
                "run identity differs from this runner's science: " + ", ".join(differing)
            )
        stored_hashes = ep._read_json(hash_path)
        if not isinstance(stored_hashes, dict):
            raise ep.PipelineError(f"invalid template hash manifest: {hash_path}")
        ep._assert_template_guard(template_dir, stored_hashes)
        campaign_root = _check_family_selection(run_root, family)
        ep._initialize_publication(run_root, resume=True)
        marker = stored
        hashes = stored_hashes
    else:
        if args.n_cfg is None:
            raise ep.PipelineError("a new run needs --n-cfg (0 = all scene configs)")
        if run_root.exists() and any(run_root.iterdir()):
            raise ep.PipelineError(f"{run_root} is not empty and has no run marker")
        marker = build_marker(
            n_cfg=args.n_cfg,
            repo=repo,
            dexrun=dexrun,
            template_dir=template_dir,
            plan=plan,
            hand=args.hand,
            object_set=args.object_set,
            extra_grasp_overrides=args.grasp_override,
        )
        if not args.plan_only:
            run_root.mkdir(parents=True, exist_ok=True)
            ep._atomic_json(hash_path, hashes)
            ep._atomic_json(marker_path, marker)
            ep._atomic_json(
                run_root / ".family-selection.json",
                {"kind": "dexonomy_family_selection_v1", **family},
            )
            ep._initialize_publication(run_root, resume=False)
        campaign_root = None
    return Run(
        repo=repo,
        run_root=run_root,
        template_dir=template_dir,
        template_hashes=hashes,
        template_names=[Path(name).stem for name in sorted(hashes)],
        family=family,
        marker=marker,
        dexrun=dexrun,
        campaign_root=campaign_root,
    )


def lock_file(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(descriptor)
        raise ep.PipelineError(f"another runner holds {path}") from exc
    return descriptor


def acquire_run_locks(run: Run) -> list[int]:
    """Exclude other runners (this one or the legacy wrappers) on any node."""
    locks = [lock_file(run.run_root / ".run-family.lock")]
    if run.campaign_root is not None:
        claim = run.campaign_root / ".whole-family-claims" / f"family_{run.family['ordinal']:02d}.json"
        if claim.is_file():
            claimed = ep._read_json(claim)
            if not isinstance(claimed, dict) or Path(str(claimed.get("run_root"))) != run.run_root:
                raise ep.PipelineError(f"{claim} claims this family for another run root")
        legacy_lock = (
            run.campaign_root / ".whole-family-locks" / f"family_{run.family['ordinal']:02d}.lock"
        )
        if legacy_lock.parent.is_dir():
            locks.append(lock_file(legacy_lock))
    return locks


# --------------------------------------------------------------------------- #
# Node-local scratch and CUDA MPS
# --------------------------------------------------------------------------- #


class Scratch:
    """Per-run local directory keyed by run root, not job id.

    A restarted job on the same node finds the previous attempt's init records,
    grasp outputs and checkpointed path logs and continues from them.
    """

    def __init__(self, base_raw: str | None, run_root: Path):
        base = Path(base_raw or os.environ.get("SLURM_TMPDIR") or "/tmp").expanduser().resolve()
        filesystem, mountpoint = ep._mount_filesystem_type(base)
        if filesystem not in ep.LOCAL_INIT_SCRATCH_FILESYSTEMS:
            raise ep.PipelineError(
                f"scratch base {base} is on {filesystem!r} ({mountpoint}); use a node-local disk"
            )
        token = hashlib.sha256(str(run_root).encode()).hexdigest()[:24]
        parent = base / f"dexonomy-run-{os.getuid()}"
        parent.mkdir(mode=0o700, exist_ok=True)
        if parent.is_symlink() or parent.stat().st_uid != os.getuid():
            raise ep.PipelineError(f"unsafe scratch directory: {parent}")
        self.lock = lock_file(parent / f"{token}.lock")
        self.root = parent / token
        self.root.mkdir(mode=0o700, exist_ok=True)
        owner = {"run_root": str(run_root), "filesystem": filesystem}
        owner_path = self.root / "owner.json"
        if owner_path.is_file() and ep._read_json(owner_path) != owner:
            raise ep.PipelineError(f"{self.root} belongs to another run")
        ep._atomic_json(owner_path, owner)

    def epoch_dir(self, epoch: int, stage: str) -> Path:
        path = self.root / f"epoch-{epoch:02d}"
        path.mkdir(mode=0o700, exist_ok=True)
        ep._assert_local_scratch_headroom(path, stage=stage)
        return path

    def remove_epoch(self, epoch: int) -> None:
        shutil.rmtree(self.root / f"epoch-{epoch:02d}", ignore_errors=True)


class Mps:
    """One CUDA MPS control daemon for the selected GPUs of this job."""

    def __init__(self, plan: Plan, scratch_root: Path):
        self.plan = plan
        self.root = scratch_root / f"mps-{os.environ.get('SLURM_JOB_ID', 'local')}-{os.getpid()}"
        self.started = False

    def _daemon_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES=",".join(self.plan.physical_gpus),
            CUDA_MPS_PIPE_DIRECTORY=str(self.root / "pipe"),
            CUDA_MPS_LOG_DIRECTORY=str(self.root / "log"),
        )
        return env

    def start(self) -> None:
        (self.root / "pipe").mkdir(parents=True, exist_ok=True)
        (self.root / "log").mkdir(parents=True, exist_ok=True)
        subprocess.run(["nvidia-cuda-mps-control", "-d"], env=self._daemon_env(), check=True)
        self.started = True
        log(f"CUDA MPS daemon for physical GPUs {','.join(self.plan.physical_gpus)} at {self.root}")

    def client_env(self, *, device_mem_mb: int | None) -> dict[str, str]:
        env = {
            "CUDA_VISIBLE_DEVICES": ",".join(str(gpu) for gpu in self.plan.logical_gpus),
            "CUDA_MPS_PIPE_DIRECTORY": str(self.root / "pipe"),
            "CUDA_MPS_LOG_DIRECTORY": str(self.root / "log"),
        }
        if device_mem_mb:
            env["CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"] = ",".join(
                f"{gpu}={device_mem_mb}M" for gpu in self.plan.logical_gpus
            )
        return env

    def stop(self) -> None:
        if not self.started:
            return
        self.started = False
        try:
            subprocess.run(
                ["nvidia-cuda-mps-control"],
                input="quit\n",
                text=True,
                env=self._daemon_env(),
                timeout=120,
                check=False,
            )
        except subprocess.TimeoutExpired:
            log("WARNING: CUDA MPS daemon did not quit within 120 s")


# --------------------------------------------------------------------------- #
# Stage processes
# --------------------------------------------------------------------------- #


class Stages:
    """Launch stage commands in their own process groups and stop them cleanly."""

    def __init__(self, run: Run, plan: Plan, mps: Mps | None):
        self.run = run
        self.plan = plan
        self.mps = mps
        self.active: list[subprocess.Popen] = []
        self.stop_requested = False

    def base_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env.update(
            PYTHONUNBUFFERED="1",
            PYTHONNOUSERSITE="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
        )
        return env

    def gpu_env(self, *, device_mem_mb: int | None) -> dict[str, str]:
        env = self.base_env()
        if self.mps is not None:
            env.update(self.mps.client_env(device_mem_mb=device_mem_mb))
        else:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(self.plan.physical_gpus)
        return env

    def run_all(
        self,
        commands: list[tuple[str, list[str], Path, dict[str, str]]],
        *,
        progress=None,
        on_success=None,
    ) -> None:
        """Run (label, command, log, env) concurrently; fail fast on any error.

        ``on_success(index)`` is called as soon as command ``index`` exits 0.
        """
        processes = []
        succeeded: set[int] = set()
        try:
            for label, command, log_path, env in commands:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                stream = log_path.open("a", encoding="utf-8")
                stream.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {label}\n")
                stream.write(shlex.join(command) + "\n")
                stream.flush()
                process = subprocess.Popen(
                    command,
                    cwd=self.run.repo,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                stream.close()
                processes.append((label, process, log_path))
                self.active.append(process)
            next_report = time.monotonic() + PROGRESS_SECONDS
            while True:
                if self.stop_requested:
                    raise Stop()
                running = 0
                for index, (label, process, log_path) in enumerate(processes):
                    code = process.poll()
                    if code is None:
                        running += 1
                    elif code != 0:
                        raise ep.PipelineError(f"{label} exited with {code}; see {log_path}")
                    elif index not in succeeded:
                        succeeded.add(index)
                        if on_success is not None:
                            on_success(index)
                if not running:
                    break
                if progress is not None and time.monotonic() >= next_report:
                    next_report = time.monotonic() + PROGRESS_SECONDS
                    try:
                        progress()
                    except Exception as exc:  # progress is diagnostic only
                        log(f"(progress unavailable: {exc})")
                time.sleep(2.0)
        finally:
            self.terminate([process for _, process, _ in processes])

    def terminate(self, processes: list[subprocess.Popen]) -> None:
        alive = [process for process in processes if process.poll() is None]
        for process in alive:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + STOP_GRACE_SECONDS
        for process in alive:
            try:
                process.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        for process in alive:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        for process in processes:
            if process in self.active:
                self.active.remove(process)


def _count_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("rb") as stream:
        return sum(block.count(b"\n") for block in iter(lambda: stream.read(1 << 20), b""))


def _logged_progress(path_log: Path) -> int:
    """Finished inputs of a running stage.

    The published path log lags by up to one checkpoint interval; the stage's
    live spool (``.path_log.txt.pending-*``) holds the same lines plus the
    newest ones, so prefer it while it exists.
    """
    done = _count_lines(path_log)
    spools = sorted(
        path_log.parent.glob(f".{path_log.name}.pending-*"),
        key=lambda candidate: candidate.stat().st_mtime,
    )
    if spools:
        done = max(done, _count_lines(spools[-1]))
    return done


class Rate:
    def __init__(self, total: int, done: int = 0):
        self.total = max(1, total)
        self.start_done = done
        self.start = time.monotonic()

    def line(self, done: int) -> str:
        elapsed = max(1e-6, time.monotonic() - self.start)
        rate = (done - self.start_done) / elapsed
        remaining = (self.total - done) / rate if rate > 0 else float("inf")
        eta = "?" if remaining == float("inf") else f"{remaining / 60:.0f} min"
        return f"{done}/{self.total} ({100.0 * done / self.total:.1f}%), {rate:.1f}/s, ETA {eta}"


# --------------------------------------------------------------------------- #
# Epoch stages
# --------------------------------------------------------------------------- #


class Epoch:
    def __init__(self, run: Run, plan: Plan, scratch: Scratch, stages: Stages, epoch: int):
        self.run = run
        self.plan = plan
        self.scratch = scratch
        self.stages = stages
        self.epoch = epoch
        self.root = run.epoch_root(epoch)
        self.persistent_wave = self.root / "grasp_data" / WAVE
        self.logs = self.root / "orchestrator_logs"
        self.timings: dict[str, object] = {}

    def guard(self) -> None:
        ep._assert_template_guard(self.run.template_dir, self.run.template_hashes)

    def _timed(self, name: str, started: float) -> None:
        self.timings[name] = round(time.monotonic() - started, 1)

    # ------------------------------ init ------------------------------ #

    def init(self, catalog: Path | None) -> Path:
        packed = ep._validate_committed_epoch_packed_init_dataset(
            epoch_root=self.root, run_root=self.run.run_root, template_dir=self.run.template_dir
        )
        if packed is not None:
            log(f"epoch {self.epoch} init: packed commit found")
            return packed
        started = time.monotonic()
        local = self.scratch.epoch_dir(self.epoch, f"epoch {self.epoch} init")
        init_root = local / "init_data"
        _remove_writer_temps(init_root)
        shard_count = self.plan.init_shards
        catalog_sha = None if catalog is None else ep._sha256(catalog)
        marker_root = local / "init_shards"
        commands = []
        for shard in range(shard_count):
            marker = marker_root / f"shard-{shard:03d}-of-{shard_count:03d}.json"
            expected = {
                "epoch": self.epoch,
                "template": self.run.template,
                "n_cfg": self.run.n_cfg,
                "catalog_sha256": catalog_sha,
                "shard_index": shard,
                "shard_count": shard_count,
            }
            if marker.is_file() and ep._read_json(marker) == expected:
                continue
            gpu = self.plan.logical_gpus[shard % self.plan.gpu_count]
            command = ep._init_command(
                self.run.dexrun,
                epoch_root=local,
                new_tmpl_dir=self.run.run_root / "published_new_tmpl",
                template_name=self.run.template,
                template_index=self.run.template_index,
                epoch_id=self.epoch,
                gpu=gpu,
                n_cfg=self.run.n_cfg,
                n_worker=self.plan.init_loader_workers,
                template_catalog_path=catalog,
            )
            command = [
                f"log_id={100000 + 1000 * self.run.template_index + shard}"
                if part.startswith("log_id=")
                else part
                for part in self.run.stage_command(command)
            ]
            command += [
                f"op.object.batch_shard_index={shard}",
                f"op.object.batch_shard_count={shard_count}",
            ]
            commands.append(
                (
                    f"epoch {self.epoch} init {self.run.template} shard {shard}/{shard_count} gpu {gpu}",
                    command,
                    self.logs / f"init_shard_{shard:03d}_of_{shard_count:03d}.log",
                    self.stages.gpu_env(device_mem_mb=int(self.plan.gpu_mem_mb * 0.92 / self.plan.init_procs_per_gpu)),
                    marker,
                    expected,
                )
            )
        if commands:
            scenes = _scene_count(self.run.repo, self.run.n_cfg, self.run.object_set)
            rate = Rate(scenes * INIT_RECORDS_PER_SCENE)
            log(
                f"epoch {self.epoch} init: {len(commands)}/{shard_count} shards on "
                f"{self.plan.gpu_count} GPUs, {self.plan.init_loader_workers} loader workers each, "
                f"~{scenes} scenes"
            )
            # Shard logs are appended across attempts; count only this attempt.
            shard_logs = {
                item[2]: item[2].stat().st_size if item[2].is_file() else 0 for item in commands
            }

            def progress() -> None:
                log(f"epoch {self.epoch} init progress: {rate.line(_init_records_logged(shard_logs))}")

            def shard_done(index: int) -> None:
                *_, marker, expected = commands[index]
                ep._atomic_json(marker, expected)

            self.stages.run_all(
                [item[:4] for item in commands], progress=progress, on_success=shard_done
            )
        self.guard()
        self._timed("init_seconds", started)
        started = time.monotonic()
        log(f"epoch {self.epoch} init: packing {init_root} into {self.root / ep.PACKED_INIT_DIRNAME}")
        packed = ep._build_epoch_packed_init_dataset(
            epoch_root=self.root,
            run_root=self.run.run_root,
            template_dir=self.run.template_dir,
            source_root=init_root,
        )
        self._timed("init_pack_seconds", started)
        return packed

    # ------------------------------ grasp ----------------------------- #

    def grasp(self, packed: Path) -> list[dict[str, object]]:
        from dexonomy.util.packed_dataset import PackedDatasetManifest

        commits = ep._grasp_result_commits_complete(epoch_root=self.root, packed_manifest=packed)
        if commits is not None:
            log(f"epoch {self.epoch} grasp: result commits found")
            return commits
        started = time.monotonic()
        local = self.scratch.epoch_dir(self.epoch, f"epoch {self.epoch} grasp")
        wave = local / "grasp_data" / WAVE
        wave.mkdir(parents=True, exist_ok=True)
        path_log = local / "log" / f"grasp_admm_{ep.GRASP_LOG_ID}" / "path_log.txt"
        total = PackedDatasetManifest(packed).record_count
        pending = (
            ep._packed_pending_count(packed, local / "init_data", path_log)
            if path_log.is_file()
            else total
        )
        if pending:
            plan = self.plan
            command = [
                self.run.dexrun,
                "op=grasp_admm",
                f"hand={self.run.hand}",
                f"save_dir={local}",
                f"grasp_dir={wave}",
                f"debug_dir={local / 'debug' / WAVE}",
                "skip_done=true",
                "strict_worker_errors=true",
                "tmpl_upd_mode=hybrid",
                f"log_id={ep.GRASP_LOG_ID}",
                "op.grasp.device=cuda",
                f"op.grasp.gpus={ep._gpu_list(plan.logical_gpus)}",
                f"op.grasp.process_per_gpu={plan.grasp_procs_per_gpu}",
                "op.grasp.step=100",
                f"op.grasp.packed_input_manifest={packed}",
                *(f"{key}={value}" for key, value in self.run.marker["grasp_overrides"].items()),
                f"op.grasp.scene_schedule_window_scenes={plan.scene_window}",
            ]
            done = total - pending
            rate = Rate(total, done)
            log(
                f"epoch {self.epoch} grasp: {pending}/{total} inputs pending, "
                f"{plan.gpu_count} GPUs x {plan.grasp_procs_per_gpu} workers, "
                f"MPS cap {plan.grasp_gpu_mem_mb} MB/worker"
            )

            def progress() -> None:
                log(f"epoch {self.epoch} grasp progress: {rate.line(_logged_progress(path_log))}")

            self.stages.run_all(
                [
                    (
                        f"epoch {self.epoch} grasp on {plan.gpu_count} GPUs",
                        command,
                        self.logs / "grasp.log",
                        self.stages.gpu_env(device_mem_mb=plan.grasp_gpu_mem_mb),
                    )
                ],
                progress=progress,
            )
            pending = ep._packed_pending_count(packed, local / "init_data", path_log)
            if pending:
                raise ep.PipelineError(f"grasp left {pending} inputs unconsumed")
        self._timed("grasp_seconds", started)
        started = time.monotonic()
        log(f"epoch {self.epoch} grasp: committing result bundles")
        commits = ep._build_grasp_result_commits(
            epoch_root=self.root, packed_manifest=packed, wave=wave
        )
        output_count = sum(int(item["output_count"]) for item in commits)
        self.persistent_wave.mkdir(parents=True, exist_ok=True)
        ep._atomic_json(
            self.persistent_wave / ".grasp-complete.json",
            {
                "version": 1,
                "stage_mode": "barrier_all_gpus",
                "epoch": self.epoch,
                "gpus": list(self.plan.logical_gpus),
                "runner": RUNNER,
                "completed_at": time.time(),
                "packed_dataset_id": PackedDatasetManifest(packed).dataset["dataset_id"],
                "result_bundle_ids": [item["result_bundle_id"] for item in commits],
                "output_count": output_count,
            },
        )
        self._timed("grasp_commit_seconds", started)
        return commits

    # ------------------------------ eval ------------------------------ #

    def eval(self, packed: Path, commits: list[dict[str, object]]):
        complete = ep._eval_commits_complete(
            epoch_root=self.root, packed_manifest=packed, result_commits=commits
        )
        if complete is not None:
            log(f"epoch {self.epoch} eval: commits found")
            return complete
        started = time.monotonic()
        local = self.scratch.epoch_dir(self.epoch, f"epoch {self.epoch} eval")
        wave = local / "grasp_data" / WAVE
        success = local / "succ_grasp" / WAVE
        staged = local / "staged_new_tmpl" / "waves" / WAVE
        path_log = local / "log" / f"eval_{ep.EVAL_LOG_ID}" / "path_log.txt"
        log(f"epoch {self.epoch} eval: materializing grasp results on local disk")
        ep._materialize_grasp_result_commits(commits, wave)
        total = sum(int(item["output_count"]) for item in commits)
        pending = ep._result_pending_count(commits, wave, path_log) if path_log.is_file() else total
        if pending:
            command = self.run.stage_command(ep._eval_command(
                self.run.dexrun,
                epoch_root=local,
                wave_grasp_dir=wave,
                wave_succ_dir=success,
                wave_debug_dir=local / "eval_debug" / WAVE,
                new_tmpl_dir=staged,
                n_worker=self.plan.eval_workers,
            ))
            rate = Rate(total, total - pending)
            log(
                f"epoch {self.epoch} eval: {pending}/{total} grasps pending, "
                f"{3 * self.plan.eval_workers} processes"
            )

            def progress() -> None:
                log(f"epoch {self.epoch} eval progress: {rate.line(_logged_progress(path_log))}")

            self.stages.run_all(
                [(f"epoch {self.epoch} eval", command, self.logs / "eval.log", self.stages.base_env())],
                progress=progress,
            )
            pending = ep._result_pending_count(commits, wave, path_log)
            if pending:
                raise ep.PipelineError(f"eval left {pending} grasps unconsumed")
        self._timed("eval_seconds", started)
        started = time.monotonic()
        log(f"epoch {self.epoch} eval: committing outcomes")
        complete = ep._build_eval_storage_commits(
            epoch_root=self.root,
            packed_manifest=packed,
            wave=wave,
            result_commits=commits,
            success_root=success,
            staged_root=staged,
        )
        eval_commits, eligible = complete
        self.persistent_wave.mkdir(parents=True, exist_ok=True)
        ep._atomic_json(
            self.persistent_wave / ".eval-complete.json",
            {
                "version": 1,
                "stage_mode": "barrier_all_gpus",
                "epoch": self.epoch,
                "wave": WAVE,
                "runner": RUNNER,
                "completed_at": time.time(),
                "eval_commit_ids": [item["eval_commit_id"] for item in eval_commits],
                "eligible_manifest_id": eligible["eligible_manifest_id"],
                "input_count": sum(int(item["result_output_count"]) for item in eval_commits),
            },
        )
        self._timed("eval_commit_seconds", started)
        return complete

    # ------------------------------ epoch ----------------------------- #

    def run_epoch(self) -> dict[str, object]:
        checkpoint_path = self.root / "checkpoint.json"
        catalog = ep._catalog_for_init(self.run.run_root, self.epoch)
        ep._activate_snapshot(self.run.run_root, ep._snapshot_path(self.run.run_root, -1))
        ep._atomic_json(
            checkpoint_path,
            {"status": "running", "epoch": self.epoch, "started_at": time.time(), "runner": RUNNER},
        )
        log(f"epoch {self.epoch}: started ({self.run.template}, catalog={catalog})")
        self.guard()
        packed = self.init(catalog)
        self.guard()
        commits = self.grasp(packed)
        self.guard()
        eval_commits, eligible = self.eval(packed, commits)
        self.guard()
        storage = ep._commit_epoch_storage_summary(
            epoch_root=self.root,
            packed_manifest=packed,
            result_commits=commits,
            eval_commits=eval_commits,
            eligible_summary=eligible,
        )
        published = ep._publish_epoch_catalog(
            self.run.run_root, self.epoch, eligible_manifest=ep._eligible_manifest_path(self.root)
        )
        counts = storage["counts"]
        catalog_path = ep._catalog_path(self.run.run_root, self.epoch)
        checkpoint = {
            "status": "completed",
            "epoch": self.epoch,
            "completed_at": time.time(),
            "counts": {
                **{key: int(counts[key]) for key in ("init", "grasp", "success", "staged_templates")},
                "published_templates_delta": published["delta_record_count"],
                "published_templates_total": published["total_record_count"],
            },
            "admm_steps": 100,
            "stage_mode": "barrier_all_gpus",
            "template_update_mode": "hybrid",
            "template_feedback": "append_only_exact_catalog_v1",
            "published_catalog": str(catalog_path.relative_to(self.run.run_root)),
            "published_catalog_id": published["catalog_id"],
            "published_catalog_sha256": published["sha256"],
            "epoch_storage_summary": str(ep._storage_summary_path(self.root).relative_to(self.run.run_root)),
            "epoch_storage_summary_sha256": ep._sha256(ep._storage_summary_path(self.root)),
            "eligible_manifest_id": storage["eligible"]["eligible_manifest_id"],
            "runner": RUNNER,
            "execution": {**self.plan.record(), "stage_seconds": self.timings},
        }
        ep._atomic_json(checkpoint_path, checkpoint)
        return checkpoint


def _remove_writer_temps(init_root: Path) -> None:
    """Drop ``.<record>.npy.<pid>.tmp`` files left by a killed init writer."""
    if not init_root.is_dir():
        return
    for directory, _dirs, files in os.walk(init_root):
        for name in files:
            if name.startswith(".") and name.endswith(".tmp") and ".npy." in name:
                os.unlink(os.path.join(directory, name))


def _scene_count(repo: Path, n_cfg: int, object_set: str = DEFAULT_OBJECT_SET) -> int:
    count = len(glob.glob(str(repo / scene_cfg_glob(object_set)), recursive=True))
    return min(count, n_cfg) if n_cfg > 0 else count


def _init_records_logged(logs: dict[Path, int]) -> int:
    """Sum the per-batch ``Get N valid`` lines written after each start offset."""
    total = 0
    for path, offset in logs.items():
        if path.is_file():
            with path.open("r", encoding="utf-8", errors="replace") as stream:
                stream.seek(offset)
                for line in stream:
                    marker = line.find("] - Get ")
                    if marker >= 0 and line.rstrip().endswith(" valid"):
                        try:
                            total += int(line[marker + 8 :].split()[0])
                        except ValueError:
                            pass
    return total


def _completed(run: Run, epoch: int) -> bool:
    path = run.epoch_root(epoch) / "checkpoint.json"
    if not path.is_file():
        return False
    checkpoint = ep._read_json(path)
    if not isinstance(checkpoint, dict) or checkpoint.get("status") != "completed":
        return False
    catalog = ep._validate_catalog(ep._catalog_path(run.run_root, epoch), expected_epoch=epoch)
    if (
        checkpoint.get("published_catalog_id") != catalog["catalog_id"]
        or checkpoint.get("published_catalog_sha256") != catalog["sha256"]
    ):
        raise ep.PipelineError(f"epoch {epoch} checkpoint/catalog identity mismatch")
    return True


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        plan = make_plan(args)
        run = prepare_run(args, plan)
    except (ep.PipelineError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    # Eval commits record (and are validated against) the eval config of this run's hand.
    ep.EVAL_CONFIG_ID = ep.eval_config_id(run.hand)
    log(
        f"family {run.family['ordinal']} = {run.template} at {run.run_root}\n"
        f"  hand={run.hand} object_set={run.object_set} "
        f"grasp_overrides={json.dumps(run.marker['grasp_overrides'], sort_keys=True)}\n"
        f"  plan: {json.dumps(plan.record(), sort_keys=True)}"
    )
    if args.plan_only:
        done = [epoch for epoch in range(args.epoch_limit) if _completed(run, epoch)]
        log(f"completed epochs: {done}; plan only, nothing started")
        return 0

    locks: list[int] = []
    scratch: Scratch | None = None
    mps: Mps | None = None
    stages: Stages | None = None
    active_epoch: int | None = None
    exit_code = 1

    stopping = False

    def request_stop(signum, _frame):
        nonlocal stopping
        if stopping:
            return
        stopping = True
        log(f"received signal {signum}; stopping stages and keeping their finished work")
        if stages is not None:
            stages.stop_requested = True
        raise Stop()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        locks = acquire_run_locks(run)
        scratch = Scratch(args.scratch_base, run.run_root)
        mps = Mps(plan, scratch.root) if plan.mps else None
        if mps is not None:
            mps.start()
        stages = Stages(run, plan, mps)
        for epoch in range(args.epoch_limit):
            if _completed(run, epoch):
                log(f"epoch {epoch}: completed checkpoint found, skipping")
                if not args.keep_scratch:
                    scratch.remove_epoch(epoch)
                continue
            active_epoch = epoch
            started = time.monotonic()
            checkpoint = Epoch(run, plan, scratch, stages, epoch).run_epoch()
            active_epoch = None
            counts = checkpoint["counts"]
            log(
                f"epoch {epoch}: completed in {(time.monotonic() - started) / 60:.1f} min; "
                f"init={counts['init']} grasp={counts['grasp']} success={counts['success']} "
                f"catalog_total={counts['published_templates_total']}; "
                f"stage seconds {json.dumps(checkpoint['execution']['stage_seconds'])}"
            )
            if not args.keep_scratch:
                scratch.remove_epoch(epoch)
        ep._assert_template_guard(run.template_dir, run.template_hashes)
        if args.epoch_limit == ep.TOTAL_EPOCHS:
            final = ep._catalog_path(run.run_root, ep.TOTAL_EPOCHS - 1)
            catalog = ep._validate_catalog(final, expected_epoch=ep.TOTAL_EPOCHS - 1)
            ep._atomic_json(
                run.run_root / "checkpoint.json",
                {
                    "status": "completed",
                    "epochs": ep.TOTAL_EPOCHS,
                    "completed_at": time.time(),
                    "admm_steps": 100,
                    "stage_mode": "barrier_all_gpus",
                    "template_update_mode": "hybrid",
                    "template_feedback": "append_only_exact_catalog_v1",
                    "published_catalog": str(final.relative_to(run.run_root)),
                    "published_catalog_id": catalog["catalog_id"],
                    "published_catalog_sha256": catalog["sha256"],
                    "published_templates_total": catalog["total_record_count"],
                },
            )
        log(f"family {run.family['ordinal']}: {args.epoch_limit} epochs completed")
        exit_code = 0
    except Stop:
        log("stopped; finished work is kept for the next attempt")
        exit_code = 143
    except Exception as exc:
        if active_epoch is not None:
            ep._atomic_json(
                run.epoch_root(active_epoch) / "checkpoint.json",
                {
                    "status": "failed",
                    "epoch": active_epoch,
                    "failed_at": time.time(),
                    "error": str(exc),
                    "runner": RUNNER,
                },
            )
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        if stages is not None and stages.active:
            stages.terminate(list(stages.active))
        if mps is not None:
            mps.stop()
        try:
            ep._assert_template_guard(run.template_dir, run.template_hashes)
        except BaseException as guard_error:
            print(f"FATAL: {guard_error}", file=sys.stderr, flush=True)
            exit_code = 2
        for descriptor in locks:
            os.close(descriptor)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
