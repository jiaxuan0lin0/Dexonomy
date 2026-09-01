#!/usr/bin/env python3
"""Lab-only real-runner gate for local-NVMe init packing.

The gate copies one immutable Sharpa template into its output artifact, patches
only ``run_epoch_pipeline.EXPECTED_TEMPLATE_COUNT`` from 33 to 1 in this
process, and runs the real ten-epoch barrier pipeline.  Production sources and
the 33-template directory are never modified.  A transparent dexrun shim binds
Dexonomy's Hydra ``init_tmpl_dir`` to the copied fixture and records every real
stage command.

After completion the gate deeply validates every packed init dataset, grasp
result commit, eval/eligible commit, catalog node, checkpoint, runtime counter,
scratch cleanup, and original-template hash.  It then performs a completed-run
``--resume`` replay and proves that all immutable storage commits stayed byte
identical and no compute command was dispatched.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import stat
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from tools import run_epoch_pipeline as runner  # noqa: E402


SCHEMA_VERSION = 1
ORIGINAL_TEMPLATE_COUNT = 33
GATE_TEMPLATE_COUNT = 1
PRODUCTION_EPOCHS = 10
ADMM_STEPS = 100
DEFAULT_TEMPLATE = "26_Sphere_4_Finger.npy"
DEFAULT_ORIGINAL_TEMPLATE_DIR = REPOSITORY / "assets/hand/sharpa/init_tmpl"
SHIM = REPOSITORY / "tools/accel_lab/dexrun_template_fixture_shim.py"
RUNNER = REPOSITORY / "tools/run_epoch_pipeline.py"
DEFAULT_REAL_DEXRUN = Path(
    "~/miniconda3/envs/dexonomy-gpu/bin/dexrun"
)
DEFAULT_ARTIFACT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/real_local_nvme_epoch_gate/"
    "job62495_t26_ncfg1_e10_r1"
)
DEFAULT_STATIC_REPORT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/real_local_nvme_epoch_gate/"
    "static_audit_r1.json"
)
PRIOR_LOCAL_PACK = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/"
    "init_local_scratch_pack_job62495_r1/report.json"
)
PRIOR_STORAGE_LOOP = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/eval_storage_closed_loop/"
    "job62495_storage_closed_loop256_r1/report.json"
)
PRIOR_LONG_GRASP = (
    REPOSITORY
    / "output/optimization/crane6_62357/"
    "c3_scene_local_cache1_p12_split4_benchmark_n64_21120/report.json"
)
PRODUCTION_SCALE_ROOT = (
    REPOSITORY
    / "output/production/sharpa_dgn_full_e10_catalog_v3_onegpu/families/"
    "25_26_Sphere_4_Finger"
)


class GateError(RuntimeError):
    """A fail-closed gate violation."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise GateError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    if path.is_symlink() or not path.is_file():
        raise GateError(f"JSON is missing or unsafe: {path}")
    try:
        with path.open("r", encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise GateError(f"cannot read JSON {path}: {exc}") from exc


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def confined_output(path: Path) -> Path:
    resolved = path.expanduser().resolve(strict=False)
    output = (REPOSITORY / "output").resolve()
    try:
        relative = resolved.relative_to(output)
    except ValueError as exc:
        raise GateError(f"artifact/report must be below {output}: {resolved}") from exc
    require(relative.parts and ".." not in relative.parts, f"unsafe output path: {resolved}")
    return resolved


def regular_template_inventory(root: Path, expected_count: int) -> dict[str, dict[str, Any]]:
    root = root.expanduser().resolve(strict=True)
    require(root.is_dir() and not root.is_symlink(), f"template root is unsafe: {root}")
    paths = sorted(root.glob("*.npy"))
    require(len(paths) == expected_count, f"expected {expected_count} templates, found {len(paths)}")
    inventory: dict[str, dict[str, Any]] = {}
    for path in paths:
        metadata = os.lstat(path)
        require(stat.S_ISREG(metadata.st_mode), f"template is not a regular file: {path}")
        inventory[path.name] = {
            "sha256": sha256(path),
            "bytes": metadata.st_size,
            "mtime_ns": metadata.st_mtime_ns,
            "mode": stat.S_IMODE(metadata.st_mode),
        }
    return inventory


def copy_fixture(source: Path, fixture_dir: Path) -> Path:
    require(not fixture_dir.exists() and not fixture_dir.is_symlink(), f"fixture exists: {fixture_dir}")
    fixture_dir.mkdir(mode=0o700, parents=True)
    destination = fixture_dir / source.name
    with source.open("rb") as input_stream, destination.open("xb") as output_stream:
        shutil.copyfileobj(input_stream, output_stream, length=1024 * 1024)
        output_stream.flush()
        os.fsync(output_stream.fileno())
    require(sha256(destination) == sha256(source), "fixture copy is not byte exact")
    descriptor = os.open(fixture_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return destination


def tree_snapshot(roots: Iterable[Path], base: Path) -> dict[str, dict[str, Any]]:
    """Hash immutable regular files and exact symlink text below selected roots."""
    result: dict[str, dict[str, Any]] = {}
    base = base.resolve()
    for root in roots:
        if not root.exists() and not root.is_symlink():
            raise GateError(f"immutable snapshot root is missing: {root}")
        candidates = [root]
        if root.is_dir() and not root.is_symlink():
            candidates.extend(sorted(root.rglob("*")))
        for path in candidates:
            relative = path.relative_to(base).as_posix()
            metadata = os.lstat(path)
            if stat.S_ISREG(metadata.st_mode):
                result[relative] = {
                    "kind": "file",
                    "bytes": metadata.st_size,
                    "sha256": sha256(path),
                }
            elif stat.S_ISLNK(metadata.st_mode):
                result[relative] = {"kind": "symlink", "target": os.readlink(path)}
            elif stat.S_ISDIR(metadata.st_mode):
                result[relative] = {"kind": "directory"}
            else:
                raise GateError(f"unsupported immutable entry: {path}")
    return result


def immutable_commit_roots(run_root: Path) -> list[Path]:
    roots = [run_root / runner.TEMPLATE_CATALOG_DIRNAME]
    for epoch_id in range(PRODUCTION_EPOCHS):
        epoch = run_root / "epochs" / f"epoch_{epoch_id:02d}"
        roots.extend(
            [
                epoch / runner.PACKED_INIT_DIRNAME,
                epoch / runner.STORAGE_COMMIT_DIRNAME,
                epoch / runner.ELIGIBLE_MANIFEST_NAME,
                epoch / runner.STORAGE_SUMMARY_NAME,
                epoch / "checkpoint.json",
            ]
        )
    return roots


def load_shim_audit(path: Path) -> list[dict[str, Any]]:
    require(path.is_file() and not path.is_symlink(), f"shim audit is missing: {path}")
    entries: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise GateError(f"invalid shim JSONL line {line_number}: {exc}") from exc
            require(isinstance(payload, dict), f"shim audit line {line_number} is not an object")
            entries.append(payload)
    return entries


def command_value(argv: Sequence[str], key: str) -> str | None:
    values = [value.split("=", 1)[1] for value in argv if value.startswith(f"{key}=")]
    require(len(values) <= 1, f"duplicate {key} in audited command")
    return values[0] if values else None


def audit_stage_commands(
    entries: Sequence[dict[str, Any]], *, fixture_dir: Path, template_name: str, n_cfg: int
) -> dict[str, Any]:
    expected_sequence = [stage for _epoch in range(PRODUCTION_EPOCHS) for stage in ("init", "grasp_admm", "eval")]
    observed: list[str] = []
    by_stage = {"init": 0, "grasp_admm": 0, "eval": 0}
    init_offsets: list[int] = []
    for entry in entries:
        argv = entry.get("argv")
        require(isinstance(argv, list) and all(isinstance(item, str) for item in argv), "invalid shim argv")
        stage = command_value(argv, "op")
        require(stage in by_stage, f"unexpected dexrun operation: {stage}")
        assert stage is not None
        observed.append(stage)
        by_stage[stage] += 1
        require(command_value(argv, "hand") == "sharpa", "non-Sharpa stage command")
        require(command_value(argv, "init_tmpl_dir") == str(fixture_dir), "stage did not use fixture")
        require(entry.get("template_name") == f"{template_name}.npy", "shim fixture name changed")
        if stage == "init":
            require(command_value(argv, "tmpl_name") == template_name, "init template changed")
            require(command_value(argv, "op.object.n_cfg") == str(n_cfg), "init n_cfg changed")
            require(command_value(argv, "op.epoch") == "1", "init stage is not one epoch")
            offset = command_value(argv, "op.epoch_offset")
            require(offset is not None and offset.isdigit(), "init epoch offset is invalid")
            init_offsets.append(int(offset))
        elif stage == "grasp_admm":
            require(command_value(argv, "op.grasp.step") == str(ADMM_STEPS), "ADMM step changed")
            require(command_value(argv, "op.grasp.qp_backend") == "clarabel_cpu", "QP backend changed")
            require(command_value(argv, "tmpl_upd_mode") == "hybrid", "template update mode changed")
            require(command_value(argv, "op.grasp.packed_input_manifest") is not None, "grasp did not use packed input")
        else:
            require(command_value(argv, "skip_traj") == "true", "eval trajectory policy changed")
            require(command_value(argv, "tmpl_max_evo") == str(runner.EVAL_TMPL_MAX_EVO), "eval evolution cap changed")
    require(observed == expected_sequence, f"stage dispatch sequence differs: {observed}")
    require(init_offsets == list(range(PRODUCTION_EPOCHS)), f"init offsets differ: {init_offsets}")
    return {
        "invocation_count": len(entries),
        "expected_invocation_count": PRODUCTION_EPOCHS * 3,
        "stage_counts": by_stage,
        "sequence_exact": True,
        "init_epoch_offsets": init_offsets,
        "fixture_injected_every_stage": True,
        "admm_command_steps": ADMM_STEPS,
        "template_update_mode": "hybrid",
    }


def aggregate_runtime_metrics(metrics_root: Path) -> dict[str, Any]:
    require(metrics_root.is_dir() and not metrics_root.is_symlink(), f"runtime metrics missing: {metrics_root}")
    paths = sorted(metrics_root.glob("worker-*.json"))
    require(paths, f"no runtime worker metrics: {metrics_root}")
    counts: dict[str, int] = {}
    pids: set[int] = set()
    for path in paths:
        payload = read_json(path)
        require(isinstance(payload, dict), f"invalid runtime metrics: {path}")
        pid = payload.get("pid")
        require(isinstance(pid, int) and pid not in pids, f"duplicate runtime pid: {pid}")
        pids.add(pid)
        node_counts = payload.get("counts")
        require(isinstance(node_counts, dict), f"runtime counts missing: {path}")
        for name, value in node_counts.items():
            require(isinstance(value, int) and value >= 0, f"invalid runtime count {name}")
            counts[name] = counts.get(name, 0) + value
    grasp_count = counts.get("grasp_count", 0)
    require(grasp_count > 0, f"runtime metrics contain no grasps: {metrics_root}")
    require(counts.get("input_wall_logical_count", 0) == grasp_count, "runtime logical/grasp count differs")
    require(counts.get("qp_call_count", 0) == grasp_count * ADMM_STEPS, "not every grasp ran 100 QP steps")
    require(
        counts.get("hand_projection_call_count", 0) == grasp_count * ADMM_STEPS,
        "not every grasp ran 100 hand projection steps",
    )
    require(counts.get("terminated_count", 0) == 0, "runtime reported terminated grasps")
    return {
        "worker_file_count": len(paths),
        "worker_pid_count": len(pids),
        "counts": counts,
        "all_grasps_exactly_100_steps": True,
        "terminated_count": 0,
    }


def scratch_expectations(environment: dict[str, str], run_root: Path) -> dict[str, Any]:
    base, filesystem_type, job_id = runner._validated_init_scratch_base(environment)
    run_token = hashlib.sha256(str(run_root.resolve()).encode("utf-8")).hexdigest()[:24]
    prefix = (
        base
        / f"{runner.INIT_SCRATCH_NAMESPACE}-uid-{os.getuid()}"
        / f"job-{job_id}"
        / f"run-{run_token}"
    )
    return {
        "base": str(base),
        "filesystem_type": filesystem_type,
        "slurm_job_id": job_id,
        "run_token": run_token,
        "epoch_roots": [str(prefix / f"epoch-{epoch_id:02d}") for epoch_id in range(PRODUCTION_EPOCHS)],
    }


def audit_scratch_cleanup(expectations: dict[str, Any]) -> dict[str, Any]:
    roots = [Path(value) for value in expectations["epoch_roots"]]
    leftovers = [str(path) for path in roots if path.exists() or path.is_symlink()]
    require(not leftovers, f"owned init scratch was not cleaned: {leftovers}")
    return {**expectations, "all_epoch_roots_removed": True, "leftovers": []}


def audit_epoch_outputs(run_root: Path, fixture_dir: Path) -> dict[str, Any]:
    from dexonomy.util.packed_dataset import PackedDatasetManifest

    epochs: list[dict[str, Any]] = []
    previous_total = 0
    total_inputs = 0
    total_grasp_outputs = 0
    total_eligible = 0
    fixture_hashes = regular_template_inventory(fixture_dir, GATE_TEMPLATE_COUNT)
    require(len(fixture_hashes) == 1, "patched runner fixture inventory is not one")
    for epoch_id in range(PRODUCTION_EPOCHS):
        epoch_root = run_root / "epochs" / f"epoch_{epoch_id:02d}"
        logical_init = epoch_root / "init_data"
        require(
            not logical_init.exists() and not logical_init.is_symlink(),
            f"persistent small-file init tree exists: {logical_init}",
        )
        persistent_markers = epoch_root / "stage_markers" / "init"
        require(
            not persistent_markers.exists() and not persistent_markers.is_symlink(),
            f"persistent init markers exist: {persistent_markers}",
        )
        packed_manifest = runner._validate_committed_epoch_packed_init_dataset(
            epoch_root=epoch_root, run_root=run_root, template_dir=fixture_dir
        )
        require(packed_manifest is not None, f"Epoch {epoch_id} has no packed init commit")
        assert packed_manifest is not None
        packed = PackedDatasetManifest(packed_manifest)
        require(packed.record_count > 0, f"Epoch {epoch_id} packed no inputs")
        require(
            packed.dataset.get("source_root") == str(logical_init.resolve()),
            f"Epoch {epoch_id} packed logical root differs",
        )
        packed_files = [
            path.relative_to(epoch_root / runner.PACKED_INIT_DIRNAME).as_posix()
            for path in sorted((epoch_root / runner.PACKED_INIT_DIRNAME).rglob("*"))
            if path.is_file() or path.is_symlink()
        ]
        require(not any(path.endswith(".npy") for path in packed_files), "packed init contains .npy files")

        result_commits = runner._grasp_result_commits_complete(
            epoch_root=epoch_root, packed_manifest=packed_manifest
        )
        require(result_commits is not None, f"Epoch {epoch_id} grasp commits incomplete")
        assert result_commits is not None
        eval_pair = runner._eval_commits_complete(
            epoch_root=epoch_root,
            packed_manifest=packed_manifest,
            result_commits=result_commits,
        )
        require(eval_pair is not None, f"Epoch {epoch_id} eval commits incomplete")
        assert eval_pair is not None
        eval_commits, eligible = eval_pair
        storage = read_json(epoch_root / runner.STORAGE_SUMMARY_NAME)
        checkpoint = read_json(epoch_root / "checkpoint.json")
        catalog = runner._validate_catalog(runner._catalog_path(run_root, epoch_id), expected_epoch=epoch_id)
        input_count = packed.record_count
        result_inputs = sum(int(item["input_record_count"]) for item in result_commits)
        grasp_outputs = sum(int(item["output_count"]) for item in result_commits)
        no_outputs = sum(int(item["no_output_count"]) for item in result_commits)
        evaluated = sum(int(item["result_output_count"]) for item in eval_commits)
        success = sum(int(item["eval_success_count"]) for item in eval_commits)
        eligible_count = int(eligible["eligible_count"])
        require(result_inputs == input_count == grasp_outputs + no_outputs, "grasp coverage differs")
        require(evaluated == grasp_outputs, "eval coverage differs")
        require(int(eligible["result_output_count"]) == grasp_outputs, "eligible result total differs")
        require(int(eligible["eval_success_count"]) == success, "eligible success total differs")
        counts = {
            "init": input_count,
            "grasp": grasp_outputs,
            "success": success,
            "staged_templates": eligible_count,
        }
        require(storage.get("counts") == counts, f"Epoch {epoch_id} storage counts differ")
        require(checkpoint.get("status") == "completed", f"Epoch {epoch_id} checkpoint incomplete")
        require(checkpoint.get("counts", {}).get("init") == input_count, "checkpoint init differs")
        require(checkpoint.get("counts", {}).get("grasp") == grasp_outputs, "checkpoint grasp differs")
        require(checkpoint.get("counts", {}).get("success") == success, "checkpoint success differs")
        require(
            checkpoint.get("counts", {}).get("staged_templates") == eligible_count,
            "checkpoint eligible differs",
        )
        require(catalog["delta_record_count"] == eligible_count, "catalog delta differs")
        require(catalog["total_record_count"] == previous_total + eligible_count, "catalog total differs")
        require(checkpoint.get("published_catalog_id") == catalog["catalog_id"], "checkpoint catalog ID differs")
        require(
            checkpoint.get("published_catalog_sha256") == catalog["sha256"],
            "checkpoint catalog hash differs",
        )
        metrics = aggregate_runtime_metrics(epoch_root / "runtime_metrics")
        require(
            metrics["counts"].get("grasp_count", 0) == input_count,
            f"Epoch {epoch_id} runtime/input count differs",
        )
        epoch_node = {
            "epoch": epoch_id,
            "packed": {
                "manifest": str(packed_manifest),
                "manifest_sha256": sha256(packed_manifest),
                "dataset_id": packed.dataset["dataset_id"],
                "bundle_count": len(packed.bundle_ordinals),
                "record_count": input_count,
                "persistent_logical_init_tree_absent": True,
                "persistent_init_markers_absent": True,
                "files": packed_files,
            },
            "grasp": {
                "input_count": result_inputs,
                "output_count": grasp_outputs,
                "no_output_count": no_outputs,
                "commit_count": len(result_commits),
            },
            "eval": {
                "result_output_count": evaluated,
                "success_count": success,
                "eligible_count": eligible_count,
                "commit_count": len(eval_commits),
            },
            "catalog": catalog,
            "runtime": metrics,
            "storage_summary_sha256": sha256(epoch_root / runner.STORAGE_SUMMARY_NAME),
            "checkpoint_sha256": sha256(epoch_root / "checkpoint.json"),
        }
        epochs.append(epoch_node)
        previous_total += eligible_count
        total_inputs += input_count
        total_grasp_outputs += grasp_outputs
        total_eligible += eligible_count

    final_checkpoint = read_json(run_root / "checkpoint.json")
    final_catalog = runner._validate_catalog(
        runner._catalog_path(run_root, PRODUCTION_EPOCHS - 1),
        expected_epoch=PRODUCTION_EPOCHS - 1,
    )
    require(final_checkpoint.get("status") == "completed", "final checkpoint incomplete")
    require(final_checkpoint.get("epochs") == PRODUCTION_EPOCHS, "final epoch count differs")
    require(final_checkpoint.get("admm_steps") == ADMM_STEPS, "final ADMM step count differs")
    require(final_checkpoint.get("published_catalog_id") == final_catalog["catalog_id"], "final catalog differs")
    require(final_checkpoint.get("published_templates_total") == total_eligible, "final template total differs")
    return {
        "epochs": epochs,
        "totals": {
            "actual_packed_inputs": total_inputs,
            "actual_grasp_outputs": total_grasp_outputs,
            "actual_eligible_templates": total_eligible,
            "final_catalog_records": final_catalog["total_record_count"],
        },
        "all_ten_epochs_complete": True,
        "all_persistent_init_small_file_trees_absent": True,
        "all_packed_grasp_eval_catalog_commits_coherent": True,
        "all_processed_grasps_exactly_100_steps_no_termination": True,
        "final_checkpoint": final_checkpoint,
    }


def runner_argv(args: argparse.Namespace, artifact: Path, *, resume: bool) -> list[str]:
    fixture = artifact / "fixture"
    run_root = artifact / "run"
    metrics_value = r"${save_dir}/runtime_metrics"
    values = [
        "--run-root",
        str(run_root),
        "--n-cfg",
        str(args.n_cfg),
        "--gpus",
        "0",
        "--stage-mode",
        "barrier_all_gpus",
        "--repo",
        str(REPOSITORY),
        "--template-dir",
        str(fixture),
        "--dexrun",
        str(SHIM),
        "--init-workers",
        str(args.init_workers),
        "--eval-workers",
        str(args.eval_workers),
        "--processes-per-grasp-gpu",
        str(args.processes_per_grasp_gpu),
        "--mesh-cache-size",
        str(args.mesh_cache_size),
        "--poll-seconds",
        "1",
        "--grasp-override",
        f"op.grasp.runtime_metrics_dir={metrics_value}",
    ]
    if resume:
        values.append("--resume")
    return values


def set_lab_environment(args: argparse.Namespace, artifact: Path) -> dict[str, str | None]:
    desired = {
        "DEXONOMY_LAB_ARTIFACT_ROOT": str(artifact),
        "DEXONOMY_LAB_TEMPLATE_DIR": str(artifact / "fixture"),
        "DEXONOMY_REAL_DEXRUN": str(Path(args.dexrun).expanduser().resolve(strict=True)),
        "DEXONOMY_LAB_SHIM_AUDIT_LOG": str(artifact / "dexrun-invocations.jsonl"),
        "SLURM_TMPDIR": str(Path(args.scratch_base).expanduser().resolve(strict=True)),
        "PYTHONNOUSERSITE": "1",
    }
    previous = {key: os.environ.get(key) for key in desired}
    os.environ.update(desired)
    return previous


def restore_environment(previous: dict[str, str | None]) -> None:
    for key, value in previous.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def invoke_real_runner(argv: Sequence[str]) -> tuple[int, float]:
    require(runner.EXPECTED_TEMPLATE_COUNT == ORIGINAL_TEMPLATE_COUNT, "runner template constant was already patched")
    require(runner.TOTAL_EPOCHS == PRODUCTION_EPOCHS, "runner epoch constant differs from production 10")
    runner.EXPECTED_TEMPLATE_COUNT = GATE_TEMPLATE_COUNT
    started = time.monotonic()
    try:
        return runner.main(list(argv)), time.monotonic() - started
    finally:
        runner.EXPECTED_TEMPLATE_COUNT = ORIGINAL_TEMPLATE_COUNT


def preflight_runtime(args: argparse.Namespace, artifact: Path) -> dict[str, Any]:
    require(os.environ.get("SLURM_JOB_ID"), "real gate must run inside Slurm")
    if args.expected_slurm_job_id:
        require(
            os.environ.get("SLURM_JOB_ID") == args.expected_slurm_job_id,
            f"expected Slurm job {args.expected_slurm_job_id}, got {os.environ.get('SLURM_JOB_ID')}",
        )
    require(SHIM.is_file() and os.access(SHIM, os.X_OK), f"shim is not executable: {SHIM}")
    real_dexrun = Path(args.dexrun).expanduser().resolve(strict=True)
    require(real_dexrun.is_file() and os.access(real_dexrun, os.X_OK), f"dexrun is not executable: {real_dexrun}")
    require(args.n_cfg > 0, "gate requires positive n_cfg")
    require(args.gpu == 0, "single allocated GPU must be addressed as logical GPU 0")
    try:
        import torch
    except ImportError as exc:
        raise GateError("dexonomy-gpu torch is unavailable") from exc
    visible = torch.cuda.device_count()
    require(visible == 1, f"gate requires exactly one visible GPU, got {visible}")
    gpu_name = torch.cuda.get_device_name(0)
    require("H100" in gpu_name.upper(), f"gate requires one H100, got {gpu_name}")
    cpus = len(os.sched_getaffinity(0))
    require(cpus >= max(args.init_workers, args.eval_workers), "CPU affinity is smaller than worker request")
    scratch = scratch_expectations(os.environ.copy(), artifact / "run")
    require(scratch["filesystem_type"] == "ext4", f"crane5 scratch is not ext4: {scratch}")
    return {
        "hostname": os.uname().nodename,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "visible_gpu_count": visible,
        "gpu_name": gpu_name,
        "cpu_affinity_count": cpus,
        "scratch": scratch,
        "artifact": str(artifact),
    }


def new_contract(args: argparse.Namespace, artifact: Path, originals: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "dexonomy_real_local_nvme_ten_epoch_gate_contract",
        "created_unix_seconds": time.time(),
        "repository": str(REPOSITORY),
        "artifact": str(artifact),
        "run_root": str(artifact / "run"),
        "fixture_dir": str(artifact / "fixture"),
        "source_template": args.template,
        "source_template_sha256": originals[args.template]["sha256"],
        "original_template_count": ORIGINAL_TEMPLATE_COUNT,
        "lab_template_count": GATE_TEMPLATE_COUNT,
        "runtime_patch": {"EXPECTED_TEMPLATE_COUNT": [33, 1]},
        "not_patched": {"TOTAL_EPOCHS": 10},
        "n_cfg": args.n_cfg,
        "epochs": PRODUCTION_EPOCHS,
        "admm_steps": ADMM_STEPS,
        "gpu_count": 1,
        "workers": {
            "init": args.init_workers,
            "eval": args.eval_workers,
            "processes_per_grasp_gpu": args.processes_per_grasp_gpu,
        },
        "runner": str(RUNNER),
        "runner_sha256": sha256(RUNNER),
        "shim": str(SHIM),
        "shim_sha256": sha256(SHIM),
        "real_dexrun": str(Path(args.dexrun).expanduser().resolve()),
        "original_templates_before": originals,
    }


def validate_contract(args: argparse.Namespace, artifact: Path) -> dict[str, Any]:
    contract = read_json(artifact / "contract.json")
    require(isinstance(contract, dict), "gate contract is invalid")
    expected = {
        "artifact": str(artifact),
        "source_template": args.template,
        "n_cfg": args.n_cfg,
        "epochs": PRODUCTION_EPOCHS,
        "admm_steps": ADMM_STEPS,
        "runner_sha256": sha256(RUNNER),
        "shim_sha256": sha256(SHIM),
        "real_dexrun": str(Path(args.dexrun).expanduser().resolve()),
        "workers": {
            "init": args.init_workers,
            "eval": args.eval_workers,
            "processes_per_grasp_gpu": args.processes_per_grasp_gpu,
        },
    }
    for key, value in expected.items():
        require(contract.get(key) == value, f"resume contract differs at {key}")
    return contract


def run_gate(args: argparse.Namespace, *, resume: bool) -> int:
    artifact = confined_output(Path(args.artifact_root))
    original_dir = Path(args.original_template_dir).expanduser().resolve(strict=True)
    originals_before = regular_template_inventory(original_dir, ORIGINAL_TEMPLATE_COUNT)
    require(args.template in originals_before, f"unknown source template: {args.template}")
    if resume:
        require(artifact.is_dir() and not artifact.is_symlink(), f"artifact is missing: {artifact}")
        contract = validate_contract(args, artifact)
        require(
            contract.get("original_templates_before") == originals_before,
            "original 33-template inventory differs from the frozen contract",
        )
        fixture = regular_template_inventory(artifact / "fixture", GATE_TEMPLATE_COUNT)
        require(fixture[args.template]["sha256"] == originals_before[args.template]["sha256"], "fixture differs")
    else:
        require(not artifact.exists() and not artifact.is_symlink(), f"fresh artifact already exists: {artifact}")
        artifact.mkdir(mode=0o700, parents=True)
        copy_fixture(original_dir / args.template, artifact / "fixture")
        contract = new_contract(args, artifact, originals_before)
        atomic_json(artifact / "contract.json", contract)

    previous_environment = set_lab_environment(args, artifact)
    runner_hash_before = sha256(RUNNER)
    started_unix = time.time()
    first_code = -1
    resume_code = -1
    first_seconds = 0.0
    resume_seconds = 0.0
    errors: list[str] = []
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "dexonomy_real_local_nvme_ten_epoch_gate",
        "status": "running",
        "mode": "resume_recovery" if resume else "fresh",
        "started_unix_seconds": started_unix,
        "contract": contract,
    }
    try:
        runtime = preflight_runtime(args, artifact)
        report["runtime"] = runtime
        first_argv = runner_argv(args, artifact, resume=resume)
        invocation_count_before = (
            len(load_shim_audit(artifact / "dexrun-invocations.jsonl"))
            if (artifact / "dexrun-invocations.jsonl").is_file()
            else 0
        )
        first_code, first_seconds = invoke_real_runner(first_argv)
        require(first_code == 0, f"real runner exited {first_code}")
        outputs_before_replay = audit_epoch_outputs(artifact / "run", artifact / "fixture")
        scratch_after_first = audit_scratch_cleanup(runtime["scratch"])
        entries_before_replay = load_shim_audit(artifact / "dexrun-invocations.jsonl")
        newly_dispatched = entries_before_replay[invocation_count_before:]
        # A recovery launch may finish already-started epochs, so only a wholly
        # fresh launch has the exact 30-command sequence assertion.
        if resume:
            command_audit = {
                "new_invocation_count": len(newly_dispatched),
                "all_new_invocations_use_fixture": all(
                    entry.get("template_dir") == str(artifact / "fixture")
                    for entry in newly_dispatched
                ),
                "note": "recovery may dispatch only unfinished stages",
            }
        else:
            command_audit = audit_stage_commands(
                newly_dispatched,
                fixture_dir=artifact / "fixture",
                template_name=Path(args.template).stem,
                n_cfg=args.n_cfg,
            )
        immutable_before = tree_snapshot(
            immutable_commit_roots(artifact / "run"), artifact / "run"
        )
        replay_invocations_before = len(entries_before_replay)
        resume_code, resume_seconds = invoke_real_runner(
            runner_argv(args, artifact, resume=True)
        )
        require(resume_code == 0, f"completed resume replay exited {resume_code}")
        immutable_after = tree_snapshot(
            immutable_commit_roots(artifact / "run"), artifact / "run"
        )
        require(immutable_after == immutable_before, "resume changed immutable commits")
        entries_after_replay = load_shim_audit(artifact / "dexrun-invocations.jsonl")
        require(
            len(entries_after_replay) == replay_invocations_before,
            "completed resume replay dispatched compute",
        )
        outputs_after_replay = audit_epoch_outputs(artifact / "run", artifact / "fixture")
        require(
            outputs_after_replay["totals"] == outputs_before_replay["totals"],
            "resume changed output totals",
        )
        report.update(
            {
                "status": "passed",
                "runner_exit_code": first_code,
                "runner_seconds": first_seconds,
                "command_audit": command_audit,
                "outputs": outputs_after_replay,
                "scratch_cleanup": audit_scratch_cleanup(runtime["scratch"]),
                "resume_replay": {
                    "exit_code": resume_code,
                    "seconds": resume_seconds,
                    "immutable_entry_count": len(immutable_before),
                    "all_immutable_commits_byte_exact": True,
                    "compute_invocations_before": replay_invocations_before,
                    "compute_invocations_after": len(entries_after_replay),
                    "no_compute_redispatched": True,
                    "scratch_clean_before": scratch_after_first["all_epoch_roots_removed"],
                    "scratch_clean_after": True,
                },
            }
        )
    except BaseException as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
        report.update(
            {
                "status": "failed",
                "runner_exit_code": first_code,
                "runner_seconds": first_seconds,
                "resume_exit_code": resume_code,
                "resume_seconds": resume_seconds,
                "errors": errors,
            }
        )
    finally:
        restore_environment(previous_environment)
        originals_after = regular_template_inventory(original_dir, ORIGINAL_TEMPLATE_COUNT)
        runner_hash_after = sha256(RUNNER)
        report["integrity"] = {
            "original_template_count": len(originals_after),
            "all_33_original_template_hashes_and_metadata_unchanged": originals_after
            == originals_before,
            "original_templates_before": originals_before,
            "original_templates_after": originals_after,
            "runner_sha256_before": runner_hash_before,
            "runner_sha256_after": runner_hash_after,
            "runner_unchanged_during_gate": runner_hash_before == runner_hash_after,
            "shim_sha256": sha256(SHIM),
        }
        if originals_after != originals_before:
            report["status"] = "failed"
            errors.append("original template inventory changed")
        if runner_hash_after != runner_hash_before:
            report["status"] = "failed"
            errors.append("production runner changed during gate")
        if errors:
            report["errors"] = errors
        report["finished_unix_seconds"] = time.time()
        report["wall_seconds"] = time.time() - started_unix
        atomic_json(artifact / "report.json", report)
    return 0 if report["status"] == "passed" else 3


def source_assignment(tree: ast.Module, name: str) -> int | None:
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(isinstance(target, ast.Name) and target.id == name for target in targets):
            value = node.value
            if isinstance(value, ast.Constant) and isinstance(value.value, int):
                return value.value
    return None


def assigns_runner_attribute(tree: ast.Module, name: str) -> bool:
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if (
                isinstance(target, ast.Attribute)
                and target.attr == name
                and isinstance(target.value, ast.Name)
                and target.value.id == "runner"
            ):
                return True
    return False


def launcher(artifact: Path, *, n_cfg: int) -> str:
    job = "62495"
    return (
        f"srun --jobid={job} --overlap --exact --nodes=1 --ntasks=1 "
        "--cpus-per-task=30 --gpus-per-task=1 --gpu-bind=closest --cpu-bind=cores "
        "--hint=nomultithread --kill-on-bad-exit=1 bash --noprofile --norc -c '"
        f"cd {REPOSITORY} && export SLURM_TMPDIR=/tmp PYTHONNOUSERSITE=1 && "
        f"exec ~/miniconda3/envs/dexonomy-gpu/bin/python "
        f"tools/accel_lab/real_local_nvme_epoch_gate.py run "
        f"--artifact-root {artifact} --n-cfg {n_cfg} --gpu 0 "
        "--init-workers 24 --eval-workers 24 --processes-per-grasp-gpu 24 "
        f"--dexrun {DEFAULT_REAL_DEXRUN} --scratch-base /tmp "
        f"--expected-slurm-job-id {job}'"
    )


def static_audit(args: argparse.Namespace) -> int:
    output = confined_output(Path(args.output))
    runner_source = RUNNER.read_text(encoding="utf-8")
    gate_source = Path(__file__).read_text(encoding="utf-8")
    shim_source = SHIM.read_text(encoding="utf-8")
    runner_tree = ast.parse(runner_source)
    gate_tree = ast.parse(gate_source)
    shim_tree = ast.parse(shim_source)
    originals = regular_template_inventory(DEFAULT_ORIGINAL_TEMPLATE_DIR, ORIGINAL_TEMPLATE_COUNT)
    require(DEFAULT_TEMPLATE in originals, "default source template is missing")
    require(source_assignment(runner_tree, "EXPECTED_TEMPLATE_COUNT") == 33, "runner template count differs")
    require(source_assignment(runner_tree, "TOTAL_EPOCHS") == 10, "runner epoch count differs")
    require("op.grasp.step=100" in runner_source, "runner does not freeze ADMM100")
    require("op.grasp.step" in runner_source and "protected" in runner_source, "step override guard missing")
    require(assigns_runner_attribute(gate_tree, "EXPECTED_TEMPLATE_COUNT"), "lab patch missing")
    require(not assigns_runner_attribute(gate_tree, "TOTAL_EPOCHS"), "lab gate patches TOTAL_EPOCHS")
    require("init_tmpl_dir" in shim_source and "os.execve" in shim_source, "fixture shim is incomplete")
    require(SHIM.is_file() and os.access(SHIM, os.X_OK), "fixture shim is not executable")
    compile(runner_tree, str(RUNNER), "exec")
    compile(gate_tree, str(Path(__file__)), "exec")
    compile(shim_tree, str(SHIM), "exec")

    prior_pack = read_json(PRIOR_LOCAL_PACK)
    prior_loop = read_json(PRIOR_STORAGE_LOOP)
    require(prior_pack.get("status") == "go_exact", "prior local-pack evidence failed")
    require(prior_pack.get("gates", {}).get("all_trial_content_identity_equal") is True, "prior pack is not exact")
    require(prior_loop.get("status") == "passed" and prior_loop.get("all_exact") is True, "prior storage loop failed")
    production_marker = read_json(PRODUCTION_SCALE_ROOT / ".epoch-pipeline.json")
    production_checkpoint = read_json(PRODUCTION_SCALE_ROOT / "epochs/epoch_00/checkpoint.json")
    scale = {
        "source": str(PRODUCTION_SCALE_ROOT),
        "actual_n_cfg": production_marker.get("n_cfg"),
        "epoch0_init_count": production_checkpoint.get("counts", {}).get("init"),
        "correction": (
            "341820 is from n_cfg=0 (all 5697 scene configs), not n_cfg=10; "
            "n_cfg=1 with one template is expected near 10 inputs and is reported factually"
        ),
    }
    report = {
        "schema_version": SCHEMA_VERSION,
        "kind": "dexonomy_real_local_nvme_epoch_gate_static_audit",
        "status": "passed",
        "generated_unix_seconds": time.time(),
        "source": {
            "gate": str(Path(__file__).resolve()),
            "gate_sha256": sha256(Path(__file__)),
            "shim": str(SHIM),
            "shim_sha256": sha256(SHIM),
            "runner": str(RUNNER),
            "runner_sha256": sha256(RUNNER),
            "python_ast_compile_passed": True,
        },
        "contract": {
            "production_runner_main_used": True,
            "only_runtime_constant_patch": {"EXPECTED_TEMPLATE_COUNT": [33, 1]},
            "total_epochs_not_patched": 10,
            "full_stage_chain": ["init", "exact_pack", "grasp_admm", "eval", "eligible", "catalog"],
            "default_n_cfg": 1,
            "gpu": "one visible H100",
            "admm_steps": 100,
            "early_stop_allowed": False,
            "template_feedback": "hybrid append-only catalog across all 10 epochs",
            "original_template_inventory_count": len(originals),
            "original_template_inventory_sha256": hashlib.sha256(
                json.dumps(originals, sort_keys=True).encode("utf-8")
            ).hexdigest(),
        },
        "post_run_gates": [
            "actual packed/grasp/eval/eligible/catalog counts for every epoch",
            "qp_call_count == grasp_count * 100 and terminated_count == 0",
            "scratch filesystem is ext4 and all 10 owned epoch roots are removed",
            "no persistent init_data tree or persistent init completion markers",
            "packed datasets contain exact bundles/manifests and no .npy small files",
            "all 33 original hashes/metadata and runner source hash unchanged",
            "completed --resume replay dispatches zero compute and changes zero immutable commits",
        ],
        "prior_storage_only_evidence": {
            "local_pack_report": str(PRIOR_LOCAL_PACK),
            "local_pack_report_sha256": sha256(PRIOR_LOCAL_PACK),
            "local_pack_speedup": prior_pack["summary"]["baseline_over_candidate_speedup"],
            "local_pack_raw_exact": True,
            "closed_loop_report": str(PRIOR_STORAGE_LOOP),
            "closed_loop_report_sha256": sha256(PRIOR_STORAGE_LOOP),
            "closed_loop_speedup": prior_loop["hot_comparison"]["candidate_speedup"],
            "closed_loop_all_exact": True,
            "scope": "storage-only evidence is linked, not rerun or misreported as whole-epoch speedup",
        },
        "real_scale_correction": scale,
        "duration_estimate": {
            "default_n_cfg1_ten_epochs": "approximately 35-75 minutes on one crane5 H100; startup-dominated",
            "representative_n_cfg104_ten_epochs": "approximately 1.5-4 hours; not launched automatically",
            "caveat": "template evolution and per-epoch process startup make these planning ranges, not gates",
        },
        "launchers": {
            "default_n_cfg1": launcher(DEFAULT_ARTIFACT, n_cfg=1),
            "representative_n_cfg104_new_artifact": launcher(
                DEFAULT_ARTIFACT.with_name("job62495_t26_ncfg104_e10_r1"), n_cfg=104
            ),
            "resume_default_after_interruption": launcher(DEFAULT_ARTIFACT, n_cfg=1).replace(
                "real_local_nvme_epoch_gate.py run ",
                "real_local_nvme_epoch_gate.py resume ",
            ),
        },
    }
    atomic_json(output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    static = subparsers.add_parser("static-audit", help="write a no-GPU static gate report")
    static.add_argument("--output", default=str(DEFAULT_STATIC_REPORT))
    for command in ("run", "resume"):
        child = subparsers.add_parser(command, help=f"{command} the real ten-epoch gate")
        child.add_argument("--artifact-root", default=str(DEFAULT_ARTIFACT))
        child.add_argument("--original-template-dir", default=str(DEFAULT_ORIGINAL_TEMPLATE_DIR))
        child.add_argument("--template", default=DEFAULT_TEMPLATE)
        child.add_argument("--n-cfg", type=int, default=1)
        child.add_argument("--gpu", type=int, default=0)
        child.add_argument("--init-workers", type=int, default=24)
        child.add_argument("--eval-workers", type=int, default=24)
        child.add_argument("--processes-per-grasp-gpu", type=int, default=24)
        child.add_argument("--mesh-cache-size", type=int, default=32)
        child.add_argument("--dexrun", default=str(DEFAULT_REAL_DEXRUN))
        child.add_argument("--scratch-base", default="/tmp")
        child.add_argument("--expected-slurm-job-id", default="62495")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "static-audit":
            return static_audit(args)
        return run_gate(args, resume=args.command == "resume")
    except (GateError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
