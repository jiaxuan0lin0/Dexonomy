#!/usr/bin/env python3
"""Production-shaped two-H100, p40/card, full-wave hot-steady gate.

This is an independent lab sidecar.  Unlike the earlier sharded dual-p40
screen, each H100 executes the complete frozen 330-record Sharpa wave using
the authority's same forty canonical 8/9-record chunks.  The two cards thus
execute 660 records in total.  Every one of the eighty persistent processes
runs its exact chunk once to fill process-local caches, waits at a parent
barrier, and then runs the identical chunk in the measured window.

The launcher mirrors production's isolation boundary: GPU 0 and GPU 1 have
different private MPS pipes, logs, control daemons and server processes.  A
worker selects its lane's private MPS namespace and its server-remapped logical
device 0 before its first CUDA import.  The server was itself started with the
lane's physical UUID, so device 0 resolves back to that exact physical H100.

Only an explicit ``run`` command inside a dedicated crane5 job-62495 child
step may touch CUDA.  Static commands cannot start Slurm, MPS or CUDA.  The
gate never edits production code, the original 33 templates, or either frozen
authority output tree.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import re
import resource
import statistics
import subprocess
import sys
import time
import traceback
from typing import Any, Iterable, Mapping, Sequence


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from tools.accel_lab import (  # noqa: E402
    grasp_worker_hot_steady_p40_dual_p20_aba_gate as authority_gate,
)


base = authority_gate.base
EXPECTED_JOB_ID = authority_gate.EXPECTED_JOB_ID
EXPECTED_NODE = authority_gate.EXPECTED_NODE
EXPECTED_CPUS = authority_gate.EXPECTED_CPUS
EXPECTED_MEMORY_TRES = authority_gate.EXPECTED_MEMORY_TRES
EXPECTED_GPU_UUIDS = authority_gate.EXPECTED_GPU_UUIDS
EXPECTED_INPUTS_PER_GPU = authority_gate.EXPECTED_INPUTS
EXPECTED_TOTAL_EXECUTIONS = 2 * EXPECTED_INPUTS_PER_GPU
EXPECTED_OUTPUTS_PER_GPU = authority_gate.EXPECTED_OUTPUTS
EXPECTED_TOTAL_OUTPUTS = 2 * EXPECTED_OUTPUTS_PER_GPU
EXPECTED_TEMPLATES = authority_gate.EXPECTED_TEMPLATES
ADMM_STEPS = authority_gate.ADMM_STEPS
EXPECTED_QP_CALLS_PER_GPU = EXPECTED_INPUTS_PER_GPU * ADMM_STEPS
EXPECTED_TOTAL_QP_CALLS = 2 * EXPECTED_QP_CALLS_PER_GPU
WORKERS_PER_GPU = 40
TOTAL_WORKERS = 80
CHUNKS_PER_GPU = 40
MESH_CACHE_SIZE = authority_gate.MESH_CACHE_SIZE
PRELOAD_MODULE = authority_gate.PRELOAD_MODULE
TIMED_ZERO_MISS_FIELDS = authority_gate.TIMED_ZERO_MISS_FIELDS
MINIMUM_SPEEDUP_VS_FASTER_AUTHORITY_A = 1.50
MAXIMUM_GPU_MEMORY_MIB = 75 * 1024
MAXIMUM_TOTAL_CPU_FRACTION_OF_60 = 0.90
MAXIMUM_LANE_CPU_FRACTION_OF_30 = 0.95
MAXIMUM_HOST_RSS_SUM_GIB = 450.0

AUTHORITY_ROOT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/"
    "grasp_worker_hot_steady_p40_dual_p20_aba/job62495_r1"
)
AUTHORITY_REPORT = AUTHORITY_ROOT / "report.json"
AUTHORITY_A1_ROOT = AUTHORITY_ROOT / "single_before/timed"
AUTHORITY_A2_ROOT = AUTHORITY_ROOT / "single_after/timed"
EXPECTED_AUTHORITY_REPORT_SHA256 = (
    "45a6191fcf9abb45640e4a136d1192373e03eda518a3ccf9a0c1127049d23304"
)
EXPECTED_AUTHORITY_A1_TREE_SHA256 = (
    "8805d6ac037b4d87bd4abbdabcf87c32a6075beb26e9676580d5b307dc7cd7b8"
)
EXPECTED_AUTHORITY_A2_TREE_SHA256 = EXPECTED_AUTHORITY_A1_TREE_SHA256
EXPECTED_CANONICAL_RECORD_ORDER_SHA256 = (
    "f31dbcb72038f62083311ceaf94d5fdf5f46d0ff26e6533bf9f73c3cbe3c8a28"
)
EXPECTED_CANONICAL_CHUNK_DIGESTS_SHA256 = (
    "4f0e9a3fc4076d2ab56a130a9f5c1f8fa1a127922ef9bb5a7248dd3fc18b6368"
)
EXPECTED_FROZEN_SOURCE_SHA256 = {
    "dexonomy/op/gen_grasp_admm.py": (
        "99455bfcb8a722a5b483b477f26c04b3380fe64067bf6ebc20bc2ec5db6b5972"
    ),
    "dexonomy/util/admm_mesh_query.py": (
        "0597ae0a3cba94512e3bc86f828cbcad7556c3f7627539636160404721b5dd95"
    ),
    "dexonomy/qp/qp_single.py": (
        "a9aebfa3caaa7938bbeb0bb725ef11428929020c0d47e7fec4dba15bb278c3d8"
    ),
    "dexonomy/qp/qp_batch2_exact.py": (
        "1f9f163703d27b1e8f94017ea39291ac0e6c10fa759c87baffa6f222bce49f58"
    ),
    "tools/accel_lab/grasp_worker_hot_steady_p40_dual_p20_aba_gate.py": (
        "b2404667919ee974c40967e30082102b9c495fea6beaf478578cddd25ed1fe67"
    ),
    "tools/accel_lab/grasp_worker_safe_preload.py": (
        "59551d800dda5662aaef0ce6070a8fad3b0d68c381206f57f97f6de22d10daca"
    ),
}

SAFE_OUTPUT_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/"
    "grasp_worker_hot_steady_dual_fullwave_p40"
)
RUNTIME_LAUNCHER = (
    REPOSITORY
    / "tools/accel_lab/run_grasp_worker_hot_steady_dual_fullwave_p40_gate.sh"
)
MPS_PIPE_ENV = ("DEXONOMY_MPS_PIPE_GPU0", "DEXONOMY_MPS_PIPE_GPU1")
MPS_LOG_ENV = ("DEXONOMY_MPS_LOG_GPU0", "DEXONOMY_MPS_LOG_GPU1")


class GateError(RuntimeError):
    """A frozen authority, allocation or scientific invariant failed."""


@dataclass(frozen=True)
class FullWaveTask:
    lane_id: int
    device_id: int
    chunk_ordinal: int
    scene_key: tuple[str, ...]
    refs: tuple[Any, ...]
    expected_paths: tuple[str, ...]
    warm_config: dict[str, Any]
    timed_config: dict[str, Any]
    sidecar_path: str
    release_timeout_seconds: float


_WORKER_LANE_ID: int | None = None
_WORKER_EXPECTED_UUID: str | None = None
_WORKER_INIT_ERROR: str | None = None
_WORKER_WARM_READY_QUEUE: Any = None
_WORKER_TIMED_RELEASE_EVENT: Any = None
_WORKER_TIMED_DONE_QUEUE: Any = None


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    return authority_gate._sha256_file(path)


def _path_order_sha256(paths: Iterable[str]) -> str:
    return authority_gate._path_order_sha256(paths)


def _npy_tree_sha256(root: Path) -> tuple[str, int]:
    entries: dict[str, dict[str, Any]] = {}
    if not root.is_dir() or root.is_symlink():
        raise GateError(f"authority tree is absent or unsafe: {root}")
    for path in sorted(root.rglob("*.npy")):
        if path.is_symlink() or not path.is_file():
            raise GateError(f"authority output is not a regular NPY: {path}")
        entries[path.relative_to(root).as_posix()] = {
            "bytes": int(path.stat().st_size),
            "sha256": _sha256_file(path),
        }
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return _sha256_bytes(payload), len(entries)


def validate_fresh_lab_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    allowed = SAFE_OUTPUT_PARENT.resolve()
    if resolved == allowed or allowed not in resolved.parents:
        raise GateError(f"artifact root must be a fresh child of {allowed}")
    if resolved.exists() or resolved.is_symlink():
        raise GateError(f"refusing to reuse artifact root: {resolved}")
    return resolved


def frozen_source_gate() -> dict[str, Any]:
    observed = {
        relative: _sha256_file(REPOSITORY / relative)
        for relative in EXPECTED_FROZEN_SOURCE_SHA256
    }
    checks = {
        relative: observed[relative] == expected
        for relative, expected in EXPECTED_FROZEN_SOURCE_SHA256.items()
    }
    if not all(checks.values()):
        changed = [name for name, passed in checks.items() if not passed]
        raise GateError(f"frozen authority/production source changed: {changed}")
    return {
        "expected": dict(EXPECTED_FROZEN_SOURCE_SHA256),
        "observed": observed,
        "checks": checks,
        "passed": True,
    }


def authority_report_gate() -> dict[str, Any]:
    if not AUTHORITY_REPORT.is_file() or AUTHORITY_REPORT.is_symlink():
        raise GateError(f"authority report is absent or unsafe: {AUTHORITY_REPORT}")
    report_sha = _sha256_file(AUTHORITY_REPORT)
    if report_sha != EXPECTED_AUTHORITY_REPORT_SHA256:
        raise GateError("completed p40 authority report SHA changed")
    report = json.loads(AUTHORITY_REPORT.read_text(encoding="utf-8"))
    if report.get("passed") is not True:
        raise GateError("completed p40 authority did not pass")
    source = frozen_source_gate()
    report_sources = report.get("static_gate", {}).get("source_hashes", {})
    for relative, expected in EXPECTED_FROZEN_SOURCE_SHA256.items():
        if relative in report_sources and report_sources[relative] != expected:
            raise GateError(f"authority report source lock differs for {relative}")
    a1_tree, a1_count = _npy_tree_sha256(AUTHORITY_A1_ROOT)
    a2_tree, a2_count = _npy_tree_sha256(AUTHORITY_A2_ROOT)
    if (a1_tree, a2_tree) != (
        EXPECTED_AUTHORITY_A1_TREE_SHA256,
        EXPECTED_AUTHORITY_A2_TREE_SHA256,
    ):
        raise GateError("authority A1/A2 raw-byte tree changed")
    if (a1_count, a2_count) != (
        EXPECTED_OUTPUTS_PER_GPU,
        EXPECTED_OUTPUTS_PER_GPU,
    ):
        raise GateError("authority A1/A2 must each contain 101 NPY outputs")
    if not report.get("scientific_output_comparisons", {}).get(
        "single_before_timed_vs_single_after_timed", {}
    ).get("exact"):
        raise GateError("authority A1/A2 are not recursively raw exact")
    plan = report.get("static_gate", {}).get("chunk_plan", {})
    if plan.get("canonical_record_order_sha256") != (
        EXPECTED_CANONICAL_RECORD_ORDER_SHA256
    ) or plan.get("canonical_chunk_digests_sha256") != (
        EXPECTED_CANONICAL_CHUNK_DIGESTS_SHA256
    ):
        raise GateError("authority canonical 40-chunk plan changed")
    a1_wall = float(report["modes"]["single_before"]["timed_wall_seconds"])
    a2_wall = float(report["modes"]["single_after"]["timed_wall_seconds"])
    a_drift = abs(a1_wall - a2_wall) / min(a1_wall, a2_wall)
    if a_drift > 0.10:
        raise GateError(f"authority A drift exceeds 10%: {a_drift}")
    return {
        "passed": True,
        "report": str(AUTHORITY_REPORT),
        "report_sha256": report_sha,
        "a1_tree_sha256": a1_tree,
        "a2_tree_sha256": a2_tree,
        "a1_npy_count": a1_count,
        "a2_npy_count": a2_count,
        "a1_wall_seconds": a1_wall,
        "a2_wall_seconds": a2_wall,
        "a_drift_fraction": a_drift,
        "faster_a_wall_seconds": min(a1_wall, a2_wall),
        "frozen_sources": source,
    }


def canonical_chunks(inventory: base.SceneInventory | None = None):
    inventory = inventory or base.load_real_inventory()
    chunks = authority_gate._canonical_chunks(inventory)
    if len(chunks) != CHUNKS_PER_GPU:
        raise GateError("authority did not yield forty canonical chunks")
    if Counter(map(len, chunks)) != Counter({9: 10, 8: 30}):
        raise GateError("authority chunks are not 10x9 + 30x8 records")
    return chunks


def chunk_plan_report(
    inventory: base.SceneInventory | None = None,
) -> dict[str, Any]:
    inventory = inventory or base.load_real_inventory()
    chunks = canonical_chunks(inventory)
    chunk_digests = [
        _path_order_sha256(ref.logical_path for ref in chunk) for chunk in chunks
    ]
    record_order = _path_order_sha256(ref.logical_path for ref in inventory.refs)
    digest_of_digests = _sha256_bytes(
        json.dumps(chunk_digests, separators=(",", ":")).encode()
    )
    lanes = []
    for lane_id in (0, 1):
        paths = tuple(ref.logical_path for chunk in chunks for ref in chunk)
        lanes.append(
            {
                "lane_id": lane_id,
                "physical_gpu_uuid": EXPECTED_GPU_UUIDS[lane_id],
                "workers": WORKERS_PER_GPU,
                "chunk_ordinals": list(range(CHUNKS_PER_GPU)),
                "records": len(paths),
                "record_order_sha256": _path_order_sha256(paths),
                "canonical_chunk_digests_sha256": digest_of_digests,
                "nc_mix": {
                    str(nc): count
                    for nc, count in sorted(
                        Counter(inventory.nc_by_path[path] for path in paths).items()
                    )
                },
            }
        )
    checks = {
        "frozen_scope_330_records_33_templates": (
            len(inventory.refs) == EXPECTED_INPUTS_PER_GPU
            and len(inventory.template_names) == EXPECTED_TEMPLATES
        ),
        "authority_record_order_exact": (
            record_order == EXPECTED_CANONICAL_RECORD_ORDER_SHA256
        ),
        "authority_chunk_boundaries_exact": (
            digest_of_digests == EXPECTED_CANONICAL_CHUNK_DIGESTS_SHA256
        ),
        "both_lanes_repeat_all_40_chunks": all(
            lane["chunk_ordinals"] == list(range(CHUNKS_PER_GPU))
            for lane in lanes
        ),
        "both_lanes_execute_330_records": [lane["records"] for lane in lanes]
        == [EXPECTED_INPUTS_PER_GPU, EXPECTED_INPUTS_PER_GPU],
        "total_scientific_executions_660": sum(lane["records"] for lane in lanes)
        == EXPECTED_TOTAL_EXECUTIONS,
    }
    return {
        "canonical_record_order_sha256": record_order,
        "canonical_chunk_digests_sha256": digest_of_digests,
        "chunk_size_histogram": {
            str(size): count
            for size, count in sorted(Counter(map(len, chunks)).items())
        },
        "lanes": lanes,
        "checks": checks,
        "passed": all(checks.values()),
    }


def static_report() -> dict[str, Any]:
    authority = authority_report_gate()
    plan = chunk_plan_report()
    return {
        "schema": "dexonomy-real330x2-hot-steady-dual-fullwave-p40-static-v1",
        "authorized_now": False,
        "authority": authority,
        "chunk_plan": plan,
        "allocation": {
            "job_id": EXPECTED_JOB_ID,
            "node": EXPECTED_NODE,
            "gpu_uuids": list(EXPECTED_GPU_UUIDS),
            "gpus": 2,
            "cpus": EXPECTED_CPUS,
            "memory": EXPECTED_MEMORY_TRES,
        },
        "candidate": {
            "workers": TOTAL_WORKERS,
            "workers_per_gpu": WORKERS_PER_GPU,
            "records_per_gpu": EXPECTED_INPUTS_PER_GPU,
            "total_record_executions": EXPECTED_TOTAL_EXECUTIONS,
            "canonical_chunks_per_gpu": CHUNKS_PER_GPU,
            "admm_steps": ADMM_STEPS,
            "early_stopping": False,
            "separate_output_roots_per_gpu_and_phase": True,
            "same_pid_warm_barrier_timed": True,
            "separate_private_mps_daemon_per_gpu": True,
            "minimum_speedup_vs_faster_authority_a": (
                MINIMUM_SPEEDUP_VS_FASTER_AUTHORITY_A
            ),
            "maximum_gpu_memory_mib_each": MAXIMUM_GPU_MEMORY_MIB,
            "maximum_total_cpu_fraction_of_60": MAXIMUM_TOTAL_CPU_FRACTION_OF_60,
            "maximum_lane_cpu_fraction_of_30": MAXIMUM_LANE_CPU_FRACTION_OF_30,
            "recursive_raw_exact_vs_both_authority_a_runs": True,
        },
        "resource_projection": {
            "historical_single_p40_peak_mib_per_card": 53421.3125,
            "projected_host_worker_rss_gib": 80 * 1.60,
            "allocated_host_memory_gib": 500,
        },
        "launcher": str(RUNTIME_LAUNCHER),
        "passed": bool(authority["passed"] and plan["passed"]),
    }


def _split_csv(value: str | None) -> tuple[str, ...]:
    return tuple(part.strip() for part in (value or "").split(",") if part.strip())


def _runtime_environment_gate() -> dict[str, Any]:
    job_id = os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOBID")
    step_id = os.environ.get("SLURM_STEP_ID")
    if str(job_id) != EXPECTED_JOB_ID:
        raise GateError(f"Slurm job mismatch: {job_id!r}")
    if not step_id or step_id in {"batch", "extern"}:
        raise GateError("a dedicated Slurm child step is required")
    allocated = tuple(sorted(os.sched_getaffinity(0)))
    if len(allocated) != EXPECTED_CPUS:
        raise GateError(f"expected 60 allocated CPUs, got {len(allocated)}")
    if int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) != EXPECTED_CPUS:
        raise GateError("SLURM_CPUS_PER_TASK must be exactly 60")
    if len(_split_csv(os.environ.get("SLURM_STEP_GPUS"))) != 2:
        raise GateError("Slurm child step must expose exactly two GPUs")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1":
        raise GateError("controller must start with CUDA_VISIBLE_DEVICES=0,1")
    if os.environ.get("GPU_DEVICE_ORDINAL") != "0,1":
        raise GateError("controller must start with GPU_DEVICE_ORDINAL=0,1")
    if os.environ.get("CUDA_MPS_PIPE_DIRECTORY") is not None or os.environ.get(
        "CUDA_MPS_LOG_DIRECTORY"
    ) is not None:
        raise GateError("controller must not inherit a shared MPS namespace")
    bad_threads = {
        name: os.environ.get(name)
        for name in authority_gate.THREAD_ENVIRONMENT
        if os.environ.get(name) != "1"
    }
    if bad_threads or os.environ.get("PYTHONNOUSERSITE") != "1":
        raise GateError(f"thread/user-site environment is unsafe: {bad_threads}")
    mps_pipes = tuple(Path(os.environ.get(name, "")) for name in MPS_PIPE_ENV)
    mps_logs = tuple(Path(os.environ.get(name, "")) for name in MPS_LOG_ENV)
    for lane_id, (pipe, log) in enumerate(zip(mps_pipes, mps_logs)):
        marker = f"dexonomy-mps-dual-fullwave-lab-{EXPECTED_JOB_ID}.gpu{lane_id}."
        if not pipe.is_absolute() or not pipe.is_dir() or marker not in str(pipe.parent):
            raise GateError(f"lane {lane_id} has invalid private MPS pipe: {pipe}")
        if not log.is_absolute() or not log.is_dir() or log.parent != pipe.parent:
            raise GateError(f"lane {lane_id} has invalid private MPS log: {log}")
    if mps_pipes[0] == mps_pipes[1] or mps_logs[0] == mps_logs[1]:
        raise GateError("the two GPU lanes share an MPS namespace")
    step_name = f"{EXPECTED_JOB_ID}.{step_id}"
    completed = subprocess.run(
        ["scontrol", "show", "step", "-o", step_name],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    if completed.returncode:
        raise GateError(f"cannot audit Slurm step: {completed.stderr.strip()}")
    scontrol = completed.stdout.strip()
    if not re.search(r"(?:^|\s)NodeList=crane5(?:\s|$)", scontrol):
        raise GateError(f"gate is crane5-only: {scontrol}")
    if not re.search(r"(?:^|\s)State=RUNNING(?:\s|$)", scontrol):
        raise GateError(f"Slurm child step is not RUNNING: {scontrol}")
    tres_match = re.search(r"(?:^|\s)TRES=([^\s]+)", scontrol)
    tres = () if tres_match is None else tuple(tres_match.group(1).split(","))
    required = {"cpu=60", "mem=500G", "gres/gpu=2"}
    if not required.issubset(set(tres)):
        raise GateError(f"child StepTRES is not exact enough: {tres}")
    return {
        "job_id": str(job_id),
        "step_id": str(step_id),
        "step_name": step_name,
        "node": EXPECTED_NODE,
        "allocated_cpu_ids": list(allocated),
        "expected_gpu_uuids": list(EXPECTED_GPU_UUIDS),
        "controller_cuda_visible_devices": "0,1",
        "controller_has_no_shared_mps_namespace": True,
        "mps_pipes": [str(path) for path in mps_pipes],
        "mps_logs": [str(path) for path in mps_logs],
        "scontrol": scontrol,
    }


def _parse_pid_lines(stdout: str) -> tuple[int, ...]:
    values = []
    for line in stdout.splitlines():
        stripped = line.strip()
        if re.fullmatch(r"[0-9]+", stripped):
            values.append(int(stripped))
    return tuple(values)


def _mps_control(
    pipe: Path, physical_uuid: str, command: str
) -> tuple[tuple[int, ...], dict[str, Any]]:
    env = dict(os.environ)
    env["CUDA_MPS_PIPE_DIRECTORY"] = str(pipe)
    env.pop("CUDA_MPS_LOG_DIRECTORY", None)
    env["CUDA_VISIBLE_DEVICES"] = str(physical_uuid)
    env["GPU_DEVICE_ORDINAL"] = str(physical_uuid)
    completed = subprocess.run(
        ["nvidia-cuda-mps-control"],
        input=command + "\n",
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
        env=env,
    )
    pids = _parse_pid_lines(completed.stdout)
    audit = {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "parsed_pids": list(pids),
    }
    if completed.returncode:
        raise GateError(f"MPS control failed for {pipe}: {audit}")
    return pids, audit


def _mps_log_client_attestation(
    pipe: Path, expected_clients: set[int]
) -> dict[str, Any]:
    """Prove client ownership when this driver's live query emits no PIDs.

    crane5 accepts ``get_client_list`` but returns an empty stdout.  Every
    fresh private controller instead records the accepted client PID in its
    control log, and its matching server records one worker creation for each
    client.  The Python workers are still held at the startup barrier here, so
    all expected process IDs must also remain live.
    """

    log_root = pipe.parent / "log"
    control_log = log_root / "control.log"
    server_log = log_root / "server.log"
    if not control_log.is_file() or not server_log.is_file():
        raise GateError(f"MPS logs are incomplete for {pipe}")
    control_text = control_log.read_text(errors="replace")
    server_text = server_log.read_text(errors="replace")
    accepted = tuple(
        int(value)
        for value in re.findall(
            r"\bNEW CLIENT ([0-9]+) from user [0-9]+:", control_text
        )
    )
    worker_created_count = len(re.findall(r"\bWorker created\b", server_text))
    checks = {
        "forty_distinct_expected_control_log_clients": len(accepted)
        == WORKERS_PER_GPU
        and len(set(accepted)) == WORKERS_PER_GPU
        and set(accepted) == expected_clients,
        "forty_server_workers_created": worker_created_count == WORKERS_PER_GPU,
        "all_expected_client_processes_live": all(
            Path(f"/proc/{pid}").is_dir() for pid in expected_clients
        ),
    }
    return {
        "control_log": str(control_log),
        "server_log": str(server_log),
        "accepted_client_pids": list(accepted),
        "expected_client_pids": sorted(expected_clients),
        "server_worker_created_count": worker_created_count,
        "checks": checks,
        "passed": all(checks.values()),
    }


def _mps_server_attestation(
    mps_pipes: Sequence[Path], startup: Mapping[str, Any]
) -> dict[str, Any]:
    lanes = []
    all_servers = []
    for lane_id, pipe in enumerate(mps_pipes):
        physical_uuid = EXPECTED_GPU_UUIDS[lane_id]
        servers, server_audit = _mps_control(
            pipe, physical_uuid, "get_server_list"
        )
        if len(servers) != 1:
            raise GateError(f"lane {lane_id} does not own exactly one MPS server")
        server_pid = servers[0]
        clients, client_audit = _mps_control(
            pipe, physical_uuid, f"get_client_list {server_pid}"
        )
        expected_clients = {
            int(pid) for pid in startup["lanes"][lane_id]["worker_pids"]
        }
        log_client_audit = _mps_log_client_attestation(pipe, expected_clients)
        cmdline_path = Path(f"/proc/{server_pid}/cmdline")
        cmdline = (
            cmdline_path.read_bytes().replace(b"\0", b" ").decode(errors="replace")
            if cmdline_path.is_file()
            else ""
        )
        checks = {
            "one_server": len(servers) == 1,
            "server_is_nvidia_mps": "nvidia-cuda-mps-server" in cmdline,
            "fresh_logs_prove_forty_expected_live_clients": log_client_audit[
                "passed"
            ],
        }
        lanes.append(
            {
                "lane_id": lane_id,
                "pipe": str(pipe),
                "server_pid": server_pid,
                "server_cmdline": cmdline,
                "client_pids": list(clients),
                "expected_client_pids": sorted(expected_clients),
                "server_control": server_audit,
                "client_control": client_audit,
                "log_client_attestation": log_client_audit,
                "checks": checks,
                "passed": all(checks.values()),
            }
        )
        all_servers.append(server_pid)
    distinct = len(set(all_servers)) == 2
    report = {
        "server_pids": all_servers,
        "two_distinct_servers": distinct,
        "lanes": lanes,
        "passed": distinct and all(lane["passed"] for lane in lanes),
    }
    if not report["passed"]:
        raise GateError(f"per-GPU MPS attestation failed: {report}")
    return report


def _worker_initializer(
    startup_ready_queue,
    startup_release_event,
    warm_ready_queue,
    timed_release_event,
    timed_done_queue,
    lane_id: int,
    expected_uuid: str,
    mps_pipe: str,
    mps_log: str,
    controller_namespace: Mapping[str, str | None],
    cpu_ids: Sequence[int],
    timeout_seconds: float,
) -> None:
    """Select one private lane before CUDA init, then attest device 0."""

    global _WORKER_LANE_ID, _WORKER_EXPECTED_UUID, _WORKER_INIT_ERROR
    global _WORKER_WARM_READY_QUEUE, _WORKER_TIMED_RELEASE_EVENT
    global _WORKER_TIMED_DONE_QUEUE
    pid = os.getpid()
    started = time.perf_counter()
    report: dict[str, Any] = {"pid": pid, "lane_id": int(lane_id)}
    try:
        cpu_ids = tuple(sorted(int(cpu) for cpu in cpu_ids))
        if len(cpu_ids) != 30:
            raise GateError("each full-wave GPU lane must own exactly 30 CPUs")
        os.sched_setaffinity(0, set(cpu_ids))
        if tuple(sorted(os.sched_getaffinity(0))) != cpu_ids:
            raise GateError("worker CPU affinity did not stick")
        if base._namespace_snapshot() != dict(controller_namespace):
            raise GateError("worker did not inherit the CUDA-clean controller namespace")
        preload = sys.modules.get(PRELOAD_MODULE)
        if preload is None:
            raise GateError("CUDA-clean forkserver preload attestation is absent")
        attestation = dict(preload.ATTESTATION)
        if int(attestation.get("server_pid", -1)) == pid:
            raise GateError("worker PID equals the Python forkserver PID")
        if attestation.get("thread_count") != 1:
            raise GateError("Python forkserver was not single-threaded")
        if any(
            attestation.get(name) is not False
            for name in ("torch_cuda_initialized", "warp_imported", "dexonomy_imported")
        ):
            raise GateError("Python forkserver was not CUDA/Warp/Dexonomy clean")
        if attestation.get("namespace_environment") != dict(controller_namespace):
            raise GateError("Python forkserver namespace differs from controller")

        # These assignments deliberately precede every CUDA/Dexonomy import.
        # The lane's MPS daemon was started on expected_uuid and remaps its
        # one physical device to client logical device 0, exactly as the v4
        # production wrapper does.
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        os.environ["GPU_DEVICE_ORDINAL"] = "0"
        os.environ["CUDA_MPS_PIPE_DIRECTORY"] = str(mps_pipe)
        os.environ["CUDA_MPS_LOG_DIRECTORY"] = str(mps_log)
        import torch

        if torch.cuda.is_initialized():
            raise GateError("worker inherited initialized Torch CUDA")
        from dexonomy.op import gen_grasp_admm as grasp

        grasp.init_worker(0, True)
        if torch.cuda.device_count() != 1 or torch.cuda.current_device() != 0:
            raise GateError("private per-GPU MPS client must expose only device 0")
        props = torch.cuda.get_device_properties(0)
        if authority_gate._normal_uuid(props.uuid) != authority_gate._normal_uuid(
            expected_uuid
        ):
            raise GateError(f"worker UUID mismatch: {props.uuid} != {expected_uuid}")
        if grasp._ISOLATED_WORKER_GPU_ID != 0:
            raise GateError("production isolated worker did not retain device 0")
        runtime = grasp.mesh_query_runtime()
        if grasp._MUJOCO_MODEL_CACHE or runtime.cache or runtime.counts or runtime.timings:
            raise GateError("new worker scientific caches were not empty")
        usage = resource.getrusage(resource.RUSAGE_SELF)
        lane_namespace = base._namespace_snapshot()
        report.update(
            {
                "passed": True,
                "ready_seconds": time.perf_counter() - started,
                "logical_device": 0,
                "device_count": 1,
                "gpu_name": props.name,
                "gpu_uuid": str(props.uuid),
                "cpu_affinity": list(cpu_ids),
                "lane_namespace": lane_namespace,
                "forkserver_attestation": attestation,
                "maximum_rss_kib": int(usage.ru_maxrss),
                "source_hashes": frozen_source_gate()["observed"],
            }
        )
        _WORKER_LANE_ID = int(lane_id)
        _WORKER_EXPECTED_UUID = str(expected_uuid)
        _WORKER_INIT_ERROR = None
        _WORKER_WARM_READY_QUEUE = warm_ready_queue
        _WORKER_TIMED_RELEASE_EVENT = timed_release_event
        _WORKER_TIMED_DONE_QUEUE = timed_done_queue
    except BaseException as error:
        _WORKER_LANE_ID = None
        _WORKER_EXPECTED_UUID = None
        _WORKER_INIT_ERROR = f"{type(error).__name__}: {error}"
        report.update(
            {
                "passed": False,
                "ready_seconds": time.perf_counter() - started,
                "error": _WORKER_INIT_ERROR,
                "traceback": traceback.format_exc(),
            }
        )
    startup_ready_queue.put(report)
    if not startup_release_event.wait(timeout=float(timeout_seconds)):
        _WORKER_INIT_ERROR = "parent did not release startup barrier"


class _FullWavePoolGroup:
    """Own two p40 pools while retaining separate GPU/MPS/CPU namespaces."""

    def __init__(
        self,
        *,
        context: Any,
        expected_uuids: Sequence[str],
        mps_pipes: Sequence[Path],
        mps_logs: Sequence[Path],
        cpu_sets: Sequence[Sequence[int]],
        controller_namespace: Mapping[str, str | None],
        startup_root: Path,
        timeout_seconds: float,
    ) -> None:
        self.context = context
        self.expected_uuids = tuple(expected_uuids)
        self.mps_pipes = tuple(Path(path) for path in mps_pipes)
        self.mps_logs = tuple(Path(path) for path in mps_logs)
        self.cpu_sets = tuple(tuple(map(int, lane)) for lane in cpu_sets)
        self.controller_namespace = dict(controller_namespace)
        self.startup_root = startup_root
        self.timeout_seconds = float(timeout_seconds)
        self.warm_ready_queue = context.Queue()
        self.timed_done_queue = context.Queue()
        self.timed_release_event = context.Event()
        self.pools: list[Any] = []
        self._startup_events: list[Any] = []
        self.startup_report: dict[str, Any] | None = None
        self.mps_report: dict[str, Any] | None = None
        self._ipc_closed = False
        if len(self.cpu_sets) != 2 or any(len(lane) != 30 for lane in self.cpu_sets):
            raise GateError("full-wave p40 needs two 30-CPU lanes")
        if set(self.cpu_sets[0]).intersection(self.cpu_sets[1]):
            raise GateError("full-wave CPU lanes overlap")
        if len(set(self.mps_pipes)) != 2:
            raise GateError("full-wave GPU lanes share an MPS pipe")
        self._build()

    def _build(self) -> None:
        startup_queues = []
        lane_rows = []
        constructors = []
        started = time.perf_counter()
        try:
            for lane_id in (0, 1):
                ready_queue = self.context.Queue()
                release_event = self.context.Event()
                lane_started = time.perf_counter()
                pool = self.context.Pool(
                    processes=WORKERS_PER_GPU,
                    initializer=_worker_initializer,
                    initargs=(
                        ready_queue,
                        release_event,
                        self.warm_ready_queue,
                        self.timed_release_event,
                        self.timed_done_queue,
                        lane_id,
                        self.expected_uuids[lane_id],
                        str(self.mps_pipes[lane_id]),
                        str(self.mps_logs[lane_id]),
                        self.controller_namespace,
                        self.cpu_sets[lane_id],
                        self.timeout_seconds,
                    ),
                )
                constructors.append(time.perf_counter() - lane_started)
                startup_queues.append(ready_queue)
                self._startup_events.append(release_event)
                self.pools.append(pool)
            for ready_queue in startup_queues:
                records = []
                for _ in range(WORKERS_PER_GPU):
                    try:
                        records.append(ready_queue.get(timeout=self.timeout_seconds))
                    except queue.Empty as error:
                        raise TimeoutError(
                            f"only {len(records)}/40 lane workers became ready"
                        ) from error
                lane_rows.append(records)
            all_rows = [row for lane in lane_rows for row in lane]
            all_pids = {int(row["pid"]) for row in all_rows}
            python_servers = {
                int(row["forkserver_attestation"]["server_pid"])
                for row in all_rows
                if isinstance(row.get("forkserver_attestation"), Mapping)
            }
            lanes = []
            for lane_id, rows in enumerate(lane_rows):
                pids = sorted(int(row["pid"]) for row in rows)
                checks = {
                    "forty_unique_workers": len(rows) == WORKERS_PER_GPU
                    and len(set(pids)) == WORKERS_PER_GPU,
                    "all_workers_passed": all(row.get("passed") is True for row in rows),
                    "one_device_exact_uuid": all(
                        row.get("logical_device") == 0
                        and row.get("device_count") == 1
                        and authority_gate._normal_uuid(row.get("gpu_uuid"))
                        == authority_gate._normal_uuid(self.expected_uuids[lane_id])
                        for row in rows
                    ),
                    "private_mps_namespace_exact": all(
                        row.get("lane_namespace", {}).get("CUDA_MPS_PIPE_DIRECTORY")
                        == str(self.mps_pipes[lane_id])
                        and row.get("lane_namespace", {}).get("CUDA_MPS_LOG_DIRECTORY")
                        == str(self.mps_logs[lane_id])
                        and row.get("lane_namespace", {}).get("CUDA_VISIBLE_DEVICES")
                        == "0"
                        for row in rows
                    ),
                    "cpu_affinity_exact": all(
                        row.get("cpu_affinity") == sorted(self.cpu_sets[lane_id])
                        for row in rows
                    ),
                }
                lanes.append(
                    {
                        "lane_id": lane_id,
                        "worker_pids": pids,
                        "constructor_seconds": constructors[lane_id],
                        "checks": checks,
                        "passed": all(checks.values()),
                        "records": sorted(rows, key=lambda row: int(row["pid"])),
                    }
                )
            checks = {
                "eighty_unique_workers": len(all_rows) == TOTAL_WORKERS
                and len(all_pids) == TOTAL_WORKERS,
                "both_lanes_passed": all(lane["passed"] for lane in lanes),
                "one_cuda_clean_python_forkserver": len(python_servers) == 1
                and not python_servers.intersection(all_pids),
                "one_frozen_source_set": len(
                    {json.dumps(row.get("source_hashes"), sort_keys=True) for row in all_rows}
                )
                == 1,
            }
            self.startup_report = {
                "workers": TOTAL_WORKERS,
                "workers_per_gpu": WORKERS_PER_GPU,
                "all_ready_seconds": time.perf_counter() - started,
                "worker_pids": sorted(all_pids),
                "python_forkserver_pids": sorted(python_servers),
                "lanes": lanes,
                "checks": checks,
                "passed": all(checks.values()),
            }
            self.startup_root.mkdir(parents=True, exist_ok=False)
            for lane in lanes:
                lane_root = self.startup_root / f"gpu{lane['lane_id']}"
                lane_root.mkdir()
                for row in lane["records"]:
                    base._write_json_fresh(lane_root / f"worker-{row['pid']}.json", row)
            if not self.startup_report["passed"]:
                raise GateError(f"full-wave worker startup failed: {checks}")
        except BaseException:
            self.terminate()
            raise
        finally:
            for ready_queue in startup_queues:
                ready_queue.close()
                ready_queue.join_thread()

    def attest_mps_and_release(self) -> dict[str, Any]:
        if self.mps_report is not None:
            raise GateError("MPS startup barrier was already released")
        self.mps_report = _mps_server_attestation(self.mps_pipes, self.startup_report)
        self.startup_report["mps"] = self.mps_report
        self.startup_report["passed"] = bool(
            self.startup_report["passed"] and self.mps_report["passed"]
        )
        base._write_json_fresh(self.startup_root / "summary.json", self.startup_report)
        for event in self._startup_events:
            event.set()
        return self.mps_report

    def dispatch(self, tasks_by_lane: Sequence[Sequence[FullWaveTask]]):
        if self.mps_report is None or not self.mps_report["passed"]:
            raise GateError("tasks cannot dispatch before two-server MPS attestation")
        if len(tasks_by_lane) != 2 or any(
            len(tasks) != WORKERS_PER_GPU for tasks in tasks_by_lane
        ):
            raise GateError("each GPU must dispatch exactly forty full-wave tasks")
        return [
            pool.map_async(_hot_worker, tasks, chunksize=1)
            for pool, tasks in zip(self.pools, tasks_by_lane)
        ]

    def _wait_rows(self, ipc_queue: Any, phase: str) -> list[dict[str, Any]]:
        rows = []
        for _ in range(TOTAL_WORKERS):
            try:
                rows.append(ipc_queue.get(timeout=self.timeout_seconds))
            except queue.Empty as error:
                raise TimeoutError(
                    f"only {len(rows)}/80 workers reached {phase} barrier"
                ) from error
        expected_keys = {
            (lane_id, ordinal)
            for lane_id in (0, 1)
            for ordinal in range(CHUNKS_PER_GPU)
        }
        checks = {
            "eighty_rows": len(rows) == TOTAL_WORKERS,
            "same_eighty_pids": {int(row["pid"]) for row in rows}
            == set(self.startup_report["worker_pids"]),
            "both_complete_chunk_sets": {
                (int(row["lane_id"]), int(row["chunk_ordinal"])) for row in rows
            }
            == expected_keys,
        }
        if phase == "warm":
            checks["all_warm_passed"] = all(row.get("passed") is True for row in rows)
        if not all(checks.values()):
            raise GateError(f"{phase} endpoint identity failed: {checks}")
        return sorted(rows, key=lambda row: (row["lane_id"], row["chunk_ordinal"]))

    def wait_warm(self) -> list[dict[str, Any]]:
        return self._wait_rows(self.warm_ready_queue, "warm")

    def wait_timed_done(self) -> list[dict[str, Any]]:
        return self._wait_rows(self.timed_done_queue, "timed")

    def _close_ipc(self) -> None:
        if self._ipc_closed:
            return
        self._ipc_closed = True
        for ipc_queue in (self.warm_ready_queue, self.timed_done_queue):
            try:
                ipc_queue.close()
                ipc_queue.join_thread()
            except BaseException:
                pass

    def close(self) -> None:
        for pool in self.pools:
            pool.close()
        for pool in self.pools:
            pool.join()
        self._close_ipc()

    def terminate(self) -> None:
        self.timed_release_event.set()
        for event in self._startup_events:
            event.set()
        for pool in self.pools:
            try:
                pool.terminate()
            except BaseException:
                pass
        for pool in self.pools:
            try:
                pool.join()
            except BaseException:
                pass
        self._close_ipc()


def _hot_worker(task: FullWaveTask) -> dict[str, Any]:
    """Warm and time one canonical chunk in one persistent process."""

    from dexonomy.op import gen_grasp_admm as grasp
    import torch

    pid = os.getpid()
    warm_row: dict[str, Any] = {
        "pid": pid,
        "lane_id": task.lane_id,
        "device_id": task.device_id,
        "chunk_ordinal": task.chunk_ordinal,
        "passed": False,
    }
    final = dict(warm_row)
    warm_delta: dict[str, Any] = {}
    warm_error = None
    try:
        if _WORKER_INIT_ERROR is not None or _WORKER_LANE_ID != task.lane_id:
            raise GateError(
                f"worker initialization mismatch: {_WORKER_INIT_ERROR or _WORKER_LANE_ID}"
            )
        if task.device_id != 0 or grasp._ISOLATED_WORKER_GPU_ID != 0:
            raise GateError("private lane must execute production device 0")
        actual_uuid = str(torch.cuda.get_device_properties(0).uuid)
        if authority_gate._normal_uuid(actual_uuid) != authority_gate._normal_uuid(
            _WORKER_EXPECTED_UUID
        ):
            raise GateError("worker physical GPU UUID changed")
        if len(task.refs) not in (8, 9):
            raise GateError("worker did not receive one authority 8/9-record chunk")

        def make_chunk(config: dict[str, Any]):
            return grasp.SceneTaskChunk(
                task.scene_key,
                task.chunk_ordinal,
                tuple((ref, config, 0) for ref in task.refs),
            )

        runtime = grasp.mesh_query_runtime()
        before = authority_gate._runtime_snapshot(runtime)
        usage_before = resource.getrusage(resource.RUSAGE_SELF)
        started = time.perf_counter()
        warm_results = grasp._isolated_scene_chunk_worker(make_chunk(task.warm_config))
        torch.cuda.synchronize(0)
        warm_wall = time.perf_counter() - started
        usage_after = resource.getrusage(resource.RUSAGE_SELF)
        warm_delta = authority_gate._runtime_delta(
            before, authority_gate._runtime_snapshot(runtime)
        )
        if tuple(warm_results) != task.expected_paths:
            raise GateError("warm pass changed logical path order")
        counts = warm_delta["counts"]
        cache_fill = bool(
            int(counts.get("cache_miss", 0)) == 1
            and int(counts.get("wp_mesh_build_count", 0)) == 1
            and int(counts.get("mujoco_model_cache_miss_count", 0)) == 1
            and int(counts.get("qp_cuda_graph_cache_miss_count", 0)) > 0
        )
        if not cache_fill:
            raise GateError(f"worker did not prove real warm cache fills: {counts}")
        warm_row.update(
            {
                "passed": True,
                "record_count": len(warm_results),
                "path_order_sha256": _path_order_sha256(task.expected_paths),
                "warm_wall_seconds": warm_wall,
                "warm_cpu_seconds": authority_gate._rusage_cpu_seconds(usage_after)
                - authority_gate._rusage_cpu_seconds(usage_before),
                "warm_runtime_delta": warm_delta,
            }
        )
    except BaseException as error:
        warm_error = f"{type(error).__name__}: {error}"
        warm_row.update({"error": warm_error, "traceback": traceback.format_exc()})
    _WORKER_WARM_READY_QUEUE.put(warm_row)
    if warm_error is not None:
        final.update({"phase": "warm", "error": warm_error})
        base._write_json_fresh(Path(task.sidecar_path), final)
        return final
    if not _WORKER_TIMED_RELEASE_EVENT.wait(
        timeout=float(task.release_timeout_seconds)
    ):
        final.update({"phase": "timed_barrier", "error": "timed release timeout"})
        base._write_json_fresh(Path(task.sidecar_path), final)
        return final

    runtime = grasp.mesh_query_runtime()
    before = authority_gate._runtime_snapshot(runtime)
    usage_before = resource.getrusage(resource.RUSAGE_SELF)
    io_before = authority_gate._proc_io()
    started = time.perf_counter()
    timed_error = None
    timed_results: list[str] = []
    try:
        timed_results = grasp._isolated_scene_chunk_worker(
            grasp.SceneTaskChunk(
                task.scene_key,
                task.chunk_ordinal,
                tuple((ref, task.timed_config, 0) for ref in task.refs),
            )
        )
        torch.cuda.synchronize(0)
        if tuple(timed_results) != task.expected_paths:
            raise GateError("timed pass changed logical path order")
    except BaseException as error:
        timed_error = f"{type(error).__name__}: {error}"
    ended_counter = time.perf_counter()
    ended_monotonic = time.monotonic()
    timed_wall = ended_counter - started
    usage_after = resource.getrusage(resource.RUSAGE_SELF)
    io_after = authority_gate._proc_io()
    # This endpoint deliberately precedes metrics materialization, sidecar I/O
    # and Pool result serialization.  The parent timer ends at the latest row.
    _WORKER_TIMED_DONE_QUEUE.put(
        {
            "pid": pid,
            "lane_id": task.lane_id,
            "chunk_ordinal": task.chunk_ordinal,
            "passed": timed_error is None,
            "error": timed_error,
            "ended_monotonic": ended_monotonic,
            "timed_scientific_wall_seconds": timed_wall,
        }
    )
    timed_delta = authority_gate._runtime_delta(
        before, authority_gate._runtime_snapshot(runtime)
    )
    counts = timed_delta["counts"]
    zero_misses = {
        field: int(counts.get(field, 0)) == 0 for field in TIMED_ZERO_MISS_FIELDS
    }
    local_hits = bool(
        int(counts.get("cache_hit", 0)) == len(task.refs)
        and int(counts.get("mujoco_model_cache_hit_count", 0)) == len(task.refs)
        and int(counts.get("qp_cuda_graph_cache_hit_count", 0)) > 0
    )
    final.update(
        {
            "passed": timed_error is None and all(zero_misses.values()) and local_hits,
            "phase": "timed",
            "error": timed_error,
            "record_count": len(timed_results),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "warm_runtime_delta": warm_delta,
            "timed_runtime_delta": timed_delta,
            "timed_zero_miss_checks": zero_misses,
            "timed_local_hit_gate": local_hits,
            "timed_wall_seconds": timed_wall,
            "timed_cpu_seconds": authority_gate._rusage_cpu_seconds(usage_after)
            - authority_gate._rusage_cpu_seconds(usage_before),
            "timed_proc_io_delta": {
                name: int(io_after.get(name, 0) - io_before.get(name, 0))
                for name in sorted(set(io_before) | set(io_after))
            },
            "maximum_rss_kib": int(usage_after.ru_maxrss),
        }
    )
    base._write_json_fresh(Path(task.sidecar_path), final)
    return final


def _sum_maps(rows: Iterable[Mapping[str, Any]], field: str) -> dict[str, float]:
    values: defaultdict[str, float] = defaultdict(float)
    for row in rows:
        for name, value in row.get(field, {}).items():
            values[str(name)] += float(value)
    return dict(sorted(values.items()))


def aggregate_worker_reports(
    reports: Sequence[Mapping[str, Any]], timed_wall: float
) -> dict[str, Any]:
    by_lane: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in reports:
        by_lane[int(row["lane_id"])].append(row)
    expected_keys = {
        (lane, ordinal)
        for lane in (0, 1)
        for ordinal in range(CHUNKS_PER_GPU)
    }
    all_warm_counts = _sum_maps(
        (row.get("warm_runtime_delta", {}) for row in reports), "counts"
    )
    all_timed_counts = _sum_maps(
        (row.get("timed_runtime_delta", {}) for row in reports), "counts"
    )
    lanes = {}
    for lane_id in (0, 1):
        rows = by_lane[lane_id]
        warm_counts = _sum_maps(
            (row.get("warm_runtime_delta", {}) for row in rows), "counts"
        )
        timed_counts = _sum_maps(
            (row.get("timed_runtime_delta", {}) for row in rows), "counts"
        )
        cpu_seconds = sum(float(row["timed_cpu_seconds"]) for row in rows)
        lane_checks = {
            "forty_workers": len(rows) == WORKERS_PER_GPU,
            "all_40_chunks": {int(row["chunk_ordinal"]) for row in rows}
            == set(range(CHUNKS_PER_GPU)),
            "warm_330_records_33000_qp": int(
                warm_counts.get("input_wall_logical_count", 0)
            )
            == EXPECTED_INPUTS_PER_GPU
            and int(warm_counts.get("qp_call_count", 0))
            == EXPECTED_QP_CALLS_PER_GPU,
            "timed_330_records_33000_qp_101_outputs": int(
                timed_counts.get("input_wall_logical_count", 0)
            )
            == EXPECTED_INPUTS_PER_GPU
            and int(timed_counts.get("qp_call_count", 0))
            == EXPECTED_QP_CALLS_PER_GPU
            and int(timed_counts.get("successful_grasp_count", 0))
            == EXPECTED_OUTPUTS_PER_GPU,
            "timed_330_mesh_mujoco_hits": int(timed_counts.get("cache_hit", 0))
            == EXPECTED_INPUTS_PER_GPU
            and int(timed_counts.get("mujoco_model_cache_hit_count", 0))
            == EXPECTED_INPUTS_PER_GPU,
            "lane_cpu_below_95pct_of_30": cpu_seconds / (timed_wall * 30)
            <= MAXIMUM_LANE_CPU_FRACTION_OF_30,
        }
        lanes[str(lane_id)] = {
            "workers": len(rows),
            "records": sum(int(row["record_count"]) for row in rows),
            "warm_counts": {name: int(value) for name, value in warm_counts.items()},
            "timed_counts": {name: int(value) for name, value in timed_counts.items()},
            "timed_cpu_seconds": cpu_seconds,
            "cpu_fraction_of_30": cpu_seconds / (timed_wall * 30),
            "checks": lane_checks,
            "passed": all(lane_checks.values()),
        }
    total_cpu = sum(float(row["timed_cpu_seconds"]) for row in reports)
    rss_sum_gib = sum(int(row["maximum_rss_kib"]) for row in reports) / 1024**2
    zero_misses = {
        field: int(all_timed_counts.get(field, 0)) for field in TIMED_ZERO_MISS_FIELDS
    }
    checks = {
        "eighty_reports_and_unique_pids": len(reports) == TOTAL_WORKERS
        and len({int(row["pid"]) for row in reports}) == TOTAL_WORKERS,
        "both_complete_40_chunk_sets": {
            (int(row["lane_id"]), int(row["chunk_ordinal"])) for row in reports
        }
        == expected_keys,
        "all_workers_passed": all(row.get("passed") is True for row in reports),
        "both_lane_aggregates_passed": all(lane["passed"] for lane in lanes.values()),
        "warm_660_records_66000_qp_80_cache_fills": int(
            all_warm_counts.get("input_wall_logical_count", 0)
        )
        == EXPECTED_TOTAL_EXECUTIONS
        and int(all_warm_counts.get("qp_call_count", 0)) == EXPECTED_TOTAL_QP_CALLS
        and int(all_warm_counts.get("cache_miss", 0)) == TOTAL_WORKERS
        and int(all_warm_counts.get("wp_mesh_build_count", 0)) == TOTAL_WORKERS
        and int(all_warm_counts.get("mujoco_model_cache_miss_count", 0))
        == TOTAL_WORKERS,
        "timed_660_records_66000_qp_202_outputs": int(
            all_timed_counts.get("input_wall_logical_count", 0)
        )
        == EXPECTED_TOTAL_EXECUTIONS
        and int(all_timed_counts.get("qp_call_count", 0)) == EXPECTED_TOTAL_QP_CALLS
        and int(all_timed_counts.get("successful_grasp_count", 0))
        == EXPECTED_TOTAL_OUTPUTS,
        "timed_graph_mesh_mujoco_misses_zero": all(
            count == 0 for count in zero_misses.values()
        ),
        "total_cpu_below_90pct_of_60": total_cpu / (timed_wall * EXPECTED_CPUS)
        <= MAXIMUM_TOTAL_CPU_FRACTION_OF_60,
        "conservative_host_rss_sum_below_450_gib": rss_sum_gib
        <= MAXIMUM_HOST_RSS_SUM_GIB,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "lanes": lanes,
        "warm_counts": {name: int(value) for name, value in all_warm_counts.items()},
        "timed_counts": {name: int(value) for name, value in all_timed_counts.items()},
        "timed_zero_miss_counts": zero_misses,
        "timed_cpu_seconds": total_cpu,
        "effective_cpu_cores": total_cpu / timed_wall,
        "timed_cpu_fraction_of_60": total_cpu / (timed_wall * EXPECTED_CPUS),
        "maximum_worker_rss_kib": max(int(row["maximum_rss_kib"]) for row in reports),
        "conservative_sum_worker_maximum_rss_gib": rss_sum_gib,
    }


def _normalize_config(config: Mapping[str, Any], phase_root: Path) -> str:
    prefix = str(phase_root.resolve())

    def normalize(value: Any, key: str | None = None) -> Any:
        if isinstance(value, Mapping):
            return {name: normalize(item, name) for name, item in sorted(value.items())}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, str) and value.startswith(prefix):
            return "<PHASE_ROOT>" + value[len(prefix) :]
        return value

    return _sha256_bytes(
        json.dumps(normalize(config), sort_keys=True, separators=(",", ":")).encode()
    )


def _make_lane_config(phase_root: Path) -> dict[str, Any]:
    from tools.accel_lab import grasp_worker_saturation_aba as config_authority

    _cfg, config = config_authority._mode_config(
        base.PROFILE_CONFIG,
        base.LOGICAL_INPUT_ROOT,
        base.PACKED_MANIFEST,
        phase_root,
        base.load_real_inventory().scene_key,
        WORKERS_PER_GPU,
        MESH_CACHE_SIZE,
    )
    config["n_worker"] = WORKERS_PER_GPU
    grasp = config["op"]["grasp"]
    grasp["gpus"] = [0]
    grasp["process_per_gpu"] = WORKERS_PER_GPU
    grasp["step"] = ADMM_STEPS
    grasp["runtime_metrics_dir"] = str((phase_root / "runtime_metrics").resolve())
    config_authority._production_profile_gate(
        json.loads(json.dumps(config)), base.PACKED_MANIFEST, MESH_CACHE_SIZE
    )
    return config


def _make_tasks(
    configs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    sidecar_roots: Sequence[Path],
    timeout_seconds: float,
) -> tuple[tuple[FullWaveTask, ...], tuple[FullWaveTask, ...]]:
    inventory = base.load_real_inventory()
    chunks = canonical_chunks(inventory)
    lanes = []
    for lane_id in (0, 1):
        warm_config, timed_config = configs[lane_id]
        tasks = []
        for ordinal, refs in enumerate(chunks):
            tasks.append(
                FullWaveTask(
                    lane_id=lane_id,
                    device_id=0,
                    chunk_ordinal=ordinal,
                    scene_key=inventory.scene_key,
                    refs=refs,
                    expected_paths=tuple(
                        base.logical_input_path(str(base.LOGICAL_INPUT_ROOT), ref)
                        for ref in refs
                    ),
                    warm_config=warm_config,
                    timed_config=timed_config,
                    sidecar_path=str(
                        sidecar_roots[lane_id] / f"worker-chunk-{ordinal:02d}.json"
                    ),
                    release_timeout_seconds=float(timeout_seconds),
                )
            )
        lanes.append(tuple(tasks))
    return lanes[0], lanes[1]


def performance_summary(
    authority: Mapping[str, Any], timed_wall: float, lane_walls: Sequence[float]
) -> dict[str, Any]:
    if timed_wall <= 0 or min(lane_walls) <= 0:
        raise GateError("candidate scientific wall times must be positive")
    faster_a = float(authority["faster_a_wall_seconds"])
    authority_rps = EXPECTED_INPUTS_PER_GPU / faster_a
    candidate_rps = EXPECTED_TOTAL_EXECUTIONS / timed_wall
    speedup = candidate_rps / authority_rps
    return {
        "authority_a1_seconds": float(authority["a1_wall_seconds"]),
        "authority_a2_seconds": float(authority["a2_wall_seconds"]),
        "authority_faster_a_seconds": faster_a,
        "authority_faster_single_330_records_per_second": authority_rps,
        "candidate_dual_fullwave_seconds": timed_wall,
        "candidate_total_record_executions": EXPECTED_TOTAL_EXECUTIONS,
        "candidate_total_records_per_second": candidate_rps,
        "candidate_per_gpu_completion_seconds": list(lane_walls),
        "candidate_per_gpu_330_records_per_second": [
            EXPECTED_INPUTS_PER_GPU / wall for wall in lane_walls
        ],
        "conservative_speedup_vs_faster_authority_a": speedup,
        "two_gpu_scaling_efficiency": speedup / 2.0,
        "minimum_speedup": MINIMUM_SPEEDUP_VS_FASTER_AUTHORITY_A,
        "speedup_gate": speedup >= MINIMUM_SPEEDUP_VS_FASTER_AUTHORITY_A,
    }


def run_runtime(args: argparse.Namespace) -> int:
    artifact_root = validate_fresh_lab_root(args.artifact_root)
    static = static_report()
    environment = _runtime_environment_gate()
    artifact_root.mkdir(parents=True, exist_ok=False)
    base._write_json_fresh(artifact_root / "static_gate.json", static)

    template_root = REPOSITORY / "assets/hand/sharpa/init_tmpl"
    source_root = REPOSITORY / "dexonomy"
    inventory = base.load_real_inventory()
    fixed_files = (
        base.PROFILE_CONFIG,
        base.PACKED_MANIFEST,
        Path(inventory.dataset_manifest),
        AUTHORITY_REPORT,
        Path(authority_gate.__file__).resolve(),
        REPOSITORY / "tools/accel_lab/grasp_worker_safe_preload.py",
        Path(__file__).resolve(),
        RUNTIME_LAUNCHER,
    )
    immutable_before = {
        "templates": authority_gate._snapshot_directory(template_root, "*.npy"),
        "sources": authority_gate._snapshot_directory(source_root, "*.py"),
        "authority_a1": authority_gate._snapshot_directory(AUTHORITY_A1_ROOT, "*.npy"),
        "authority_a2": authority_gate._snapshot_directory(AUTHORITY_A2_ROOT, "*.npy"),
        "fixed_files": authority_gate._snapshot_specific_files(fixed_files),
        "packed_raw_sha256": dict(inventory.raw_sha256),
    }

    phase_roots = []
    sidecar_roots = []
    configs = []
    config_hashes = {}
    for lane_id in (0, 1):
        lane_root = artifact_root / f"gpu{lane_id}"
        warm_root = lane_root / "warm"
        timed_root = lane_root / "timed"
        sidecar_root = lane_root / "timed_worker_deltas"
        sidecar_root.mkdir(parents=True, exist_ok=False)
        warm_config = _make_lane_config(warm_root)
        timed_config = _make_lane_config(timed_root)
        warm_hash = _normalize_config(warm_config, warm_root)
        timed_hash = _normalize_config(timed_config, timed_root)
        if warm_hash != timed_hash:
            raise GateError(f"lane {lane_id} warm/timed scientific configs differ")
        phase_roots.append((warm_root, timed_root))
        sidecar_roots.append(sidecar_root)
        configs.append((warm_config, timed_config))
        config_hashes[str(lane_id)] = {"warm": warm_hash, "timed": timed_hash}
    if len({row["timed"] for row in config_hashes.values()}) != 1:
        raise GateError("the two GPU lanes do not use the same scientific config")

    allocated = tuple(environment["allocated_cpu_ids"])
    cpu_sets = base.partition_cpu_sibling_groups(
        allocated, base._system_cpu_topology(allocated)
    )
    mps_pipes = tuple(Path(value) for value in environment["mps_pipes"])
    mps_logs = tuple(Path(value) for value in environment["mps_logs"])
    mp.set_forkserver_preload([PRELOAD_MODULE])
    context = mp.get_context("forkserver")
    controller_namespace = base._namespace_snapshot()
    group = _FullWavePoolGroup(
        context=context,
        expected_uuids=EXPECTED_GPU_UUIDS,
        mps_pipes=mps_pipes,
        mps_logs=mps_logs,
        cpu_sets=cpu_sets,
        controller_namespace=controller_namespace,
        startup_root=artifact_root / "startup",
        timeout_seconds=float(args.timeout),
    )
    group.attest_mps_and_release()
    tasks = _make_tasks(configs, sidecar_roots, args.timeout)

    from tools.accel_lab import grasp_worker_saturation_aba as metrics_authority

    samplers = [metrics_authority._NvmlSampler(uuid) for uuid in EXPECTED_GPU_UUIDS]
    gpu_reports = []
    try:
        warm_started = time.perf_counter()
        async_results = group.dispatch(tasks)
        warm_rows = group.wait_warm()
        warm_wall = time.perf_counter() - warm_started
        for sampler in samplers:
            sampler.start()
        timed_start = time.monotonic()
        group.timed_release_event.set()
        timed_done = group.wait_timed_done()
        lane_ends = [
            max(
                float(row["ended_monotonic"])
                for row in timed_done
                if int(row["lane_id"]) == lane_id
            )
            for lane_id in (0, 1)
        ]
        timed_end = max(lane_ends)
        timed_wall = timed_end - timed_start
        lane_walls = [ended - timed_start for ended in lane_ends]
        if timed_wall <= 0:
            raise GateError("timed worker endpoints predate parent release")
        for sampler in samplers:
            raw = sampler.finish()
            gpu_reports.append(
                authority_gate._timed_nvml_window_report(
                    sampler, raw, timed_start, timed_end
                )
            )
        worker_reports = []
        for result in async_results:
            worker_reports.extend(result.get(timeout=float(args.timeout)))
        group.close()
    except BaseException:
        for sampler in samplers[len(gpu_reports) :]:
            try:
                sampler.finish()
            except BaseException:
                pass
        group.terminate()
        raise

    aggregate = aggregate_worker_reports(worker_reports, timed_wall)
    gpu_sampling = all(
        not row["errors"]
        and int(row["sample_count"]) >= 10
        and row["gpu_util_percent"]["max"] is not None
        for row in gpu_reports
    )
    memory_gate = all(
        float(row["memory_used_mib"]["max"]) <= MAXIMUM_GPU_MEMORY_MIB
        for row in gpu_reports
    )
    comparisons = {}
    for lane_id, (warm_root, timed_root) in enumerate(phase_roots):
        for authority_name, authority_root in (
            ("authority_a1", AUTHORITY_A1_ROOT),
            ("authority_a2", AUTHORITY_A2_ROOT),
        ):
            for phase, candidate_root in (("warm", warm_root), ("timed", timed_root)):
                comparisons[
                    f"{authority_name}_vs_gpu{lane_id}_{phase}"
                ] = authority_gate._compact_comparison(
                    metrics_authority._compare_scientific_outputs(
                        authority_root, candidate_root
                    )
                )
        comparisons[f"gpu{lane_id}_warm_vs_timed"] = (
            authority_gate._compact_comparison(
                metrics_authority._compare_scientific_outputs(warm_root, timed_root)
            )
        )
    comparisons["gpu0_timed_vs_gpu1_timed"] = authority_gate._compact_comparison(
        metrics_authority._compare_scientific_outputs(
            phase_roots[0][1], phase_roots[1][1]
        )
    )
    raw_exact = all(value["exact"] for value in comparisons.values())
    performance = performance_summary(static["authority"], timed_wall, lane_walls)

    base._INVENTORY_CACHE = None
    immutable_after = {
        "templates": authority_gate._snapshot_directory(template_root, "*.npy"),
        "sources": authority_gate._snapshot_directory(source_root, "*.py"),
        "authority_a1": authority_gate._snapshot_directory(AUTHORITY_A1_ROOT, "*.npy"),
        "authority_a2": authority_gate._snapshot_directory(AUTHORITY_A2_ROOT, "*.npy"),
        "fixed_files": authority_gate._snapshot_specific_files(fixed_files),
        "packed_raw_sha256": dict(base.load_real_inventory().raw_sha256),
    }
    immutable = immutable_before == immutable_after
    gates = {
        "startup_and_two_private_mps_servers_valid": group.startup_report["passed"]
        is True,
        "worker_runtime_cpu_and_host_memory_valid": aggregate["passed"],
        "gpu_sampling_timed_only": gpu_sampling,
        "gpu_memory_below_75_gib_each": memory_gate,
        "all_four_candidate_trees_raw_exact_vs_a1_and_a2": raw_exact,
        "speedup_at_least_1_50x": performance["speedup_gate"],
        "sources_inputs_templates_authorities_immutable": immutable,
    }
    report = {
        "schema": "dexonomy-real330x2-hot-steady-dual-fullwave-p40-v1",
        "passed": all(gates.values()),
        "artifact_root": str(artifact_root),
        "static_gate": static,
        "environment": environment,
        "config_hashes": config_hashes,
        "cpu_sets": [list(lane) for lane in cpu_sets],
        "startup": group.startup_report,
        "warm_cache_fill_wall_seconds": warm_wall,
        "warm_rows": warm_rows,
        "timed_endpoint_rows": timed_done,
        "timed_wall_seconds": timed_wall,
        "lane_timed_wall_seconds": lane_walls,
        "worker_aggregate": aggregate,
        "gpus": {str(gpu): value for gpu, value in enumerate(gpu_reports)},
        "scientific_output_comparisons": comparisons,
        "performance": performance,
        "immutability": {
            "before": immutable_before,
            "after": immutable_after,
            "passed": immutable,
        },
        "gates": gates,
    }
    base._write_json_fresh(artifact_root / "report.json", report)
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "artifact_root": str(artifact_root),
                "timed_seconds": timed_wall,
                "total_records_per_second": performance[
                    "candidate_total_records_per_second"
                ],
                "speedup": performance[
                    "conservative_speedup_vs_faster_authority_a"
                ],
                "effective_cpu_cores": aggregate["effective_cpu_cores"],
                "mps_server_pids": group.mps_report["server_pids"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report["passed"] else 1


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("static-audit")
    commands.add_parser("runtime-plan")
    runtime = commands.add_parser("run")
    runtime.add_argument("artifact_root", type=Path)
    runtime.add_argument("--timeout", type=float, default=1200.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command in {"static-audit", "runtime-plan"}:
        report = static_report()
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["passed"] else 1
    if args.command == "run":
        return run_runtime(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
