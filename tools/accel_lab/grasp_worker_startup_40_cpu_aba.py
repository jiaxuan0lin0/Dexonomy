#!/usr/bin/env python3
"""Job-62495 CPU-only A/B/A gate for 40 grasp-worker cold startup.

This driver launches three fresh Python interpreters in a dedicated CPU-only
Slurm step:

* A1: 40 independent ``spawn`` workers import the safe dependency set.
* B: one CUDA-clean forkserver imports that set once, then forks 40 workers.
* A2: a second fresh 40-worker spawn bracket.

No phase imports Dexonomy or Warp and ``CUDA_VISIBLE_DEVICES`` must be empty.
The dependency set includes the large packages used by grasp startup (Torch,
NumPy, SciPy, Trimesh, MuJoCo, Clarabel, Hydra/OmegaConf, qpsolvers), while the
production files are read only for SHA-256 identity.  Every worker is forced
through a first-task barrier, so all 40 PIDs execute work.  Results, config,
task sequence, source hashes, package attestations, namespace, and template
snapshots must match before timing is considered.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


REPOSITORY = Path(__file__).resolve().parents[2]
MICROGATE = REPOSITORY / "tools/accel_lab/grasp_worker_startup_microgate.py"
REPORT_MARKER = "DEXONOMY_STARTUP_MICROGATE="
EXPECTED_PRELOAD_MODULES = {
    "clarabel",
    "hydra",
    "mujoco",
    "numpy",
    "omegaconf",
    "qpsolvers",
    "scipy",
    "scipy.spatial.transform",
    "torch",
    "trimesh",
}
THREAD_ENVIRONMENT = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
ALLOWED_OUTPUT_PARENT = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_worker_startup_40_cpu_aba"
)
PHASES = (
    ("a_spawn_before", "spawn_safe_dependencies"),
    ("b_forkserver", "forkserver_safe_dependencies"),
    ("a_spawn_after", "spawn_safe_dependencies"),
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _snapshot(paths: list[Path]) -> dict[str, object]:
    records = {}
    for path in sorted(paths):
        resolved = path.resolve(strict=True)
        records[str(resolved.relative_to(REPOSITORY))] = {
            "sha256": _sha256_file(resolved),
            "size": resolved.stat().st_size,
        }
    payload = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return {
        "file_count": len(records),
        "files": records,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _immutable_snapshot() -> dict[str, object]:
    template_root = REPOSITORY / "assets/hand/sharpa/init_tmpl"
    templates = sorted(template_root.glob("*.npy"))
    if len(templates) != 33:
        raise RuntimeError(f"expected 33 original Sharpa templates, got {len(templates)}")
    sources = [
        REPOSITORY / "dexonomy/main.py",
        REPOSITORY / "dexonomy/op/__init__.py",
        REPOSITORY / "dexonomy/op/gen_grasp_admm.py",
        REPOSITORY / "dexonomy/util/admm_mesh_query.py",
        REPOSITORY / "dexonomy/util/warp_util.py",
        REPOSITORY / "tools/accel_lab/grasp_worker_safe_preload.py",
        MICROGATE,
        Path(__file__).resolve(),
    ]
    return {
        "original_templates": _snapshot(templates),
        "relevant_sources": _snapshot(sources),
    }


def _slurm_cpu_only_gate(expected_job_id: str, expected_cpus: int) -> dict[str, object]:
    job_id = os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOBID")
    if str(job_id) != str(expected_job_id):
        raise RuntimeError(f"Slurm job mismatch: {job_id!r} != {expected_job_id!r}")
    step_id = os.environ.get("SLURM_STEP_ID")
    if not step_id or step_id in {"batch", "extern"}:
        raise RuntimeError(f"a dedicated srun child step is required: {step_id!r}")
    cpus_per_task = int(os.environ.get("SLURM_CPUS_PER_TASK", "0"))
    affinity = sorted(os.sched_getaffinity(0))
    if cpus_per_task != expected_cpus or len(affinity) != expected_cpus:
        raise RuntimeError(
            f"expected exact {expected_cpus}-CPU child: "
            f"SLURM_CPUS_PER_TASK={cpus_per_task}, affinity={len(affinity)}"
        )
    if os.environ.get("SLURM_STEP_GPUS") not in {None, ""}:
        raise RuntimeError(
            f"CPU-only step unexpectedly owns GPUs: {os.environ.get('SLURM_STEP_GPUS')!r}"
        )
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU-only gate requires CUDA_VISIBLE_DEVICES to be empty")
    for name in (
        "GPU_DEVICE_ORDINAL",
        "CUDA_MPS_PIPE_DIRECTORY",
        "CUDA_MPS_LOG_DIRECTORY",
    ):
        if os.environ.get(name) not in {None, ""}:
            raise RuntimeError(f"CPU-only gate forbids {name}={os.environ.get(name)!r}")
    if os.environ.get("PYTHONNOUSERSITE") != "1":
        raise RuntimeError("PYTHONNOUSERSITE=1 is required")
    bad_threads = {
        name: os.environ.get(name)
        for name in THREAD_ENVIRONMENT
        if os.environ.get(name) != "1"
    }
    if bad_threads:
        raise RuntimeError(f"CPU math thread limits are not exact: {bad_threads}")

    step_name = f"{job_id}.{step_id}"
    completed = subprocess.run(
        ["scontrol", "show", "step", "-o", step_name],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    if completed.returncode:
        raise RuntimeError(
            f"cannot audit Slurm step {step_name}: "
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )
    scontrol = completed.stdout.strip()
    match = re.search(r"(?:^|\s)TRES=([^\s]+)", scontrol)
    tres = [] if match is None else match.group(1).split(",")
    cpu_entries = [item for item in tres if item.startswith("cpu=")]
    gpu_entries = [item for item in tres if item.startswith("gres/gpu")]
    if cpu_entries != [f"cpu={expected_cpus}"] or gpu_entries:
        raise RuntimeError(
            f"StepTRES does not prove exact CPU-only ownership: TRES={tres}"
        )
    return {
        "job_id": str(job_id),
        "step_id": str(step_id),
        "step_name": step_name,
        "cpus_per_task": cpus_per_task,
        "affinity_cpu_count": len(affinity),
        "affinity_cpu_ids": affinity,
        "tres": tres,
        "scontrol": scontrol,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def _marked_report(stdout: str) -> dict[str, Any]:
    rows = [
        line[len(REPORT_MARKER) :]
        for line in stdout.splitlines()
        if line.startswith(REPORT_MARKER)
    ]
    if len(rows) != 1:
        raise RuntimeError(f"child emitted {len(rows)} marked reports")
    return json.loads(rows[0])


def _phase_gate(report: dict[str, Any], workers: int, tasks: int) -> dict[str, object]:
    rounds = report.get("rounds", [])
    run = rounds[0] if len(rounds) == 1 else {}
    readiness = run.get("readiness", [])
    exact = run.get("exact_checks", {})
    checks = {
        "child_report_passed": report.get("passed") is True,
        "one_cold_round": len(rounds) == 1 and run.get("temperature") == "cold",
        "worker_count_exact": run.get("ready_pid_count") == workers,
        "every_worker_executed_task": run.get("task_pid_count") == workers,
        "task_count_exact": run.get("tasks") == tasks,
        "all_exact_checks": bool(exact) and all(exact.values()),
        "all_readiness_passed": len(readiness) == workers
        and all(item.get("passed") is True for item in readiness),
        "no_warp_import": len(readiness) == workers
        and all(item.get("warp_imported_after_worker_import") is False for item in readiness),
        "no_dexonomy_import": len(readiness) == workers
        and all(item.get("dexonomy_imported_after_worker_import") is False for item in readiness),
        "no_torch_cuda_init": len(readiness) == workers
        and all(
            item.get("torch_cuda_initialized_after_worker_import") is False
            and item.get("torch_cuda_initialized_after_reset") is False
            for item in readiness
        ),
        "preload_set_exact": len(readiness) == workers
        and all(
            set(
                item.get("worker_safe_dependency_attestation", {}).get(
                    "preloaded_modules", []
                )
            )
            == EXPECTED_PRELOAD_MODULES
            for item in readiness
        ),
    }
    return {"passed": all(checks.values()), "checks": checks}


def _run(args: argparse.Namespace) -> dict[str, object]:
    if args.workers != 40 or args.tasks < 400:
        raise ValueError("this bounded gate fixes workers=40 and tasks>=400")
    if args.minimum_speedup < 1.0:
        raise ValueError("minimum speedup must be at least 1")
    output_root = args.output_root.expanduser().resolve()
    allowed = ALLOWED_OUTPUT_PARENT.resolve()
    if output_root == allowed or allowed not in output_root.parents:
        raise ValueError(f"output root must be a fresh child of {allowed}")
    if output_root.exists() or output_root.is_symlink():
        raise FileExistsError(f"refusing to overwrite output root: {output_root}")
    allowed.mkdir(parents=True, exist_ok=True)
    output_root.mkdir()

    slurm = _slurm_cpu_only_gate(args.expected_job_id, args.expected_cpus)
    before = _immutable_snapshot()
    python = Path(args.python).expanduser().resolve(strict=True)
    environment = os.environ.copy()
    phase_reports: dict[str, Any] = {}
    commands = {}
    for label, mode in PHASES:
        command = [
            str(python),
            str(MICROGATE),
            "--internal-run",
            "--mode",
            mode,
            "--workers",
            str(args.workers),
            "--tasks",
            str(args.tasks),
            "--rounds",
            "1",
            "--readiness-timeout",
            str(args.readiness_timeout),
        ]
        commands[label] = command
        started = time.perf_counter()
        completed = subprocess.run(
            command,
            cwd=REPOSITORY,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=args.phase_timeout,
        )
        wall = time.perf_counter() - started
        if completed.returncode:
            failure = {
                "label": label,
                "mode": mode,
                "returncode": completed.returncode,
                "wall_seconds": wall,
                "stdout_tail": completed.stdout[-10000:],
                "stderr_tail": completed.stderr[-10000:],
            }
            (output_root / f"{label}_failure.json").write_text(
                json.dumps(failure, indent=2, sort_keys=True) + "\n"
            )
            raise RuntimeError(f"phase failed: {failure}")
        report = _marked_report(completed.stdout)
        report["subprocess_wall_seconds"] = wall
        report["stderr"] = completed.stderr
        report["gate"] = _phase_gate(report, args.workers, args.tasks)
        phase_reports[label] = report
        (output_root / f"{label}.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n"
        )
        if report["gate"]["passed"] is not True:
            raise RuntimeError(f"phase contract failed: {label}: {report['gate']}")

    after = _immutable_snapshot()
    immutable_exact = before == after
    runs = {label: phase_reports[label]["rounds"][0] for label, _mode in PHASES}
    digests = {
        label: {
            "result": run["canonical_result_sha256"],
            "source": run["source_set_sha256"],
            "config": run["config_sha256"],
        }
        for label, run in runs.items()
    }
    digest_exact = len({json.dumps(value, sort_keys=True) for value in digests.values()}) == 1
    a_before = float(runs["a_spawn_before"]["all_workers_ready_seconds"])
    candidate = float(runs["b_forkserver"]["all_workers_ready_seconds"])
    a_after = float(runs["a_spawn_after"]["all_workers_ready_seconds"])
    speedups = {
        "a_before_over_b": a_before / candidate,
        "a_after_over_b": a_after / candidate,
        "geometric_spawn_bracket_over_b": math.sqrt(a_before * a_after) / candidate,
        "conservative_min_spawn_over_b": min(a_before, a_after) / candidate,
        "spawn_bracket_max_over_min": max(a_before, a_after) / min(a_before, a_after),
    }
    scientific_checks = {
        "all_phases_passed": all(
            report["gate"]["passed"] for report in phase_reports.values()
        ),
        "aba_result_source_config_hashes_exact": digest_exact,
        "immutable_templates_and_sources": immutable_exact,
        "no_gpu_in_step_tres": not any(
            item.startswith("gres/gpu") for item in slurm["tres"]
        ),
    }
    performance_checks = {
        "candidate_beats_both_spawn_brackets": speedups[
            "conservative_min_spawn_over_b"
        ]
        >= args.minimum_speedup,
        "spawn_bracket_stable_within_2x": speedups[
            "spawn_bracket_max_over_min"
        ]
        <= 2.0,
    }
    exact_passed = all(scientific_checks.values())
    performance_passed = all(performance_checks.values())
    if exact_passed and performance_passed:
        status = "go_exact_positive_gain"
    elif exact_passed:
        status = "exact_but_no_repeatable_gain"
    else:
        status = "stop_contract_failure"
    report = {
        "schema_version": 1,
        "kind": "dexonomy_grasp_worker_startup_40_cpu_aba",
        "status": status,
        "passed": exact_passed,
        "performance_passed": performance_passed,
        "workers": args.workers,
        "tasks": args.tasks,
        "slurm": slurm,
        "phases": phase_reports,
        "digests": digests,
        "speedups": speedups,
        "scientific_checks": scientific_checks,
        "performance_checks": performance_checks,
        "immutable_before": before,
        "immutable_after": after,
        "commands": commands,
        "scope": {
            "gpu_allocated_or_used": False,
            "warp_imported": False,
            "dexonomy_imported": False,
            "admm_samples": 0,
            "production_modified": False,
            "templates_modified": False,
            "existing_reports_overwritten": False,
        },
    }
    (output_root / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    return report


def _static(args: argparse.Namespace) -> dict[str, object]:
    sources = [Path(__file__).resolve(), MICROGATE, REPOSITORY / "tools/accel_lab/grasp_worker_safe_preload.py"]
    imported_roots = set()
    for path in sources:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_roots.update(alias.name.split(".", 1)[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots.add(node.module.split(".", 1)[0])
    checks = {
        "fixed_aba_order": PHASES
        == (
            ("a_spawn_before", "spawn_safe_dependencies"),
            ("b_forkserver", "forkserver_safe_dependencies"),
            ("a_spawn_after", "spawn_safe_dependencies"),
        ),
        "fixed_worker_count": args.workers == 40,
        "task_floor": args.tasks >= 400,
        "job_is_fixed_by_default": str(args.expected_job_id) == "62495",
        "no_warp_import_statement": "warp" not in imported_roots,
        "microgate_exists": MICROGATE.is_file(),
    }
    return {"passed": all(checks.values()), "checks": checks}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--expected-job-id", default="62495")
    parser.add_argument("--expected-cpus", type=int, default=60)
    parser.add_argument("--workers", type=int, default=40)
    parser.add_argument("--tasks", type=int, default=400)
    parser.add_argument("--readiness-timeout", type=float, default=600.0)
    parser.add_argument("--phase-timeout", type=float, default=900.0)
    parser.add_argument("--minimum-speedup", type=float, default=1.05)
    parser.add_argument(
        "--python",
        default="~/miniconda3/envs/dexonomy-gpu/bin/python",
    )
    parser.add_argument("--static-only", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.static_only:
        print(json.dumps(_static(args), indent=2, sort_keys=True))
        return
    if args.output_root is None:
        raise ValueError("--output-root is required")
    report = _run(args)
    print(
        json.dumps(
            {
                "status": report["status"],
                "speedups": report["speedups"],
                "report": str(args.output_root.expanduser().resolve() / "report.json"),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
