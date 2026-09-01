#!/usr/bin/env python3
"""CPU-only audit for the exact-r3-authorized timing-only launcher."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess


REPO = Path(__file__).resolve().parents[3]
LAUNCHER = REPO / "tools/accel_lab/tests/run_grasp_event_pipeline_timing_only_job62495.sh"
GATE = REPO / "tools/accel_lab/tests/grasp_event_pipeline_real_gpu_gate.py"
EXACT_ROOT = REPO / "output/optimization/crane5_accel_lab/grasp_event_pipeline/job62495_exact_r3"
EXACT_REPORT = EXACT_ROOT / "report.json"
R4_REPORT = REPO / "output/optimization/crane5_accel_lab/persistent_owner_exact_nc16_w8_job62495_r4/report.json"
TEMPLATES = REPO / "assets/hand/sharpa/init_tmpl"
EXPECTED_GATE_SHA = "317a46d712715d4bdcc84bbab73096a902a444820971396c3c0d96e7a496c887"
EXPECTED_EXACT_SHA = "db0c61d7544df1cf340af75929021dd582b00b9df573bda6993cef2691b56008"
EXPECTED_R4_SHA = "ce175044711d5ec5f9e37c27391ee6255fc4f0183a921aa1ed1d908c0d8644e3"
EXPECTED_UUID = "GPU-72c40760-0a8c-35d5-450a-de42413b0031"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit() -> dict:
    exact = json.loads(EXACT_REPORT.read_text(encoding="utf-8"))
    launcher_text = LAUNCHER.read_text(encoding="utf-8")
    syntax = subprocess.run(
        ["bash", "-n", str(LAUNCHER)], capture_output=True, text=True, check=False
    )
    required_fragments = (
        "readonly expected_job_id=62495",
        f"readonly expected_uuid={EXPECTED_UUID}",
        "job62495_exact_r3",
        "expected_exact_report_sha=",
        "expected_gate_sha=",
        'NodeList=crane5',
        'State=RUNNING',
        'gres/gpu=1',
        'SLURM_CPUS_PER_TASK:-0} == 60',
        'mktemp -d "/tmp/dexonomy-mps-event-timing-',
        "trap cleanup EXIT INT TERM",
        'nvidia-cuda-mps-control <<<"quit"',
        '"$python" "$gate" timing',
    )
    missing = [fragment for fragment in required_fragments if fragment not in launcher_text]

    production_expected = exact["gates"]["production_dependencies_immutable"]
    production_current = {
        path: sha256(Path(path)) for path in production_expected
    }
    inputs_expected = exact["gates"]["selected_inputs_immutable"]
    inputs_current = {path: sha256(Path(path)) for path in inputs_expected}
    template_files = sorted(TEMPLATES.glob("*.npy"))
    template_manifest = {
        path.relative_to(TEMPLATES).as_posix(): sha256(path)
        for path in template_files
    }
    template_snapshot = hashlib.sha256(
        json.dumps(template_manifest, sort_keys=True).encode()
    ).hexdigest()
    exact_template = exact["gates"]["original_33_templates_immutable"]

    checks = {
        "launcher_bash_syntax": syntax.returncode == 0,
        "launcher_required_guards_present": not missing,
        "launcher_executable": bool(LAUNCHER.stat().st_mode & 0o111),
        "exact_report_sha256": sha256(EXACT_REPORT) == EXPECTED_EXACT_SHA,
        "gate_sha256_matches_exact": (
            sha256(GATE) == EXPECTED_GATE_SHA == exact["gate_source_sha256"]
        ),
        "exact_passed_and_authorizes_timing": (
            exact.get("passed") is True
            and exact.get("decision") == "eligible_for_clean_aba_timing"
        ),
        "exact_scope_locked": exact.get("scope")
        == {
            "admm_steps": 100,
            "early_stop_allowed": False,
            "expected_gpu_uuid": EXPECTED_UUID,
            "fault": {"lane": 1, "stage": "fresh_clarabel", "step": 2},
            "gpu": 0,
            "lanes": 4,
            "nc": 16,
        },
        "r4_authority_unchanged": (
            sha256(R4_REPORT)
            == EXPECTED_R4_SHA
            == exact["authority"]["r4_report_sha256"]
        ),
        "selected_inputs_unchanged": inputs_current == inputs_expected,
        "production_dependencies_unchanged": (
            production_current == production_expected
        ),
        "original_33_templates_unchanged": (
            len(template_files) == exact_template["file_count"] == 33
            and template_snapshot == exact_template["snapshot_sha256"]
        ),
    }
    return {
        "schema": "dexonomy-event-timing-only-launcher-static-v1",
        "scope": "CPU/static only; no CUDA, MPS, Slurm mutation or output writes",
        "launcher": str(LAUNCHER),
        "launcher_sha256": sha256(LAUNCHER),
        "exact_report": str(EXACT_REPORT),
        "missing_launcher_fragments": missing,
        "bash_syntax_stderr": syntax.stderr,
        "checks": checks,
        "passed": all(checks.values()),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
