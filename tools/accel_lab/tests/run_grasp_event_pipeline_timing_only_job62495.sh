#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
  echo "usage: $0 FRESH_TIMING_ROOT" >&2
  exit 64
fi

readonly repo=.
readonly python=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly gate=$repo/tools/accel_lab/tests/grasp_event_pipeline_real_gpu_gate.py
readonly exact_root=$repo/output/optimization/crane5_accel_lab/grasp_event_pipeline/job62495_exact_r3
readonly exact_report=$exact_root/report.json
readonly timing_root=$1
readonly allowed=$repo/output/optimization/crane5_accel_lab/grasp_event_pipeline/
readonly expected_job_id=62495
readonly expected_uuid=GPU-72c40760-0a8c-35d5-450a-de42413b0031
readonly expected_exact_report_sha=db0c61d7544df1cf340af75929021dd582b00b9df573bda6993cef2691b56008
readonly expected_gate_sha=317a46d712715d4bdcc84bbab73096a902a444820971396c3c0d96e7a496c887

[[ "$timing_root" == "$allowed"* && "$timing_root" != "${allowed%/}" ]] || {
  echo "timing root must be a fresh child of ${allowed%/}" >&2
  exit 65
}
[[ ! -e "$timing_root" && ! -L "$timing_root" ]] || {
  echo "refusing existing timing root: $timing_root" >&2
  exit 66
}
[[ -d "$exact_root" && ! -L "$exact_root" && -f "$exact_report" && ! -L "$exact_report" ]] || {
  echo "pinned exact_r3 authority is absent or linked: $exact_root" >&2
  exit 67
}
[[ $(sha256sum "$exact_report" | awk '{print $1}') == "$expected_exact_report_sha" ]] || {
  echo "exact_r3 report hash changed" >&2
  exit 68
}
[[ $(sha256sum "$gate" | awk '{print $1}') == "$expected_gate_sha" ]] || {
  echo "event gate source changed since exact_r3" >&2
  exit 69
}

# JSON semantics are checked before MPS starts.  The Python timing command
# repeats source, r4, input, template and production-dependency checks.
"$python" - "$exact_report" "$expected_gate_sha" "$expected_uuid" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
expected_gate_sha, expected_uuid = sys.argv[2:]
assert report.get("passed") is True
assert report.get("decision") == "eligible_for_clean_aba_timing"
assert report.get("gate_source_sha256") == expected_gate_sha
scope = report.get("scope", {})
assert scope.get("expected_gpu_uuid") == expected_uuid
assert scope.get("lanes") == 4
assert scope.get("nc") == 16
assert scope.get("admm_steps") == 100
assert scope.get("early_stop_allowed") is False
PY

[[ ${SLURM_JOB_ID:-${SLURM_JOBID:-}} == "$expected_job_id" ]] || {
  echo "launcher is pinned to Slurm job $expected_job_id" >&2
  exit 70
}
[[ -n ${SLURM_STEP_ID:-} && ${SLURM_STEP_ID:-} != batch && ${SLURM_STEP_ID:-} != extern ]] || {
  echo "run inside one dedicated crane5 Slurm child step" >&2
  exit 71
}
(( ${SLURM_CPUS_PER_TASK:-0} == 60 )) || {
  echo "timing repeat requires exactly 60 allocated CPUs" >&2
  exit 72
}
readonly step_gpus=${SLURM_STEP_GPUS:-}
[[ -n "$step_gpus" && "$step_gpus" != *,* ]] || {
  echo "timing repeat requires exactly one SLURM_STEP_GPUS entry" >&2
  exit 73
}

readonly step_ref=${expected_job_id}.${SLURM_STEP_ID}
readonly step_record=$(scontrol show step -o "$step_ref")
[[ "$step_record" == *"NodeList=crane5"* ]] || {
  echo "timing repeat is crane5-only: $step_record" >&2
  exit 74
}
[[ " $step_record " =~ [[:space:]]State=RUNNING([[:space:]]|$) ]] || {
  echo "Slurm step is not RUNNING: $step_record" >&2
  exit 75
}
[[ " $step_record " =~ [[:space:]]TRES=[^[:space:]]*gres/gpu=1(,|[[:space:]]) ]] || {
  echo "StepTRES does not prove exactly one GPU: $step_record" >&2
  exit 76
}

mapfile -t visible_uuids < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
(( ${#visible_uuids[@]} == 1 )) && [[ ${visible_uuids[0]} == "$expected_uuid" ]] || {
  echo "expected only $expected_uuid, got ${visible_uuids[*]:-none}" >&2
  exit 77
}

readonly mps_root=$(mktemp -d "/tmp/dexonomy-mps-event-timing-${expected_job_id}.XXXXXX")
chmod 700 "$mps_root"
export CUDA_MPS_PIPE_DIRECTORY=$mps_root/pipe
export CUDA_MPS_LOG_DIRECTORY=$mps_root/log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

mps_started=0
cleanup() {
  status=$?
  trap - EXIT INT TERM
  if (( mps_started == 1 )); then
    CUDA_VISIBLE_DEVICES="$expected_uuid" \
      GPU_DEVICE_ORDINAL="$expected_uuid" \
      nvidia-cuda-mps-control <<<"quit" >/dev/null 2>&1 || true
  fi
  echo "event timing-only MPS logs: $CUDA_MPS_LOG_DIRECTORY" >&2
  exit "$status"
}
trap cleanup EXIT INT TERM

CUDA_VISIBLE_DEVICES="$expected_uuid" \
  GPU_DEVICE_ORDINAL="$expected_uuid" \
  nvidia-cuda-mps-control -d
mps_started=1

export CUDA_VISIBLE_DEVICES=0
export GPU_DEVICE_ORDINAL=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1
unset CUDA_MPS_ACTIVE_THREAD_PERCENTAGE || true

cd "$repo"
"$python" "$gate" timing \
  "$exact_root" \
  "$timing_root" \
  --gpu 0 \
  --expected-gpu-uuid "$expected_uuid"
