#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
  echo "usage: $0 FRESH_ARTIFACT_ROOT" >&2
  exit 64
fi

readonly repository=.
readonly python_bin=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly gate=${repository}/tools/accel_lab/tests/grasp_event_pipeline_persistent_steady_gate.py
readonly allowed_root=${repository}/output/optimization/crane5_accel_lab/grasp_event_pipeline_persistent_steady
readonly exact_report=${repository}/output/optimization/crane5_accel_lab/grasp_event_pipeline/job62495_exact_r3/report.json
readonly exact_gate=${repository}/tools/accel_lab/tests/grasp_event_pipeline_real_gpu_gate.py
readonly expected_exact_report_sha=db0c61d7544df1cf340af75929021dd582b00b9df573bda6993cef2691b56008
readonly expected_exact_gate_sha=317a46d712715d4bdcc84bbab73096a902a444820971396c3c0d96e7a496c887
readonly expected_job_id=62495
readonly expected_gpu_uuid=GPU-72c40760-0a8c-35d5-450a-de42413b0031
readonly artifact_root=$(realpath -m -- "$1")

[[ "$artifact_root" == "${allowed_root}/"* ]] || {
  echo "artifact must be a fresh child of ${allowed_root}: $artifact_root" >&2
  exit 65
}
[[ ! -e "$artifact_root" && ! -L "$artifact_root" ]] || {
  echo "refusing to overwrite existing artifact: $artifact_root" >&2
  exit 66
}
[[ -f "$exact_report" && ! -L "$exact_report" ]] || {
  echo "pinned exact-r3 report is absent or linked" >&2
  exit 67
}
[[ $(sha256sum "$exact_report" | awk '{print $1}') == "$expected_exact_report_sha" ]] || {
  echo "pinned exact-r3 report bytes changed" >&2
  exit 68
}
[[ $(sha256sum "$exact_gate" | awk '{print $1}') == "$expected_exact_gate_sha" ]] || {
  echo "exact event implementation changed since exact-r3" >&2
  exit 69
}

# This performs only pinned-file/static checks and must finish before any MPS
# daemon or CUDA client is started.
"$python_bin" "$gate" static-audit >/dev/null

readonly observed_job_id=${SLURM_JOB_ID:-${SLURM_JOBID:-}}
[[ "$observed_job_id" == "$expected_job_id" ]] || {
  echo "launcher is pinned to Slurm job $expected_job_id" >&2
  exit 70
}
[[ -n ${SLURM_STEP_ID:-} && ${SLURM_STEP_ID} != batch && ${SLURM_STEP_ID} != extern ]] || {
  echo "launcher requires one dedicated Slurm child step" >&2
  exit 71
}
[[ $(hostname -s) == crane5 ]] || {
  echo "launcher is pinned to crane5" >&2
  exit 72
}
[[ ${SLURM_CPUS_PER_TASK:-} =~ ^[0-9]+$ ]] && (( SLURM_CPUS_PER_TASK >= 8 )) || {
  echo "persistent steady gate requires SLURM_CPUS_PER_TASK>=8" >&2
  exit 73
}
[[ -n ${SLURM_STEP_GPUS:-} && ${SLURM_STEP_GPUS} != *,* ]] || {
  echo "launcher requires exactly one SLURM_STEP_GPUS entry" >&2
  exit 74
}

readonly step_ref=${expected_job_id}.${SLURM_STEP_ID}
readonly step_record=$(scontrol show step -o "$step_ref")
[[ " $step_record " =~ [[:space:]]State=RUNNING([[:space:]]|$) ]] || {
  echo "Slurm child step is not RUNNING: $step_record" >&2
  exit 75
}
[[ "$step_record" == *"NodeList=crane5"* ]] || {
  echo "Slurm child step is not on crane5: $step_record" >&2
  exit 76
}
[[ " $step_record " =~ [[:space:]]TRES=[^[:space:]]*gres/gpu=1(,|[[:space:]]) ]] || {
  echo "StepTRES must prove exactly one GPU: $step_record" >&2
  exit 77
}
[[ " $step_record " =~ [[:space:]]TRES=[^[:space:]]*cpu=([0-9]+)(,|[[:space:]]) ]] || {
  echo "StepTRES does not contain a CPU allocation: $step_record" >&2
  exit 78
}
readonly step_tres_cpus=${BASH_REMATCH[1]}
(( step_tres_cpus >= 8 )) || {
  echo "StepTRES requires at least eight CPUs, got $step_tres_cpus" >&2
  exit 78
}

readonly physical_visible=${CUDA_VISIBLE_DEVICES:-}
IFS=',' read -r -a physical_tokens <<< "$physical_visible"
(( ${#physical_tokens[@]} == 1 )) && [[ -n ${physical_tokens[0]} ]] || {
  echo "launcher requires exactly one Slurm-visible GPU token" >&2
  exit 79
}
mapfile -t physical_uuids < <(
  nvidia-smi --id="${physical_tokens[0]}" \
    --query-gpu=uuid --format=csv,noheader,nounits
)
(( ${#physical_uuids[@]} == 1 )) && [[ ${physical_uuids[0]} == "$expected_gpu_uuid" ]] || {
  echo "expected physical $expected_gpu_uuid, got ${physical_uuids[*]:-none}" >&2
  exit 80
}

readonly mps_root=$(mktemp -d "/tmp/dexonomy-mps-event-steady-${expected_job_id}.XXXXXX")
chmod 700 "$mps_root"
export CUDA_MPS_PIPE_DIRECTORY=${mps_root}/pipe
export CUDA_MPS_LOG_DIRECTORY=${mps_root}/log
mkdir -m 700 "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

mps_started=0
cleanup() {
  local status=$?
  trap - EXIT INT TERM
  if (( mps_started == 1 )); then
    CUDA_VISIBLE_DEVICES="$expected_gpu_uuid" \
      GPU_DEVICE_ORDINAL="$expected_gpu_uuid" \
      nvidia-cuda-mps-control <<<"quit" >/dev/null 2>&1 || true
  fi
  if [[ "$mps_root" == "/tmp/dexonomy-mps-event-steady-${expected_job_id}."* ]]; then
    rm -rf -- "$mps_root"
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

CUDA_VISIBLE_DEVICES="$expected_gpu_uuid" \
  GPU_DEVICE_ORDINAL="$expected_gpu_uuid" \
  nvidia-cuda-mps-control -d
mps_started=1

export CUDA_VISIBLE_DEVICES=0
export GPU_DEVICE_ORDINAL=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
unset CUDA_MPS_ACTIVE_THREAD_PERCENTAGE || true

cd "$repository"
"$python_bin" - <<'PY'
import os
import torch

expected = "72c407600a8c35d5450ade42413b0031"
assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
assert os.environ["GPU_DEVICE_ORDINAL"] == "0"
assert torch.cuda.device_count() == 1, torch.cuda.device_count()
actual = (
    str(torch.cuda.get_device_properties(0).uuid)
    .lower()
    .removeprefix("gpu-")
    .replace("-", "")
)
assert actual == expected, (actual, expected)
print(
    "PERSISTENT_EVENT_STEADY_GPU_ASSERT "
    f"job={os.environ['SLURM_JOB_ID']} step={os.environ['SLURM_STEP_ID']} "
    f"uuid=GPU-{actual} logical_cuda=0",
    flush=True,
)
PY

# Deliberately do not use exec: the shell must retain ownership of the EXIT /
# signal traps so the private MPS daemon and namespace are always cleaned.
"$python_bin" "$gate" timing "$artifact_root" \
  --gpu 0 \
  --expected-gpu-uuid "$expected_gpu_uuid"
