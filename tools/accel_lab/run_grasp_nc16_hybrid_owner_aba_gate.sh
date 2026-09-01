#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
  echo "usage: $0 FRESH_OUTPUT_DIR" >&2
  exit 64
fi

readonly output_dir=$1
readonly repo=.
readonly python=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly driver="$repo/tools/accel_lab/grasp_nc16_hybrid_owner_aba_gate.py"
readonly allowed="$repo/output/optimization/crane5_accel_lab/grasp_nc16_hybrid_owner_aba/"
readonly expected_job_id=62495
readonly expected_uuid=GPU-72c40760-0a8c-35d5-450a-de42413b0031

[[ "$output_dir" == "$allowed"* && "$output_dir" != "${allowed%/}" ]] || {
  echo "output must be a fresh child of ${allowed%/}" >&2
  exit 64
}
[[ ! -e "$output_dir" && ! -L "$output_dir" ]] || {
  echo "refusing existing output: $output_dir" >&2
  exit 64
}
[[ ${SLURM_JOB_ID:-${SLURM_JOBID:-}} == "$expected_job_id" ]] || {
  echo "launcher is pinned to job $expected_job_id" >&2
  exit 65
}
[[ -n ${SLURM_STEP_ID:-} && ${SLURM_STEP_ID:-} != batch && ${SLURM_STEP_ID:-} != extern ]] || {
  echo "run inside one dedicated crane5 Slurm child step" >&2
  exit 66
}
(( ${SLURM_CPUS_PER_TASK:-0} == 60 )) || {
  echo "gate requires exactly 60 allocated CPUs" >&2
  exit 67
}

readonly step_ref="${expected_job_id}.${SLURM_STEP_ID}"
readonly step_record=$(scontrol show step -o "$step_ref")
[[ "$step_record" == *"NodeList=crane5"* && "$step_record" == *"State=RUNNING"* ]] || {
  echo "gate requires one running crane5 child step: $step_record" >&2
  exit 68
}
[[ " $step_record " =~ [[:space:]]TRES=[^[:space:]]*gres/gpu=1(,|[[:space:]]) ]] || {
  echo "StepTRES does not prove exactly one GPU: $step_record" >&2
  exit 69
}

mapfile -t visible_uuids < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
(( ${#visible_uuids[@]} == 1 )) && [[ ${visible_uuids[0]} == "$expected_uuid" ]] || {
  echo "expected only $expected_uuid, got ${visible_uuids[*]:-none}" >&2
  exit 70
}

# Keep the prefix accepted by the already-audited child environment validator.
readonly mps_root=$(mktemp -d "/tmp/dexonomy-mps-wide-lab-${expected_job_id}.XXXXXX")
chmod 700 "$mps_root"
export CUDA_MPS_PIPE_DIRECTORY="$mps_root/pipe"
export CUDA_MPS_LOG_DIRECTORY="$mps_root/log"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

mps_started=0
cleanup() {
  local status=$?
  trap - EXIT INT TERM
  if (( mps_started == 1 )); then
    CUDA_VISIBLE_DEVICES="$expected_uuid" \
      GPU_DEVICE_ORDINAL="$expected_uuid" \
      nvidia-cuda-mps-control <<<"quit" >/dev/null 2>&1 || true
  fi
  if [[ "$mps_root" == "/tmp/dexonomy-mps-wide-lab-${expected_job_id}."* && \
        "$mps_root" != "/tmp/dexonomy-mps-wide-lab-${expected_job_id}." ]]; then
    if ! rm -rf -- "$mps_root"; then
      echo "failed to remove private MPS directory: $mps_root" >&2
    fi
  else
    echo "refusing unsafe MPS cleanup target: $mps_root" >&2
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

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

cd "$repo"
"$python" "$driver" run "$output_dir" \
  --gpu 0 \
  --expected-gpu-uuid "$expected_uuid" \
  --owner-processes 15 \
  --owner-batch 2
