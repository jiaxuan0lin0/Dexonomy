#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
  echo "usage: $0 FRESH_ARTIFACT_ROOT" >&2
  exit 64
fi

readonly repo=.
readonly python=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly driver="$repo/tools/accel_lab/grasp_worker_hot_steady_mps_active10_p40_screen.py"
readonly artifact_root=$1
readonly allowed="$repo/output/optimization/crane5_accel_lab/grasp_worker_hot_steady_mps_active10_p40/"
readonly expected_job_id=62495
# Parent 62495 owns GRES IDX1-2; its one-GPU child step receives IDX2.
readonly expected_uuid=GPU-72c40760-0a8c-35d5-450a-de42413b0031
readonly active_thread_percentage=10

[[ "$artifact_root" == "$allowed"* && "$artifact_root" != "${allowed%/}" ]] || {
  echo "artifact root must be a fresh child of ${allowed%/}" >&2
  exit 64
}
[[ ! -e "$artifact_root" && ! -L "$artifact_root" ]] || {
  echo "refusing existing artifact root: $artifact_root" >&2
  exit 64
}
[[ ${SLURM_JOB_ID:-${SLURM_JOBID:-}} == "$expected_job_id" ]] || {
  echo "launcher is pinned to Slurm job $expected_job_id" >&2
  exit 65
}
[[ -n ${SLURM_STEP_ID:-} && ${SLURM_STEP_ID:-} != batch && ${SLURM_STEP_ID:-} != extern ]] || {
  echo "run inside one dedicated crane5 Slurm child step" >&2
  exit 66
}
(( ${SLURM_CPUS_PER_TASK:-0} == 60 )) || {
  echo "screen requires exactly 60 CPUs in one task" >&2
  exit 67
}

readonly step_ref="${expected_job_id}.${SLURM_STEP_ID}"
readonly step_record=$(scontrol show step -o "$step_ref")
[[ " $step_record " =~ [[:space:]]NodeList=crane5([[:space:]]|$) ]] || {
  echo "screen is crane5-only: $step_record" >&2
  exit 68
}
[[ " $step_record " =~ [[:space:]]State=RUNNING([[:space:]]|$) ]] || {
  echo "Slurm step is not RUNNING: $step_record" >&2
  exit 68
}
[[ " $step_record " =~ [[:space:]]TRES=[^[:space:]]*cpu=60(,|[[:space:]]) ]] || {
  echo "StepTRES does not prove cpu=60: $step_record" >&2
  exit 69
}
[[ " $step_record " =~ [[:space:]]TRES=[^[:space:]]*mem=500G(,|[[:space:]]) ]] || {
  echo "StepTRES does not prove mem=500G: $step_record" >&2
  exit 69
}
[[ " $step_record " =~ [[:space:]]TRES=[^[:space:]]*gres/gpu=1(,|[[:space:]]) ]] || {
  echo "StepTRES does not prove gres/gpu=1: $step_record" >&2
  exit 69
}

readonly physical_visible=${CUDA_VISIBLE_DEVICES:-}
IFS=',' read -r -a physical_tokens <<< "$physical_visible"
(( ${#physical_tokens[@]} == 1 )) || {
  echo "screen requires exactly one cgroup-visible GPU" >&2
  exit 70
}
mapfile -t visible_uuids < <(
  nvidia-smi --id="${physical_tokens[0]}" --query-gpu=uuid --format=csv,noheader
)
(( ${#visible_uuids[@]} == 1 )) && [[ ${visible_uuids[0]} == "$expected_uuid" ]] || {
  echo "screen requires $expected_uuid; got ${visible_uuids[*]:-none}" >&2
  exit 70
}

readonly mps_root=$(mktemp -d "/tmp/dexonomy-mps-v4-${expected_job_id}.active10-p40.XXXXXX")
chmod 700 "$mps_root"
readonly mps_pipe="$mps_root/pipe"
readonly mps_log="$mps_root/log"
export CUDA_MPS_PIPE_DIRECTORY="$mps_pipe"
export CUDA_MPS_LOG_DIRECTORY="$mps_log"
export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="$active_thread_percentage"
mkdir -p "$mps_pipe" "$mps_log"

mps_started=0
cleanup() {
  status=$?
  trap - EXIT INT TERM
  mps_safe_to_remove=0
  if (( mps_started == 1 )); then
    if ! CUDA_VISIBLE_DEVICES="$expected_uuid" \
      GPU_DEVICE_ORDINAL="$expected_uuid" \
      CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="$active_thread_percentage" \
      timeout 15s nvidia-cuda-mps-control <<<"quit" >/dev/null 2>&1; then
      echo "private MPS daemon did not confirm shutdown" >&2
      (( status != 0 )) || status=71
    else
      mps_safe_to_remove=1
    fi
  else
    mps_safe_to_remove=1
  fi
  if (( mps_safe_to_remove == 0 )); then
    echo "MPS pipe retained for recovery: $mps_pipe" >&2
  elif [[ "$mps_pipe" == "/tmp/dexonomy-mps-v4-${expected_job_id}.active10-p40."*/pipe ]]; then
    rm -rf -- "$mps_pipe"
  else
    echo "refusing to remove unexpected MPS pipe: $mps_pipe" >&2
    (( status != 0 )) || status=72
  fi
  echo "private MPS logs retained at $mps_log" >&2
  exit "$status"
}
signal_exit() {
  readonly signal_status=$1
  trap - INT TERM
  exit "$signal_status"
}
trap cleanup EXIT
trap 'signal_exit 130' INT
trap 'signal_exit 143' TERM

# The active-thread limit is already exported here, before the daemon exists.
CUDA_VISIBLE_DEVICES="$expected_uuid" \
  GPU_DEVICE_ORDINAL="$expected_uuid" \
  CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="$active_thread_percentage" \
  nvidia-cuda-mps-control -d
mps_started=1

# Every probe, forkserver and worker inherits the same value before CUDA context.
export CUDA_VISIBLE_DEVICES=0
export GPU_DEVICE_ORDINAL=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="$active_thread_percentage"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1

cd "$repo"
"$python" "$driver" run "$artifact_root" \
  --timeout "${MPS_ACTIVE5_TIMEOUT_SECONDS:-900}"
