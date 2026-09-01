#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
  echo "usage: $0 FRESH_ARTIFACT_ROOT" >&2
  exit 64
fi

readonly repo=.
readonly python=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly driver="$repo/tools/accel_lab/grasp_worker_hot_steady_dual_fullwave_p40_gate.py"
readonly artifact_root=$1
readonly allowed="$repo/output/optimization/crane5_accel_lab/grasp_worker_hot_steady_dual_fullwave_p40/"
readonly expected_job_id=62495
readonly expected_uuid0=GPU-b9daad50-667a-1c57-34cf-c9fe27091507
readonly expected_uuid1=GPU-72c40760-0a8c-35d5-450a-de42413b0031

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
  echo "full-wave p40 gate requires exactly 60 CPUs" >&2
  exit 67
}

readonly step_ref="${expected_job_id}.${SLURM_STEP_ID}"
readonly step_record=$(scontrol show step -o "$step_ref")
[[ " $step_record " =~ [[:space:]]NodeList=crane5([[:space:]]|$) ]] || {
  echo "gate is crane5-only: $step_record" >&2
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
[[ " $step_record " =~ [[:space:]]TRES=[^[:space:]]*gres/gpu=2(,|[[:space:]]) ]] || {
  echo "StepTRES does not prove gres/gpu=2: $step_record" >&2
  exit 69
}

readonly physical_visible=${CUDA_VISIBLE_DEVICES:-}
IFS=',' read -r -a physical_tokens <<< "$physical_visible"
(( ${#physical_tokens[@]} == 2 )) || {
  echo "gate requires exactly two cgroup-visible GPUs" >&2
  exit 70
}
visible_uuids=()
for physical_token in "${physical_tokens[@]}"; do
  mapfile -t token_uuids < <(
    nvidia-smi --id="$physical_token" --query-gpu=uuid --format=csv,noheader
  )
  (( ${#token_uuids[@]} == 1 )) || {
    echo "cannot resolve one UUID for visible GPU token $physical_token" >&2
    exit 70
  }
  visible_uuids+=("${token_uuids[0]}")
done
[[ ${visible_uuids[0]} == "$expected_uuid0" && ${visible_uuids[1]} == "$expected_uuid1" ]] || {
  echo "GPU order mismatch: ${visible_uuids[*]}" >&2
  exit 70
}

readonly mps_root0=$(mktemp -d "/tmp/dexonomy-mps-dual-fullwave-lab-${expected_job_id}.gpu0.XXXXXX")
readonly mps_root1=$(mktemp -d "/tmp/dexonomy-mps-dual-fullwave-lab-${expected_job_id}.gpu1.XXXXXX")
chmod 700 "$mps_root0" "$mps_root1"
readonly mps_pipe0="$mps_root0/pipe"
readonly mps_pipe1="$mps_root1/pipe"
readonly mps_log0="$mps_root0/log"
readonly mps_log1="$mps_root1/log"
mkdir -p "$mps_pipe0" "$mps_pipe1" "$mps_log0" "$mps_log1"

mps_started0=0
mps_started1=0
cleanup() {
  status=$?
  trap - EXIT INT TERM
  for lane in 1 0; do
    if (( lane == 0 )); then
      lane_started=$mps_started0
      lane_uuid=$expected_uuid0
      lane_pipe=$mps_pipe0
      lane_log=$mps_log0
      lane_pattern="/tmp/dexonomy-mps-dual-fullwave-lab-${expected_job_id}.gpu0."*/pipe
    else
      lane_started=$mps_started1
      lane_uuid=$expected_uuid1
      lane_pipe=$mps_pipe1
      lane_log=$mps_log1
      lane_pattern="/tmp/dexonomy-mps-dual-fullwave-lab-${expected_job_id}.gpu1."*/pipe
    fi
    lane_safe_to_remove=0
    if (( lane_started == 1 )); then
      if ! CUDA_VISIBLE_DEVICES="$lane_uuid" \
        GPU_DEVICE_ORDINAL="$lane_uuid" \
        CUDA_MPS_PIPE_DIRECTORY="$lane_pipe" \
        CUDA_MPS_LOG_DIRECTORY="$lane_log" \
        timeout 15s nvidia-cuda-mps-control <<<"quit" >/dev/null 2>&1; then
        echo "GPU $lane private MPS daemon did not confirm shutdown" >&2
        (( status != 0 )) || status=71
      else
        lane_safe_to_remove=1
      fi
    else
      lane_safe_to_remove=1
    fi
    if (( lane_safe_to_remove == 0 )); then
      echo "GPU $lane MPS pipe retained for recovery: $lane_pipe" >&2
    elif [[ "$lane_pipe" == $lane_pattern ]]; then
      rm -rf -- "$lane_pipe"
    else
      echo "refusing unexpected GPU $lane MPS pipe path: $lane_pipe" >&2
      (( status != 0 )) || status=72
    fi
    echo "GPU $lane private MPS logs retained at $lane_log" >&2
  done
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

CUDA_VISIBLE_DEVICES="$expected_uuid0" \
  GPU_DEVICE_ORDINAL="$expected_uuid0" \
  CUDA_MPS_PIPE_DIRECTORY="$mps_pipe0" \
  CUDA_MPS_LOG_DIRECTORY="$mps_log0" \
  nvidia-cuda-mps-control -d
mps_started0=1
CUDA_VISIBLE_DEVICES="$expected_uuid1" \
  GPU_DEVICE_ORDINAL="$expected_uuid1" \
  CUDA_MPS_PIPE_DIRECTORY="$mps_pipe1" \
  CUDA_MPS_LOG_DIRECTORY="$mps_log1" \
  nvidia-cuda-mps-control -d
mps_started1=1

export DEXONOMY_MPS_PIPE_GPU0=$mps_pipe0
export DEXONOMY_MPS_PIPE_GPU1=$mps_pipe1
export DEXONOMY_MPS_LOG_GPU0=$mps_log0
export DEXONOMY_MPS_LOG_GPU1=$mps_log1
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
export CUDA_VISIBLE_DEVICES=0,1
export GPU_DEVICE_ORDINAL=0,1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1

cd "$repo"
"$python" "$driver" run "$artifact_root" \
  --timeout "${DUAL_FULLWAVE_P40_TIMEOUT_SECONDS:-1200}"
