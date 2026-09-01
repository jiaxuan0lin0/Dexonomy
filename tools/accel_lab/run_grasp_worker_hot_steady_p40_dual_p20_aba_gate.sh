#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
  echo "usage: $0 FRESH_ARTIFACT_ROOT" >&2
  exit 64
fi

readonly repo=.
readonly python=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly driver="$repo/tools/accel_lab/grasp_worker_hot_steady_p40_dual_p20_aba_gate.py"
readonly artifact_root=$1
readonly allowed="$repo/output/optimization/crane5_accel_lab/grasp_worker_hot_steady_p40_dual_p20_aba/"
readonly expected_job_id=62495
readonly expected_uuid0=GPU-b9daad50-667a-1c57-34cf-c9fe27091507
readonly expected_uuid1=GPU-72c40760-0a8c-35d5-450a-de42413b0031
readonly expected_uuids="$expected_uuid0,$expected_uuid1"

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
  echo "gate requires exactly 60 CPUs in one task" >&2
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
  echo "GPU order must be $expected_uuids; got ${visible_uuids[*]}" >&2
  exit 70
}

readonly mps_root=$(mktemp -d "/tmp/dexonomy-mps-dual-lab-${expected_job_id}.hot40-dual20.XXXXXX")
chmod 700 "$mps_root"
readonly mps_pipe="$mps_root/pipe"
readonly mps_log="$mps_root/log"
export CUDA_MPS_PIPE_DIRECTORY="$mps_pipe"
export CUDA_MPS_LOG_DIRECTORY="$mps_log"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

mps_started=0
cleanup() {
  status=$?
  trap - EXIT INT TERM
  mps_safe_to_remove=0
  if (( mps_started == 1 )); then
    if ! CUDA_VISIBLE_DEVICES="$expected_uuids" \
      GPU_DEVICE_ORDINAL="$expected_uuids" \
      timeout 15s nvidia-cuda-mps-control <<<"quit" >/dev/null 2>&1; then
      echo "private MPS daemon did not confirm shutdown" >&2
      (( status != 0 )) || status=71
    else
      mps_safe_to_remove=1
    fi
  else
    mps_safe_to_remove=1
  fi
  # The pipe contains only this launcher's sockets and is removed after quit;
  # the small log directory is deliberately retained for failure auditing.
  if (( mps_safe_to_remove == 0 )); then
    echo "MPS pipe retained for recovery because shutdown was not confirmed: $mps_pipe" >&2
  elif [[ "$mps_pipe" == "/tmp/dexonomy-mps-dual-lab-${expected_job_id}.hot40-dual20."*/pipe ]]; then
    rm -rf -- "$mps_pipe"
  else
    echo "refusing to remove unexpected MPS pipe path: $mps_pipe" >&2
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

CUDA_VISIBLE_DEVICES="$expected_uuids" \
  GPU_DEVICE_ORDINAL="$expected_uuids" \
  nvidia-cuda-mps-control -d
mps_started=1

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
  --expected-gpu-uuids "$expected_uuids" \
  --timeout "${HOT_STEADY_TIMEOUT_SECONDS:-900}"
