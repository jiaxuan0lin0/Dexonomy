#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
  echo "usage: $0 FRESH_ARTIFACT_ROOT" >&2
  exit 2
fi

readonly repo=.
readonly python=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly artifact_root=$1
readonly expected_job_id=62495
readonly allowed="$repo/output/optimization/crane5_accel_lab/grasp_dual_h100_node/"

[[ "$artifact_root" == "$allowed"* && "$artifact_root" != "${allowed%/}" ]] || {
  echo "artifact root must be a fresh child of ${allowed%/}" >&2
  exit 2
}
[[ ! -e "$artifact_root" && ! -L "$artifact_root" ]] || {
  echo "refusing existing artifact root: $artifact_root" >&2
  exit 2
}
[[ ${SLURM_JOB_ID:-${SLURM_JOBID:-}} == "$expected_job_id" ]] || {
  echo "Slurm job mismatch" >&2
  exit 2
}
[[ -n ${SLURM_STEP_ID:-} && ${SLURM_STEP_ID:-} != batch && ${SLURM_STEP_ID:-} != extern ]] || {
  echo "run inside one dedicated crane5 Slurm step" >&2
  exit 2
}
(( ${SLURM_CPUS_PER_TASK:-0} == 60 )) || {
  echo "dual H100 gate requires exactly 60 CPUs" >&2
  exit 2
}
readonly step_ref="${expected_job_id}.${SLURM_STEP_ID}"
readonly step_record=$(scontrol show step -o "$step_ref")
[[ "$step_record" == *"NodeList=crane5"* ]] || {
  echo "dual H100 gate is crane5-only: $step_record" >&2
  exit 2
}
[[ " $step_record " =~ [[:space:]]State=RUNNING([[:space:]]|$) ]] || {
  echo "Slurm step is not RUNNING: $step_record" >&2
  exit 2
}
[[ " $step_record " =~ [[:space:]]TRES=[^[:space:]]*gres/gpu=2(,|[[:space:]]) ]] || {
  echo "Slurm step does not prove exactly two GPUs: $step_record" >&2
  exit 2
}

readonly physical_visible=${CUDA_VISIBLE_DEVICES:-}
IFS=',' read -r -a physical_tokens <<< "$physical_visible"
(( ${#physical_tokens[@]} == 2 )) || {
  echo "dual H100 gate requires exactly two cgroup-visible GPUs" >&2
  exit 2
}

# Resolve each Slurm-visible token in its CUDA order, then start MPS by UUID.
# UUID visibility avoids a second ordinal remap inside the MPS server.
visible_uuids=()
for physical_token in "${physical_tokens[@]}"; do
  mapfile -t token_uuids < <(
    nvidia-smi --id="$physical_token" --query-gpu=uuid --format=csv,noheader
  )
  (( ${#token_uuids[@]} == 1 )) || {
    echo "cannot resolve one UUID for visible GPU token $physical_token" >&2
    exit 2
  }
  visible_uuids+=("${token_uuids[0]}")
done
(( ${#visible_uuids[@]} == 2 )) || {
  echo "expected exactly two cgroup-visible UUIDs" >&2
  exit 2
}
[[ ${visible_uuids[0]} != "${visible_uuids[1]}" ]] || {
  echo "visible GPU UUIDs are not distinct" >&2
  exit 2
}
readonly expected_uuids="${visible_uuids[0]},${visible_uuids[1]}"

readonly mps_root=$(mktemp -d "/tmp/dexonomy-mps-dual-lab-${expected_job_id}.XXXXXX")
chmod 700 "$mps_root"
export CUDA_MPS_PIPE_DIRECTORY="$mps_root/pipe"
export CUDA_MPS_LOG_DIRECTORY="$mps_root/log"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

mps_started=0
cleanup() {
  status=$?
  trap - EXIT INT TERM
  if (( mps_started == 1 )); then
    CUDA_VISIBLE_DEVICES="$expected_uuids" \
      GPU_DEVICE_ORDINAL="$expected_uuids" \
      nvidia-cuda-mps-control <<<"quit" >/dev/null 2>&1 || true
  fi
  echo "dual H100 lab MPS logs: $CUDA_MPS_LOG_DIRECTORY" >&2
  exit "$status"
}
trap cleanup EXIT INT TERM

CUDA_VISIBLE_DEVICES="$expected_uuids" \
  GPU_DEVICE_ORDINAL="$expected_uuids" \
  nvidia-cuda-mps-control -d
mps_started=1

export CUDA_VISIBLE_DEVICES=0,1
export GPU_DEVICE_ORDINAL=0,1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1

cd "$repo"
"$python" tools/accel_lab/grasp_dual_h100_node_gate.py run \
  "$artifact_root" \
  --expected-job-id "$expected_job_id" \
  --expected-gpu-uuids "$expected_uuids" \
  --startup-timeout 180
