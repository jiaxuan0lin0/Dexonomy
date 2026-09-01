#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
  echo "usage: $0 FRESH_ARTIFACT_ROOT" >&2
  exit 64
fi

readonly repo=.
readonly python=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly driver="$repo/tools/accel_lab/grasp_native_default_multiscene_h100_gate.py"
readonly artifact_root=$1
readonly allowed="$repo/output/optimization/crane5_accel_lab/grasp_native_default_multiscene_h100/"

[[ "$artifact_root" == "$allowed"* && "$artifact_root" != "${allowed%/}" ]] || {
  echo "artifact root must be a fresh child of ${allowed%/}" >&2
  exit 64
}
[[ ! -e "$artifact_root" && ! -L "$artifact_root" ]] || {
  echo "refusing existing artifact root: $artifact_root" >&2
  exit 64
}
[[ -n ${SLURM_JOB_ID:-} && -n ${SLURM_STEP_ID:-} ]] || {
  echo "run inside a dedicated Slurm child step" >&2
  exit 65
}
[[ ${SLURM_STEP_ID:-} != batch && ${SLURM_STEP_ID:-} != extern ]] || {
  echo "batch/extern is not an isolated child step" >&2
  exit 65
}

readonly step_record=$(scontrol show step -o "${SLURM_JOB_ID}.${SLURM_STEP_ID}")
[[ " $step_record " =~ [[:space:]]NodeList=crane5([[:space:]]|$) ]] || {
  echo "native gate is crane5-only: $step_record" >&2
  exit 66
}
[[ " $step_record " =~ [[:space:]]State=RUNNING([[:space:]]|$) ]] || {
  echo "Slurm child step is not RUNNING: $step_record" >&2
  exit 66
}
[[ " $step_record " =~ [[:space:]]TRES=[^[:space:]]*gres/gpu=1(,|[[:space:]]) ]] || {
  echo "child step must own exactly one GPU: $step_record" >&2
  exit 67
}

readonly physical_visible=${CUDA_VISIBLE_DEVICES:-}
[[ -n "$physical_visible" && "$physical_visible" != *,* ]] || {
  echo "gate requires exactly one cgroup-visible physical GPU" >&2
  exit 68
}
readonly gpu_row=$(
  nvidia-smi --id="$physical_visible" --query-gpu=name,uuid --format=csv,noheader
)
[[ "$gpu_row" == *H100* ]] || {
  echo "gate requires an H100; got $gpu_row" >&2
  exit 68
}
readonly expected_uuid=${gpu_row##*, }

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1
unset CUDA_MPS_ACTIVE_THREAD_PERCENTAGE

cd "$repo"
exec "$repo/tools/run_with_cuda_mps_v4.sh" \
  "$python" -B "$driver" run "$artifact_root" \
  --expected-uuid "$expected_uuid" \
  --timeout "${NATIVE_MULTISCENE_GATE_TIMEOUT_SECONDS:-900}"
