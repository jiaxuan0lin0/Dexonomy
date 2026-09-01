#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
  echo "usage: $0 FRESH_ARTIFACT_ROOT" >&2
  exit 2
fi
if [[ -n ${SLURM_JOB_ID:-} || -n ${SLURM_JOBID:-} ]]; then
  echo "CPU/static gate must run outside Slurm" >&2
  exit 2
fi

readonly repo=.
readonly python=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly artifact_root=$1
readonly allowed="$repo/output/optimization/crane5_accel_lab/grasp_dual_h100_node/"

[[ "$artifact_root" == "$allowed"* && "$artifact_root" != "${allowed%/}" ]] || {
  echo "artifact root must be a fresh child of ${allowed%/}" >&2
  exit 2
}
[[ ! -e "$artifact_root" && ! -L "$artifact_root" ]] || {
  echo "refusing existing artifact root: $artifact_root" >&2
  exit 2
}

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1

cd "$repo"
exec "$python" tools/accel_lab/grasp_dual_h100_node_gate.py \
  cpu-fixture "$artifact_root"
