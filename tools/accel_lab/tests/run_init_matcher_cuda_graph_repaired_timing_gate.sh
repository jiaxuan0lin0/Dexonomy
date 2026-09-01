#!/usr/bin/env bash
set -euo pipefail

readonly repository=.
readonly python_bin=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly gate=${repository}/tools/accel_lab/tests/init_matcher_cuda_graph_repaired_timing_gate.py

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 FRESH_OUTPUT_ROOT [10|20]" >&2
  exit 64
fi

readonly output_root=$1
readonly scenes=${2:-10}
readonly expected_job_id=62495
readonly expected_gpu_uuid=72c40760-0a8c-35d5-450a-de42413b0031

if [[ ${SLURM_JOB_ID:-${SLURM_JOBID:-}} != "${expected_job_id}" ]]; then
  echo "gate is pinned to Slurm job ${expected_job_id}" >&2
  exit 65
fi
if [[ -z ${SLURM_STEP_ID:-} || ${SLURM_STEP_ID:-} == batch || ${SLURM_STEP_ID:-} == extern ]]; then
  echo "run this launcher inside one fresh Slurm child step" >&2
  exit 66
fi
if [[ $(hostname -s) != crane5 ]]; then
  echo "gate is pinned to crane5" >&2
  exit 67
fi
if [[ -z ${CUDA_VISIBLE_DEVICES:-} || ${CUDA_VISIBLE_DEVICES} == *,* ]]; then
  echo "gate requires exactly one logical CUDA_VISIBLE_DEVICES entry" >&2
  exit 68
fi
if [[ -z ${SLURM_STEP_GPUS:-} || ${SLURM_STEP_GPUS} == *,* ]]; then
  echo "gate requires exactly one SLURM_STEP_GPUS entry" >&2
  exit 69
fi
if [[ ${scenes} != 10 && ${scenes} != 20 ]]; then
  echo "scene count must be 10 or 20 so every real block remains canonical B=10" >&2
  exit 70
fi
if [[ -e ${output_root} ]]; then
  echo "refusing to overwrite ${output_root}" >&2
  exit 71
fi

cd "${repository}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8

exec "${python_bin}" "${gate}" \
  --output-root "${output_root}" \
  --family 26_Sphere_4_Finger \
  --scenes "${scenes}" \
  --workers 8 \
  --seed 12 \
  --expected-job-id "${expected_job_id}" \
  --expected-gpu-uuid "${expected_gpu_uuid}"
