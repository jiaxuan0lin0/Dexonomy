#!/usr/bin/env bash
set -euo pipefail

readonly repository=.
readonly python=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly expected_job_id=62495
readonly expected_cpus=60

if [[ ${SLURM_JOB_ID-} != "$expected_job_id" ]]; then
  echo "expected SLURM_JOB_ID=$expected_job_id, got ${SLURM_JOB_ID-<unset>}" >&2
  exit 2
fi
if [[ -z ${SLURM_STEP_ID-} || ${SLURM_STEP_ID-} == batch || ${SLURM_STEP_ID-} == extern ]]; then
  echo "a dedicated srun child step is required" >&2
  exit 2
fi
if [[ ${SLURM_CPUS_PER_TASK-0} != "$expected_cpus" ]]; then
  echo "expected exact SLURM_CPUS_PER_TASK=$expected_cpus, got ${SLURM_CPUS_PER_TASK-0}" >&2
  exit 2
fi
if [[ -n ${SLURM_STEP_GPUS-} ]]; then
  echo "CPU-only gate must not own a Slurm GPU: ${SLURM_STEP_GPUS}" >&2
  exit 2
fi
if [[ -n ${CUDA_VISIBLE_DEVICES-} ]]; then
  echo "CPU-only gate requires an empty CUDA_VISIBLE_DEVICES" >&2
  exit 2
fi
for name in GPU_DEVICE_ORDINAL CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; do
  if [[ -n ${!name-} ]]; then
    echo "CPU-only gate forbids $name=${!name}" >&2
    exit 2
  fi
done

if (( $# != 1 )); then
  echo "usage: $0 FRESH_OUTPUT_ROOT" >&2
  exit 2
fi
readonly output_root=$1

export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "$repository"
exec "$python" tools/accel_lab/grasp_worker_startup_40_cpu_aba.py \
  --output-root "$output_root" \
  --expected-job-id "$expected_job_id" \
  --expected-cpus "$expected_cpus" \
  --workers 40 \
  --tasks 400 \
  --readiness-timeout 600 \
  --phase-timeout 900 \
  --minimum-speedup 1.05
