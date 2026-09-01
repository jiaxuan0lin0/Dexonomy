#!/usr/bin/env bash
set -euo pipefail

readonly repository=.
readonly python_bin=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly expected_gpu_uuid=GPU-72c40760-0a8c-35d5-450a-de42413b0031

if [[ $# -ne 1 ]]; then
  echo "usage: $0 FRESH_OUTPUT_ROOT" >&2
  exit 64
fi

readonly output_root=$1

if [[ ${SLURM_JOB_ID:-} != 62495 ]]; then
  echo "shape-bucket gate is pinned to persistent job 62495" >&2
  exit 65
fi
if [[ -z ${SLURM_STEP_ID:-} ]]; then
  echo "refusing to run outside an allocated Slurm child step" >&2
  exit 66
fi
if [[ ${CUDA_VISIBLE_DEVICES:-} != 0 ]]; then
  echo "gate requires exactly CUDA_VISIBLE_DEVICES=0" >&2
  exit 67
fi
if [[ -e ${output_root} ]]; then
  echo "refusing to overwrite ${output_root}" >&2
  exit 68
fi

cd "${repository}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

exec "${python_bin}" tools/accel_lab/init_filter_qp_shape_bucket_gate.py \
  --output-root "${output_root}" \
  --family 12_Precision_Disk \
  --workers 8 \
  --seed 12 \
  --expected-gpu-uuid "${expected_gpu_uuid}"
