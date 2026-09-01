#!/usr/bin/env bash
set -euo pipefail

readonly repository=.
readonly python_bin=~/miniconda3/envs/dexonomy-gpu/bin/python

if [[ $# -ne 1 ]]; then
  echo "usage: $0 FRESH_OUTPUT_ROOT" >&2
  exit 64
fi
readonly output_root=$1

if [[ -z ${SLURM_STEP_ID:-} ]]; then
  echo "refusing to run outside an allocated Slurm child step" >&2
  exit 65
fi
if [[ ${CUDA_VISIBLE_DEVICES:-} != 0 ]]; then
  echo "fail-closed gate requires exactly CUDA_VISIBLE_DEVICES=0" >&2
  exit 66
fi
if [[ -e ${output_root} ]]; then
  echo "refusing to overwrite ${output_root}" >&2
  exit 67
fi

cd "${repository}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

exec "${python_bin}" tools/accel_lab/init_object_shared_pack_gate.py \
  --output-root "${output_root}" \
  --family 12_Precision_Disk \
  --scenes 20 \
  --workers 8 \
  --seed 12 \
  --gpu-full-output
