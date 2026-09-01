#!/usr/bin/env bash
set -euo pipefail

readonly repository=.
readonly python_bin=~/miniconda3/envs/dexonomy-gpu/bin/python

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 FRESH_OUTPUT_ROOT [10|20]" >&2
  exit 64
fi

readonly output_root=$1
readonly scenes=${2:-20}

if [[ -z ${SLURM_STEP_ID:-} ]]; then
  echo "refusing to run outside an allocated Slurm child step" >&2
  exit 65
fi
if [[ -z ${CUDA_VISIBLE_DEVICES:-} ]]; then
  echo "CUDA_VISIBLE_DEVICES is empty" >&2
  exit 66
fi
if [[ ${scenes} != 10 && ${scenes} != 20 ]]; then
  echo "scene count must be 10 or 20 so every real block remains B=10" >&2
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

exec "${python_bin}" tools/accel_lab/init_matcher_cuda_graph_gate.py \
  --output-root "${output_root}" \
  --family 26_Sphere_4_Finger \
  --scenes "${scenes}" \
  --workers 8 \
  --seed 12
