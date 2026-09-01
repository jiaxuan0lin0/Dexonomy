#!/usr/bin/env bash
set -euo pipefail

readonly repository=.
readonly python_bin=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly shared_cache=${repository}/output/optimization/crane5_accel_lab/init_filter_qp_segment_graph_multinc_suite_job62495_runtime_r1/shared_real_b10_object_block.pt
readonly expected_gpu_uuid=GPU-72c40760-0a8c-35d5-450a-de42413b0031

if [[ $# -ne 1 ]]; then
  echo "usage: $0 FRESH_OUTPUT_ROOT" >&2
  exit 64
fi

readonly output_root=$1

if [[ ${SLURM_JOB_ID:-} != 62495 ]]; then
  echo "NC10 retest is pinned to persistent job 62495" >&2
  exit 65
fi
if [[ -z ${SLURM_STEP_ID:-} ]]; then
  echo "refusing to run outside a Slurm child step" >&2
  exit 66
fi
if [[ ${CUDA_VISIBLE_DEVICES:-} != 0 ]]; then
  echo "NC10 retest requires exactly CUDA_VISIBLE_DEVICES=0" >&2
  exit 67
fi
if [[ -e ${output_root} ]]; then
  echo "refusing to overwrite ${output_root}" >&2
  exit 68
fi
if [[ ! -f ${shared_cache} ]]; then
  echo "missing immutable real-B10 shared cache ${shared_cache}" >&2
  exit 69
fi

cd "${repository}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

exec "${python_bin}" tools/accel_lab/init_filter_qp_segment_graph_gate.py \
  --output-root "${output_root}" \
  --family 11_Power_Sphere \
  --workers 8 \
  --seed 12 \
  --expected-gpu-uuid "${expected_gpu_uuid}" \
  --object-block-cache "${shared_cache}" \
  --abba-blocks 8
