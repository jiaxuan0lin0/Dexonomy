#!/usr/bin/env bash
set -euo pipefail

readonly repository=.
readonly python_bin=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly probe=${repository}/tools/accel_lab/init_matcher_warp_capture_probe.py

if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "usage: $0 FRESH_OUTPUT_PREFIX [EXPECTED_JOB_ID] [EXPECTED_GPU_UUID]" >&2
  exit 64
fi

readonly output_prefix=$1
readonly expected_job_id=${2:-62495}
readonly expected_gpu_uuid=${3:-72c40760-0a8c-35d5-450a-de42413b0031}

if [[ ${SLURM_JOB_ID:-${SLURM_JOBID:-}} != "${expected_job_id}" ]]; then
  echo "probe is pinned to Slurm job ${expected_job_id}" >&2
  exit 65
fi
if [[ -z ${SLURM_STEP_ID:-} || ${SLURM_STEP_ID:-} == batch || ${SLURM_STEP_ID:-} == extern ]]; then
  echo "run this launcher inside one fresh Slurm child step" >&2
  exit 66
fi
if [[ $(hostname -s) != crane5 ]]; then
  echo "probe is pinned to crane5" >&2
  exit 67
fi
if [[ -z ${CUDA_VISIBLE_DEVICES:-} || ${CUDA_VISIBLE_DEVICES} == *,* ]]; then
  echo "probe requires exactly one logical CUDA_VISIBLE_DEVICES entry" >&2
  exit 68
fi
if [[ -z ${SLURM_STEP_GPUS:-} || ${SLURM_STEP_GPUS} == *,* ]]; then
  echo "probe requires exactly one SLURM_STEP_GPUS entry" >&2
  exit 69
fi

readonly suffixes=(
  minimal_official
  minimal_duplicate_wrapper
  dex_forward_original
  dex_forward_reuse_active
  dex_autograd_reuse_active
  matcher_reuse_active
)
for suffix in "${suffixes[@]}"; do
  if [[ -e ${output_prefix}__${suffix} ]]; then
    echo "refusing to overwrite ${output_prefix}__${suffix}" >&2
    exit 70
  fi
done

cd "${repository}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8

run_layer() {
  local suffix=$1
  local layer=$2
  local variant=$3
  local expectation=$4
  "${python_bin}" "${probe}" \
    --output-root "${output_prefix}__${suffix}" \
    --layer "${layer}" \
    --variant "${variant}" \
    --expect "${expectation}" \
    --expected-job-id "${expected_job_id}" \
    --expected-gpu-uuid "${expected_gpu_uuid}"
}

# Every command is a fresh process.  The two negative controls are successful
# only when they reproduce Warp's precise stream-registry failure.
run_layer minimal_official minimal official pass
run_layer minimal_duplicate_wrapper minimal duplicate_wrapper known_stream_failure
run_layer dex_forward_original dex_forward original known_stream_failure
run_layer dex_forward_reuse_active dex_forward reuse_active pass
run_layer dex_autograd_reuse_active dex_autograd reuse_active pass
run_layer matcher_reuse_active matcher reuse_active pass

echo "layered reports: ${output_prefix}__{${suffixes[*]}}/report.json"
