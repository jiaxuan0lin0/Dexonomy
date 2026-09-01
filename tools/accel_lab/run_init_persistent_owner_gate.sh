#!/usr/bin/env bash
set -euo pipefail

readonly repository=.
readonly python_bin=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly expected_job_id=62495
readonly expected_gpu_uuid=GPU-72c40760-0a8c-35d5-450a-de42413b0031
readonly allowed_output_prefix=${repository}/output/optimization/crane5_accel_lab/init_persistent_owner
readonly allowed_bundle_prefix=${repository}/output/optimization/crane5_accel_lab/

if [[ $# -ne 2 ]]; then
  echo "usage: $0 FRESH_OUTPUT_ROOT EXISTING_B10_OBJECT_BUNDLE" >&2
  exit 64
fi
readonly output_root=$1
readonly object_bundle=$2

if [[ ${SLURM_JOB_ID:-} != ${expected_job_id} ]]; then
  echo "persistent init owner gate is pinned to Slurm job ${expected_job_id}" >&2
  exit 65
fi
if [[ -z ${SLURM_STEP_ID:-} || ${SLURM_STEP_ID:-} == batch || ${SLURM_STEP_ID:-} == extern ]]; then
  echo "run inside one dedicated Slurm child step, not batch/extern" >&2
  exit 66
fi
readonly step_gpus=${SLURM_STEP_GPUS:-}
if [[ -z ${step_gpus} || ${step_gpus} == *,* ]]; then
  echo "gate requires exactly one SLURM_STEP_GPUS entry" >&2
  exit 67
fi
if [[ ${CUDA_VISIBLE_DEVICES:-} != 0 ]]; then
  echo "fail-closed gate requires exactly CUDA_VISIBLE_DEVICES=0" >&2
  exit 68
fi
if (( ${SLURM_CPUS_PER_TASK:-0} != 8 )); then
  echo "gate requires exactly 8 CPUs, got ${SLURM_CPUS_PER_TASK:-unset}" >&2
  exit 69
fi
if [[ ${output_root} != "${allowed_output_prefix}"* ]]; then
  echo "output must stay below ${allowed_output_prefix}*" >&2
  exit 70
fi
if [[ -e ${output_root} || -L ${output_root} ]]; then
  echo "refusing to overwrite ${output_root}" >&2
  exit 71
fi
if [[ ${object_bundle} != "${allowed_bundle_prefix}"* || ! -f ${object_bundle} || -L ${object_bundle} ]]; then
  echo "real object bundle is absent or a symlink: ${object_bundle}" >&2
  exit 72
fi

readonly step_ref=${expected_job_id}.${SLURM_STEP_ID}
readonly step_record=$(scontrol show step -o "${step_ref}")
if [[ ${step_record} != *"NodeList=crane5"* || ${step_record} != *"State=RUNNING"* ]]; then
  echo "gate requires one running crane5 child step: ${step_record}" >&2
  exit 73
fi
readonly step_tres=$(sed -n 's/.* TRES=\([^ ]*\).*/\1/p' <<<"${step_record}")
if [[ ! ${step_tres} =~ (^|,)gres/gpu=1(,|$) ]]; then
  echo "StepTRES does not prove exactly one GPU: ${step_record}" >&2
  exit 74
fi

mapfile -t visible_uuids < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
if (( ${#visible_uuids[@]} != 1 )) || [[ ${visible_uuids[0]:-} != "${expected_gpu_uuid}" ]]; then
  echo "expected only ${expected_gpu_uuid}, got ${visible_uuids[*]:-none}" >&2
  exit 75
fi

cd "${repository}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8

exec "${python_bin}" tools/accel_lab/init_persistent_owner_gate.py driver \
  --output-root "${output_root}" \
  --object-bundle "${object_bundle}" \
  --object-logical-path epoch-000/block-000000.npy \
  --workers 8 \
  --seed 12 \
  --epoch 0 \
  --expected-gpu-uuid "${expected_gpu_uuid}" \
  --families 9_Palmar_Pinch 1_Large_Diameter 9_Palmar_Pinch \
  --minimum-speedup 1.05
