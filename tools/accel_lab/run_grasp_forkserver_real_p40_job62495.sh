#!/usr/bin/env bash
set -euo pipefail

readonly repository=.
readonly python=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly expected_job_id=62495
readonly expected_cpus=60
readonly expected_gpu_uuid=GPU-72c40760-0a8c-35d5-450a-de42413b0031
readonly logical_input_root="$repository/output/optimization/crane6_62357/scene_local_init_n64_e1_r1/init_data"
readonly packed_manifest="$repository/output/optimization/crane6_62357/packed_init_n64_template8192_r1/manifest.json"
readonly profile_config="$repository/output/optimization/crane6_62357/c5_packed_scene_local_cache1_p12_split8_benchmark_n64_21120/log/grasp/.hydra/config.yaml"
readonly reference_root="$repository/output/optimization/crane5_accel_lab/grasp_worker_saturation/job62495_p24_p40_p24_packed_r1"
readonly r2_root="$repository/output/optimization/crane5_accel_lab/grasp_forkserver_real_p40/job62495_real330_p40_r2"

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
if [[ ${SLURM_GPUS_ON_NODE-} != 1 ]]; then
  echo "expected exactly one step GPU, got SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE-<unset>}" >&2
  exit 2
fi
if [[ ${CUDA_VISIBLE_DEVICES-} != 0 || ${GPU_DEVICE_ORDINAL-} != 0 ]]; then
  echo "private MPS client must see only allocation-local logical GPU 0" >&2
  exit 2
fi
if [[ -z ${CUDA_MPS_PIPE_DIRECTORY-} || -z ${CUDA_MPS_LOG_DIRECTORY-} ]]; then
  echo "private CUDA MPS v4 directories are required" >&2
  exit 2
fi
if [[ ! -d ${CUDA_MPS_PIPE_DIRECTORY} || ! -d ${CUDA_MPS_LOG_DIRECTORY} ]]; then
  echo "private CUDA MPS directories do not exist" >&2
  exit 2
fi
if [[ ${CUDA_MPS_PIPE_DIRECTORY} != /tmp/dexonomy-mps-v4-62495.*/* ]]; then
  echo "unexpected MPS namespace: ${CUDA_MPS_PIPE_DIRECTORY}" >&2
  exit 2
fi
if (( $# != 1 )); then
  echo "usage: $0 FRESH_ARTIFACT_ROOT" >&2
  exit 2
fi
readonly artifact_root=$1

export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "$repository"
exec "$python" tools/accel_lab/grasp_forkserver_real_p40_gate.py \
  "$logical_input_root" \
  "$packed_manifest" \
  "$profile_config" \
  "$artifact_root" \
  --reference-root "$reference_root" \
  --r2-root "$r2_root" \
  --expected-gpu-uuid "$expected_gpu_uuid" \
  --expected-job-id "$expected_job_id" \
  --expected-cpus "$expected_cpus" \
  --workers 40 \
  --mesh-cache-size 32 \
  --startup-timeout 600
