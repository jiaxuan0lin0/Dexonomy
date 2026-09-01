#!/usr/bin/env bash
set -euo pipefail

readonly repository=.
readonly python=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly expected_job_id=62495
readonly expected_gpu_uuid=GPU-72c40760-0a8c-35d5-450a-de42413b0031

[[ ${SLURM_JOB_ID-} == "$expected_job_id" ]] || exit 2
[[ -n ${SLURM_STEP_ID-} && ${SLURM_STEP_ID-} != batch && ${SLURM_STEP_ID-} != extern ]] || exit 2
[[ ${SLURM_CPUS_PER_TASK-0} == 60 ]] || exit 2
[[ ${SLURM_GPUS_ON_NODE-} == 1 ]] || exit 2
[[ ${CUDA_VISIBLE_DEVICES-} == 0 && ${GPU_DEVICE_ORDINAL-} == 0 ]] || exit 2
[[ -n ${CUDA_MPS_PIPE_DIRECTORY-} && -n ${CUDA_MPS_LOG_DIRECTORY-} ]] || exit 2
[[ ${CUDA_MPS_PIPE_DIRECTORY} == /tmp/dexonomy-mps-v4-62495.*/* ]] || exit 2
(( $# == 1 )) || exit 2

export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$repository"
exec "$python" tools/accel_lab/grasp_forkserver_real_p48_gate.py \
  output/optimization/crane6_62357/scene_local_init_n64_e1_r1/init_data \
  output/optimization/crane6_62357/packed_init_n64_template8192_r1/manifest.json \
  output/optimization/crane6_62357/c5_packed_scene_local_cache1_p12_split8_benchmark_n64_21120/log/grasp/.hydra/config.yaml \
  "$1" \
  --reference-root output/optimization/crane5_accel_lab/grasp_worker_saturation/job62495_p24_p40_p24_packed_r1 \
  --r2-root output/optimization/crane5_accel_lab/grasp_forkserver_real_p40/job62495_real330_p40_r2 \
  --expected-gpu-uuid "$expected_gpu_uuid" --expected-job-id "$expected_job_id" \
  --expected-cpus 60 --workers 48 --mesh-cache-size 32 --startup-timeout 600
