#!/usr/bin/env bash
set -euo pipefail

parent_job_id="${1:-62495}"
repo=.
python_bin=~/miniconda3/envs/dexonomy-gpu/bin/python

exec srun \
  --jobid="${parent_job_id}" \
  --exact \
  --exclusive \
  --gres=none \
  --nodes=1 \
  --ntasks=1 \
  --cpus-per-task=8 \
  --mem=80G \
  --cpu-bind=cores \
  --chdir="${repo}" \
  env \
    CUDA_VISIBLE_DEVICES= \
    MUJOCO_GL=egl \
    PYTHONHASHSEED=0 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    "${python_bin}" tools/accel_lab/processed_template_bank_gate.py \
      --catalog output/production/sharpa_dgn_full_e10_catalog_v3_onegpu/families/25_26_Sphere_4_Finger/template_catalog/catalogs/epoch-000000.json \
      --template-name 26_Sphere_4_Finger \
      --initial assets/hand/sharpa/init_tmpl/26_Sphere_4_Finger.npy \
      --output output/optimization/crane5_accel_lab/processed_template_bank_real512_job62495_r2 \
      --records 512 \
      --incremental-records 32 \
      --workers 4 \
      --production-log output/production/sharpa_dgn_full_e10_catalog_v3_onegpu/families/25_26_Sphere_4_Finger/epochs/epoch_01/orchestrator_logs/init_17.log
