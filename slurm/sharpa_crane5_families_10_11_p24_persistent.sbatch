#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-sharpa-f10-11
#SBATCH --partition=debug
#SBATCH --nodelist=crane5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=80
#SBATCH --gres=gpu:2
#SBATCH --mem=500G
#SBATCH --time=UNLIMITED
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=.
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err

set -euo pipefail

readonly repo=.
readonly env_root=~/miniconda3/envs/dexonomy-gpu
readonly python_bin="$env_root/bin/python"
readonly dexrun_bin="$env_root/bin/dexrun"
readonly dispatcher="$repo/tools/run_epoch_pipeline_family_dispatch.py"
readonly campaign_root="$repo/output/production/sharpa_dgn_full_e10_independent_r1"
readonly retry_seconds=300

export LC_ALL=C
export LANG=C
export CONDA_PREFIX="$env_root"
export PATH="$env_root/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
unset PYTHONHOME PYTHONPATH

mkdir -p "$repo/output/production" "$repo/output/slurm_logs"
cd "$repo"

echo "Independent-family crane5 supervisor: job=${SLURM_JOB_ID:-unknown} host=$(hostname) families=10-11"
echo "Resources: 2 GPUs, 80 CPUs, 24 grasp workers/GPU; SSH is not part of the allocation lifetime."

while true; do
  if ! "$python_bin" - <<'PY'
import subprocess
import torch

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 2
names = [torch.cuda.get_device_name(i) for i in range(2)]
assert all("H100" in name for name in names), names
print("CUDA preflight:", names)
PY
  then
    echo "CUDA preflight failed; retaining resources and retrying in ${retry_seconds}s." >&2
    sleep "$retry_seconds"
    continue
  fi

  set +e
  "$python_bin" "$dispatcher" \
    --campaign-root "$campaign_root" \
    --families 10-11 \
    --n-cfg 0 \
    --gpus 0,1 \
    --stage-mode barrier_all_gpus \
    --repo "$repo" \
    --dexrun "$dexrun_bin" \
    --init-workers 24 \
    --eval-workers 24 \
    --processes-per-grasp-gpu 24
  dispatch_status=$?
  set -e

  if [[ $dispatch_status -eq 0 ]]; then
    echo "Families 10-11 completed successfully; releasing crane5."
    exit 0
  fi
  echo "Dispatch exited with status $dispatch_status; retaining resources and retrying in ${retry_seconds}s." >&2
  sleep "$retry_seconds"
done
