#!/usr/bin/env bash
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=UNLIMITED
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=.
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.out
#
# One lane of a campaign (tools/production/campaign_lane.py): runs families one after another on the
# node, GPUs and CPUs this job got.  Submitted and resubmitted by tools/production/campaign_watchdog.py:
#
#   sbatch --job-name=<campaign>_lane_<lane> --nodelist=crane0 --gres=gpu:8 --cpus-per-task=100 \
#     --mem=220G slurm/dexonomy_campaign_lane.sbatch <campaign dir> <lane>
set -euo pipefail

readonly repo=.
readonly env_root=~/miniconda3/envs/dexonomy-gpu

export LC_ALL=C LANG=C
export CONDA_PREFIX=$env_root
export PATH="$env_root/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$repo
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
unset PYTHONHOME

echo "[$(date '+%F %T')] lane $2 on $(hostname -s): CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" \
  "cpus=$(env -u OMP_NUM_THREADS nproc) restart=${SLURM_RESTART_COUNT:-0}"
# exec: SIGTERM from scancel/requeue reaches the lane, which stops run_family cleanly.
exec "$env_root/bin/python" "$repo/tools/production/campaign_lane.py" --campaign "$1" --lane "$2"
