#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.out
#
# One lane of a campaign (tools/production/campaign_lane.py): runs families one after another on the
# node, GPUs and CPUs this job got.  tools/production/campaign_watchdog.py submits and resubmits it from
# the repository root, with the lane's own sbatch options from campaign.json:
#
#   sbatch --job-name=<campaign>_lane_<lane> --partition=<partition> --time=<limit> --nodelist=<node> \
#     --gres=gpu:8 --cpus-per-task=100 --mem=220G slurm/dexonomy_campaign_lane.sbatch <campaign dir> <lane>
#
# DEXONOMY_REPO_ROOT: the repository, if the job is not submitted from its root.
# DEXONOMY_ENV:       the Python environment, if it is not the activated conda one.
set -euo pipefail

# Slurm runs a copy of this file, so its own location says nothing about the repository.
readonly repo=${DEXONOMY_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
readonly env_root=${DEXONOMY_ENV:-${CONDA_PREFIX:-}}
if [[ ! -f $repo/tools/production/campaign_lane.py ]]; then
  echo "$repo is not the Dexonomy repository: submit from its root or set DEXONOMY_REPO_ROOT" >&2
  exit 2
fi
if [[ -z $env_root || ! -x $env_root/bin/python ]]; then
  echo "no Python environment at '$env_root': activate it before sbatch or set DEXONOMY_ENV" >&2
  exit 2
fi
cd "$repo"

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
