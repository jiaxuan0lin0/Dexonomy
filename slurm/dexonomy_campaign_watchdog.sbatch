#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.out
#
# Keep the lanes of a campaign running.  Submit from the repository root, with the conda environment
# activated.  The lanes use the same repository and environment as this job; their partition, time limit
# and resources come from campaign.json, or from SBATCH_PARTITION and SBATCH_TIMELIMIT:
#
#   mkdir -p output/slurm_logs   # Slurm does not create it, and the job fails without it
#   sbatch --job-name=<prefix>_watchdog --partition=<partition> --time=<limit> \
#     slurm/dexonomy_campaign_watchdog.sbatch <campaign dir>
#
# DEXONOMY_REPO_ROOT: the repository, if the job is not submitted from its root.
# DEXONOMY_ENV:       the Python environment, if it is not the activated conda one.
set -euo pipefail

# Slurm runs a copy of this file, so its own location says nothing about the repository.
readonly repo=${DEXONOMY_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
readonly env_root=${DEXONOMY_ENV:-${CONDA_PREFIX:-}}
if [[ ! -f $repo/tools/production/campaign_watchdog.py ]]; then
  echo "$repo is not the Dexonomy repository: submit from its root or set DEXONOMY_REPO_ROOT" >&2
  exit 2
fi
if [[ -z $env_root || ! -x $env_root/bin/python ]]; then
  echo "no Python environment at '$env_root': activate it before sbatch or set DEXONOMY_ENV" >&2
  exit 2
fi
cd "$repo"

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec "$env_root/bin/python" -I "$repo/tools/production/campaign_watchdog.py" --campaign "$1" "${@:2}"
