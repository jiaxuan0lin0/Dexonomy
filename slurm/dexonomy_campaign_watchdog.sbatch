#!/usr/bin/env bash
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=UNLIMITED
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=.
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.out
#
#   sbatch --job-name=<prefix>_watchdog --nodelist=crane2 slurm/dexonomy_campaign_watchdog.sbatch <campaign dir>
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec ~/miniconda3/envs/dexonomy-gpu/bin/python -I \
  tools/production/campaign_watchdog.py --campaign "$1" "${@:2}"
