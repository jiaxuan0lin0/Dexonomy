#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-crane0
#SBATCH --partition=debug
#SBATCH --nodelist=crane0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=74
#SBATCH --mem=256000M
#SBATCH --gres=gpu:5
#SBATCH --time=UNLIMITED
#SBATCH --chdir=.
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err

set -euo pipefail
readonly repo=.
exec bash "$repo/tools/run_with_node_local_runtime.sh" \
  ~/.cache/dexonomy-env-stage/dexonomy-gpu-exact-20260915.tar.zst \
  80a630260b0a81d3865e6c38ccc15339c18d9af1b87c8160a45eef0fedde91b6 -- \
  ~/miniconda3/envs/dexonomy-gpu/bin/python \
  "$repo/tools/run_crane0_combined_recovery.py"
