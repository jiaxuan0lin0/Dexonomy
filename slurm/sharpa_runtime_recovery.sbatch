#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-recovery
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=UNLIMITED
#SBATCH --chdir=.
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err

set -euo pipefail
[[ $# == 4 ]] || { echo "expected ARCHIVE SHA256 PROFILE TEMPLATES" >&2; exit 64; }
readonly repo=.
echo "Recovery allocation: job=$SLURM_JOB_ID node=$(hostname) profile=$3 templates=$4"
exec bash "$repo/tools/run_with_node_local_runtime.sh" "$1" "$2" -- \
  bash "$repo/tools/run_sharpa_recovery_queue.sh" "$3" "$4"
