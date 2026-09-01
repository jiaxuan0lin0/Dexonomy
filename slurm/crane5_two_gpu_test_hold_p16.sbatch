#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-test-hold-c5
#SBATCH --partition=debug
#SBATCH --nodelist=crane5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:2
#SBATCH --mem=500G
#SBATCH --time=UNLIMITED
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=.
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err

set -euo pipefail

echo "Persistent crane5 test allocation: job=${SLURM_JOB_ID:-unknown} host=$(hostname)"
echo "Reserved resources: 2 GPUs, 32 CPUs (16/GPU), 500 GiB memory."
echo "No workload is started automatically; release only with manual scancel."
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

while true; do
  sleep 3600
done
