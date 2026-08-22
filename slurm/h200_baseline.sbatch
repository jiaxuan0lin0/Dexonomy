#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-h200-baseline
#SBATCH --partition=debug
#SBATCH --nodelist=crane7
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:1
#SBATCH --mem=773574M
#SBATCH --exclusive
#SBATCH --time=7-00:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

process_per_gpu=${PROCESS_PER_GPU:-4}
manifest=${MANIFEST:-benchmarks/manifests/h200_smoke_264.json}
exp_name=${EXP_NAME:-h200_smoke_p${process_per_gpu}}

exec benchmarks/run_h200_baseline.sh \
    "$process_per_gpu" "$manifest" "$exp_name"
