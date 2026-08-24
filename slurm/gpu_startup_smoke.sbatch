#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-gpu-smoke
#SBATCH --nodes=1
#SBATCH --nodelist=crane5
#SBATCH --gres=gpu:3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=/tmp/dexonomy-gpu-smoke-%j.out
#SBATCH --error=/tmp/dexonomy-gpu-smoke-%j.err
set -euo pipefail

gpu_count=${1:-3}
expected_gpu=${2:-H100}
repo=${DEXONOMY_REPO_ROOT:-.}
python_bin=${DEXONOMY_PYTHON:-~/miniconda3/envs/dexonomy-h200/bin/python}

[[ "$gpu_count" =~ ^[0-9]+$ && "$gpu_count" -gt 0 ]] || { echo "invalid GPU_COUNT" >&2; exit 2; }
cd "$repo"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

srun --nodes=1 --ntasks="$gpu_count" --cpus-per-task=4 --gpus-per-task=1 \
  --gpu-bind=single:1 --kill-on-bad-exit=1 --exact \
  "$python_bin" tools/gpu_startup_smoke.py --expected-gpu "$expected_gpu"
