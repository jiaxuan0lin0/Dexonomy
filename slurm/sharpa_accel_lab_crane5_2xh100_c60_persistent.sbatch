#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-accel-lab
#SBATCH --partition=debug
#SBATCH --nodelist=crane5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=60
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

cd "$repo"

host_name=$(hostname -s)
cpu_count=${SLURM_CPUS_PER_TASK:-0}
gpu_names=$(nvidia-smi --query-gpu=name --format=csv,noheader)
gpu_count=$(awk 'END {print NR}' <<<"$gpu_names")
echo "Acceleration-lab preflight: host=$host_name cpus=$cpu_count gpus=$gpu_count"
printf '%s\n' "$gpu_names"
[[ "$host_name" == crane5 ]] || {
  echo "Expected crane5, got $host_name" >&2
  exit 1
}
[[ "$cpu_count" == 60 ]] || {
  echo "Expected SLURM_CPUS_PER_TASK=60, got $cpu_count" >&2
  exit 1
}
[[ "$gpu_count" == 2 ]] || {
  echo "Expected exactly two visible GPUs, got $gpu_count" >&2
  exit 1
}
awk 'index($0, "H100") == 0 {exit 1}' <<<"$gpu_names" || {
  echo "A visible GPU is not an H100" >&2
  exit 1
}
"$env_root/bin/python" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 2; print([torch.cuda.get_device_name(i) for i in range(2)])'

echo "Persistent acceleration lab ready: job=${SLURM_JOB_ID} host=$(hostname -s) allocated_cpus=${SLURM_CPUS_PER_TASK}"
echo "The allocation is intentionally retained until manual scancel."
while true; do
  sleep 3600
done
