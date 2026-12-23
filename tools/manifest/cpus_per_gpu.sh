#!/usr/bin/env bash
# Print --cpus-per-task for the one-GPU tasks of this Slurm allocation.
#
#   usage: tools/manifest/cpus_per_gpu.sh GPU_COUNT
#
# CPUS_PER_GPU sets it.  The default is the allocation's physical cores divided by the GPUs:
# the tasks run with --hint=nomultithread, so Slurm gives them one CPU per core.
set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^[1-9][0-9]*$ ]]; then
  echo "usage: $0 GPU_COUNT" >&2
  exit 2
fi
gpu_count=$1

if [[ -n "${CPUS_PER_GPU:-}" ]]; then
  [[ "$CPUS_PER_GPU" =~ ^[1-9][0-9]*$ ]] || { echo "invalid CPUS_PER_GPU" >&2; exit 2; }
  echo "$CPUS_PER_GPU"
  exit 0
fi

cpus=${SLURM_JOB_CPUS_PER_NODE:-}
cpus=${cpus%%[(,]*}  # "128(x2)" or "128,64": the first node
threads=$(sinfo --noheader --Node --nodes="${SLURM_JOB_NODELIST:-}" --format=%Z | awk 'NR == 1 { print $1 }')
if [[ ! "$cpus" =~ ^[1-9][0-9]*$ || ! "$threads" =~ ^[1-9][0-9]*$ ]]; then
  echo "cannot read the CPUs of this allocation from Slurm: set CPUS_PER_GPU" >&2
  exit 2
fi
per_gpu=$((cpus / threads / gpu_count))
echo "$((per_gpu > 0 ? per_gpu : 1))"
