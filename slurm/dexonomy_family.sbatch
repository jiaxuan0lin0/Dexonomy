#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-family
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err
#
# Run or resume one Sharpa family on whatever node, GPUs and CPUs the job got.
# Submit from the repository root, with the conda environment activated.
# Resources are chosen at submission; the runner sizes every stage from them:
#
#   mkdir -p output/slurm_logs   # Slurm does not create it, and the job fails without it
#   sbatch --partition=<partition> --time=<limit> --gres=gpu:4 --cpus-per-task=128 --mem=0 --exclusive \
#     slurm/dexonomy_family.sbatch \
#     --run-root output/production/<campaign>/families/32_33_Inferior_Pincer \
#     --family 32 --epoch-limit 5
#
#   # two GPUs, 64 CPUs:            --gres=gpu:2 --cpus-per-task=64
#   # only some allocated GPUs:     append  --gpus 0,2
#
# All arguments go to tools/production/run_family.py.  Stages read Python, assets and code
# from node-local copies (tools/production/run_node_local.sh).  A failed attempt is retried
# up to DEXONOMY_ATTEMPTS times; committed epochs, packed init, and on the same
# node also local init records and grasp/eval progress, are reused.
#
# DEXONOMY_REPO_ROOT: the repository, if the job is not submitted from its root.
# DEXONOMY_ENV:       the Python environment, if it is not the activated conda one.
set -euo pipefail

# Slurm runs a copy of this file, so its own location says nothing about the repository.
readonly repo=${DEXONOMY_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
readonly env_root=${DEXONOMY_ENV:-${CONDA_PREFIX:-}}
if [[ ! -f $repo/tools/production/run_family.py ]]; then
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

attempts=${DEXONOMY_ATTEMPTS:-3}
for ((attempt = 1; attempt <= attempts; attempt++)); do
  echo "[$(date '+%F %T')] attempt $attempt/$attempts on $(hostname -s):" \
    "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} cpus=$(env -u OMP_NUM_THREADS nproc) args: $*"
  status=0
  "$repo/tools/production/run_node_local.sh" "$env_root/bin/python" "$repo/tools/production/run_family.py" "$@" \
    || status=$?
  case $status in
    0) exit 0 ;;
    2 | 143) exit "$status" ;;  # invalid run/arguments, or stopped by a signal
  esac
  echo "[$(date '+%F %T')] attempt $attempt exited with $status" >&2
  if (( attempt < attempts )); then sleep 120; fi
done
exit 1
