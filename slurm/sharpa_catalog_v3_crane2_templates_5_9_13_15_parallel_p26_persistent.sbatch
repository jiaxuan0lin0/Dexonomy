#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-tpl-c2-v3
#SBATCH --partition=debug
#SBATCH --nodelist=crane2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=104
#SBATCH --gres=gpu:4
#SBATCH --mem=257000M
#SBATCH --exclusive
#SBATCH --time=UNLIMITED
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=.
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err

set -euo pipefail

readonly repo=.
readonly env_root=~/miniconda3/envs/dexonomy-gpu
readonly python_bin="$env_root/bin/python"
readonly dexrun_bin="$env_root/bin/dexrun"
readonly dispatcher="$repo/tools/run_epoch_pipeline_family_dispatch.py"
readonly queue_runner="$repo/tools/run_template_parallel_queue.py"
readonly campaign_root="$repo/output/production/sharpa_dgn_full_e10_catalog_v3_onegpu"
readonly bootstrap_campaign="$repo/output/production/sharpa_dgn_full_e10_independent_r1"
readonly templates=5-9,13-15
readonly retry_seconds=300

readonly expected_template_sha=e3663d794459893dc6be0b8871de5bc5e291275f8b09f62714a498204a8503cf
readonly expected_dispatcher_sha=8f14bc20a4c158684a4326a3cd1f56dc772a5d9c7831e41112334aa0f0fc18cc
readonly expected_queue_sha=0f2a221851a0269108cdeda63b83afa1b2f2c656490702f48d9fcba410e32f03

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

mkdir -p "$repo/output/production" "$repo/output/slurm_logs"
cd "$repo"

preflight() {
  local actual
  [[ -x "$python_bin" && -x "$dexrun_bin" ]] || return 1
  [[ -f "$dispatcher" && -x "$queue_runner" ]] || return 1
  [[ -d "$bootstrap_campaign" && ! -L "$campaign_root" ]] || return 1
  [[ $(find assets/hand/sharpa/init_tmpl -maxdepth 1 -type f -name '*.npy' | awk 'END {print NR}') == 33 ]] || return 1
  actual=$(find assets/hand/sharpa/init_tmpl -maxdepth 1 -type f -name '*.npy' -print0 | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}') || return 1
  [[ "$actual" == "$expected_template_sha" ]] || return 1
  [[ $(sha256sum "$dispatcher" | awk '{print $1}') == "$expected_dispatcher_sha" ]] || return 1
  [[ $(sha256sum "$queue_runner" | awk '{print $1}') == "$expected_queue_sha" ]] || return 1
  [[ $(nvidia-smi --query-gpu=name --format=csv,noheader | awk 'END {print NR}') == 4 ]] || return 1
  nvidia-smi --query-gpu=name --format=csv,noheader | awk 'index($0, "Quadro RTX 8000") == 0 {exit 1}' || return 1
  "$python_bin" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 4; print("CUDA preflight:", [torch.cuda.get_device_name(i) for i in range(4)])' || return 1
}

echo "Parallel template supervisor: job=${SLURM_JOB_ID:-unknown} host=$(hostname) templates=$templates"
echo "Four lanes: 1 GPU + 26 CPUs each. Allocation survives SSH disconnects."

while true; do
  if ! preflight; then
    echo "Preflight failed; retaining allocation and retrying in ${retry_seconds}s." >&2
    sleep "$retry_seconds"
    continue
  fi
  set +e
  "$python_bin" "$queue_runner" \
    --templates "$templates" \
    --slots 4 \
    --cpus-per-template 26 \
    --mem-per-template-mb 64000 \
    --campaign-root "$campaign_root" \
    --bootstrap-campaign-root "$bootstrap_campaign" \
    --repo "$repo" \
    --python "$python_bin" \
    --dispatcher "$dispatcher" \
    --dexrun "$dexrun_bin" \
    --init-workers 24 \
    --eval-workers 24 \
    --processes-per-grasp-gpu 16 \
    --retry-seconds 60
  queue_status=$?
  set -e
  if [[ $queue_status -eq 0 ]] && preflight; then
    echo "Templates $templates completed successfully; releasing crane2."
    exit 0
  fi
  echo "Template queue exited $queue_status; retrying in ${retry_seconds}s." >&2
  sleep "$retry_seconds"
done
