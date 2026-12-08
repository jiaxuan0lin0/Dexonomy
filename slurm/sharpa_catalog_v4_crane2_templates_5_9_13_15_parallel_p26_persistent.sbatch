#!/usr/bin/env bash
# DRAFT ONLY: do not submit until the v4 production gate is approved.
#SBATCH --job-name=dexonomy-tpl-c2-v4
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
readonly v4_dispatcher="$repo/tools/run_epoch_pipeline_family_dispatch_v4.py"
readonly v4_family_shard="$repo/tools/run_epoch_pipeline_family_shard_v4.py"
readonly v4_mps_wrapper="$repo/tools/run_with_cuda_mps_v4.sh"
readonly queue_runner="$repo/tools/run_template_parallel_queue.py"
readonly legacy_dispatcher="$repo/tools/run_epoch_pipeline_family_dispatch.py"
readonly legacy_family_shard="$repo/tools/run_epoch_pipeline_family_shard.py"
readonly legacy_epoch_runner="$repo/tools/run_epoch_pipeline.py"
readonly legacy_mps_wrapper="$repo/tools/run_with_cuda_mps.sh"
readonly smoke="$repo/output/optimization/production_resume_validation/mps_spawn_cuda_warp_smoke.py"
readonly campaign_root="$repo/output/production/sharpa_dgn_full_e10_catalog_v3_onegpu"
readonly bootstrap_campaign="$repo/output/production/sharpa_dgn_full_e10_independent_r1"
readonly template_dir="$repo/assets/hand/sharpa/init_tmpl"
readonly templates=5-9,13-15
readonly slots=4
readonly cpus_per_template=26
readonly retry_seconds=300

readonly expected_template_sha=e3663d794459893dc6be0b8871de5bc5e291275f8b09f62714a498204a8503cf
readonly expected_v4_dispatcher_sha=69e5f52b0591c49bd9e3b033e37b08890d9781e697a8254d89768ef20e12aaba
readonly expected_v4_family_shard_sha=ec686aaedbd1a2799ac3fae635413b56ca1c45c9de0bfa5983f7902a01f38c73
readonly expected_v4_mps_sha=27ef945a5ce53a6411a486e2633100521829406b50aa8eb37de14231ef79c64e
readonly expected_queue_sha=0f2a221851a0269108cdeda63b83afa1b2f2c656490702f48d9fcba410e32f03
readonly expected_legacy_dispatcher_sha=8f14bc20a4c158684a4326a3cd1f56dc772a5d9c7831e41112334aa0f0fc18cc
readonly expected_legacy_family_shard_sha=c7378d1ffe891713194e23cf60f4ca3f15f0f55e112db5fa974dafdab6175202
readonly expected_legacy_epoch_runner_sha=be7ac8c0fe2835bbac6c990baaa8e409d2825317bd02e958f95c23ac048299d6
readonly expected_legacy_mps_sha=36a9d9d4a0b613a0f87366ea8c2736c6cfbec1ed7f85f441b5f06d4f310e29cc
readonly expected_smoke_sha=ef26e62958f61e4b5712b11caf57ab76f0d18641f48ad1ef2f870b3af0db487d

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

check_regular_hash() {
  local path=$1
  local expected=$2
  local actual
  if [[ ! -f "$path" || -L "$path" ]]; then
    echo "Pinned input is not a regular non-symlink file: $path" >&2
    return 1
  fi
  actual=$(sha256sum -- "$path" | awk '{print $1}') || return 1
  if [[ "$actual" != "$expected" ]]; then
    echo "Pinned SHA mismatch: $path expected=$expected actual=$actual" >&2
    return 1
  fi
}

verify_pinned_inputs() {
  local actual_template_sha
  [[ -x "$python_bin" && -x "$dexrun_bin" ]] || return 1
  [[ -x "$v4_dispatcher" && -x "$v4_family_shard" ]] || return 1
  [[ -x "$v4_mps_wrapper" && -x "$queue_runner" ]] || return 1
  [[ -d "$campaign_root" && ! -L "$campaign_root" ]] || return 1
  [[ -d "$bootstrap_campaign" && ! -L "$bootstrap_campaign" ]] || return 1
  [[ -d "$template_dir" && ! -L "$template_dir" ]] || return 1
  [[ $(find assets/hand/sharpa/init_tmpl -maxdepth 1 -type f -name '*.npy' | awk 'END {print NR}') == 33 ]] || return 1
  actual_template_sha=$(find assets/hand/sharpa/init_tmpl -maxdepth 1 -type f -name '*.npy' -print0 | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}') || return 1
  [[ "$actual_template_sha" == "$expected_template_sha" ]] || {
    echo "Original 33-template SHA mismatch" >&2
    return 1
  }
  check_regular_hash "$v4_dispatcher" "$expected_v4_dispatcher_sha" || return 1
  check_regular_hash "$v4_family_shard" "$expected_v4_family_shard_sha" || return 1
  check_regular_hash "$v4_mps_wrapper" "$expected_v4_mps_sha" || return 1
  check_regular_hash "$queue_runner" "$expected_queue_sha" || return 1
  check_regular_hash "$legacy_dispatcher" "$expected_legacy_dispatcher_sha" || return 1
  check_regular_hash "$legacy_family_shard" "$expected_legacy_family_shard_sha" || return 1
  check_regular_hash "$legacy_epoch_runner" "$expected_legacy_epoch_runner_sha" || return 1
  check_regular_hash "$legacy_mps_wrapper" "$expected_legacy_mps_sha" || return 1
  check_regular_hash "$smoke" "$expected_smoke_sha" || return 1
  grep -Fq '"op.grasp.qp_backend": "clarabel_cpu"' "$legacy_epoch_runner" || return 1
  grep -Fq '"op.grasp.runtime_backend": "exact_cache"' "$legacy_epoch_runner" || return 1
}

verify_allocation() {
  local gpu_count
  [[ -n "${SLURM_JOB_ID:-}" ]] || return 1
  [[ $(hostname -s) == crane2 ]] || return 1
  gpu_count=$(nvidia-smi --query-gpu=name --format=csv,noheader | awk 'END {print NR}') || return 1
  [[ "$gpu_count" == "$slots" ]] || return 1
  nvidia-smi --query-gpu=name --format=csv,noheader | awk 'index($0, "Quadro RTX 8000") == 0 {exit 1}' || return 1
  "$python_bin" -c "import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == $slots; print('CUDA preflight:', [torch.cuda.get_device_name(i) for i in range($slots)])" || return 1
}

smoke_allocation_gpus() {
  local visible=${CUDA_VISIBLE_DEVICES:-}
  local gpu_id unique_count
  local -a gpu_ids=()
  [[ -n "$visible" ]] || return 1
  IFS=',' read -r -a gpu_ids <<<"$visible"
  [[ ${#gpu_ids[@]} -eq $slots ]] || return 1
  unique_count=$(printf '%s\n' "${gpu_ids[@]}" | sort -u | awk 'END {print NR}') || return 1
  [[ "$unique_count" == "$slots" ]] || return 1
  for gpu_id in "${gpu_ids[@]}"; do
    [[ -n "$gpu_id" && "$gpu_id" != *[[:space:]]* ]] || return 1
    echo "v4 spawn Torch/Warp smoke: allocation-local GPU ID $gpu_id"
    timeout --signal=TERM 180s env \
      CUDA_VISIBLE_DEVICES="$gpu_id" \
      GPU_DEVICE_ORDINAL="$gpu_id" \
      "$v4_mps_wrapper" "$python_bin" "$smoke" || return 1
  done
}

preflight() {
  verify_pinned_inputs && verify_allocation && smoke_allocation_gpus
}

run_queue() {
  "$python_bin" "$queue_runner" \
    --templates "$templates" \
    --slots "$slots" \
    --cpus-per-template "$cpus_per_template" \
    --mem-per-template-mb 64000 \
    --campaign-root "$campaign_root" \
    --bootstrap-campaign-root "$bootstrap_campaign" \
    --repo "$repo" \
    --python "$python_bin" \
    --dispatcher "$v4_dispatcher" \
    --dexrun "$dexrun_bin" \
    --init-workers 24 \
    --eval-workers 24 \
    --processes-per-grasp-gpu 16 \
    --retry-seconds 60 \
    "$@"
}

retain_allocation() {
  echo "Templates $templates completed; retaining crane2 until manual scancel."
  while true; do sleep 3600; done
}

# v4 only fixes strict resume and allocation-local MPS remapping.  The frozen
# runner remains clarabel_cpu/exact_cache.  A GPU-QP sidecar requires a new v5
# only after its independent production gate; no unverified switch belongs here.
if [[ "${DEXONOMY_V4_DRY_RUN:-0}" == 1 ]]; then
  verify_pinned_inputs
  run_queue --dry-run
  echo "Dry run only: no Slurm workload was submitted or started."
  exit 0
fi
[[ "${DEXONOMY_V4_DRY_RUN:-0}" == 0 ]] || {
  echo "DEXONOMY_V4_DRY_RUN must be 0 or 1" >&2
  exit 2
}

echo "v4 template supervisor: job=${SLURM_JOB_ID:-unknown} host=$(hostname) templates=$templates"
echo "Four lanes: 1 GPU + 26 CPUs each; persistent across SSH disconnects."
while true; do
  if ! preflight; then
    echo "Strict v4 preflight failed; queue is locked and will retry in ${retry_seconds}s." >&2
    sleep "$retry_seconds"
    continue
  fi
  set +e
  run_queue
  queue_status=$?
  set -e
  if [[ $queue_status -eq 0 ]] && verify_pinned_inputs; then
    retain_allocation
  fi
  echo "Template queue exited $queue_status; retrying after a fresh preflight in ${retry_seconds}s." >&2
  sleep "$retry_seconds"
done
