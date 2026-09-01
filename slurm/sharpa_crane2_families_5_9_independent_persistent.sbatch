#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-sharpa-f05-09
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
readonly runner="$repo/tools/run_epoch_pipeline.py"
readonly family_wrapper="$repo/tools/run_epoch_pipeline_family_shard.py"
readonly dispatcher="$repo/tools/run_epoch_pipeline_family_dispatch.py"
readonly mps_wrapper="$repo/tools/run_with_cuda_mps.sh"
readonly exact_npy_helper="$repo/tools/exact_npy_dataset.py"
readonly campaign_root="$repo/output/production/sharpa_dgn_full_e10_independent_r1"
readonly retry_seconds=300
readonly selected_families=5-9

readonly expected_template_count=33
readonly expected_template_sha=e3663d794459893dc6be0b8871de5bc5e291275f8b09f62714a498204a8503cf
readonly expected_scene_count=34182
readonly expected_python_tree_sha=c93fea7cf834cbea153f312c157f943d9216396f876f131b165fb6a630525288
readonly expected_config_tree_sha=861d89b51a56e92a190f27a89818a06f7589058f7f5e6217eac96a98b0babd9b
readonly expected_hand_runtime_sha=5b57bb1fcc12a093311ea442b37c4b0d6f213b730e95c4f698cc1083168469aa
readonly expected_runner_sha=b45ca330a7578c37650f374f852ed5e4a5fb24fa516a17d63b070d60267d68c2
readonly expected_family_wrapper_sha=84d36eea1519993e942c501704306c02d80cbf67866543bb63e2f7d231a3c7b2
readonly expected_dispatcher_sha=527b37963908d79820ef725614e00fb54fd2575f9d624457f1f76acaf64e92b1
readonly expected_mps_wrapper_sha=36a9d9d4a0b613a0f87366ea8c2736c6cfbec1ed7f85f441b5f06d4f310e29cc
readonly expected_exact_npy_helper_sha=2593ba46af5a897191070c2d7d07ea41ccf3bfb02352a15541c26dbad75473f7
readonly expected_environment_sha=b1aafe938423f536849e6f18631a6137c0b5fd369b0ef3da7ca4ea730a96277c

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

check_equal() {
  local label=$1
  local expected=$2
  local actual=$3
  if [[ "$actual" != "$expected" ]]; then
    echo "PRECHECK FAILED: $label expected=$expected actual=$actual" >&2
    return 1
  fi
}

preflight() {
  local actual

  [[ ! -L "$campaign_root" ]] || { echo "PRECHECK FAILED: campaign root is a symlink" >&2; return 1; }
  [[ -x "$python_bin" && -x "$dexrun_bin" && -x "$mps_wrapper" ]] || return 1
  [[ -f "$runner" && -f "$family_wrapper" && -f "$dispatcher" && -f "$exact_npy_helper" ]] || return 1

  actual=$(find assets/hand/sharpa/init_tmpl -maxdepth 1 -type f -name '*.npy' | awk 'END {print NR}') || return 1
  check_equal template_count "$expected_template_count" "$actual" || return 1
  actual=$(find assets/hand/sharpa/init_tmpl -maxdepth 1 -type f -name '*.npy' -print0 | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}') || return 1
  check_equal original_template_sha "$expected_template_sha" "$actual" || return 1
  actual=$(find assets/object/DGN_5k/scene_cfg -type f -path '*/floating/*.npy' | awk 'END {print NR}') || return 1
  check_equal dgn_scene_count "$expected_scene_count" "$actual" || return 1

  actual=$(find dexonomy -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}') || return 1
  check_equal dexonomy_python_tree_sha "$expected_python_tree_sha" "$actual" || return 1
  actual=$(find dexonomy/config -type f \( -name '*.yaml' -o -name '*.yml' \) -print0 | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}') || return 1
  check_equal dexonomy_config_tree_sha "$expected_config_tree_sha" "$actual" || return 1
  actual=$(find assets/hand/sharpa -maxdepth 1 -type f \( -name '*.yaml' -o -name '*.xml' \) -print0 | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}') || return 1
  check_equal sharpa_runtime_asset_sha "$expected_hand_runtime_sha" "$actual" || return 1

  actual=$(sha256sum "$runner" | awk '{print $1}') || return 1
  check_equal epoch_runner_sha "$expected_runner_sha" "$actual" || return 1
  actual=$(sha256sum "$family_wrapper" | awk '{print $1}') || return 1
  check_equal family_wrapper_sha "$expected_family_wrapper_sha" "$actual" || return 1
  actual=$(sha256sum "$dispatcher" | awk '{print $1}') || return 1
  check_equal dispatcher_sha "$expected_dispatcher_sha" "$actual" || return 1
  actual=$(sha256sum "$mps_wrapper" | awk '{print $1}') || return 1
  check_equal mps_wrapper_sha "$expected_mps_wrapper_sha" "$actual" || return 1
  actual=$(sha256sum "$exact_npy_helper" | awk '{print $1}') || return 1
  check_equal exact_npy_helper_sha "$expected_exact_npy_helper_sha" "$actual" || return 1
  actual=$("$python_bin" -m pip freeze --all | sort | sha256sum | awk '{print $1}') || return 1
  check_equal dexonomy_gpu_environment_sha "$expected_environment_sha" "$actual" || return 1

  actual=$(nvidia-smi --query-gpu=name --format=csv,noheader | awk 'END {print NR}') || return 1
  check_equal visible_gpu_count 4 "$actual" || return 1
  if ! nvidia-smi --query-gpu=name --format=csv,noheader | awk 'index($0, "Quadro RTX 8000") == 0 {exit 1}'; then
    echo "PRECHECK FAILED: every allocated crane2 GPU must be a Quadro RTX 8000" >&2
    return 1
  fi
  "$python_bin" -c 'import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count() == 4; print("CUDA preflight:", [torch.cuda.get_device_name(i) for i in range(4)])'
}

all_selected_complete() {
  local family_id ordinal_pattern roots root
  for family_id in 5 6 7 8 9; do
    printf -v ordinal_pattern '%02d_*' "$family_id"
    mapfile -t roots < <(find "$campaign_root/families" -mindepth 1 -maxdepth 1 -type d -name "$ordinal_pattern" 2>/dev/null | sort)
    [[ ${#roots[@]} -eq 1 ]] || return 1
    root=${roots[0]}
    jq -e --argjson family_id "$family_id" '.kind == "dexonomy_whole_family_epoch_shard_v1" and .selected_ordinals == [$family_id] and .epochs == 10' "$root/.whole-family-shard.json" >/dev/null 2>&1 || return 1
    jq -e '.status == "completed" and .epochs == 10 and .admm_steps == 100 and .stage_mode == "barrier_all_gpus"' "$root/checkpoint.json" >/dev/null 2>&1 || return 1
  done
}

echo "Independent-family crane2 supervisor: job=${SLURM_JOB_ID:-unknown} host=$(hostname) families=$selected_families"
echo "Each family owns its own ten-epoch run root; SSH is not part of the allocation lifetime."

attempt=0
while true; do
  if ! preflight; then
    echo "Preflight is not clean; retaining the allocation and retrying in ${retry_seconds}s." >&2
    sleep "$retry_seconds"
    continue
  fi
  if all_selected_complete; then
    echo "Families 5-9 are independently complete; releasing crane2."
    exit 0
  fi

  attempt=$((attempt + 1))
  echo "Dispatch attempt $attempt starting at $(date --iso-8601=seconds)"
  set +e
  "$python_bin" "$dispatcher" \
    --campaign-root "$campaign_root" \
    --families "$selected_families" \
    --n-cfg 0 \
    --gpus 0,1,2,3 \
    --stage-mode barrier_all_gpus \
    --repo "$repo" \
    --dexrun "$dexrun_bin" \
    --init-workers 12 \
    --eval-workers 12 \
    --processes-per-grasp-gpu 16
  dispatch_status=$?
  set -e

  if [[ $dispatch_status -eq 0 ]] && preflight && all_selected_complete; then
    echo "Families 5-9 completed successfully; releasing crane2."
    exit 0
  fi
  echo "Dispatch exited with status $dispatch_status; retaining resources and retrying in ${retry_seconds}s." >&2
  sleep "$retry_seconds"
done
