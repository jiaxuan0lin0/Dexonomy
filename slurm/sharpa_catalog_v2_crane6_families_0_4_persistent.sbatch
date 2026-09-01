#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-catv2-f00-04
#SBATCH --partition=debug
#SBATCH --nodelist=crane6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=60
#SBATCH --gres=gpu:4
#SBATCH --mem=535398M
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
readonly exact_pack_helper="$repo/tools/exact_npy_pack.py"
readonly catalog_writer="$repo/tools/template_catalog.py"
readonly catalog_reader="$repo/dexonomy/util/template_catalog.py"
readonly packed_reader="$repo/dexonomy/util/packed_dataset.py"
readonly campaign_root="$repo/output/production/sharpa_dgn_full_e10_catalog_v2"
readonly bootstrap_campaign="$repo/output/production/sharpa_dgn_full_e10_independent_r1"
readonly bootstrap_family="$bootstrap_campaign/families/00_1_Large_Diameter"
readonly retry_seconds=300

readonly expected_template_count=33
readonly expected_template_sha=e3663d794459893dc6be0b8871de5bc5e291275f8b09f62714a498204a8503cf
readonly expected_scene_count=34182
readonly expected_python_tree_sha=09d1d24daef6bc65445f340f8c51ecd77ec00c2436a8bed5dc38f9af2eb329f5
readonly expected_config_tree_sha=861d89b51a56e92a190f27a89818a06f7589058f7f5e6217eac96a98b0babd9b
readonly expected_hand_runtime_sha=5b57bb1fcc12a093311ea442b37c4b0d6f213b730e95c4f698cc1083168469aa
readonly expected_runner_sha=be7ac8c0fe2835bbac6c990baaa8e409d2825317bd02e958f95c23ac048299d6
readonly expected_family_wrapper_sha=c7378d1ffe891713194e23cf60f4ca3f15f0f55e112db5fa974dafdab6175202
readonly expected_dispatcher_sha=8f14bc20a4c158684a4326a3cd1f56dc772a5d9c7831e41112334aa0f0fc18cc
readonly expected_mps_wrapper_sha=36a9d9d4a0b613a0f87366ea8c2736c6cfbec1ed7f85f441b5f06d4f310e29cc
readonly expected_exact_npy_helper_sha=2593ba46af5a897191070c2d7d07ea41ccf3bfb02352a15541c26dbad75473f7
readonly expected_exact_pack_sha=4273d9f7586841014a6f42aed7ef54cd3e89c31573f668fe253c0cb96d2e1adb
readonly expected_catalog_writer_sha=1c24ed659d63347028506ea7d668ca89422bf22f85cf2e56d0ede355c42e0f89
readonly expected_catalog_reader_sha=83606920b09fc50d248476d68a3b74ac2632768c0137b14149bce37afc9230d4
readonly expected_packed_reader_sha=88526ae228996cf1d47ab9726ab52af710da57ce9cf38d9bfb80ca6d9a1b5cfd
readonly expected_environment_sha=b1aafe938423f536849e6f18631a6137c0b5fd369b0ef3da7ca4ea730a96277c
readonly expected_bootstrap_checkpoint_sha=a2674b40b8fa5ba01e4186c2e017ffb283063d8d5a39a851d67893f8ecb89c89
readonly expected_bootstrap_manifest_sha=8120acdf68829201dc5ac54972575c5ece1ec3dc3765150b4447134fed1fe711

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
  [[ ! -L "$campaign_root" && ! -L "$bootstrap_campaign" ]] || return 1
  [[ -x "$python_bin" && -x "$dexrun_bin" && -x "$mps_wrapper" ]] || return 1
  [[ -f "$runner" && -f "$family_wrapper" && -f "$dispatcher" ]] || return 1
  [[ -f "$exact_npy_helper" && -f "$exact_pack_helper" ]] || return 1
  [[ -f "$catalog_writer" && -f "$catalog_reader" && -f "$packed_reader" ]] || return 1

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

  check_equal epoch_runner_sha "$expected_runner_sha" "$(sha256sum "$runner" | awk '{print $1}')" || return 1
  check_equal family_wrapper_sha "$expected_family_wrapper_sha" "$(sha256sum "$family_wrapper" | awk '{print $1}')" || return 1
  check_equal dispatcher_sha "$expected_dispatcher_sha" "$(sha256sum "$dispatcher" | awk '{print $1}')" || return 1
  check_equal mps_wrapper_sha "$expected_mps_wrapper_sha" "$(sha256sum "$mps_wrapper" | awk '{print $1}')" || return 1
  check_equal exact_npy_helper_sha "$expected_exact_npy_helper_sha" "$(sha256sum "$exact_npy_helper" | awk '{print $1}')" || return 1
  check_equal exact_pack_sha "$expected_exact_pack_sha" "$(sha256sum "$exact_pack_helper" | awk '{print $1}')" || return 1
  check_equal catalog_writer_sha "$expected_catalog_writer_sha" "$(sha256sum "$catalog_writer" | awk '{print $1}')" || return 1
  check_equal catalog_reader_sha "$expected_catalog_reader_sha" "$(sha256sum "$catalog_reader" | awk '{print $1}')" || return 1
  check_equal packed_reader_sha "$expected_packed_reader_sha" "$(sha256sum "$packed_reader" | awk '{print $1}')" || return 1
  actual=$("$python_bin" -m pip freeze --all | sort | sha256sum | awk '{print $1}') || return 1
  check_equal dexonomy_gpu_environment_sha "$expected_environment_sha" "$actual" || return 1

  check_equal bootstrap_checkpoint_sha "$expected_bootstrap_checkpoint_sha" "$(sha256sum "$bootstrap_family/epochs/epoch_00/checkpoint.json" | awk '{print $1}')" || return 1
  check_equal bootstrap_manifest_sha "$expected_bootstrap_manifest_sha" "$(sha256sum "$bootstrap_family/template_snapshots/epoch_00/manifest.json" | awk '{print $1}')" || return 1
  "$python_bin" -c 'import json,sys; value=json.load(open(sys.argv[1])); assert value["status"] == "completed" and value["epoch"] == 0 and value["counts"]["published_templates_total"] == 182822' "$bootstrap_family/epochs/epoch_00/checkpoint.json" || return 1

  check_equal visible_gpu_count 4 "$(nvidia-smi --query-gpu=name --format=csv,noheader | awk 'END {print NR}')" || return 1
  nvidia-smi --query-gpu=name --format=csv,noheader | awk 'index($0, "H100") == 0 {exit 1}' || return 1
  "$python_bin" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 4; print([torch.cuda.get_device_name(i) for i in range(4)])' || return 1
}

all_selected_complete() {
  "$python_bin" -c '
import json, sys
from pathlib import Path
root = Path(sys.argv[1]) / "families"
for ordinal in map(int, sys.argv[2:]):
    matches = list(root.glob(f"{ordinal:02d}_*"))
    assert len(matches) == 1
    shard = json.load(open(matches[0] / ".whole-family-shard.json"))
    final = json.load(open(matches[0] / "checkpoint.json"))
    assert shard["selected_ordinals"] == [ordinal] and shard["epochs"] == 10
    assert final["status"] == "completed" and final["epochs"] == 10
    assert final["admm_steps"] == 100 and final["stage_mode"] == "barrier_all_gpus"
    assert final["template_feedback"] == "append_only_exact_catalog_v1"
' "$campaign_root" 0 1 2 3 4 >/dev/null 2>&1
}

retain_completed_allocation() {
  echo "Families 0-4 are complete; retaining crane6 until this job is manually cancelled."
  while true; do
    sleep 3600
  done
}

echo "Catalog-v2 crane6 supervisor: job=${SLURM_JOB_ID:-unknown} host=$(hostname) families=0-4"
echo "The allocation is owned by Slurm and survives SSH disconnects."

attempt=0
while true; do
  if ! preflight; then
    echo "Preflight is not clean; retaining the allocation and retrying in ${retry_seconds}s." >&2
    sleep "$retry_seconds"
    continue
  fi
  if all_selected_complete; then
    retain_completed_allocation
  fi

  attempt=$((attempt + 1))
  echo "Dispatch attempt $attempt starting at $(date --iso-8601=seconds)"
  set +e
  "$python_bin" "$dispatcher" \
    --campaign-root "$campaign_root" \
    --bootstrap-campaign-root "$bootstrap_campaign" \
    --families 0-4 \
    --n-cfg 0 \
    --gpus 0,1,2,3 \
    --stage-mode barrier_all_gpus \
    --repo "$repo" \
    --dexrun "$dexrun_bin" \
    --init-workers 14 \
    --eval-workers 56 \
    --processes-per-grasp-gpu 12
  dispatch_status=$?
  set -e

  if [[ $dispatch_status -eq 0 ]] && preflight && all_selected_complete; then
    retain_completed_allocation
  fi
  echo "Dispatch exited with status $dispatch_status; retaining resources and retrying in ${retry_seconds}s." >&2
  sleep "$retry_seconds"
done
