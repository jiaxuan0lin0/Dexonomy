#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-sharpa-full-e10
#SBATCH --partition=debug
#SBATCH --nodelist=crane7
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:4
#SBATCH --mem=0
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
readonly mps_wrapper="$repo/tools/run_with_cuda_mps.sh"
readonly exact_npy_helper="$repo/tools/exact_npy_dataset.py"
readonly run_root="$repo/output/production/sharpa_dgn_full_e10_crane7_r1"
readonly lock_path="$repo/output/production/.sharpa_dgn_full_e10_crane7_r1.lock"
readonly retry_seconds=300

# These fingerprints were recorded only after the exact four-H100, 64-scene
# production A/B gate passed.  A queued/requeued job must run that same profile.
readonly expected_template_count=33
readonly expected_template_sha=e3663d794459893dc6be0b8871de5bc5e291275f8b09f62714a498204a8503cf
readonly expected_scene_count=34182
readonly expected_python_tree_sha=c93fea7cf834cbea153f312c157f943d9216396f876f131b165fb6a630525288
readonly expected_config_tree_sha=861d89b51a56e92a190f27a89818a06f7589058f7f5e6217eac96a98b0babd9b
readonly expected_hand_runtime_sha=5b57bb1fcc12a093311ea442b37c4b0d6f213b730e95c4f698cc1083168469aa
readonly expected_runner_sha=b45ca330a7578c37650f374f852ed5e4a5fb24fa516a17d63b070d60267d68c2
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

mkdir -p "$repo/output/production"
cd "$repo"

# The lock is outside RUN_ROOT so it cannot make a fresh run look non-empty.
# Its descriptor remains open for the full allocation lifetime.
exec 9>"$lock_path"
if ! flock -n 9; then
  echo "Another job already owns $run_root; refusing a duplicate writer." >&2
  exit 73
fi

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

  [[ ! -L "$run_root" ]] || { echo "PRECHECK FAILED: run root must not be a symlink: $run_root" >&2; return 1; }
  [[ -x "$python_bin" ]] || { echo "PRECHECK FAILED: missing $python_bin" >&2; return 1; }
  [[ -x "$dexrun_bin" ]] || { echo "PRECHECK FAILED: missing $dexrun_bin" >&2; return 1; }
  [[ -x "$mps_wrapper" ]] || { echo "PRECHECK FAILED: missing $mps_wrapper" >&2; return 1; }
  [[ -f "$runner" ]] || { echo "PRECHECK FAILED: missing $runner" >&2; return 1; }
  [[ -f "$exact_npy_helper" ]] || { echo "PRECHECK FAILED: missing $exact_npy_helper" >&2; return 1; }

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
  actual=$(sha256sum "$mps_wrapper" | awk '{print $1}') || return 1
  check_equal mps_wrapper_sha "$expected_mps_wrapper_sha" "$actual" || return 1
  actual=$(sha256sum "$exact_npy_helper" | awk '{print $1}') || return 1
  check_equal exact_npy_helper_sha "$expected_exact_npy_helper_sha" "$actual" || return 1
  actual=$("$python_bin" -m pip freeze --all | sort | sha256sum | awk '{print $1}') || return 1
  check_equal dexonomy_gpu_environment_sha "$expected_environment_sha" "$actual" || return 1

  actual=$(nvidia-smi --query-gpu=name --format=csv,noheader | awk 'END {print NR}') || return 1
  check_equal visible_gpu_count 4 "$actual" || return 1
  if nvidia-smi --query-gpu=name --format=csv,noheader | awk 'index($0, "H200") == 0 {exit 1}'; then
    :
  else
    echo "PRECHECK FAILED: every allocated crane7 GPU must be an H200" >&2
    return 1
  fi
  if ! "$python_bin" -c 'import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count() == 4; print("CUDA preflight:", [torch.cuda.get_device_name(i) for i in range(4)])'; then
    echo "PRECHECK FAILED: dexonomy-gpu cannot use all four allocated GPUs" >&2
    return 1
  fi
}

run_completed() {
  [[ -d "$run_root" && ! -L "$run_root" && -f "$run_root/checkpoint.json" ]] &&
    jq -e '.status == "completed" and .epochs == 10 and .admm_steps == 100 and .stage_mode == "barrier_all_gpus"' \
      "$run_root/checkpoint.json" >/dev/null 2>&1
}

echo "Persistent crane7 supervisor started: job=${SLURM_JOB_ID:-unknown} host=$(hostname) run_root=$run_root"
echo "The allocation is independent of SSH and has no retry or wall-time limit."

attempt=0
while true; do
  if ! preflight; then
    echo "Preflight is not clean; retaining the allocation and checking again in ${retry_seconds}s." >&2
    sleep "$retry_seconds"
    continue
  fi

  if run_completed; then
    echo "All ten epochs are already complete and validated; releasing the allocation."
    exit 0
  fi

  resume_args=()
  marker_path="$run_root/.epoch-pipeline.json"
  template_manifest_path="$run_root/original-template-sha256.json"
  if [[ -f "$marker_path" && -f "$template_manifest_path" ]]; then
    resume_args=(--resume)
  elif [[ -e "$marker_path" || -e "$template_manifest_path" ]]; then
    echo "Incomplete/corrupt run markers detected; retaining the allocation for inspection." >&2
    sleep "$retry_seconds"
    continue
  elif [[ -e "$run_root" ]]; then
    if [[ ! -d "$run_root" || -L "$run_root" ]] || find "$run_root" -mindepth 1 -print -quit | grep -q .; then
      echo "Fresh run root is unsafe or non-empty; retaining the allocation for inspection." >&2
      sleep "$retry_seconds"
      continue
    fi
  fi

  attempt=$((attempt + 1))
  echo "Pipeline attempt $attempt starting at $(date --iso-8601=seconds); resume=${resume_args[*]:-false}"
  set +e
  "$python_bin" "$runner" \
    --run-root "$run_root" \
    --n-cfg 0 \
    --gpus 0,1,2,3 \
    --stage-mode barrier_all_gpus \
    --repo "$repo" \
    --dexrun "$dexrun_bin" \
    --init-workers 12 \
    --eval-workers 12 \
    --processes-per-grasp-gpu 12 \
    "${resume_args[@]}"
  pipeline_status=$?
  set -e

  if [[ $pipeline_status -eq 0 ]] && preflight && run_completed; then
    echo "All ten epochs completed successfully; releasing the allocation."
    exit 0
  fi
  echo "Pipeline attempt $attempt exited with status $pipeline_status; retaining resources and resuming in ${retry_seconds}s." >&2
  sleep "$retry_seconds"
done
