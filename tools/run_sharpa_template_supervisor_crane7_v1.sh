#!/usr/bin/env bash
set -uo pipefail

readonly repo=.
readonly env_root=~/miniconda3/envs/dexonomy-gpu
readonly python_bin="$env_root/bin/python"
readonly dexrun_bin="$env_root/bin/dexrun"
readonly auditor="$repo/tools/audit_sharpa_production_crane7_v1.py"
readonly queue_adapter="$repo/tools/run_template_parallel_queue_crane7_v1.py"
readonly dispatcher="$repo/tools/run_epoch_pipeline_family_dispatch_v5.py"
readonly family_shard="$repo/tools/run_epoch_pipeline_family_shard_v5.py"
readonly base_queue="$repo/tools/run_template_parallel_queue.py"
readonly mps_wrapper="$repo/tools/run_with_cuda_mps_v4.sh"
readonly smoke="$repo/output/optimization/production_resume_validation/mps_spawn_cuda_warp_smoke.py"
readonly campaign_root="$repo/output/production/sharpa_dgn_full_e10_catalog_v3_onegpu"
readonly bootstrap_campaign="$repo/output/production/sharpa_dgn_full_e10_independent_r1"
readonly snapshot_root="$repo/output/production/source_snapshots/dexonomy-v5-sharpa-218c129e486d6e08314dcb3c869ffb86bb40f20594d312d039f943c2cf8bcc2b"
readonly retry_seconds=60

readonly expected_auditor_sha=2ef9f0f85debceb572d0619f5b730caced118fb4d49b5762dede864345b0a4ba
readonly expected_queue_adapter_sha=cd0a482531eb3ea9c388ccd8ac237465a909761c04173d7e6f24a9ac50b68cbf
readonly expected_base_queue_sha=9672d4c109f870bccaba64e7406820c7c0014571bcf7ac1276c3993474c4cfa7
readonly expected_dispatcher_sha=55064d7bdf8ce68231fe5930810ecc305169184ec8d6dce9767428fc022f3546
readonly expected_family_shard_sha=b79261042e6e0fa97cb68074ddf306f2364ffe6d6aa414225ae7eae024f78b72
readonly expected_mps_wrapper_sha=2a87da49746821d46a119121130e0f089675949c04efdf16ff24b9ed698393b8
readonly expected_smoke_sha=ef26e62958f61e4b5712b11caf57ab76f0d18641f48ad1ef2f870b3af0db487d
readonly expected_dexrun_sha=564f3f89d696a6142c3b22d78634419e886ab6bd2d57af668e46dc87f74ca759

export LC_ALL=C
export LANG=C
export CONDA_PREFIX="$env_root"
export PATH="$env_root/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export DEXONOMY_V5_AUDITOR_PATH="$auditor"
export DEXONOMY_V5_AUDITOR_SHA256="$expected_auditor_sha"
export DEXONOMY_V5_PROFILE=crane7
export DEXONOMY_V5_SNAPSHOT_ROOT="$snapshot_root"
unset PYTHONHOME
export PYTHONPATH="$snapshot_root"

check_hash() {
  local path=$1 expected=$2 actual
  [[ -f "$path" && ! -L "$path" ]] || return 1
  actual=$(sha256sum -- "$path" | awk '{print $1}') || return 1
  [[ "$actual" == "$expected" ]] || {
    echo "crane7 pin mismatch: $path expected=$expected actual=$actual" >&2
    return 1
  }
}

memory_to_mib() {
  local raw=${1:-0}
  case "$raw" in
    *K) echo $(( ${raw%K} / 1024 )) ;;
    *M) echo $(( ${raw%M} )) ;;
    *G) echo $(( ${raw%G} * 1024 )) ;;
    *T) echo $(( ${raw%T} * 1024 * 1024 )) ;;
    *[!0-9]*) return 1 ;;
    *) echo "$raw" ;;
  esac
}

verify_static_inputs() {
  check_hash "$auditor" "$expected_auditor_sha" || return 1
  check_hash "$queue_adapter" "$expected_queue_adapter_sha" || return 1
  check_hash "$base_queue" "$expected_base_queue_sha" || return 1
  check_hash "$dispatcher" "$expected_dispatcher_sha" || return 1
  check_hash "$family_shard" "$expected_family_shard_sha" || return 1
  check_hash "$mps_wrapper" "$expected_mps_wrapper_sha" || return 1
  check_hash "$smoke" "$expected_smoke_sha" || return 1
  check_hash "$dexrun_bin" "$expected_dexrun_sha" || return 1
  "$python_bin" "$auditor" --profile crane7 --snapshot-root "$snapshot_root" >/dev/null
}

verify_allocation() {
  local affinity_count allocated_memory available_memory gpu_count visible unique_count
  local -a gpu_ids=()
  [[ -n ${SLURM_JOB_ID:-} && $(hostname -s) == crane7 ]] || return 1
  [[ ${SLURM_CPUS_PER_TASK:-0} == 128 ]] || return 1
  affinity_count=$("$python_bin" -c 'import os; print(len(os.sched_getaffinity(0)))') || return 1
  [[ "$affinity_count" == 128 ]] || return 1
  if [[ ${SLURM_MEM_PER_NODE:-0} == 0 ]]; then
    allocated_memory=$(awk '/^MemTotal:/ {print int($2 / 1024)}' /proc/meminfo) || return 1
  else
    allocated_memory=$(memory_to_mib "${SLURM_MEM_PER_NODE}") || return 1
  fi
  (( allocated_memory >= 760000 )) || {
    echo "allocation memory ${allocated_memory}MiB is below 760000MiB" >&2
    return 1
  }
  available_memory=$(awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo) || return 1
  (( available_memory >= 500000 )) || {
    echo "node MemAvailable=${available_memory}MiB is below the safe launch floor" >&2
    return 1
  }
  visible=${CUDA_VISIBLE_DEVICES:-}
  IFS=',' read -r -a gpu_ids <<<"$visible"
  [[ ${#gpu_ids[@]} == 4 ]] || return 1
  unique_count=$(printf '%s\n' "${gpu_ids[@]}" | sort -u | awk 'END {print NR}') || return 1
  [[ "$unique_count" == 4 ]] || return 1
  gpu_count=$(nvidia-smi --query-gpu=name --format=csv,noheader | awk 'END {print NR}') || return 1
  [[ "$gpu_count" == 4 ]] || return 1
  nvidia-smi --query-gpu=name --format=csv,noheader |
    awk 'index($0, "H200") == 0 {exit 1}' || return 1
}

verify_gpus_idle() {
  local apps
  apps=$(nvidia-smi \
    --query-compute-apps=pid,process_name,used_gpu_memory \
    --format=csv,noheader 2>/dev/null) || return 1
  if [[ -n "$apps" ]]; then
    echo "foreign or stale GPU compute processes still occupy crane7:" >&2
    printf '%s\n' "$apps" >&2
    return 1
  fi
  "$python_bin" -c \
    'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 4; print("CUDA preflight:", [torch.cuda.get_device_name(i) for i in range(4)])'
}

smoke_allocation_gpus() {
  local visible=${CUDA_VISIBLE_DEVICES:-} gpu_id unique_count
  local -a gpu_ids=()
  IFS=',' read -r -a gpu_ids <<<"$visible"
  [[ ${#gpu_ids[@]} == 4 ]] || return 1
  unique_count=$(printf '%s\n' "${gpu_ids[@]}" | sort -u | awk 'END {print NR}') || return 1
  [[ "$unique_count" == 4 ]] || return 1
  for gpu_id in "${gpu_ids[@]}"; do
    echo "crane7 Torch/Warp/MPS smoke: allocation GPU $gpu_id"
    timeout --signal=TERM 180s env \
      CUDA_VISIBLE_DEVICES="$gpu_id" \
      GPU_DEVICE_ORDINAL="$gpu_id" \
      PYTHONPATH="$snapshot_root" \
      "$mps_wrapper" "$python_bin" "$smoke" || return 1
  done
}

run_queue() {
  "$python_bin" "$queue_adapter" \
    --templates 26-30 \
    --slots 4 \
    --cpus-per-template 32 \
    --mem-per-template-mb 190000 \
    --campaign-root "$campaign_root" \
    --bootstrap-campaign-root "$bootstrap_campaign" \
    --repo "$repo" \
    --python "$python_bin" \
    --dispatcher "$dispatcher" \
    --dexrun "$dexrun_bin" \
    --init-workers 28 \
    --eval-workers 28 \
    --processes-per-grasp-gpu 12 \
    --launch-preflight-auditor "$auditor" \
    --launch-preflight-auditor-sha256 "$expected_auditor_sha" \
    --launch-preflight-profile crane7 \
    --launch-preflight-snapshot-root "$snapshot_root" \
    --retry-seconds 60 \
    "$@"
}

retain_allocation() {
  echo "Templates 26-30 completed; retaining crane7 until manual scancel."
  while true; do sleep 3600; done
}

cd "$repo" || retain_allocation

case "${DEXONOMY_CRANE7_DRY_RUN:-0}" in
  1)
    verify_static_inputs || exit 2
    verify_allocation || exit 2
    run_queue --dry-run || exit 2
    echo "crane7 supervisor dry run passed; no family output was created."
    exit 0
    ;;
  0) ;;
  *)
    echo "DEXONOMY_CRANE7_DRY_RUN must be 0 or 1" >&2
    exit 64
    ;;
esac

echo "crane7 template supervisor started: job=${SLURM_JOB_ID:-unknown} templates=26-30 slots=4"
echo "Allocation, retries, and post-completion hold have no wall-time limit."

while true; do
  if ! verify_static_inputs || ! verify_allocation || ! verify_gpus_idle; then
    echo "crane7 preflight is not clean; retaining allocation and retrying in ${retry_seconds}s" >&2
    sleep "$retry_seconds"
    continue
  fi
  if ! smoke_allocation_gpus; then
    echo "crane7 CUDA/MPS smoke failed; retaining allocation and retrying in ${retry_seconds}s" >&2
    sleep "$retry_seconds"
    continue
  fi
  run_queue
  queue_status=$?
  if [[ $queue_status -eq 0 ]] && verify_static_inputs; then
    retain_allocation
  fi
  echo "crane7 template queue exited $queue_status; retaining allocation and retrying in ${retry_seconds}s" >&2
  sleep "$retry_seconds"
done
