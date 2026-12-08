#!/usr/bin/env bash
set -euo pipefail

# Three one-GPU family lanes on crane6.  Keep the scientific worker topology
# unchanged and cap every CUDA MPS client so a synchronized cold start cannot
# consume the final 5-6 GiB of an H100.
readonly repo=.
readonly env_root=~/miniconda3/envs/dexonomy-gpu
readonly python_bin="$env_root/bin/python"
readonly dexrun_bin="$env_root/bin/dexrun"
readonly auditor="$repo/tools/audit_sharpa_production_v5.py"
readonly dispatcher="$repo/tools/run_epoch_pipeline_family_dispatch_v5.py"
readonly queue_runner="$repo/tools/run_template_parallel_queue.py"
readonly mps_wrapper="$repo/tools/run_with_cuda_mps_v4.sh"
readonly smoke="$repo/output/optimization/production_resume_validation/mps_spawn_cuda_warp_smoke.py"
readonly campaign_root="$repo/output/production/sharpa_dgn_full_e10_catalog_v3_onegpu"
readonly bootstrap_campaign="$repo/output/production/sharpa_dgn_full_e10_independent_r1"
readonly snapshot_root="$repo/output/production/source_snapshots/dexonomy-v5-sharpa-218c129e486d6e08314dcb3c869ffb86bb40f20594d312d039f943c2cf8bcc2b"
readonly auditor_sha=788ad35e60873e155f47a83b98846e5122924c46bc7ebcdd0ebf768a94f46e6c
readonly dispatcher_sha=55064d7bdf8ce68231fe5930810ecc305169184ec8d6dce9767428fc022f3546
readonly queue_runner_sha=e5995c3d32edfff1e26ac47b55d476f9c10cd7f6047452d2f162edfe06d63490
readonly mps_wrapper_sha=27ef945a5ce53a6411a486e2633100521829406b50aa8eb37de14231ef79c64e
readonly smoke_sha=ef26e62958f61e4b5712b11caf57ab76f0d18641f48ad1ef2f870b3af0db487d
readonly mps_limit=0=6272M
readonly slots=3
readonly cpus_per_template=15
readonly mem_per_template_mb=133000
readonly required_memory_mb=$((slots * mem_per_template_mb))

check_hash() {
  local path=$1 expected=$2 actual
  [[ -f "$path" && ! -L "$path" ]] || return 1
  actual=$(sha256sum -- "$path" | awk '{print $1}') || return 1
  [[ "$actual" == "$expected" ]] || {
    echo "crane6 3-GPU pin mismatch: $path expected=$expected actual=$actual" >&2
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

check_hash "$auditor" "$auditor_sha"
check_hash "$dispatcher" "$dispatcher_sha"
check_hash "$queue_runner" "$queue_runner_sha"
check_hash "$mps_wrapper" "$mps_wrapper_sha"
check_hash "$smoke" "$smoke_sha"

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
export CUDA_MPS_PINNED_DEVICE_MEM_LIMIT="$mps_limit"
export DEXONOMY_V5_AUDITOR_PATH="$auditor"
export DEXONOMY_V5_PROFILE=crane6
export DEXONOMY_V5_SNAPSHOT_ROOT="$snapshot_root"
unset PYTHONHOME
export PYTHONPATH="$snapshot_root"

cd "$repo"

"$python_bin" "$auditor" --profile crane6 --snapshot-root "$snapshot_root"

[[ $(hostname -s) == crane6 ]] || {
  echo "crane6 3-GPU supervisor started on the wrong node" >&2
  exit 2
}
affinity_count=$("$python_bin" -c 'import os; print(len(os.sched_getaffinity(0)))')
(( affinity_count >= slots * cpus_per_template )) || {
  echo "allocation exposes only $affinity_count CPUs; need at least $((slots * cpus_per_template))" >&2
  exit 2
}
allocated_memory=$(memory_to_mib "${SLURM_MEM_PER_NODE:-0}")
(( allocated_memory >= required_memory_mb )) || {
  echo "allocation memory ${allocated_memory}MiB < required ${required_memory_mb}MiB" >&2
  exit 2
}
IFS=',' read -r -a gpu_ids <<<"${CUDA_VISIBLE_DEVICES:-}"
(( ${#gpu_ids[@]} == slots )) || {
  echo "expected $slots visible GPUs, found ${#gpu_ids[@]}" >&2
  exit 2
}
gpu_count=$(nvidia-smi --query-gpu=name --format=csv,noheader | awk 'END {print NR}')
(( gpu_count == slots )) || {
  echo "NVML exposes $gpu_count GPUs, expected $slots" >&2
  exit 2
}
nvidia-smi --query-gpu=name --format=csv,noheader |
  awk 'index($0, "H100") == 0 {exit 1}'
"$python_bin" -c \
  'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 3; print("CUDA preflight:", [torch.cuda.get_device_name(i) for i in range(3)])'

for gpu_id in "${gpu_ids[@]}"; do
  [[ -n "$gpu_id" && "$gpu_id" != *[[:space:]]* ]] || exit 2
  echo "crane6 3-GPU Torch/Warp/MPS smoke: allocation-local GPU $gpu_id"
  timeout --signal=TERM 180s env \
    CUDA_VISIBLE_DEVICES="$gpu_id" \
    GPU_DEVICE_ORDINAL="$gpu_id" \
    PYTHONPATH="$snapshot_root" \
    "$mps_wrapper" "$python_bin" "$smoke"
done

echo "crane6 3-GPU supervisor: templates=4,10-12 slots=3 epoch-limit=5 MPS-client-limit=$mps_limit"
exec "$python_bin" "$queue_runner" \
  --templates 4,10-12 \
  --slots "$slots" \
  --cpus-per-template "$cpus_per_template" \
  --mem-per-template-mb "$mem_per_template_mb" \
  --campaign-root "$campaign_root" \
  --bootstrap-campaign-root "$bootstrap_campaign" \
  --repo "$repo" \
  --python "$python_bin" \
  --dispatcher "$dispatcher" \
  --dexrun "$dexrun_bin" \
  --init-workers 14 \
  --eval-workers 14 \
  --processes-per-grasp-gpu 12 \
  --epoch-limit 5 \
  --launch-preflight-auditor "$auditor" \
  --launch-preflight-auditor-sha256 "$auditor_sha" \
  --launch-preflight-profile crane6 \
  --launch-preflight-snapshot-root "$snapshot_root" \
  --retry-seconds 60 \
  --max-attempts 1
