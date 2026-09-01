#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
  echo "usage: $0 crane0|crane2|crane5|crane6" >&2
  exit 64
fi

readonly profile=$1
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
readonly retry_seconds=300
readonly auditor_sha=${DEXONOMY_V5_AUDITOR_SHA256:-}

if [[ ! "$auditor_sha" =~ ^[0-9a-f]{64}$ ]]; then
  echo "DEXONOMY_V5_AUDITOR_SHA256 must be the launcher's pinned lowercase SHA256" >&2
  exit 64
fi

case "$profile" in
  crane0)
    node=crane0
    gpu_pattern='RTX A5000'
    templates=16-23
    slots=8
    job_cpus=104
    cpus_per_template=13
    mem_per_template_mb=32000
    init_workers=12
    eval_workers=12
    grasp_workers=12
    ;;
  crane2)
    node=crane2
    gpu_pattern='Quadro RTX 8000'
    templates=5-9,13-15
    slots=4
    job_cpus=104
    cpus_per_template=26
    mem_per_template_mb=64000
    init_workers=24
    eval_workers=24
    grasp_workers=16
    ;;
  crane5)
    node=crane5
    gpu_pattern=H100
    templates=24-25
    slots=2
    job_cpus=64
    cpus_per_template=32
    mem_per_template_mb=250000
    # These values are part of the existing family resume marker.  The two
    # newly available CPUs remain supervisor/I/O headroom rather than changing
    # the scientific execution topology mid-family.
    init_workers=28
    eval_workers=28
    grasp_workers=24
    ;;
  crane6)
    node=crane6
    gpu_pattern=H100
    templates=0-4,10-12
    slots=4
    job_cpus=60
    cpus_per_template=15
    mem_per_template_mb=133000
    init_workers=14
    eval_workers=14
    grasp_workers=12
    ;;
  *)
    echo "unknown v5 production profile: $profile" >&2
    exit 64
    ;;
esac
readonly node gpu_pattern templates slots job_cpus cpus_per_template
readonly mem_per_template_mb init_workers eval_workers grasp_workers
readonly required_memory_mb=$((slots * mem_per_template_mb))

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
export DEXONOMY_V5_PROFILE="$profile"
export DEXONOMY_V5_SNAPSHOT_ROOT="$snapshot_root"
unset PYTHONHOME
export PYTHONPATH="$snapshot_root"

cd "$repo"

verify_static_inputs() {
  local actual_auditor_sha
  [[ -x "$python_bin" && -x "$dexrun_bin" && -x "$mps_wrapper" ]] || return 1
  [[ -f "$auditor" && ! -L "$auditor" ]] || return 1
  [[ -f "$dispatcher" && ! -L "$dispatcher" ]] || return 1
  [[ -f "$queue_runner" && ! -L "$queue_runner" ]] || return 1
  [[ -f "$smoke" && ! -L "$smoke" ]] || return 1
  actual_auditor_sha=$(sha256sum -- "$auditor" | awk '{print $1}') || return 1
  [[ "$actual_auditor_sha" == "$auditor_sha" ]] || {
    echo "v5 auditor pin mismatch: expected=$auditor_sha actual=$actual_auditor_sha" >&2
    return 1
  }
  "$python_bin" "$auditor" \
    --profile "$profile" \
    --snapshot-root "$snapshot_root"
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

verify_allocation() {
  local affinity_count allocated_memory gpu_count visible unique_count
  local -a gpu_ids=()
  [[ -n ${SLURM_JOB_ID:-} ]] || return 1
  [[ $(hostname -s) == "$node" ]] || return 1
  [[ ${SLURM_CPUS_PER_TASK:-0} == "$job_cpus" ]] || return 1
  affinity_count=$("$python_bin" -c 'import os; print(len(os.sched_getaffinity(0)))') || return 1
  (( affinity_count >= job_cpus )) || return 1
  allocated_memory=$(memory_to_mib "${SLURM_MEM_PER_NODE:-0}") || return 1
  (( allocated_memory >= required_memory_mb )) || {
    echo "allocation memory ${allocated_memory}MiB < required ${required_memory_mb}MiB" >&2
    return 1
  }
  visible=${CUDA_VISIBLE_DEVICES:-}
  [[ -n "$visible" ]] || return 1
  IFS=',' read -r -a gpu_ids <<<"$visible"
  [[ ${#gpu_ids[@]} == "$slots" ]] || return 1
  unique_count=$(printf '%s\n' "${gpu_ids[@]}" | sort -u | awk 'END {print NR}') || return 1
  [[ "$unique_count" == "$slots" ]] || return 1
  gpu_count=$(nvidia-smi --query-gpu=name --format=csv,noheader | awk 'END {print NR}') || return 1
  [[ "$gpu_count" == "$slots" ]] || return 1
  nvidia-smi --query-gpu=name --format=csv,noheader |
    awk -v pattern="$gpu_pattern" 'index($0, pattern) == 0 {exit 1}' || return 1
  "$python_bin" -c \
    "import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == $slots; print('CUDA preflight:', [torch.cuda.get_device_name(i) for i in range($slots)])" || return 1
}

smoke_allocation_gpus() {
  local visible=${CUDA_VISIBLE_DEVICES:-} gpu_id unique_count
  local -a gpu_ids=()
  IFS=',' read -r -a gpu_ids <<<"$visible"
  [[ ${#gpu_ids[@]} == "$slots" ]] || return 1
  unique_count=$(printf '%s\n' "${gpu_ids[@]}" | sort -u | awk 'END {print NR}') || return 1
  [[ "$unique_count" == "$slots" ]] || return 1
  for gpu_id in "${gpu_ids[@]}"; do
    [[ -n "$gpu_id" && "$gpu_id" != *[[:space:]]* ]] || return 1
    echo "v5 Torch/Warp/MPS smoke: allocation-local GPU $gpu_id"
    timeout --signal=TERM 180s env \
      CUDA_VISIBLE_DEVICES="$gpu_id" \
      GPU_DEVICE_ORDINAL="$gpu_id" \
      PYTHONPATH="$snapshot_root" \
      "$mps_wrapper" "$python_bin" "$smoke" || return 1
  done
}

run_queue() {
  "$python_bin" "$queue_runner" \
    --templates "$templates" \
    --slots "$slots" \
    --cpus-per-template "$cpus_per_template" \
    --mem-per-template-mb "$mem_per_template_mb" \
    --campaign-root "$campaign_root" \
    --bootstrap-campaign-root "$bootstrap_campaign" \
    --repo "$repo" \
    --python "$python_bin" \
    --dispatcher "$dispatcher" \
    --dexrun "$dexrun_bin" \
    --init-workers "$init_workers" \
    --eval-workers "$eval_workers" \
    --processes-per-grasp-gpu "$grasp_workers" \
    --launch-preflight-auditor "$auditor" \
    --launch-preflight-auditor-sha256 "$auditor_sha" \
    --launch-preflight-profile "$profile" \
    --launch-preflight-snapshot-root "$snapshot_root" \
    --retry-seconds 60 \
    "$@"
}

retain_allocation() {
  echo "Templates $templates completed; retaining $node until manual scancel."
  while true; do sleep 3600; done
}

case "${DEXONOMY_V5_DRY_RUN:-0}" in
  1)
    verify_static_inputs
    run_queue --dry-run
    echo "v5 dry run passed for $profile; no allocation/CUDA/MPS/output mutation occurred."
    exit 0
    ;;
  0) ;;
  *)
    echo "DEXONOMY_V5_DRY_RUN must be 0 or 1" >&2
    exit 64
    ;;
esac

echo "v5 template supervisor: job=${SLURM_JOB_ID:-unknown} node=$node templates=$templates slots=$slots"
echo "Source snapshot: $snapshot_root"
while true; do
  if ! verify_static_inputs || ! verify_allocation || ! smoke_allocation_gpus; then
    echo "strict v5 preflight failed; no lane will start; retrying in ${retry_seconds}s" >&2
    sleep "$retry_seconds"
    continue
  fi
  set +e
  run_queue
  queue_status=$?
  set -e
  if [[ $queue_status -eq 0 ]] && verify_static_inputs; then
    retain_allocation
  fi
  echo "template queue exited $queue_status; retrying after fresh preflight in ${retry_seconds}s" >&2
  sleep "$retry_seconds"
done
