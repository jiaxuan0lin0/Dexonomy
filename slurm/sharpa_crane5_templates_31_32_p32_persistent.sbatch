#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-tpl-c5-tail
#SBATCH --partition=debug
#SBATCH --nodelist=crane5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:2
#SBATCH --mem=500G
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
readonly auditor="$repo/tools/audit_sharpa_production_crane7_v1.py"
readonly queue_runner="$repo/tools/run_template_parallel_queue.py"
readonly dispatcher="$repo/tools/run_epoch_pipeline_family_dispatch_v5.py"
readonly family_shard="$repo/tools/run_epoch_pipeline_family_shard_v5.py"
readonly mps_wrapper="$repo/tools/run_with_cuda_mps_v4.sh"
readonly smoke="$repo/output/optimization/production_resume_validation/mps_spawn_cuda_warp_smoke.py"
readonly campaign_root="$repo/output/production/sharpa_dgn_full_e10_catalog_v3_onegpu"
readonly bootstrap_campaign="$repo/output/production/sharpa_dgn_full_e10_independent_r1"
readonly snapshot_root="$repo/output/production/source_snapshots/dexonomy-v5-sharpa-218c129e486d6e08314dcb3c869ffb86bb40f20594d312d039f943c2cf8bcc2b"

readonly templates=${DEXONOMY_TEMPLATES:-31-32}
readonly slots=${DEXONOMY_SLOTS:-2}
readonly mem_per_template_mb=${DEXONOMY_MEM_PER_TEMPLATE_MB:-250000}
readonly retain_after_completion=${DEXONOMY_RETAIN_AFTER_COMPLETION:-1}
case "$templates:$slots" in
  31:1|32:1|31-32:1|31-32:2) ;;
  *)
    echo "allowed template/slot pairs are 31:1, 32:1, 31-32:1, and 31-32:2" >&2
    exit 64
    ;;
esac
[[ "$mem_per_template_mb" =~ ^[1-9][0-9]*$ ]] || {
  echo "DEXONOMY_MEM_PER_TEMPLATE_MB must be a positive integer" >&2
  exit 64
}
[[ "$retain_after_completion" == 0 || "$retain_after_completion" == 1 ]] || {
  echo "DEXONOMY_RETAIN_AFTER_COMPLETION must be 0 or 1" >&2
  exit 64
}
readonly job_cpus=$((slots * 32))

readonly expected_auditor_sha=2ef9f0f85debceb572d0619f5b730caced118fb4d49b5762dede864345b0a4ba
readonly expected_queue_sha=9672d4c109f870bccaba64e7406820c7c0014571bcf7ac1276c3993474c4cfa7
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
    echo "crane5 tail pin mismatch: $path expected=$expected actual=$actual" >&2
    return 1
  }
}

verify_static_inputs() {
  check_hash "$auditor" "$expected_auditor_sha" || return 1
  check_hash "$queue_runner" "$expected_queue_sha" || return 1
  check_hash "$dispatcher" "$expected_dispatcher_sha" || return 1
  check_hash "$family_shard" "$expected_family_shard_sha" || return 1
  check_hash "$mps_wrapper" "$expected_mps_wrapper_sha" || return 1
  check_hash "$smoke" "$expected_smoke_sha" || return 1
  check_hash "$dexrun_bin" "$expected_dexrun_sha" || return 1
  "$python_bin" "$auditor" --profile crane7 --snapshot-root "$snapshot_root" >/dev/null
}

verify_allocation() {
  local affinity_count gpu_count visible unique_count
  local -a gpu_ids=()
  [[ -n ${SLURM_JOB_ID:-} && $(hostname -s) == crane5 ]] || return 1
  [[ ${SLURM_CPUS_PER_TASK:-0} == "$job_cpus" ]] || return 1
  affinity_count=$("$python_bin" -c 'import os; print(len(os.sched_getaffinity(0)))') || return 1
  (( affinity_count >= job_cpus )) || return 1
  visible=${CUDA_VISIBLE_DEVICES:-}
  IFS=',' read -r -a gpu_ids <<<"$visible"
  [[ ${#gpu_ids[@]} == "$slots" ]] || return 1
  unique_count=$(printf '%s\n' "${gpu_ids[@]}" | sort -u | awk 'END {print NR}') || return 1
  [[ "$unique_count" == "$slots" ]] || return 1
  gpu_count=$(nvidia-smi --query-gpu=name --format=csv,noheader | awk 'END {print NR}') || return 1
  [[ "$gpu_count" == "$slots" ]] || return 1
  nvidia-smi --query-gpu=name --format=csv,noheader | awk 'index($0, "H100") == 0 {exit 1}'
}

smoke_allocation_gpus() {
  local visible=${CUDA_VISIBLE_DEVICES:-} gpu_id
  local -a gpu_ids=()
  IFS=',' read -r -a gpu_ids <<<"$visible"
  for gpu_id in "${gpu_ids[@]}"; do
    echo "crane5 tail Torch/Warp/MPS smoke: allocation GPU $gpu_id"
    timeout --signal=TERM 180s env \
      CUDA_VISIBLE_DEVICES="$gpu_id" \
      GPU_DEVICE_ORDINAL="$gpu_id" \
      PYTHONPATH="$snapshot_root" \
      "$mps_wrapper" "$python_bin" "$smoke"
  done
}

mkdir -p "$repo/output/slurm_logs"
cd "$repo"

echo "crane5 tail supervisor: job=${SLURM_JOB_ID:-unknown} templates=$templates slots=$slots"
while true; do
  if ! verify_static_inputs || ! verify_allocation || ! smoke_allocation_gpus; then
    echo "crane5 tail preflight failed; retrying in 300s" >&2
    sleep 300
    continue
  fi
  set +e
  "$python_bin" "$queue_runner" \
    --templates "$templates" \
    --slots "$slots" \
    --cpus-per-template 32 \
    --mem-per-template-mb "$mem_per_template_mb" \
    --campaign-root "$campaign_root" \
    --bootstrap-campaign-root "$bootstrap_campaign" \
    --repo "$repo" \
    --python "$python_bin" \
    --dispatcher "$dispatcher" \
    --dexrun "$dexrun_bin" \
    --init-workers 28 \
    --eval-workers 28 \
    --processes-per-grasp-gpu 24 \
    --launch-preflight-auditor "$auditor" \
    --launch-preflight-auditor-sha256 "$expected_auditor_sha" \
    --launch-preflight-profile crane7 \
    --launch-preflight-snapshot-root "$snapshot_root" \
    --retry-seconds 60
  queue_status=$?
  set -e
  if [[ $queue_status -eq 0 ]] && verify_static_inputs; then
    echo "Templates $templates completed."
    if [[ "$retain_after_completion" == 1 ]]; then
      echo "Retaining crane5 until manual scancel."
      while true; do sleep 3600; done
    fi
    exit 0
  fi
  echo "crane5 tail queue exited $queue_status; retrying in 300s" >&2
  sleep 300
done
