#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 6 ]]; then
  echo "usage: $0 MODE RUN_NAME MANIFEST_DIR SOURCE_INIT_ROOT WORKERS CACHE_SIZE" >&2
  exit 2
fi
mode=$1
run_name=$2
manifest_dir=$3
source_root=$4
workers=$5
cache_size=$6
rank=${SLURM_PROCID:-0}
repo=${DEXONOMY_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}
python_bin=${DEXONOMY_PYTHON:-python}
dexrun_bin=${DEXONOMY_DEXRUN:-dexrun}
save_root=${DEXONOMY_SAVE_ROOT:-output/production_runs}
dry_run=${DEXONOMY_DRY_RUN:-0}

[[ "$mode" == grasp || "$mode" == eval ]] || { echo "invalid mode: $mode" >&2; exit 2; }
[[ "$run_name" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "unsafe RUN_NAME" >&2; exit 2; }
[[ "$workers" =~ ^[0-9]+$ && "$workers" -gt 0 ]] || { echo "invalid workers" >&2; exit 2; }
[[ "$cache_size" =~ ^[0-9]+$ && "$cache_size" -gt 0 ]] || { echo "invalid cache size" >&2; exit 2; }

cd "$repo"
manifest="$manifest_dir/gpu_$rank.json"
[[ -f "$manifest" ]] || { echo "missing manifest: $manifest" >&2; exit 2; }
shard_root="$save_root/$run_name/shards/gpu_$rank"
log_root="$shard_root/log/production"
marker="$shard_root/.production-run"

if [[ "$dry_run" == 1 ]]; then
  printf 'mode=%s rank=%s manifest=%q source=%q output=%q workers=%s cache=%s\n' \
    "$mode" "$rank" "$manifest" "$source_root" "$shard_root" "$workers" "$cache_size"
  exit 0
fi

[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "production shard requires Slurm" >&2; exit 2; }
if [[ $(nvidia-smi -L | wc -l) -ne 1 ]]; then
  echo "each task must see exactly one GPU" >&2
  exit 2
fi
mkdir -p "$log_root"
manifest_hash=$(sha256sum "$manifest" | awk '{print $1}')
marker_value="run=$run_name manifest_sha256=$manifest_hash rank=$rank"
if [[ -f "$marker" ]]; then
  [[ "$(<"$marker")" == "$marker_value" ]] || { echo "run marker mismatch: $marker" >&2; exit 3; }
else
  [[ ! -e "$shard_root/init_data" ]] || { echo "unmarked output exists: $shard_root" >&2; exit 3; }
  printf '%s\n' "$marker_value" > "$marker"
fi

export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset MASTER_ADDR MASTER_PORT WORLD_SIZE RANK LOCAL_RANK NCCL_DEBUG

if [[ "$mode" == grasp ]]; then
  "$python_bin" tools/manifest/stage_manifest.py --manifest "$manifest" --source-root "$source_root" \
    --dest-root "$shard_root/init_data" --resume
  command=("$dexrun_bin" op=grasp_admm hand=sharpa "save_dir=$shard_root" skip_done=true
    strict_worker_errors=true
    op.grasp.device=cuda 'op.grasp.gpus=[0]' "op.grasp.process_per_gpu=$workers"
    op.grasp.worker_pool_mode=isolated_per_gpu
    op.grasp.mesh_query_backend=warp_raw "op.grasp.mesh_cache_size=$cache_size"
    op.grasp.mesh_task_schedule=unordered
    op.grasp.qp_backend=clarabel_cpu op.grasp.runtime_backend=exact_cache
    op.grasp.step=100 op.grasp.substep=10 op.grasp.step_obj=1 op.grasp.step_hand=1
    op.grasp.rho_admm=1e3 op.grasp.lr_obj=2e-4)
  printf '%q ' "${command[@]}" > "$log_root/grasp-command.txt"
  printf '\n' >> "$log_root/grasp-command.txt"
  "${command[@]}" >> "$log_root/grasp.stdout" 2>&1
else
  command=("$dexrun_bin" op=eval hand=sharpa "save_dir=$shard_root" skip_done=true
    strict_worker_errors=true
    skip_traj=true tmpl_upd_mode=disabled "n_worker=$workers")
  printf '%q ' "${command[@]}" > "$log_root/eval-command.txt"
  printf '\n' >> "$log_root/eval-command.txt"
  "${command[@]}" >> "$log_root/eval.stdout" 2>&1
fi
