#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "usage: $0 SAVE_DIR GPU_COUNT [N_CFG|all]" >&2
  exit 2
fi

save_dir=$1
gpu_count=$2
n_cfg=${3:-100}
repo=${DEXONOMY_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}
workers=${INIT_WORKERS_PER_GPU:-4}

[[ "$gpu_count" =~ ^[0-9]+$ && "$gpu_count" -gt 0 ]] || { echo "invalid GPU_COUNT" >&2; exit 2; }
[[ "$workers" =~ ^[0-9]+$ && "$workers" -gt 0 ]] || { echo "invalid INIT_WORKERS_PER_GPU" >&2; exit 2; }
if [[ "$n_cfg" == all ]]; then
  n_cfg=null
elif [[ ! "$n_cfg" =~ ^[0-9]+$ || "$n_cfg" -eq 0 ]]; then
  echo "N_CFG must be a positive integer or 'all'" >&2
  exit 2
fi
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "run inside an existing Slurm allocation" >&2; exit 2; }

cd "$repo"
[[ -d assets/hand/sharpa/init_tmpl ]] || { echo "missing Sharpa templates" >&2; exit 2; }
cpus_per_gpu=$(tools/manifest/cpus_per_gpu.sh "$gpu_count")

export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

srun --nodes=1 --ntasks="$gpu_count" --cpus-per-task="$cpus_per_gpu" --gpus-per-task=1 \
  --gpu-bind=single:1 --cpu-bind=cores --hint=nomultithread \
  --kill-on-bad-exit=1 --exact \
  bash -c '
    set -euo pipefail
    save_dir=$1
    gpu_count=$2
    n_cfg=$3
    workers=$4
    dexrun_bin=${DEXONOMY_DEXRUN:-dexrun}
    mapfile -t templates < <(find assets/hand/sharpa/init_tmpl -maxdepth 1 -type f -name "*.npy" -printf "%f\n" | sort)
    [[ ${#templates[@]} -gt 0 ]] || { echo "no Sharpa templates found" >&2; exit 2; }
    for ((index=SLURM_PROCID; index<${#templates[@]}; index+=gpu_count)); do
      template=${templates[index]%.npy}
      echo "rank=$SLURM_PROCID template=$template"
      "$dexrun_bin" op=init hand=sharpa "save_dir=$save_dir" \
        "tmpl_name=$template" "log_id=$index" "n_worker=$workers" \
        "init_gpu=[0]" "op.object.n_cfg=$n_cfg"
      log_path="$save_dir/log/init_$index/main.log"
      grep -q "Finish initialization" "$log_path" || {
        echo "initialization did not finish cleanly: $template ($log_path)" >&2
        exit 3
      }
    done
  ' _ "$save_dir" "$gpu_count" "$n_cfg" "$workers"
