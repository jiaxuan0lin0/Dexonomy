#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 RUN_NAME GPU_COUNT" >&2
  exit 2
fi

run_name=$1
gpu_count=$2
repo=${DEXONOMY_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}
manifest=${MANIFEST:-manifests/all.json}
source_root=${SOURCE_INIT_ROOT:-output/production_source/init_data}
manifest_dir=${MANIFEST_SHARD_DIR:-manifests/$run_name}
workers=${WORKERS_PER_GPU:-12}
cache_size=${MESH_CACHE_SIZE:-32}
save_root=${DEXONOMY_SAVE_ROOT:-output/production_runs}
python_bin=${DEXONOMY_PYTHON:-python}
utility_cpus=${DEXONOMY_UTILITY_CPUS:-4}

[[ "$run_name" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "unsafe RUN_NAME" >&2; exit 2; }
[[ "$gpu_count" =~ ^[0-9]+$ && "$gpu_count" -gt 0 ]] || { echo "invalid GPU_COUNT" >&2; exit 2; }
[[ "$workers" =~ ^[0-9]+$ && "$workers" -gt 0 ]] || { echo "invalid WORKERS_PER_GPU" >&2; exit 2; }
[[ "$cache_size" =~ ^[0-9]+$ && "$cache_size" -gt 0 ]] || { echo "invalid MESH_CACHE_SIZE" >&2; exit 2; }
[[ "$utility_cpus" =~ ^[0-9]+$ && "$utility_cpus" -gt 0 ]] || { echo "invalid DEXONOMY_UTILITY_CPUS" >&2; exit 2; }
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "run inside an existing Slurm allocation" >&2; exit 2; }
if [[ "${SLURM_GPUS_ON_NODE:-}" =~ ^[0-9]+$ && "$SLURM_GPUS_ON_NODE" -ne "$gpu_count" ]]; then
  echo "GPU_COUNT=$gpu_count does not match SLURM_GPUS_ON_NODE=$SLURM_GPUS_ON_NODE" >&2
  exit 2
fi

cd "$repo"
[[ -f "$manifest" ]] || { echo "missing manifest: $manifest" >&2; exit 2; }
[[ -d "$source_root" ]] || { echo "missing source init root: $source_root" >&2; exit 2; }
cpus_per_gpu=$(tools/manifest/cpus_per_gpu.sh "$gpu_count")

if [[ -d "$manifest_dir" && -n "$(find "$manifest_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "using existing manifest shards: $manifest_dir"
else
  srun --nodes=1 --ntasks=1 --cpus-per-task="$utility_cpus" --exact \
    "$python_bin" tools/manifest/shard_manifest.py \
    --manifest "$manifest" \
    --source-root "$source_root" \
    --output-dir "$manifest_dir" \
    --shards "$gpu_count"
fi

srun --nodes=1 --ntasks=1 --cpus-per-task="$utility_cpus" --exact \
  "$python_bin" tools/manifest/verify_manifest_shards.py \
  --manifest "$manifest" \
  --shard-dir "$manifest_dir" \
  --shards "$gpu_count"

launch() {
  local mode=$1
  srun --nodes=1 --ntasks="$gpu_count" --cpus-per-task="$cpus_per_gpu" --gpus-per-task=1 \
    --gpu-bind=single:1 --cpu-bind=cores --hint=nomultithread \
    --kill-on-bad-exit=1 --exact \
    tools/manifest/run_multi_gpu_production_shard.sh \
    "$mode" "$run_name" "$manifest_dir" "$source_root" "$workers" "$cache_size"
}

launch grasp
launch eval

shard_root="$save_root/$run_name/shards"
merged_root="$save_root/$run_name/merged"
srun --nodes=1 --ntasks=1 --cpus-per-task="$utility_cpus" --exact \
  "$python_bin" tools/manifest/verify_outputs.py --manifest "$manifest" --shard-root "$shard_root"
srun --nodes=1 --ntasks=1 --cpus-per-task="$utility_cpus" --exact \
  "$python_bin" tools/manifest/merge_shards.py --shard-root "$shard_root" --output-root "$merged_root" --resume
srun --nodes=1 --ntasks=1 --cpus-per-task="$utility_cpus" --exact \
  "$python_bin" tools/manifest/verify_outputs.py --manifest "$manifest" --shard-root "$merged_root"
