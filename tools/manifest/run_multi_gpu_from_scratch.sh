#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 RUN_NAME GPU_COUNT" >&2
  exit 2
fi

run_name=$1
gpu_count=$2
repo=${DEXONOMY_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}
source_save_dir=${SOURCE_SAVE_DIR:-output/production_source}
source_root=${SOURCE_INIT_ROOT:-$source_save_dir/init_data}
manifest=${MANIFEST:-manifests/all.json}
init_n_cfg=${INIT_N_CFG:-100}
python_bin=${DEXONOMY_PYTHON:-python}

[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "run inside an existing Slurm allocation" >&2; exit 2; }
cd "$repo"

export SOURCE_SAVE_DIR="$source_save_dir"
export SOURCE_INIT_ROOT="$source_root"
export MANIFEST="$manifest"

if [[ -f "$manifest" ]]; then
  [[ -d "$source_root" ]] || { echo "manifest exists but source root is missing: $source_root" >&2; exit 2; }
  echo "using existing initialization manifest: $manifest"
else
  tools/manifest/run_multi_gpu_initialization.sh "$source_save_dir" "$gpu_count" "$init_n_cfg"
  srun --nodes=1 --ntasks=1 --cpus-per-task="${DEXONOMY_UTILITY_CPUS:-4}" --exact \
    "$python_bin" tools/manifest/build_init_manifest.py \
    --source-root "$source_root" \
    --output "$manifest"
fi

exec tools/manifest/run_multi_gpu_production.sh "$run_name" "$gpu_count"
