#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-h200-4gpu
#SBATCH --nodes=1
#SBATCH --nodelist=crane7
#SBATCH --gres=gpu:4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --hint=nomultithread
#SBATCH --mem=700G
#SBATCH --exclusive
#SBATCH --time=07-00:00:00

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "ERROR: 4-GPU benchmark must run inside Slurm"
    exit 2
fi
if [[ "$(hostname -s)" != "crane7" ]]; then
    echo "ERROR: 4-GPU H200 benchmark must run on crane7"
    exit 2
fi
if [[ $# -ne 5 ]]; then
    echo "usage: sbatch $0 RUN_NAME MANIFEST_DIR WORKERS SCHEDULE CACHE_SIZE"
    exit 2
fi

run_name=$1
manifest_dir=$2
workers=$3
schedule=$4
cache_size=$5
repo_root=$(git rev-parse --show-toplevel)
artifact_root=${H200_ARTIFACT_ROOT:-benchmark_artifacts/${SLURM_JOB_ID}}
mkdir -p "$artifact_root/$run_name"
cd "$repo_root"

launch_shards() {
    local mode=$1
    srun \
        --nodes=1 \
        --ntasks=4 \
        --cpus-per-task=16 \
        --gpus-per-task=1 \
        --gpu-bind=single:1 \
        --hint=nomultithread \
        --kill-on-bad-exit=1 \
        --exact \
        bash -c '
            rank=$SLURM_PROCID
            first=$((rank * 16))
            last=$((first + 15))
            exec taskset -c "$first-$last" \
                benchmarks/run_h200_multigpu_shard.sh "$@"
        ' _ "$mode" "$run_name" "$manifest_dir" "$workers" "$schedule" "$cache_size"
}

start_epoch=$(date +%s)
launch_shards grasp
end_epoch=$(date +%s)
echo "grasp_wall_seconds=$((end_epoch - start_epoch))" > "$artifact_root/$run_name/wall.txt"
launch_shards eval
