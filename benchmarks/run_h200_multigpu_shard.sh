#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "ERROR: multigpu shard must run inside Slurm"
    exit 2
fi
if [[ "$(hostname -s)" != "crane7" ]]; then
    echo "ERROR: H200 multigpu shard must run on crane7"
    exit 2
fi
if [[ $# -ne 6 ]]; then
    echo "usage: $0 MODE RUN_NAME MANIFEST_DIR WORKERS SCHEDULE CACHE_SIZE"
    exit 2
fi

mode=$1
run_name=$2
manifest_dir=$3
workers=$4
schedule=$5
cache_size=$6
rank=${SLURM_PROCID:?SLURM_PROCID is required}
if [[ "$mode" != "grasp" && "$mode" != "eval" ]]; then
    echo "ERROR: mode must be grasp or eval"
    exit 2
fi
if [[ "$schedule" != "unordered" && "$schedule" != "grouped" ]]; then
    echo "ERROR: schedule must be unordered or grouped"
    exit 2
fi
if [[ "$mode" == "grasp" && "$(nvidia-smi -L | wc -l)" -ne 1 ]]; then
    echo "ERROR: shard task must see exactly one Slurm-assigned GPU"
    exit 2
fi

repo_root=$(git rev-parse --show-toplevel)
python_bin=${DEXONOMY_PYTHON:-~/miniconda3/envs/dexonomy-h200/bin/python}
dexrun_bin=${DEXONOMY_DEXRUN:-~/miniconda3/envs/dexonomy-h200/bin/dexrun}
source_init_root=${H200_SOURCE_INIT_ROOT:-output_h200_fixed/source33k_sharpa/init_data}
save_root=${H200_MULTIGPU_SAVE_ROOT:-output_h200_multigpu}
artifact_root=${H200_ARTIFACT_ROOT:-benchmark_artifacts/${SLURM_JOB_ID}}
run_root=$save_root/$run_name
shard_root=$run_root/gpu_$rank
artifact_dir=$artifact_root/$run_name/gpu_$rank
manifest=$manifest_dir/gpu_$rank.json

cd "$repo_root"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

if [[ "$mode" == "eval" ]]; then
    if [[ ! -d "$shard_root/grasp_data" ]]; then
        echo "ERROR: missing grasp output for eval: $shard_root/grasp_data"
        exit 3
    fi
    start_epoch=$(date +%s)
    /usr/bin/time -v -o "$artifact_dir/eval-time.txt" \
        "$dexrun_bin" \
        op=eval \
        hand=sharpa \
        "save_dir=$shard_root" \
        skip_done=false \
        skip_traj=true \
        tmpl_upd_mode=disabled \
        "n_worker=$workers" \
        > "$artifact_dir/eval-stdout.txt" 2>&1
    end_epoch=$(date +%s)
    grasp_count=$(find "$shard_root/grasp_data" -type f -name '*.npy' | wc -l)
    eval_count=0
    if [[ -d "$shard_root/succ_grasp" ]]; then
        eval_count=$(find -L "$shard_root/succ_grasp" -type f -name '*.npy' | wc -l)
    fi
    {
        echo "grasp_count=$grasp_count"
        echo "eval_success_count=$eval_count"
        echo "eval_elapsed_seconds=$((end_epoch - start_epoch))"
    } | tee "$artifact_dir/eval-summary.txt"
    exit 0
fi

if [[ -e "$shard_root" ]]; then
    echo "ERROR: output shard already exists: $shard_root"
    exit 3
fi
if [[ -e "$artifact_dir" ]]; then
    echo "ERROR: artifact shard already exists: $artifact_dir"
    exit 3
fi
mkdir -p "$artifact_dir"

"$python_bin" benchmarks/stage_fixed_manifest.py \
    --manifest "$manifest" \
    --source-root "$source_init_root" \
    --dest-root "$shard_root/init_data"

command=(
    "$dexrun_bin"
    op=grasp_admm
    hand=sharpa
    "save_dir=$shard_root"
    skip_done=false
    op.grasp.device=cuda
    'op.grasp.gpus=[0]'
    "op.grasp.process_per_gpu=$workers"
    op.grasp.mesh_query_backend=warp_raw
    "op.grasp.mesh_cache_size=$cache_size"
    "op.grasp.mesh_task_schedule=$schedule"
    op.grasp.step=100
    op.grasp.substep=10
    op.grasp.step_obj=1
    op.grasp.step_hand=1
    op.grasp.rho_admm=1e3
    op.grasp.lr_obj=2e-4
)

{
    date -Is
    hostname
    echo "SLURM_JOB_ID=$SLURM_JOB_ID"
    echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-}"
    echo "SLURM_PROCID=$SLURM_PROCID"
    echo "SLURM_LOCALID=${SLURM_LOCALID:-}"
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
    echo "workers=$workers"
    echo "schedule=$schedule"
    echo "mesh_cache_size=$cache_size"
    echo "manifest=$manifest"
    taskset -pc $$
    grep -E '^(Cpus_allowed_list|Mems_allowed_list):' /proc/self/status
    git rev-parse HEAD
    git status --short
    printf "command="
    printf "%q " "${command[@]}"
    printf "\n"
    nvidia-smi -L
    nvidia-smi
    nvidia-smi topo -m
    lscpu
} > "$artifact_dir/metadata.txt" 2>&1
"${command[@]}" --cfg job --resolve > "$artifact_dir/hydra-config.yaml"
nvidia-smi nvlink -g 0 > "$artifact_dir/nvlink-before.txt" 2>&1 || true

nvidia-smi dmon -i 0 -s pucvmet -d 2 > "$artifact_dir/nvidia-dmon.txt" 2>&1 &
gpu_mon=$!
pidstat -rudw -p ALL 2 > "$artifact_dir/pidstat.txt" 2>&1 &
cpu_mon=$!
mpstat -P ALL 2 > "$artifact_dir/mpstat.txt" 2>&1 &
core_mon=$!
iostat -xz 2 > "$artifact_dir/iostat.txt" 2>&1 &
io_mon=$!
(
    while true; do
        date +%s
        nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory \
            --format=csv,noheader || true
        sleep 2
    done
) > "$artifact_dir/compute-apps.csv" 2>&1 &
app_mon=$!

cleanup() {
    kill "$gpu_mon" "$cpu_mon" "$core_mon" "$io_mon" "$app_mon" 2>/dev/null || true
    wait "$gpu_mon" "$cpu_mon" "$core_mon" "$io_mon" "$app_mon" 2>/dev/null || true
}
trap cleanup EXIT

start_epoch=$(date +%s)
set +e
/usr/bin/time -v -o "$artifact_dir/time.txt" "${command[@]}" \
    > "$artifact_dir/stdout.txt" 2>&1
status=$?
set -e
end_epoch=$(date +%s)
cleanup
trap - EXIT
nvidia-smi nvlink -g 0 > "$artifact_dir/nvlink-after.txt" 2>&1 || true

input_count=$(find "$shard_root/init_data" -type f -name '*.npy' | wc -l)
success_count=0
if [[ -d "$shard_root/grasp_data" ]]; then
    success_count=$(find "$shard_root/grasp_data" -type f -name '*.npy' | wc -l)
fi
elapsed=$((end_epoch - start_epoch))
"$python_bin" benchmarks/summarize_mesh_query_metrics.py \
    "$shard_root/log/grasp_admm_0/mesh_query_metrics" \
    --elapsed-seconds "$elapsed" \
    --output "$artifact_dir/mesh-query-metrics.json" \
    > "$artifact_dir/mesh-query-metrics-stdout.txt"
{
    echo "status=$status"
    echo "gpu_rank=$rank"
    echo "workers=$workers"
    echo "schedule=$schedule"
    echo "mesh_cache_size=$cache_size"
    echo "input_count=$input_count"
    echo "success_count=$success_count"
    echo "elapsed_seconds=$elapsed"
    awk -v n="$input_count" -v t="$elapsed" 'BEGIN {printf "inputs_per_second=%.6f\n", n/t}'
    awk '
        !/^#/ && NF >= 15 {
            n += 1; sm += $5; fb += $15;
            if ($5 > max_sm) max_sm = $5;
            if ($15 > max_fb) max_fb = $15;
        }
        END {
            if (n > 0) {
                printf "gpu_sm_percent_mean=%.3f\n", sm/n;
                printf "gpu_sm_percent_max=%.3f\n", max_sm;
                printf "gpu_fb_mib_mean=%.3f\n", fb/n;
                printf "gpu_fb_mib_max=%.3f\n", max_fb;
            }
        }
    ' "$artifact_dir/nvidia-dmon.txt"
} | tee "$artifact_dir/summary.txt"
exit "$status"
