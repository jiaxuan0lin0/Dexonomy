#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "ERROR: benchmark must run inside a Slurm allocation"
    exit 2
fi
if [[ "$(hostname -s)" != "crane7" ]]; then
    echo "ERROR: H200 benchmark must run on crane7"
    exit 2
fi
if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "usage: $0 PROCESS_PER_GPU MANIFEST EXP_NAME [MESH_QUERY_BACKEND]"
    exit 2
fi

process_per_gpu=$1
manifest=$2
exp_name=$3
mesh_query_backend=${4:-trimesh}
repo_root=$(git rev-parse --show-toplevel)
python_bin=${DEXONOMY_PYTHON:-~/miniconda3/envs/dexonomy-h200/bin/python}
dexrun_bin=${DEXONOMY_DEXRUN:-~/miniconda3/envs/dexonomy-h200/bin/dexrun}
source_init_root=${H200_SOURCE_INIT_ROOT:-output_h200_fixed/source33k_sharpa/init_data}
save_root=${H200_SAVE_ROOT:-output_h200_bench}
artifact_root=${H200_ARTIFACT_ROOT:-benchmark_artifacts/${SLURM_JOB_ID}}
artifact_dir=${artifact_root}/${exp_name}
run_root=${save_root}/${exp_name}_sharpa
init_root=${run_root}/init_data
mesh_cache_size=${H200_MESH_CACHE_SIZE:-32}
input_limit=${H200_INPUT_LIMIT:-}

cd "$repo_root"
if [[ -e "$run_root" ]]; then
    echo "ERROR: output path already exists; refusing to overwrite: $run_root"
    exit 3
fi
if [[ -e "$artifact_dir" ]]; then
    echo "ERROR: artifact path already exists; refusing to overwrite: $artifact_dir"
    exit 3
fi
mkdir -p "$artifact_dir"

export CUDA_VISIBLE_DEVICES=${H200_GPU:-0}
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

stage_command=(
    "$python_bin" benchmarks/stage_fixed_manifest.py
    --manifest "$manifest"
    --source-root "$source_init_root"
    --dest-root "$init_root"
)
if [[ -n "$input_limit" ]]; then
    stage_command+=(--limit "$input_limit")
fi
"${stage_command[@]}"

command=(
    "$dexrun_bin"
    op=grasp_admm
    hand=sharpa
    "save_root=$save_root"
    "exp_name=$exp_name"
    skip_done=false
    op.grasp.device=cuda
    'op.grasp.gpus=[0]'
    "op.grasp.process_per_gpu=$process_per_gpu"
    "op.grasp.mesh_query_backend=$mesh_query_backend"
    "op.grasp.mesh_cache_size=$mesh_cache_size"
    op.grasp.step=100
)
run_command=("${command[@]}")
if [[ -n "${H200_CPROFILE_OUTPUT:-}" ]]; then
    run_command=(
        "$python_bin" -m cProfile
        -o "$artifact_dir/$H200_CPROFILE_OUTPUT"
        "$dexrun_bin" "${command[@]:1}"
    )
fi

{
    date -Is
    hostname
    echo "SLURM_JOB_ID=$SLURM_JOB_ID"
    echo "SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST:-}"
    echo "SLURM_CPU_BIND=${SLURM_CPU_BIND:-}"
    echo "SLURM_MEM_BIND=${SLURM_MEM_BIND:-}"
    echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    echo "mesh_query_backend=$mesh_query_backend"
    echo "mesh_cache_size=$mesh_cache_size"
    echo "input_limit=${input_limit:-all}"
    taskset -pc $$
    grep -E '^(Cpus_allowed_list|Mems_allowed_list):' /proc/self/status
    git rev-parse HEAD
    git status --short
    printf "command="
    printf "%q " "${run_command[@]}"
    printf "\n"
    nvidia-smi
    nvidia-smi topo -m
    lscpu
    echo "numa_node0_cpulist=$(cat /sys/devices/system/node/node0/cpulist)"
    echo "numa_node1_cpulist=$(cat /sys/devices/system/node/node1/cpulist)"
    conda list -n dexonomy-h200
} > "$artifact_dir/metadata.txt" 2>&1

"${command[@]}" --cfg job --resolve > "$artifact_dir/hydra-config.yaml"
nvidia-smi dmon -i 0 -s pucvmet -d 2 > "$artifact_dir/nvidia-dmon.txt" 2>&1 &
gpu_mon=$!
pidstat -rudw -p ALL 2 > "$artifact_dir/pidstat.txt" 2>&1 &
cpu_mon=$!
mpstat -P ALL 2 > "$artifact_dir/mpstat.txt" 2>&1 &
core_mon=$!
iostat -xz 2 > "$artifact_dir/iostat.txt" 2>&1 &
io_mon=$!

cleanup() {
    kill "$gpu_mon" "$cpu_mon" "$core_mon" "$io_mon" 2>/dev/null || true
    wait "$gpu_mon" "$cpu_mon" "$core_mon" "$io_mon" 2>/dev/null || true
}
trap cleanup EXIT

start_epoch=$(date +%s)
set +e
/usr/bin/time -v -o "$artifact_dir/time.txt" "${run_command[@]}" \
    > "$artifact_dir/stdout.txt" 2>&1
status=$?
set -e
end_epoch=$(date +%s)
cleanup
trap - EXIT

input_count=$(find "$init_root" -type f -name '*.npy' | wc -l)
success_count=0
if [[ -d "$run_root/grasp_data" ]]; then
    success_count=$(find "$run_root/grasp_data" -type f -name '*.npy' | wc -l)
fi
elapsed=$((end_epoch - start_epoch))
"$python_bin" benchmarks/summarize_mesh_query_metrics.py \
    "$run_root/log/grasp_admm_0/mesh_query_metrics" \
    --elapsed-seconds "$elapsed" \
    --output "$artifact_dir/mesh-query-metrics.json" \
    > "$artifact_dir/mesh-query-metrics-stdout.txt"
{
    echo "status=$status"
    echo "process_per_gpu=$process_per_gpu"
    echo "input_count=$input_count"
    echo "success_count=$success_count"
    echo "elapsed_seconds=$elapsed"
    awk -v n="$input_count" -v t="$elapsed" 'BEGIN {printf "initialization_per_second=%.6f\n", n/t}'
    awk -v n="$success_count" -v t="$elapsed" 'BEGIN {printf "successful_grasp_per_second=%.6f\n", n/t}'
    awk '
        !/^#/ && NF >= 15 {
            n += 1; power += $2; sm += $5; fb += $15;
            if ($5 > max_sm) max_sm = $5;
            if ($15 > max_fb) max_fb = $15;
        }
        END {
            if (n > 0) {
                printf "gpu_power_w_mean=%.3f\n", power/n;
                printf "gpu_sm_percent_mean=%.3f\n", sm/n;
                printf "gpu_sm_percent_max=%.3f\n", max_sm;
                printf "gpu_fb_mib_mean=%.3f\n", fb/n;
                printf "gpu_fb_mib_max=%.3f\n", max_fb;
            }
        }
    ' "$artifact_dir/nvidia-dmon.txt"
} | tee "$artifact_dir/summary.txt"

exit "$status"
