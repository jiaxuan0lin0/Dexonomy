#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "ERROR: evaluation must run inside a Slurm allocation"
    exit 2
fi
if [[ "$(hostname -s)" != "crane7" ]]; then
    echo "ERROR: H200 evaluation must run on crane7"
    exit 2
fi
if [[ $# -ne 1 ]]; then
    echo "usage: $0 EXP_NAME"
    exit 2
fi

exp_name=$1
repo_root=$(git rev-parse --show-toplevel)
python_bin=${DEXONOMY_PYTHON:-~/miniconda3/envs/dexonomy-h200/bin/python}
dexrun_bin=${DEXONOMY_DEXRUN:-~/miniconda3/envs/dexonomy-h200/bin/dexrun}
save_root=${H200_SAVE_ROOT:-output_h200_bench}
artifact_root=${H200_ARTIFACT_ROOT:-benchmark_artifacts/${SLURM_JOB_ID}}
artifact_dir=${artifact_root}/${exp_name}
run_root=${save_root}/${exp_name}_sharpa

cd "$repo_root"
mkdir -p "$artifact_dir"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

start_epoch=$(date +%s)
/usr/bin/time -v -o "$artifact_dir/eval-time.txt" \
    "$dexrun_bin" \
    op=eval \
    hand=sharpa \
    "save_root=$save_root" \
    "exp_name=$exp_name" \
    skip_done=false \
    skip_traj=true \
    tmpl_upd_mode=disabled \
    n_worker=32 \
    > "$artifact_dir/eval-stdout.txt" 2>&1
end_epoch=$(date +%s)

grasp_count=$(find "$run_root/grasp_data" -type f -name '*.npy' | wc -l)
eval_success_count=0
if [[ -d "$run_root/succ_grasp" ]]; then
    eval_success_count=$(find -L "$run_root/succ_grasp" -type f -name '*.npy' | wc -l)
fi
{
    echo "grasp_count=$grasp_count"
    echo "eval_success_count=$eval_success_count"
    echo "eval_elapsed_seconds=$((end_epoch - start_epoch))"
} | tee "$artifact_dir/eval-summary.txt"
