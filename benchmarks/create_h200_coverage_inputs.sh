#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "ERROR: coverage inputs must be generated inside Slurm"
    exit 2
fi
if [[ "$(hostname -s)" != "crane7" ]]; then
    echo "ERROR: H200 coverage inputs must be generated on crane7"
    exit 2
fi

repo_root=$(git rev-parse --show-toplevel)
python_bin=${DEXONOMY_PYTHON:-~/miniconda3/envs/dexonomy-h200/bin/python}
dexrun_bin=${DEXONOMY_DEXRUN:-~/miniconda3/envs/dexonomy-h200/bin/dexrun}
fixture_root=${H200_COVERAGE_FIXTURE_ROOT:-benchmark_artifacts/${SLURM_JOB_ID}/coverage-fixtures}
save_root=${H200_COVERAGE_SAVE_ROOT:-output_h200_fixed}
exp_name=${H200_COVERAGE_EXP_NAME:-source_coverage}
output_root=${save_root}/${exp_name}_sharpa

cd "$repo_root"
if [[ -e "$fixture_root" ]]; then
    echo "ERROR: fixture path already exists; refusing to overwrite: $fixture_root"
    exit 3
fi
if [[ -e "$output_root" ]]; then
    echo "ERROR: output path already exists; refusing to overwrite: $output_root"
    exit 3
fi

"$python_bin" benchmarks/create_h200_coverage_fixtures.py \
    --output-root "$fixture_root"

mapfile -t templates < <(
    find assets/hand/sharpa/init_tmpl -maxdepth 1 -type f -name '*.npy' \
        -printf '%f\n' | sed 's/\.npy$//' | sort -V
)
if [[ ${#templates[@]} -ne 33 ]]; then
    echo "ERROR: expected 33 Sharpa templates, found ${#templates[@]}"
    exit 4
fi

for template in "${templates[@]}"; do
    echo "template_start=$template time=$(date -Is)"
    "$dexrun_bin" \
        op=init \
        hand=sharpa \
        "tmpl_name=$template" \
        op.epoch=1 \
        op.object.n_cfg=2 \
        op.object.batch_size=2 \
        "op.object.cfg_path=$fixture_root/scene_cfg/**/floating/*.npy" \
        'init_gpu=[0]' \
        n_worker=2 \
        "save_root=$save_root" \
        "exp_name=$exp_name" \
        skip_done=true
    count=$(find "$output_root/init_data/$template" -type f -name '*.npy' | wc -l)
    if [[ "$count" -ne 20 ]]; then
        echo "ERROR: expected 20 inputs for $template, found $count"
        exit 5
    fi
    echo "template_done=$template count=$count time=$(date -Is)"
done

total=$(find "$output_root/init_data" -type f -name '*.npy' | wc -l)
if [[ "$total" -ne 660 ]]; then
    echo "ERROR: expected 660 total coverage inputs, found $total"
    exit 6
fi
echo "coverage_inputs=$total output_root=$output_root"
