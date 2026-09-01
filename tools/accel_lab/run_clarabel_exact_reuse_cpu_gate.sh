#!/usr/bin/env bash
set -euo pipefail

readonly python_bin=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly repository=.

if [[ $# -ne 1 ]]; then
    echo "usage: $0 OUTPUT_DIR" >&2
    exit 2
fi

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${repository}${PYTHONPATH:+:${PYTHONPATH}}"

exec "${python_bin}" \
    "${repository}/tools/accel_lab/clarabel_exact_reuse_cpu_gate.py" \
    --output-dir "$1"
