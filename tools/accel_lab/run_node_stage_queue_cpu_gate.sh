#!/usr/bin/env bash
set -euo pipefail

readonly gate_repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly gate_python="${DEXONOMY_GATE_PYTHON:-~/miniconda3/envs/dexonomy-gpu/bin/python}"

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    echo "refusing to run the CPU-only lab gate inside a Slurm allocation" >&2
    exit 2
fi
if [[ $# -eq 0 ]]; then
    echo "usage: $0 --output-root /tmp/a-fresh-node-stage-queue-gate [options]" >&2
    exit 2
fi

export CUDA_VISIBLE_DEVICES=""
cd "$gate_repo"
exec "$gate_python" tools/accel_lab/node_stage_queue_gate.py "$@"
