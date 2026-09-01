#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: $0 OUTPUT_DIR EXPECTED_GPU_UUID EXPECTED_JOB_ID [GPU_INDEX]" >&2
  exit 64
fi

OUTPUT_DIR=$1
EXPECTED_GPU_UUID=$2
EXPECTED_JOB_ID=$3
GPU_INDEX=${4:-0}
REPOSITORY=.
PYTHON=~/miniconda3/envs/dexonomy-gpu/bin/python

cd "$REPOSITORY"
exec "$PYTHON" tools/accel_lab/mujoco_transform_full_grasp_gate.py \
  "$OUTPUT_DIR" \
  --gpu "$GPU_INDEX" \
  --expected-gpu-uuid "$EXPECTED_GPU_UUID" \
  --expected-job-id "$EXPECTED_JOB_ID"
