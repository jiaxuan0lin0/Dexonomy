#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
  echo "usage: $0 FRESH_OUTPUT_DIR [diverse|scene_local|both]" >&2
  exit 64
fi

readonly output_dir=$1
readonly requested_layout=${2:-both}
readonly repo=.
readonly python=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly driver="$repo/tools/accel_lab/grasp_nc16_gpu_island_width_gate.py"
readonly expected_job_id=62495
readonly expected_uuid=GPU-72c40760-0a8c-35d5-450a-de42413b0031

[[ "$output_dir" == /* ]] || {
  echo "output must be absolute" >&2
  exit 64
}
[[ ! -e "$output_dir" && ! -L "$output_dir" ]] || {
  echo "refusing existing output: $output_dir" >&2
  exit 64
}
[[ "${SLURM_JOB_ID:-}" == "$expected_job_id" ]] || {
  echo "launcher is pinned to job $expected_job_id" >&2
  exit 65
}
[[ -n "${SLURM_STEP_ID:-}" && "${SLURM_STEP_ID}" != batch && "${SLURM_STEP_ID}" != extern ]] || {
  echo "launcher requires a dedicated child step" >&2
  exit 66
}
readonly step_ref="${SLURM_JOB_ID}.${SLURM_STEP_ID}"
readonly step_record=$(scontrol show step "$step_ref" | tr '\n' ' ')
[[ "$step_record" == *"State=RUNNING"* && "$step_record" == *"NodeList=crane5"* ]] || {
  echo "child step is not RUNNING on crane5: $step_record" >&2
  exit 73
}
[[ "$step_record" == *"gres/gpu=1"* ]] || {
  echo "StepTRES must contain exactly gres/gpu=1: $step_record" >&2
  exit 74
}
[[ "${SLURM_CPUS_PER_TASK:-0}" -eq 60 ]] || {
  echo "gate requires exactly 60 allocated CPUs" >&2
  exit 74
}
mapfile -t visible_uuids < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[[ ${#visible_uuids[@]} -eq 1 && "${visible_uuids[0]}" == "$expected_uuid" ]] || {
  echo "expected only $expected_uuid, got ${visible_uuids[*]:-none}" >&2
  exit 75
}

case "$requested_layout" in
  diverse) readonly layout_args=(--layout diverse) ;;
  scene_local) readonly layout_args=(--layout scene_local) ;;
  both) readonly layout_args=(--layout diverse --layout scene_local) ;;
  *) echo "layout must be diverse, scene_local, or both" >&2; exit 64 ;;
esac

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID

cd "$repo"
exec "$python" "$driver" run "$output_dir" \
  "${layout_args[@]}" \
  --width 8 --width 16 --width 32 --width 64 \
  --steps "${NC16_ISLAND_STEPS:-3}" \
  --cpu-solver-workers 60 \
  --gpu 0 \
  --expected-gpu-uuid "$expected_uuid"
