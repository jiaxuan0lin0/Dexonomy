#!/usr/bin/env bash
set -euo pipefail

readonly repository=.
readonly python_bin=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly expected_job_id=62495
readonly expected_uuid=GPU-72c40760-0a8c-35d5-450a-de42413b0031

if [[ $# -ne 1 ]]; then
  echo "usage: $0 FRESH_OUTPUT_ROOT" >&2
  exit 64
fi
readonly output_root=$1

[[ ${SLURM_JOB_ID:-} == "$expected_job_id" ]] || {
  echo "expected SLURM_JOB_ID=$expected_job_id, got ${SLURM_JOB_ID:-unset}" >&2
  exit 65
}
[[ -n ${SLURM_STEP_ID:-} && ${SLURM_STEP_ID:-} != batch ]] || {
  echo "refusing to run outside a Slurm child step" >&2
  exit 66
}
[[ ${SLURM_CPUS_PER_TASK:-} =~ ^[0-9]+$ ]] &&
  (( SLURM_CPUS_PER_TASK >= 1 && SLURM_CPUS_PER_TASK <= 15 )) || {
  echo "gate requires 1..15 CPUs, got ${SLURM_CPUS_PER_TASK:-unset}" >&2
  exit 67
}
readonly step_gpus=${SLURM_STEP_GPUS:-}
[[ -n "$step_gpus" && "$step_gpus" != *,* ]] || {
  echo "expected exactly one SLURM_STEP_GPUS entry, got ${step_gpus:-unset}" >&2
  exit 68
}
readonly step_ref=${SLURM_JOB_ID}.${SLURM_STEP_ID}
readonly step_record=$(scontrol show step "$step_ref" | tr '\n' ' ')
[[ "$step_record" == *"gres/gpu=1"* ]] || {
  echo "Slurm step does not own exactly one GPU: $step_record" >&2
  exit 69
}
mapfile -t visible_uuids < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[[ ${#visible_uuids[@]} -eq 1 && ${visible_uuids[0]} == "$expected_uuid" ]] || {
  echo "expected only $expected_uuid, got ${visible_uuids[*]:-none}" >&2
  exit 70
}
[[ ! -e "$output_root" && ! -L "$output_root" ]] || {
  echo "refusing existing output: $output_root" >&2
  exit 71
}

cd "$repository"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK}

"$python_bin" - <<'PY'
import os
import torch

expected = "72c407600a8c35d5450ade42413b0031"
assert torch.cuda.device_count() == 1, torch.cuda.device_count()
actual = (
    str(torch.cuda.get_device_properties(0).uuid)
    .lower()
    .removeprefix("gpu-")
    .replace("-", "")
)
assert actual == expected, (actual, expected)
assert int(os.environ["SLURM_CPUS_PER_TASK"]) <= 15
print(
    "GRASP_GEOMETRY_REUSE_GPU_ASSERT "
    f"job={os.environ['SLURM_JOB_ID']} step={os.environ['SLURM_STEP_ID']} "
    f"step_gpus={os.environ['SLURM_STEP_GPUS']} uuid=GPU-{actual}",
    flush=True,
)
PY

exec "$python_bin" tools/accel_lab/grasp_geometry_reuse_gpu_gate.py \
  "$output_root" \
  --gpu 0 \
  --expected-job-id "$expected_job_id" \
  --expected-gpu-uuid "$expected_uuid"
