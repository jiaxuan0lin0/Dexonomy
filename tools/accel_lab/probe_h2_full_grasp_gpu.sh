#!/usr/bin/env bash
set -euo pipefail

# Run this in a short `srun --gres=gpu:1` step before the full gate.  Slurm's
# global step GPU id is authoritative; CUDA_VISIBLE_DEVICES may be renumbered
# by the device cgroup.
readonly step_gpus=${SLURM_STEP_GPUS:-}
[[ -n "$step_gpus" && "$step_gpus" != *,* ]] || {
  echo "expected exactly one SLURM_STEP_GPUS entry, got ${step_gpus:-unset}" >&2
  exit 2
}
readonly step_ref="${SLURM_JOB_ID:?}.${SLURM_STEP_ID:?}"
readonly step_record=$(scontrol show step "$step_ref" | tr '\n' ' ')
[[ "$step_record" == *"gres/gpu=1"* ]] || {
  echo "StepTRES does not show exactly one GPU: $step_record" >&2
  exit 2
}
# The device cgroup renumbers a globally allocated STEP_GPUS=1 to visible
# nvidia-smi index 0.  Its one visible UUID is the safe physical identity.
mapfile -t visible_uuids < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[[ ${#visible_uuids[@]} -eq 1 && "${visible_uuids[0]}" == GPU-* ]] || {
  echo "expected exactly one cgroup-visible UUID, got ${visible_uuids[*]:-none}" >&2
  exit 2
}
readonly allocated_uuid=${visible_uuids[0]}
export H2_FULL_GRASP_ALLOCATED_UUID="$allocated_uuid"

~/miniconda3/envs/dexonomy-gpu/bin/python - <<'PY'
import json
import os
import torch

expected = os.environ["H2_FULL_GRASP_ALLOCATED_UUID"].lower().removeprefix("gpu-")
if torch.cuda.device_count() != 1:
    raise SystemExit(f"expected one visible CUDA GPU, got {torch.cuda.device_count()}")
actual = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
if actual != expected:
    raise SystemExit(f"allocated/visible UUID mismatch: {expected} != {actual}")
print(json.dumps({
    "probe": "PASS",
    "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
    "slurm_step_gpus": os.environ.get("SLURM_STEP_GPUS"),
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "physical_uuid": "GPU-" + actual,
    "torch_logical_device": 0,
    "torch_name": torch.cuda.get_device_name(0),
}, sort_keys=True), flush=True)
PY
