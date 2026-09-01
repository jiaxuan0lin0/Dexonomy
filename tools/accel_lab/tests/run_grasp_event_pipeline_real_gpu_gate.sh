#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
  echo "usage: $0 FRESH_EXACT_ROOT FRESH_TIMING_ROOT" >&2
  exit 64
fi

readonly repository=.
readonly python_bin=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly gate=${repository}/tools/accel_lab/tests/grasp_event_pipeline_real_gpu_gate.py
readonly allowed_root=${repository}/output/optimization/crane5_accel_lab/grasp_event_pipeline
readonly expected_job_id=62495
readonly expected_gpu_uuid=GPU-72c40760-0a8c-35d5-450a-de42413b0031
readonly exact_root=$(realpath -m -- "$1")
readonly timing_root=$(realpath -m -- "$2")

for output_root in "$exact_root" "$timing_root"; do
  [[ "$output_root" == "${allowed_root}/"* ]] || {
    echo "output must be a fresh child of ${allowed_root}: $output_root" >&2
    exit 64
  }
  [[ ! -e "$output_root" && ! -L "$output_root" ]] || {
    echo "refusing to overwrite existing output: $output_root" >&2
    exit 64
  }
done
[[ "$exact_root" != "$timing_root" ]] || {
  echo "exact and timing outputs must be distinct" >&2
  exit 64
}
[[ "${exact_root}/" != "${timing_root}/"* && "${timing_root}/" != "${exact_root}/"* ]] || {
  echo "exact and timing outputs must not contain one another" >&2
  exit 64
}

readonly observed_job_id=${SLURM_JOB_ID:-${SLURM_JOBID:-}}
[[ "$observed_job_id" == "$expected_job_id" ]] || {
  echo "launcher is pinned to Slurm job $expected_job_id" >&2
  exit 65
}
[[ -n ${SLURM_STEP_ID:-} && ${SLURM_STEP_ID} != batch && ${SLURM_STEP_ID} != extern ]] || {
  echo "launcher requires one dedicated Slurm child step" >&2
  exit 66
}
[[ $(hostname -s) == crane5 ]] || {
  echo "launcher is pinned to crane5" >&2
  exit 67
}
[[ ${SLURM_CPUS_PER_TASK:-} =~ ^[0-9]+$ ]] && (( SLURM_CPUS_PER_TASK >= 4 )) || {
  echo "launcher requires SLURM_CPUS_PER_TASK>=4" >&2
  exit 68
}
[[ -n ${SLURM_STEP_GPUS:-} && ${SLURM_STEP_GPUS} != *,* ]] || {
  echo "launcher requires exactly one SLURM_STEP_GPUS entry" >&2
  exit 69
}

readonly step_ref=${expected_job_id}.${SLURM_STEP_ID}
readonly step_record=$(scontrol show step -o "$step_ref")
[[ " $step_record " =~ [[:space:]]State=RUNNING([[:space:]]|$) ]] || {
  echo "Slurm child step is not RUNNING: $step_record" >&2
  exit 70
}
[[ "$step_record" == *"NodeList=crane5"* ]] || {
  echo "Slurm child step is not on crane5: $step_record" >&2
  exit 71
}
[[ " $step_record " =~ [[:space:]]TRES=[^[:space:]]*gres/gpu=1(,|[[:space:]]) ]] || {
  echo "StepTRES must prove exactly one GPU: $step_record" >&2
  exit 72
}
[[ " $step_record " =~ [[:space:]]TRES=[^[:space:]]*cpu=([0-9]+)(,|[[:space:]]) ]] || {
  echo "StepTRES does not contain a CPU allocation: $step_record" >&2
  exit 73
}
readonly step_tres_cpus=${BASH_REMATCH[1]}
(( step_tres_cpus >= 4 )) || {
  echo "StepTRES requires at least four CPUs, got $step_tres_cpus" >&2
  exit 73
}

readonly physical_visible=${CUDA_VISIBLE_DEVICES:-}
IFS=',' read -r -a physical_tokens <<< "$physical_visible"
(( ${#physical_tokens[@]} == 1 )) && [[ -n ${physical_tokens[0]} ]] || {
  echo "launcher requires exactly one Slurm-visible GPU token" >&2
  exit 74
}
mapfile -t physical_uuids < <(
  nvidia-smi --id="${physical_tokens[0]}" \
    --query-gpu=uuid --format=csv,noheader,nounits
)
(( ${#physical_uuids[@]} == 1 )) && [[ ${physical_uuids[0]} == "$expected_gpu_uuid" ]] || {
  echo "expected physical $expected_gpu_uuid, got ${physical_uuids[*]:-none}" >&2
  exit 75
}

# The server is scoped to this one child allocation and starts against the
# physical UUID.  Clients are remapped to the server's allocation-local
# logical device 0 only after the control daemon is alive.
readonly mps_root=$(mktemp -d "/tmp/dexonomy-mps-event-lab-${expected_job_id}.XXXXXX")
chmod 700 "$mps_root"
export CUDA_MPS_PIPE_DIRECTORY=${mps_root}/pipe
export CUDA_MPS_LOG_DIRECTORY=${mps_root}/log
mkdir -m 700 "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

mps_started=0
cleanup() {
  local status=$?
  trap - EXIT INT TERM
  if (( mps_started == 1 )); then
    CUDA_VISIBLE_DEVICES="$expected_gpu_uuid" \
      GPU_DEVICE_ORDINAL="$expected_gpu_uuid" \
      nvidia-cuda-mps-control <<<"quit" >/dev/null 2>&1 || true
  fi
  if [[ "$mps_root" == "/tmp/dexonomy-mps-event-lab-${expected_job_id}."* ]]; then
    rm -rf -- "$mps_root"
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

CUDA_VISIBLE_DEVICES="$expected_gpu_uuid" \
  GPU_DEVICE_ORDINAL="$expected_gpu_uuid" \
  nvidia-cuda-mps-control -d
mps_started=1

export CUDA_VISIBLE_DEVICES=0
export GPU_DEVICE_ORDINAL=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "$repository"
"$python_bin" - <<'PY'
import os
import torch

expected = "72c407600a8c35d5450ade42413b0031"
assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
assert os.environ["GPU_DEVICE_ORDINAL"] == "0"
assert torch.cuda.device_count() == 1, torch.cuda.device_count()
actual = (
    str(torch.cuda.get_device_properties(0).uuid)
    .lower()
    .removeprefix("gpu-")
    .replace("-", "")
)
assert actual == expected, (actual, expected)
print(
    "EVENT_PIPELINE_GPU_ASSERT "
    f"job={os.environ['SLURM_JOB_ID']} step={os.environ['SLURM_STEP_ID']} "
    f"uuid=GPU-{actual} logical_cuda=0",
    flush=True,
)
PY

"$python_bin" "$gate" exact "$exact_root" \
  --gpu 0 \
  --expected-gpu-uuid "$expected_gpu_uuid"

"$python_bin" "$gate" timing "$exact_root" "$timing_root" \
  --gpu 0 \
  --expected-gpu-uuid "$expected_gpu_uuid"
