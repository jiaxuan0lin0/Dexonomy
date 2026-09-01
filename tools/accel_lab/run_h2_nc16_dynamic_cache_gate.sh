#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
  echo "usage: $0 OUTPUT_DIR SOCKET_BASENAME" >&2
  exit 2
fi

readonly output_dir=$1
readonly socket_basename=$2
readonly repo=.
readonly sandbox="$repo/output/optimization/crane5_62438/cupiqp_sandbox"
readonly bridge="$sandbox/h2_runtime_bridge"
readonly python=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly server="$repo/tools/accel_lab/h2_nc16_dynamic_cache_sidecar.jl"
readonly driver="$repo/tools/accel_lab/h2_nc16_dynamic_cache_gate.py"
readonly socket_path="$bridge/$socket_basename"
readonly socket_client_path="output/optimization/crane5_62438/cupiqp_sandbox/h2_runtime_bridge/$socket_basename"
readonly ready_timeout_sec=${H2_DYNAMIC_CACHE_READY_TIMEOUT_SEC:-600}
readonly cpu_workers=${H2_DYNAMIC_CACHE_CPU_WORKERS:-8}

[[ "$output_dir" == /* ]] || {
  echo "OUTPUT_DIR must be absolute" >&2
  exit 2
}
[[ "$output_dir" == "$repo/output/optimization/crane5_accel_lab/"* ]] || {
  echo "OUTPUT_DIR must stay below crane5_accel_lab" >&2
  exit 2
}
[[ "$socket_basename" == *.sock && "$socket_basename" != */* ]] || {
  echo "socket basename must be a plain .sock name" >&2
  exit 2
}
[[ ! -e "$socket_path" && ! -L "$socket_path" ]] || {
  echo "refusing existing socket path: $socket_path" >&2
  exit 2
}
[[ ! -e "$output_dir" ]] || {
  echo "refusing existing output directory: $output_dir" >&2
  exit 2
}
[[ "$cpu_workers" =~ ^[1-8]$ ]] || {
  echo "H2_DYNAMIC_CACHE_CPU_WORKERS must be in [1,8]" >&2
  exit 2
}
[[ "$ready_timeout_sec" =~ ^[0-9]+$ ]] &&
  (( ready_timeout_sec >= 30 && ready_timeout_sec <= 900 )) || {
  echo "H2_DYNAMIC_CACHE_READY_TIMEOUT_SEC must be in [30,900]" >&2
  exit 2
}
(( ${#socket_client_path} < 100 )) || {
  echo "repo-relative client socket is too long: $socket_client_path" >&2
  exit 2
}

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
readonly allocated_cpus=${SLURM_CPUS_PER_TASK:-0}
(( allocated_cpus >= cpu_workers && allocated_cpus <= 8 )) || {
  echo "gate requires $cpu_workers..8 allocated CPUs, got $allocated_cpus" >&2
  exit 2
}
mapfile -t visible_uuids < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[[ ${#visible_uuids[@]} -eq 1 && "${visible_uuids[0]}" == GPU-* ]] || {
  echo "expected exactly one cgroup-visible UUID, got ${visible_uuids[*]:-none}" >&2
  exit 2
}
readonly allocated_uuid=${visible_uuids[0]}
export H2_DYNAMIC_CACHE_EXPECTED_UUID="$allocated_uuid"
export H2_SIDECAR_EXPECTED_UUID="$allocated_uuid"

"$python" - <<'PY'
import os
import torch

expected = os.environ["H2_DYNAMIC_CACHE_EXPECTED_UUID"].lower().removeprefix("gpu-")
assert torch.cuda.device_count() == 1, torch.cuda.device_count()
actual = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
assert actual == expected, (actual, expected)
print(
    "H2_DYNAMIC_CACHE_GPU_ASSERT "
    f"step_gpus={os.environ.get('SLURM_STEP_GPUS')} "
    f"cvd={os.environ.get('CUDA_VISIBLE_DEVICES')} physical_uuid=GPU-{actual}",
    flush=True,
)
PY

mkdir -p "$output_dir"
export H2_DYNAMIC_CACHE_AUDIT_DIR="$output_dir"
export JULIA_DEPOT_PATH="$sandbox/cuclarabel_depot"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "$bridge"
"$sandbox/cuclarabel_julia/bin/julia" \
  --project="$sandbox/cuclarabel_project" \
  "$server" "$socket_basename" 0.0 \
  >"$output_dir/sidecar.log" 2>&1 &
readonly server_pid=$!

cleanup() {
  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

for _attempt in $(seq 1 "$((ready_timeout_sec * 5))"); do
  if [[ -S "$socket_path" ]] && grep -q H2_SIDECAR_READY "$output_dir/sidecar.log"; then
    break
  fi
  if ! kill -0 "$server_pid" 2>/dev/null; then
    tail -n 120 "$output_dir/sidecar.log"
    exit 1
  fi
  sleep 0.2
done
[[ -S "$socket_path" ]] || {
  tail -n 120 "$output_dir/sidecar.log"
  exit 1
}

cd "$repo"
"$python" "$driver" \
  --socket "$socket_client_path" \
  --output-dir "$output_dir" \
  --device cuda:0 \
  --cpu-workers "$cpu_workers" \
  --expected-uuid "$allocated_uuid" \
  --timeout 180
