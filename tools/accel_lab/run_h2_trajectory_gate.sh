#!/usr/bin/env bash
set -euo pipefail

if (( $# < 4 )); then
  echo "usage: $0 OUTPUT_DIR SOCKET_BASENAME STEPS NC [NC ...]" >&2
  exit 2
fi

readonly output_dir=$1
readonly socket_basename=$2
readonly steps=$3
shift 3

readonly repo=.
readonly sandbox="$repo/output/optimization/crane5_62438/cupiqp_sandbox"
readonly bridge="$sandbox/h2_runtime_bridge"
readonly python=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly socket_path="$bridge/$socket_basename"
readonly expected_physical_uuid=GPU-b9daad50-667a-1c57-34cf-c9fe27091507
readonly frozen_server="$bridge/h2_sidecar_server.jl"
readonly aligned_server="$repo/tools/accel_lab/h2_sidecar_server_python_aligned.jl"
readonly server_script=${H2_TRAJECTORY_SERVER_SCRIPT:-$frozen_server}
readonly candidate_label=${H2_TRAJECTORY_CANDIDATE_LABEL:-frozen Julia/CuClarabel defaults}
readonly ready_timeout_sec=${H2_TRAJECTORY_READY_TIMEOUT_SEC:-120}

[[ "$server_script" == "$frozen_server" || "$server_script" == "$aligned_server" ]] || {
  echo "unapproved H2 trajectory server: $server_script" >&2
  exit 2
}
[[ "$ready_timeout_sec" =~ ^[0-9]+$ ]] &&
  (( ready_timeout_sec >= 30 && ready_timeout_sec <= 600 )) || {
  echo "H2_TRAJECTORY_READY_TIMEOUT_SEC must be an integer in [30,600]" >&2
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

mkdir -p "$output_dir"
export JULIA_DEPOT_PATH="$sandbox/cuclarabel_depot"
# The Slurm step must expose the allocation's two node GPUs so node index 0
# can be selected explicitly.  A one-GPU overlapping step previously mapped
# logical 0 to physical node index 1; fail closed rather than trusting that
# remapping.
[[ "${CUDA_VISIBLE_DEVICES:-}" == "0,1" ]] || {
  echo "expected Slurm CUDA_VISIBLE_DEVICES=0,1 before pinning, got ${CUDA_VISIBLE_DEVICES:-unset}" >&2
  exit 2
}
node_zero_uuid=$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader | sed -n '1p')
[[ "$node_zero_uuid" == "$expected_physical_uuid" ]] || {
  echo "node GPU index 0 UUID mismatch: $node_zero_uuid != $expected_physical_uuid" >&2
  exit 2
}
export CUDA_VISIBLE_DEVICES=0
[[ "$CUDA_VISIBLE_DEVICES" == "0" ]] || {
  echo "failed to pin CUDA_VISIBLE_DEVICES=0" >&2
  exit 2
}
export H2_SIDECAR_EXPECTED_UUID="$expected_physical_uuid"
"$python" - <<'PY'
import torch
expected = "GPU-b9daad50-667a-1c57-34cf-c9fe27091507".lower().removeprefix("gpu-")
assert torch.cuda.device_count() == 1, torch.cuda.device_count()
actual = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
assert actual == expected, (actual, expected)
print(f"H2_TRAJECTORY_GPU_ASSERT visible=0 physical_uuid={actual}", flush=True)
PY

cd "$bridge"
"$sandbox/cuclarabel_julia/bin/julia" \
  --project="$sandbox/cuclarabel_project" \
  "$server_script" "$socket_basename" 0.0 \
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
    tail -n 100 "$output_dir/sidecar.log"
    exit 1
  fi
  sleep 0.2
done
[[ -S "$socket_path" ]] || {
  tail -n 100 "$output_dir/sidecar.log"
  exit 1
}

contact_args=()
for nc in "$@"; do
  contact_args+=(--contact-count "$nc")
done

cd "$bridge"
"$python" "$repo/tools/accel_lab/h2_trajectory_gate.py" \
  --socket "$socket_basename" \
  --output-dir "$output_dir" \
  --steps "$steps" \
  --timeout 180 \
  --candidate-label "$candidate_label" \
  "${contact_args[@]}"
