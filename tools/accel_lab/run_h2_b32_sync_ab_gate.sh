#!/usr/bin/env bash
set -euo pipefail

(( $# == 2 )) || { echo "usage: $0 OUTPUT_DIR SOCKET_BASENAME" >&2; exit 2; }
readonly output_dir=$1 socket_basename=$2
readonly repo=.
readonly sandbox="$repo/output/optimization/crane5_62438/cupiqp_sandbox"
readonly bridge="$sandbox/h2_runtime_bridge"
readonly server="$repo/tools/accel_lab/h2_b32_sync_ab_sidecar.jl"
readonly driver="$repo/tools/accel_lab/h2_b32_sync_ab_gate.py"
readonly python=~/miniconda3/envs/dexonomy-gpu/bin/python
readonly socket_path="$bridge/$socket_basename"

[[ "$output_dir" == "$repo/output/optimization/crane5_accel_lab/"* ]] || exit 2
[[ "$socket_basename" == *.sock && "$socket_basename" != */* ]] || exit 2
[[ ! -e "$output_dir" && ! -e "$socket_path" ]] || exit 2
[[ "${SLURM_STEP_GPUS:-}" != *,* && -n "${SLURM_STEP_GPUS:-}" ]] || exit 2
readonly step="${SLURM_JOB_ID:?}.${SLURM_STEP_ID:?}"
readonly tres=$(scontrol show step "$step" | tr '\n' ' ')
[[ "$tres" == *"gres/gpu=1"* ]] || { echo "$tres" >&2; exit 2; }
(( ${SLURM_CPUS_PER_TASK:-0} >= 8 && ${SLURM_CPUS_PER_TASK:-0} <= 8 )) || exit 2
mapfile -t uuids < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
(( ${#uuids[@]} == 1 )) || exit 2
export H2_SIDECAR_EXPECTED_UUID="${uuids[0]}"
export H2_DYNAMIC_CACHE_AUDIT_DIR="$output_dir"
export JULIA_DEPOT_PATH="$sandbox/cuclarabel_depot"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$output_dir"
cd "$bridge"
"$sandbox/cuclarabel_julia/bin/julia" --project="$sandbox/cuclarabel_project" \
  "$server" "$socket_basename" 0.0 >"$output_dir/sidecar.log" 2>&1 &
readonly server_pid=$!
cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
for _ in $(seq 1 3000); do
  [[ -S "$socket_path" ]] && grep -q H2_SIDECAR_READY "$output_dir/sidecar.log" && break
  kill -0 "$server_pid" 2>/dev/null || { tail -100 "$output_dir/sidecar.log"; exit 1; }
  sleep 0.2
done
[[ -S "$socket_path" ]] || exit 1
cd "$repo"
"$python" "$driver" --socket "output/optimization/crane5_62438/cupiqp_sandbox/h2_runtime_bridge/$socket_basename" --output-dir "$output_dir"
