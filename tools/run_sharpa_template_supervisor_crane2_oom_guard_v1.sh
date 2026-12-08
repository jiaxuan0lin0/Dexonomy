#!/usr/bin/env bash
set -euo pipefail

# Each Quadro RTX 8000 exposes 46080 MiB.  The crane2 resume topology uses
# sixteen MPS grasp clients per card, so 16 * 2560 MiB leaves 5120 MiB of
# device-memory headroom for the MPS server, CUDA internals, and transients.
# The active family selection and epoch target are supplied by the pinned base
# supervisor; changing this file invalidates an already-running outer launcher.
readonly repo=.
readonly base_supervisor="$repo/tools/run_sharpa_template_supervisor_v5.sh"
readonly expected_base_supervisor_sha=a3022fcd645138487931b78d86552ceea74b355e92c28e9eba1beb861a5e7504
readonly expected_mps_limit=0=2560M

check_hash() {
  local path=$1 expected=$2 actual
  [[ -f "$path" && ! -L "$path" ]] || return 1
  actual=$(sha256sum -- "$path" | awk '{print $1}') || return 1
  [[ "$actual" == "$expected" ]] || {
    echo "crane2 OOM guard pin mismatch: $path expected=$expected actual=$actual" >&2
    return 1
  }
}

case "${CUDA_MPS_PINNED_DEVICE_MEM_LIMIT:-}" in
  ""|"$expected_mps_limit")
    export CUDA_MPS_PINNED_DEVICE_MEM_LIMIT="$expected_mps_limit"
    ;;
  *)
    echo "refusing unexpected CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=${CUDA_MPS_PINNED_DEVICE_MEM_LIMIT}" >&2
    exit 64
    ;;
esac

check_hash "$base_supervisor" "$expected_base_supervisor_sha"
echo "crane2 MPS guard: 16 logical workers, per-client device memory limit=$CUDA_MPS_PINNED_DEVICE_MEM_LIMIT, per-card headroom=5120MiB"

case "${DEXONOMY_CRANE2_OOM_GUARD_DRY_RUN:-0}" in
  1) exit 0 ;;
  0) ;;
  *)
    echo "DEXONOMY_CRANE2_OOM_GUARD_DRY_RUN must be 0 or 1" >&2
    exit 64
    ;;
esac

exec bash "$base_supervisor" crane2
