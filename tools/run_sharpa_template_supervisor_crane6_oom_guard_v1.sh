#!/usr/bin/env bash
set -euo pipefail

# The packed/local-scratch resume path removes the NFS latency that used to
# stagger cold CUDA-graph creation across the twelve MPS clients.  Keep the
# frozen twelve-worker scientific topology.  A 6272-MiB client ceiling leaves
# about 5.6 GiB per 79.1-GiB H100 for the MPS server, CUDA internals, and
# transient allocations.  NVIDIA MPS accounts CUDA internal allocations in
# this per-client limit.
readonly repo=.
readonly base_supervisor="$repo/tools/run_sharpa_template_supervisor_v5.sh"
readonly expected_base_supervisor_sha=a3022fcd645138487931b78d86552ceea74b355e92c28e9eba1beb861a5e7504
readonly expected_mps_limit=0=6272M

check_hash() {
  local path=$1 expected=$2 actual
  [[ -f "$path" && ! -L "$path" ]] || return 1
  actual=$(sha256sum -- "$path" | awk '{print $1}') || return 1
  [[ "$actual" == "$expected" ]] || {
    echo "crane6 OOM guard pin mismatch: $path expected=$expected actual=$actual" >&2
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
echo "crane6 MPS guard: 12 logical workers, per-client device memory limit=$CUDA_MPS_PINNED_DEVICE_MEM_LIMIT, per-card headroom~=5.6GiB"

case "${DEXONOMY_CRANE6_OOM_GUARD_DRY_RUN:-0}" in
  1) exit 0 ;;
  0) ;;
  *)
    echo "DEXONOMY_CRANE6_OOM_GUARD_DRY_RUN must be 0 or 1" >&2
    exit 64
    ;;
esac

exec bash "$base_supervisor" crane6
