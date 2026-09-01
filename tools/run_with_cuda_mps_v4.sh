#!/usr/bin/env bash
set -euo pipefail

if [[ $# -eq 0 ]]; then
  echo "usage: $0 COMMAND [ARG ...]" >&2
  exit 2
fi

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Dexonomy CUDA MPS v4 run must be inside a Slurm allocation" >&2
  exit 2
fi
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "CUDA_VISIBLE_DEVICES is empty; refusing to start an unscoped MPS daemon" >&2
  exit 2
fi

# The template queue gives each family process one physical allocation-local
# GPU ID.  NVIDIA MPS remaps that single visible physical GPU to logical GPU 0
# for clients.  Passing the physical ID on to clients works only for lane 0;
# lanes 1+ ask the daemon for a logical device that does not exist.
readonly mps_physical_visible_devices="$CUDA_VISIBLE_DEVICES"
if [[ "$mps_physical_visible_devices" == *,* ]]; then
  echo "CUDA MPS v4 requires exactly one visible physical GPU per family lane" >&2
  exit 2
fi

# A private control pipe prevents this step from addressing another user's or
# another family lane's MPS daemon on a shared node.
mps_root=$(mktemp -d "/tmp/dexonomy-mps-v4-${SLURM_JOB_ID}.XXXXXX")
chmod 700 "$mps_root"
export CUDA_MPS_PIPE_DIRECTORY="$mps_root/pipe"
export CUDA_MPS_LOG_DIRECTORY="$mps_root/log"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

mps_started=0
cleanup() {
  status=$?
  trap - EXIT INT TERM
  if [[ $mps_started -eq 1 ]]; then
    CUDA_VISIBLE_DEVICES="$mps_physical_visible_devices" \
      GPU_DEVICE_ORDINAL="$mps_physical_visible_devices" \
      nvidia-cuda-mps-control <<<"quit" >/dev/null 2>&1 || true
  fi
  echo "CUDA MPS v4 logs: $CUDA_MPS_LOG_DIRECTORY" >&2
  exit "$status"
}
trap cleanup EXIT INT TERM

# Start the daemon while the allocation-local physical ID is still visible.
CUDA_VISIBLE_DEVICES="$mps_physical_visible_devices" \
  GPU_DEVICE_ORDINAL="$mps_physical_visible_devices" \
  nvidia-cuda-mps-control -d
mps_started=1

# The daemon's one-device namespace is logical 0, irrespective of which
# physical allocation-local ID was used to start it.
export CUDA_VISIBLE_DEVICES=0
export GPU_DEVICE_ORDINAL=0

exec_status=0
"$@" || exec_status=$?
exit "$exec_status"
