#!/usr/bin/env bash
set -euo pipefail

if [[ $# -eq 0 ]]; then
  echo "usage: $0 COMMAND [ARG ...]" >&2
  exit 2
fi

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Dexonomy CUDA MPS run must be inside a Slurm allocation" >&2
  exit 2
fi
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "CUDA_VISIBLE_DEVICES is empty; refusing to start an unscoped MPS daemon" >&2
  exit 2
fi

# A private control pipe is important on a shared node: cleanup below can then
# address only the daemon started by this job step.
mps_root=$(mktemp -d "/tmp/dexonomy-mps-${SLURM_JOB_ID}.XXXXXX")
export CUDA_MPS_PIPE_DIRECTORY="$mps_root/pipe"
export CUDA_MPS_LOG_DIRECTORY="$mps_root/log"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

mps_started=0
cleanup() {
  status=$?
  trap - EXIT INT TERM
  if [[ $mps_started -eq 1 ]]; then
    printf 'quit\n' | nvidia-cuda-mps-control >/dev/null 2>&1 || true
  fi
  echo "CUDA MPS logs: $CUDA_MPS_LOG_DIRECTORY" >&2
  exit "$status"
}
trap cleanup EXIT INT TERM

nvidia-cuda-mps-control -d
mps_started=1
exec_status=0
"$@" || exec_status=$?
exit "$exec_status"
