#!/usr/bin/env bash
set -euo pipefail

if [[ $# -eq 0 ]]; then
  echo "usage: $0 COMMAND [ARG ...]" >&2
  exit 2
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Multi-GPU CUDA MPS requires a Slurm allocation" >&2
  exit 2
fi

readonly physical_visible_devices="${CUDA_VISIBLE_DEVICES:-}"
IFS=, read -r -a visible_devices <<<"$physical_visible_devices"
if [[ ${#visible_devices[@]} -ne 4 ]]; then
  echo "Multi-GPU CUDA MPS requires exactly four visible GPUs" >&2
  exit 2
fi
declare -A seen_devices=()
for device in "${visible_devices[@]}"; do
  if [[ ! $device =~ ^[0-9]+$ || -n ${seen_devices[$device]:-} ]]; then
    echo "Multi-GPU CUDA MPS requires four distinct numeric GPU IDs" >&2
    exit 2
  fi
  seen_devices[$device]=1
done

mps_root=$(mktemp -d "/tmp/dexonomy-mps-multigpu-v1-${SLURM_JOB_ID}.XXXXXX")
chmod 700 "$mps_root"
export CUDA_MPS_PIPE_DIRECTORY="$mps_root/pipe"
export CUDA_MPS_LOG_DIRECTORY="$mps_root/log"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

mps_started=0
command_pid=

process_group_exists() {
  [[ -n "$command_pid" ]] && kill -0 -- "-$command_pid" 2>/dev/null
}

stop_command_group() {
  local signal_name=$1 attempts=$2
  process_group_exists || return 0
  kill "-$signal_name" -- "-$command_pid" 2>/dev/null || true
  while (( attempts > 0 )); do
    process_group_exists || return 0
    sleep 0.1
    ((attempts -= 1))
  done
  return 1
}

cleanup() {
  status=$?
  trap - EXIT INT TERM
  if ! stop_command_group TERM 100; then
    stop_command_group KILL 100 || {
      echo "Multi-GPU CUDA MPS client process group $command_pid survived SIGKILL" >&2
      status=125
    }
  fi
  if [[ $mps_started -eq 1 ]]; then
    CUDA_VISIBLE_DEVICES="$physical_visible_devices" \
      GPU_DEVICE_ORDINAL="$physical_visible_devices" \
      nvidia-cuda-mps-control <<<"quit" >/dev/null 2>&1 || status=125
  fi
  echo "Multi-GPU CUDA MPS logs: $CUDA_MPS_LOG_DIRECTORY" >&2
  exit "$status"
}
trap cleanup EXIT INT TERM

CUDA_VISIBLE_DEVICES="$physical_visible_devices" \
  GPU_DEVICE_ORDINAL="$physical_visible_devices" \
  nvidia-cuda-mps-control -d
mps_started=1

# MPS clients see the four selected physical devices as logical GPUs 0-3.
export CUDA_VISIBLE_DEVICES=0,1,2,3
export GPU_DEVICE_ORDINAL=0,1,2,3

exec_status=0
setsid "$@" &
command_pid=$!
wait "$command_pid" || exec_status=$?
exit "$exec_status"
