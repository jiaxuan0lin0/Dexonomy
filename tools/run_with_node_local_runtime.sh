#!/usr/bin/env bash
# Preserve production paths while reading Python and its libraries from local disk.
set -euo pipefail

if (( $# < 4 )) || [[ $3 != -- || ! $2 =~ ^[0-9a-f]{64}$ ]]; then
  echo "usage: $0 ARCHIVE SHA256 -- COMMAND [ARG ...]" >&2
  exit 64
fi
readonly archive=$1 expected_sha=$2
shift 3
readonly logical_env=~/miniconda3/envs/dexonomy-gpu
readonly repo=.
readonly uid_number=$(/usr/bin/id -u)
readonly cache=/tmp/dexonomy-runtime-${uid_number}/${expected_sha}
readonly zstd_source=$repo/output/production/launch_bundles/zstd-linux-x86_64-479620d20f6ec48f.bin
readonly zstd_sha=479620d20f6ec48f251d6bd37046611016ed9a69afd6531a1f013a0f4622965a
readonly python_sha=dfcd6ce79c3df24bb1346841478bddc07f710c418115ac1c5a10695aef81b851
readonly dexrun_sha=564f3f89d696a6142c3b22d78634419e886ab6bd2d57af668e46dc87f74ca759

verify_hash() {
  local actual
  actual=$(sha256sum -- "$1")
  [[ ${actual%% *} == "$2" ]] || {
    echo "runtime checksum mismatch: $1" >&2
    return 1
  }
}

umask 077
mkdir -p "$cache"
[[ ! -L /tmp/dexonomy-runtime-${uid_number} && ! -L "$cache" ]]
[[ $(stat -c %u "$cache") == "$uid_number" ]]
exec 9>"$cache/stage.lock"
flock -x 9
if [[ ! -f "$cache/ready" ]]; then
  echo "Staging exact runtime on $(hostname): $cache" >&2
  cp -- "$zstd_source" "$cache/zstd"
  verify_hash "$cache/zstd" "$zstd_sha"
  chmod 700 "$cache/zstd"
  cp -- "$archive" "$cache/runtime.tar.zst.partial"
  verify_hash "$cache/runtime.tar.zst.partial" "$expected_sha"
  temporary=$(mktemp -d "$cache/extract.XXXXXX")
  "$cache/zstd" -qdc "$cache/runtime.tar.zst.partial" | tar -xf - -C "$temporary"
  verify_hash "$temporary/bin/python3.10" "$python_sha"
  verify_hash "$temporary/bin/dexrun" "$dexrun_sha"
  mv -- "$temporary" "$cache/env"
  mv -- "$cache/runtime.tar.zst.partial" "$cache/runtime.tar.zst"
  printf '%s\n' "$expected_sha" > "$cache/ready"
fi
[[ $(cat "$cache/ready") == "$expected_sha" ]]
verify_hash "$cache/env/bin/python3.10" "$python_sha"
verify_hash "$cache/env/bin/dexrun" "$dexrun_sha"
flock -u 9
exec 9>&-

export XDG_CACHE_HOME=$cache/xdg
export WARP_CACHE_PATH=$cache/warp
export CUDA_CACHE_PATH=$cache/cuda
export MPLCONFIGDIR=$cache/matplotlib
export PYTHONPYCACHEPREFIX=$cache/pycache
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
mkdir -p "$XDG_CACHE_HOME" "$WARP_CACHE_PATH" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
# Device mounts must remain accessible to CUDA and the MPS server.
exec /usr/bin/bwrap --bind / / --dev-bind /dev /dev \
  --ro-bind "$cache/env" "$logical_env" -- "$@"
