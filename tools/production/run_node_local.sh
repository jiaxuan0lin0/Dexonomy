#!/usr/bin/env bash
# Run COMMAND with the conda env, read-only assets and repository code on
# node-local disk, bind-mounted back over their original paths.
#
#   usage: tools/production/run_node_local.sh COMMAND [ARG ...]
#
# Every Dexonomy stage opens thousands of small files (Python imports, scene
# configs, meshes, hand STLs).  On NFS that is the dominant metadata load.
# This wrapper copies the archives built by tools/production/build_node_cache.py to local
# disk once per node (cached by content hash, so later jobs on the same node
# reuse them), snapshots dexonomy/ and tools/ for this job, and uses bwrap to
# mount everything at the original paths.  Path strings recorded in outputs or
# hashed into seeds are therefore unchanged.  Outputs on NFS stay writable.
#
# Environment:
#   DEXONOMY_NODE_LOCAL=0     run COMMAND directly on shared storage (no staging)
#   DEXONOMY_NODE_CACHE       local cache root (default ${SLURM_TMPDIR:-/tmp}/dexonomy-node-$UID)
#   DEXONOMY_NODE_BUNDLES     archive directory (default <repo>/output/node_cache)
#
# The body is one function so bash parses it completely before running; an
# edit to this file can then never change a job that is already running.
set -euo pipefail

log() { echo "[node-local $(date '+%H:%M:%S')] $*" >&2; }

count_tree() {  # prints "<non-directory entries> <lstat bytes>"
  find "$@" ! -type d -printf '%s\n' | awk '{ n += 1; b += $1 } END { printf "%d %d\n", n, b }'
}

# Caches that default to $HOME (NFS): Warp kernels, CUDA JIT, matplotlib, ...
setup_caches() {  # env_dir: the environment that will actually run
  local env_dir=$1 warp_version dist
  dist=$(ls -d "$env_dir"/lib/python3*/site-packages/warp_lang-*.dist-info 2>/dev/null | head -1)
  warp_version=${dist##*/warp_lang-}
  warp_version=${warp_version%.dist-info}
  # Warp's module hash covers kernel source and options but not the Warp
  # version, so caches of different versions must never share a directory.
  export WARP_CACHE_PATH=${WARP_CACHE_PATH:-$cache/warp-${warp_version:-unknown}}
  export CUDA_CACHE_PATH=${CUDA_CACHE_PATH:-$cache/cuda-jit}
  export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$cache/xdg}
  export MPLCONFIGDIR=${MPLCONFIGDIR:-$cache/matplotlib}
  export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$cache/triton}
  export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$cache/inductor}
  export PYTHONDONTWRITEBYTECODE=1
  mkdir -p "$WARP_CACHE_PATH" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" \
    "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
  rm -rf -- "$cache/warp-kernels"  # pre-versioned layout of this script
  # Seed from kernels this Warp version already compiled, so 100+ workers do
  # not all compile the same modules at startup (a few dozen small files).
  local seed=$HOME/.cache/warp/$warp_version
  if [[ -n $warp_version && -d $seed && -z $(ls -A "$WARP_CACHE_PATH") ]]; then
    cp -a --no-clobber "$seed"/. "$WARP_CACHE_PATH"/ 2>/dev/null || true
  fi
}

stage_archive() {  # kind archive sha256 files bytes -> prints the staged directory
  local kind=$1 archive=$2 sha=$3 files=$4 bytes=$5
  local dest=$cache/$kind-${sha:0:16} lock_fd
  exec {lock_fd}>"$cache/.$kind.lock"
  flock -x "$lock_fd"
  if [[ ! -f $dest/.ready ]]; then
    local started=$SECONDS partial=$dest.partial.$$
    rm -rf "$dest" "$partial"
    mkdir -p "$partial/root"
    log "staging $kind archive $archive"
    cp -- "$bundles/$archive" "$partial/archive.tar.zst"
    echo "$sha  $partial/archive.tar.zst" | sha256sum -c --quiet - || {
      echo "checksum mismatch for $archive" >&2
      exit 1
    }
    zstd -q -d -c "$partial/archive.tar.zst" | tar -xf - -C "$partial/root"
    rm -f -- "$partial/archive.tar.zst"
    local got
    got=$(cd "$partial/root" && count_tree .)
    if [[ $got != "$files $bytes" ]]; then
      echo "unpacked $kind differs from its manifest: got '$got', expected '$files $bytes'" >&2
      exit 1
    fi
    echo "$sha" > "$partial/.ready"
    mv -T -- "$partial" "$dest"
    log "staged $kind in $((SECONDS - started))s at $dest"
  fi
  [[ $(cat "$dest/.ready") == "$sha" ]]
  flock -u "$lock_fd"
  exec {lock_fd}>&-
  echo "$dest"
}

collect_unused() {  # remove staged versions that no running job holds
  local keep_env=$1 keep_assets=$2 old fd
  find "$cache" -maxdepth 1 -name '*.partial.*' -mmin +1440 -exec rm -rf {} + 2>/dev/null || true
  for old in "$cache"/env-* "$cache"/assets-*; do
    [[ -f $old/.ready && $old != "$keep_env" && $old != "$keep_assets" ]] || continue
    exec {fd}<"$old/.ready"
    if flock -xn "$fd"; then
      log "removing unused staged copy $old"
      rm -rf -- "$old"
    fi
    exec {fd}<&-
  done
}

main() {
  if (( $# == 0 )); then
    echo "usage: $0 COMMAND [ARG ...]" >&2
    exit 64
  fi
  repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
  bundles=${DEXONOMY_NODE_BUNDLES:-$repo/output/node_cache}
  cache=${DEXONOMY_NODE_CACHE:-${SLURM_TMPDIR:-/tmp}/dexonomy-node-$(id -u)}

  umask 077
  mkdir -p "$cache"
  [[ ! -L $cache && $(stat -c %u "$cache") == "$(id -u)" ]] || {
    echo "unsafe node cache: $cache" >&2
    exit 1
  }

  if [[ ${DEXONOMY_NODE_LOCAL:-1} == 0 ]]; then
    log "staging disabled; running from shared storage"
    local env_prefix
    env_prefix=${CONDA_PREFIX:-$(python -c 'import sys; print(sys.prefix)')}
    setup_caches "$env_prefix"
    exec "$@"
  fi

  [[ -f $bundles/current.env ]] || {
    echo "no node cache archives at $bundles; run tools/production/build_node_cache.py first" >&2
    exit 1
  }
  # shellcheck disable=SC1091
  source "$bundles/current.env"

  local env_dir assets_dir env_use assets_use
  env_dir=$(stage_archive env "$env_archive" "$env_sha256" "$env_files" "$env_bytes")
  assets_dir=$(stage_archive assets "$assets_archive" "$assets_sha256" "$assets_files" "$assets_bytes")
  # Shared locks mark these copies as in use for the whole job (the descriptors
  # are inherited by COMMAND), so collect_unused in another job skips them.
  exec {env_use}<"$env_dir/.ready" {assets_use}<"$assets_dir/.ready"
  flock -s "$env_use"
  flock -s "$assets_use"
  collect_unused "$env_dir" "$assets_dir"
  setup_caches "$env_dir/root/$env_member"

  # A private snapshot of the code for this job: later edits to the repository
  # cannot leak into processes that a running job spawns, and no stage imports
  # Python modules from NFS.
  code=$(mktemp -d "$cache/code-${SLURM_JOB_ID:-local}.XXXXXX")
  trap 'rm -rf -- "$code"' EXIT
  tar -C "$repo" --exclude=__pycache__ --exclude='*.pyc' -cf - dexonomy tools | tar -xf - -C "$code"

  local binds=(--ro-bind "$env_dir/root/$env_member" "$env_logical_path") tree
  for tree in $assets_trees; do
    binds+=(--ro-bind "$assets_dir/root/$tree" "$repo/$tree")
  done
  binds+=(--ro-bind "$code/dexonomy" "$repo/dexonomy" --ro-bind "$code/tools" "$repo/tools")

  log "env=$env_archive assets=$assets_archive code=$code"
  export DEXONOMY_NODE_LOCAL_ENV=$env_archive DEXONOMY_NODE_LOCAL_ASSETS=$assets_archive
  # /dev must stay a device bind for CUDA and the MPS daemon.  bwrap runs in the
  # background so a SIGTERM (scancel/requeue) is forwarded to COMMAND at once;
  # COMMAND then stops its stages cleanly and keeps their finished work.
  bwrap --bind / / --dev-bind /dev /dev "${binds[@]}" -- "$@" &
  child=$!
  trap 'pkill -TERM -P "$child" 2>/dev/null || kill -TERM "$child" 2>/dev/null || true' TERM INT
  local status=0
  wait "$child" || status=$?
  while kill -0 "$child" 2>/dev/null; do
    status=0
    wait "$child" || status=$?
  done
  exit "$status"
}

main "$@"
exit
