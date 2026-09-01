#!/bin/bash
#SBATCH --job-name=dexonomy-tpl-c0-v9-att
#SBATCH --partition=debug
#SBATCH --nodelist=crane0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=104
#SBATCH --gres=gpu:8
#SBATCH --mem=257000M
#SBATCH --exclusive
#SBATCH --time=UNLIMITED
#SBATCH --requeue
#SBATCH --export=NIL
#SBATCH --input=/dev/null
#SBATCH --open-mode=append
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/dexonomy-c0-%j.out
#SBATCH --error=/tmp/dexonomy-c0-%j.err

set -euo pipefail
export PATH=/usr/bin:/bin
export HOME=/tmp
unset BASH_ENV ENV CDPATH LD_PRELOAD LD_LIBRARY_PATH PYTHONHOME PYTHONPATH

readonly repo=.
readonly wrapper_relative=tools/run_sharpa_template_supervisor_v6_storage_attested_crane0_wrapper.sh
readonly expected_wrapper_sha=0e24c9c032a08bebd0d0814c55f719ce16263613a8afc47ec43abfccaec95f33
readonly node_cache_root=/tmp/jiaxuan-dexonomy-stage

# Fresh formal storage audit: issued 2026-08-28T17:23:23Z and valid through
# 2026-08-28T19:23:23Z.  Regenerate rather than editing/reusing it after expiry.
export DEXONOMY_V6_ENVELOPE_PATH="$repo/output/production/audit_attestations/crane0-v6-storage-audit-20260828T172252Z-final.json"
export DEXONOMY_V6_ENVELOPE_SHA256=a178f37cc3cceaa07f2611cf64a93d635392d9467677c4199aea397017b29fed

export DEXONOMY_V6_LAUNCH_ARCHIVE_PATH="$repo/output/production/launch_bundles/dexonomy-v6-launch-code-20260828T173519Z-r9.tar.zst"
export DEXONOMY_V6_LAUNCH_ARCHIVE_SHA256=1105555d3ba00b073d0b82faeb349f4b4fb67ead18b35e40f69a72518fa3553f
export DEXONOMY_V6_ENV_ARCHIVE_PATH=~/.cache/dexonomy-env-stage/dexonomy-gpu-20260829.tar.zst
export DEXONOMY_V6_ENV_ARCHIVE_SHA256=3f7c1cb6077bd595a51fd5a8be9a408799e7dd3eb54129a6d3fe7bfd438e6290
export DEXONOMY_V6_ZSTD_PATH="$repo/output/production/launch_bundles/zstd-linux-x86_64-479620d20f6ec48f.bin"
export DEXONOMY_V6_ZSTD_SHA256=479620d20f6ec48f251d6bd37046611016ed9a69afd6531a1f013a0f4622965a
export DEXONOMY_V5_AUDITOR_SHA256=a7c6a16c27399f56f712b1dec4ab0cb7f23ff146eaa1809537c98889f9d2f0ad

umask 077
readonly local_stdout="/tmp/dexonomy-c0-${SLURM_JOB_ID:?}.out"
readonly local_stderr="/tmp/dexonomy-c0-${SLURM_JOB_ID:?}.err"
readonly mirrored_stdout="$repo/output/slurm_logs/dexonomy-tpl-c0-v9-att-${SLURM_JOB_ID}.out"
readonly mirrored_stderr="$repo/output/slurm_logs/dexonomy-tpl-c0-v9-att-${SLURM_JOB_ID}.err"
bootstrap_root=$(mktemp -d "/tmp/dexonomy-v9-bootstrap-${SLURM_JOB_ID}.XXXXXX")
readonly bootstrap_root

# This is deliberately a detached best-effort observer.  Its first NFS touch
# happens after a local sleep and inside a timeout-bounded background process;
# it is never awaited by the launch path and cannot hold any GPU lane.
mirror_local_logs() {
  while :; do
    sleep 60
    timeout --signal=TERM --kill-after=10s 45s \
      /usr/bin/python3 -I - \
        "$local_stdout" "$mirrored_stdout" \
        "$local_stderr" "$mirrored_stderr" <<'PY' || true
from __future__ import annotations

import os
from pathlib import Path
import stat
import sys


def mirror(source_raw: str, destination_raw: str) -> None:
    source = Path(source_raw)
    destination = Path(destination_raw)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_fd = os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    temporary = destination.parent / (
        f".{destination.name}.job-{os.environ['SLURM_JOB_ID']}.pid-{os.getpid()}.tmp"
    )
    destination_fd = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    try:
        source_stat = os.fstat(source_fd)
        if not stat.S_ISREG(source_stat.st_mode) or source_stat.st_uid != os.getuid():
            raise RuntimeError("local Slurm log source is not an owned regular file")
        while True:
            chunk = os.read(source_fd, 1024 * 1024)
            if not chunk:
                break
            view = memoryview(chunk)
            while view:
                view = view[os.write(destination_fd, view):]
        os.fsync(destination_fd)
    finally:
        os.close(source_fd)
        os.close(destination_fd)
    os.replace(temporary, destination)


mirror(sys.argv[1], sys.argv[2])
mirror(sys.argv[3], sys.argv[4])
PY
  done
}

mirror_local_logs >/dev/null 2>&1 &
readonly log_mirror_pid=$!

cleanup_bootstrap() {
  kill "$log_mirror_pid" 2>/dev/null || true
  chmod -R u+rwX -- "$bootstrap_root" 2>/dev/null || true
  rm -rf -- "$bootstrap_root"
}
trap cleanup_bootstrap EXIT

readonly local_zstd="$bootstrap_root/zstd"
readonly local_archive="$bootstrap_root/launch-code.tar.zst"
readonly local_code_root="$bootstrap_root/code"
mkdir -m 700 "$local_code_root"
readonly cache_wait_deadline=$((SECONDS + 120))

stage_bootstrap_payload() {
  local label=$1 nfs_source=$2 cache_source=$3 destination=$4 expected_sha=$5
  local observed attempt source
  while (( SECONDS < cache_wait_deadline )); do
    if [[ -f "$cache_source" && ! -L "$cache_source" ]]; then
      observed=$(sha256sum -- "$cache_source" 2>/dev/null | awk '{print $1}') || true
      [[ "$observed" == "$expected_sha" ]] && break
    fi
    sleep 2
  done
  if [[ -f "$cache_source" && ! -L "$cache_source" ]]; then
    observed=$(sha256sum -- "$cache_source" 2>/dev/null | awk '{print $1}') || true
  else
    observed=
  fi
  source=$nfs_source
  [[ "$observed" == "$expected_sha" ]] && source=$cache_source

  for attempt in 1 2 3; do
    /usr/bin/python3 -I - "$destination" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
try:
    path.unlink()
except FileNotFoundError:
    pass
PY
    if timeout --signal=TERM --kill-after=30s 1800s \
      /usr/bin/python3 -I - "$source" "$destination" "$expected_sha" <<'PY'
import hashlib
import os
from pathlib import Path
import stat
import sys

source = Path(sys.argv[1]).absolute()
destination = Path(sys.argv[2]).absolute()
expected = sys.argv[3]
current = Path(source.anchor)
for component in source.parts[1:]:
    current /= component
    if stat.S_ISLNK(os.lstat(current).st_mode):
        raise SystemExit(f"bootstrap source component is a symlink: {current}")
source_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
destination_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
source_fd = os.open(source, source_flags)
destination_fd = os.open(destination, destination_flags, 0o400)
digest = hashlib.sha256()
try:
    if not stat.S_ISREG(os.fstat(source_fd).st_mode):
        raise SystemExit("bootstrap source is not regular")
    while True:
        chunk = os.read(source_fd, 1024 * 1024)
        if not chunk:
            break
        digest.update(chunk)
        view = memoryview(chunk)
        while view:
            view = view[os.write(destination_fd, view):]
    os.fsync(destination_fd)
finally:
    os.close(source_fd)
    os.close(destination_fd)
if digest.hexdigest() != expected:
    raise SystemExit("bootstrap payload SHA changed")
PY
    then
      echo "v9 bootstrap staged $label on attempt $attempt"
      return 0
    fi
    echo "v9 bootstrap $label attempt $attempt failed; retrying" >&2
    sleep 10
  done
  return 1
}

stage_bootstrap_payload zstd "$DEXONOMY_V6_ZSTD_PATH" \
  "$node_cache_root/zstd" "$local_zstd" "$DEXONOMY_V6_ZSTD_SHA256"
chmod 500 "$local_zstd"
stage_bootstrap_payload launch-code "$DEXONOMY_V6_LAUNCH_ARCHIVE_PATH" \
  "$node_cache_root/launch-code-$DEXONOMY_V6_LAUNCH_ARCHIVE_SHA256.tar.zst" \
  "$local_archive" "$DEXONOMY_V6_LAUNCH_ARCHIVE_SHA256"

"$local_zstd" -dc -- "$local_archive" |
  tar --extract --file - --directory "$local_code_root" \
    --no-same-owner --no-same-permissions "$wrapper_relative"
readonly wrapper="$local_code_root/$wrapper_relative"
[[ -f "$wrapper" && ! -L "$wrapper" ]] || {
  echo "local v9 storage-attested wrapper is absent or unsafe" >&2
  exit 1
}
actual_wrapper_sha=$(sha256sum -- "$wrapper" | awk '{print $1}')
readonly actual_wrapper_sha
[[ "$actual_wrapper_sha" == "$expected_wrapper_sha" ]] || {
  echo "local v9 wrapper SHA changed: $actual_wrapper_sha != $expected_wrapper_sha" >&2
  exit 1
}
chmod 500 "$wrapper"

bash "$wrapper" crane0
