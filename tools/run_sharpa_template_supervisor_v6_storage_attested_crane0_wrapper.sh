#!/usr/bin/env bash
set -euo pipefail

# This wrapper first consumes SHA-pinned crane0 cache payloads.  A 120-second
# grace window lets storage-side sbcast finish after allocation; only a missing
# cache falls back to sequential, timeout-bounded NFS archive reads.  Launch
# imports and executable entry points are node-local after admission.
readonly repo=.
readonly generator_python=/usr/bin/python3
readonly expected_source_sha=177a1132a835f9cd3e0db7ab5c2c7792d14c175657919a15e213e26e4e4d3e2c
readonly expected_generated_sha=ddb5b8ef847b3c7aecee53762bb74fc71340d6bc0d8c5b5495592c466bc8acb3
readonly audited_snapshot="$repo/output/production/source_snapshots/dexonomy-v5-sharpa-218c129e486d6e08314dcb3c869ffb86bb40f20594d312d039f943c2cf8bcc2b"
readonly snapshot_name=dexonomy-v5-sharpa-218c129e486d6e08314dcb3c869ffb86bb40f20594d312d039f943c2cf8bcc2b
readonly node_cache_root=/tmp/jiaxuan-dexonomy-stage
readonly node_cache_marker_sha=a0d5b3574a84a56edee12b63118798f122b60b9c41c06d4a905da7150e5faf98
readonly node_cache_critical_manifest_sha=eaf72fb7f340df64b9491788a562dc68a51d45edcec3882e3c39d7e339863474
readonly source_archive_sha=aba22d7e0ef26b6284d2a0f95ad75f1a855358df42209c54750961f9dc7fde5e
readonly node_cache_python_sha=f15221d80703f980b4df5b935dea9eb7c4f84a223751f30c9bee58bf54eb5361
readonly expected_local_dexrun_sha=b20f1708419023947b4c77ed43868c6d6247a8b6692b20cc334eb28ba023582e
readonly expected_local_dexrun_body_sha=4c2321af7e5cfa2de6ad7de298e4ff8e7008638a614dfa456dcad0424e319978

readonly archive_source=${DEXONOMY_V6_LAUNCH_ARCHIVE_PATH:?}
readonly archive_sha=${DEXONOMY_V6_LAUNCH_ARCHIVE_SHA256:?}
readonly env_archive_source=${DEXONOMY_V6_ENV_ARCHIVE_PATH:?}
readonly env_archive_sha=${DEXONOMY_V6_ENV_ARCHIVE_SHA256:?}
readonly zstd_source=${DEXONOMY_V6_ZSTD_PATH:?}
readonly zstd_sha=${DEXONOMY_V6_ZSTD_SHA256:?}
readonly envelope_source=${DEXONOMY_V6_ENVELOPE_PATH:?}
readonly envelope_sha=${DEXONOMY_V6_ENVELOPE_SHA256:?}
readonly verifier_sha=${DEXONOMY_V5_AUDITOR_SHA256:?}
for value in "$archive_sha" "$env_archive_sha" "$zstd_sha" "$envelope_sha" "$verifier_sha"; do
  [[ "$value" =~ ^[0-9a-f]{64}$ ]] || {
    echo "v6 pinned SHA256 is not lowercase canonical hex" >&2
    exit 64
  }
done

umask 077
stage_root=$(mktemp -d "/tmp/dexonomy-v6-${SLURM_JOB_ID:-dry-run}.XXXXXX")
readonly stage_root
readonly local_zstd="$stage_root/zstd"
readonly local_archive="$stage_root/launch-code.tar.zst"
readonly local_env_archive="$stage_root/environment.tar.zst"
readonly local_envelope="$stage_root/storage-audit-envelope.json"
readonly local_code_root="$stage_root/code"
readonly fallback_env_root="$stage_root/environment"
readonly generated="$stage_root/supervisor.sh"
trap 'chmod -R u+rwX -- "$stage_root" 2>/dev/null || true; rm -rf -- "$stage_root"' EXIT
mkdir -m 700 "$local_code_root"
readonly cache_wait_deadline=$((SECONDS + 120))

stage_payload() {
  local label=$1 nfs_source=$2 cache_source=$3 destination=$4 expected_sha=$5
  local attempt observed_cache_sha
  while (( SECONDS < cache_wait_deadline )); do
    if [[ -f "$cache_source" && ! -L "$cache_source" ]]; then
      observed_cache_sha=$(sha256sum -- "$cache_source" 2>/dev/null | awk '{print $1}') || true
      if [[ "$observed_cache_sha" == "$expected_sha" ]]; then
        break
      fi
    fi
    sleep 2
  done
  for attempt in 1 2 3; do
    rm -f -- "$destination"
    if timeout --signal=TERM --kill-after=30s 1800s \
      "$generator_python" -I - \
        "$nfs_source" "$cache_source" "$destination" "$expected_sha" <<'PY'
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
import sys


def reject_symlink_components(path: Path) -> None:
    absolute = path.absolute()
    current = Path(absolute.anchor)
    for component in absolute.parts[1:]:
        current /= component
        mode = os.lstat(current).st_mode
        if stat.S_ISLNK(mode):
            raise SystemExit(f"pinned NFS payload component is a symlink: {current}")


def copy_pinned(source: Path, destination: Path, expected: str) -> str:
    reject_symlink_components(source)
    source_flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        source_flags |= os.O_NOFOLLOW
    source_fd = os.open(source, source_flags)
    destination_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        destination_flags |= os.O_NOFOLLOW
    destination_fd = os.open(destination, destination_flags, 0o400)
    digest = hashlib.sha256()
    try:
        if not stat.S_ISREG(os.fstat(source_fd).st_mode):
            raise SystemExit(f"pinned NFS payload is not regular: {source}")
        if not stat.S_ISREG(os.fstat(destination_fd).st_mode):
            raise SystemExit(f"local payload target is not regular: {destination}")
        while True:
            chunk = os.read(source_fd, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            view = memoryview(chunk)
            while view:
                written = os.write(destination_fd, view)
                view = view[written:]
        os.fsync(destination_fd)
    finally:
        os.close(source_fd)
        os.close(destination_fd)
    actual = digest.hexdigest()
    if actual != expected:
        raise SystemExit(f"pinned NFS payload SHA changed: {actual} != {expected}")
    return actual


nfs_source = Path(sys.argv[1])
cache_source = Path(sys.argv[2])
destination = Path(sys.argv[3])
expected = sys.argv[4]
sources = ((cache_source, "node-cache"), (nfs_source, "NFS-fallback"))
for source, kind in sources:
    try:
        copy_pinned(source, destination, expected)
    except (FileNotFoundError, NotADirectoryError, PermissionError, SystemExit) as exc:
        try:
            destination.unlink()
        except FileNotFoundError:
            pass
        print(f"v6 payload candidate rejected ({kind}): {exc}", file=sys.stderr)
        continue
    print(kind)
    break
else:
    raise SystemExit("no pinned payload candidate passed")
PY
    then
      echo "v6 staged $label on attempt $attempt"
      return 0
    fi
    echo "v6 $label stage attempt $attempt failed; retrying" >&2
    sleep 10
  done
  echo "v6 $label staging exhausted retries" >&2
  return 1
}

stage_payload zstd "$zstd_source" "$node_cache_root/zstd" "$local_zstd" "$zstd_sha"
chmod 500 "$local_zstd"
stage_payload envelope "$envelope_source" \
  "$node_cache_root/storage-audit-$envelope_sha.json" \
  "$local_envelope" "$envelope_sha"
stage_payload launch-code "$archive_source" \
  "$node_cache_root/launch-code-$archive_sha.tar.zst" \
  "$local_archive" "$archive_sha"

"$local_zstd" -dc -- "$local_archive" |
  tar --extract --file - --directory "$local_code_root" \
    --no-same-owner --no-same-permissions

"$generator_python" -I - "$local_code_root" <<'PY'
from __future__ import annotations

import os
from pathlib import Path
import stat
import sys


root = Path(sys.argv[1])
expected_top = {"tools", "output"}
if {path.name for path in root.iterdir()} != expected_top:
    raise SystemExit("launch archive top-level layout differs")
for path in (root, *root.rglob("*")):
    value = os.lstat(path)
    if stat.S_ISLNK(value.st_mode):
        raise SystemExit(f"local launch archive contains a symlink: {path}")
    if stat.S_ISDIR(value.st_mode):
        os.chmod(path, 0o500)
    elif stat.S_ISREG(value.st_mode):
        if value.st_nlink != 1:
            raise SystemExit(f"local launch archive contains a hard link: {path}")
        os.chmod(path, 0o500)
    else:
        raise SystemExit(f"local launch archive has a special entry: {path}")
PY

readonly source="$local_code_root/tools/run_sharpa_template_supervisor_v5.sh"

readonly local_verifier="$local_code_root/tools/verify_sharpa_storage_audit_envelope_v6.py"
actual_verifier_sha=$(sha256sum -- "$local_verifier" | awk '{print $1}')
readonly actual_verifier_sha
[[ "$actual_verifier_sha" == "$verifier_sha" ]] || {
  echo "local v6 envelope verifier SHA changed: $actual_verifier_sha != $verifier_sha" >&2
  exit 1
}

export DEXONOMY_V6_LOCAL_CODE_ROOT="$local_code_root"
export DEXONOMY_V6_ENVELOPE_LOCAL_PATH="$local_envelope"
export DEXONOMY_V6_ENVELOPE_SHA256="$envelope_sha"
export DEXONOMY_V6_LAUNCH_ARCHIVE_SHA256="$archive_sha"
export DEXONOMY_V6_AUDITED_SNAPSHOT_ROOT="$audited_snapshot"

readonly admission_job_id=${SLURM_JOB_ID:?v6 admission requires SLURM_JOB_ID}
[[ "$admission_job_id" =~ ^[0-9]+$ ]] || {
  echo "v6 admission job ID is not canonical" >&2
  exit 64
}
readonly admission_node=$(hostname -s)
readonly admission_sidecar="$node_cache_root/job-admission-$admission_job_id-$envelope_sha.json"
"$generator_python" -I - "$node_cache_root" <<'PY'
import os
from pathlib import Path
import stat
import sys

root = Path(sys.argv[1])
try:
    root.mkdir(mode=0o700)
except FileExistsError:
    pass
value = os.lstat(root)
if (
    stat.S_ISLNK(value.st_mode)
    or not stat.S_ISDIR(value.st_mode)
    or value.st_uid != os.getuid()
    or stat.S_IMODE(value.st_mode) != 0o700
):
    raise SystemExit("v6 admission cache root is absent or unsafe")
PY

# Slurm normally exports the submission environment.  Never let stale or
# partial admission values from that environment influence first admission;
# only the strictly validated sidecar below may restore them.
unset DEXONOMY_V6_ADMISSION_JOB_ID
unset DEXONOMY_V6_ADMISSION_NODE
unset DEXONOMY_V6_ADMISSION_WALL_TIME_NS
unset DEXONOMY_V6_ADMISSION_MONOTONIC_NS
unset DEXONOMY_V6_ADMISSION_BOOT_ID
unset DEXONOMY_V6_JOB_NONCE

admission_restored=0
restored_proof_fields=()
if [[ -e "$admission_sidecar" || -L "$admission_sidecar" ]]; then
  mapfile -t restored_fields < <(
    "$generator_python" -I - \
      "$admission_sidecar" "$admission_job_id" "$admission_node" \
      "$envelope_sha" "$archive_sha" "$env_archive_sha" "$zstd_sha" \
      "$verifier_sha" "$node_cache_critical_manifest_sha" <<'PY'
from pathlib import Path
import json
import os
import stat
import sys

(
    path_raw, job_id, node, envelope_sha, launch_sha, env_sha, zstd_sha,
    verifier_sha, critical_manifest_sha,
) = sys.argv[1:]
path = Path(path_raw)
flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
descriptor = os.open(path, flags)
try:
    metadata = os.fstat(descriptor)
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_uid != os.getuid()
        or metadata.st_nlink != 1
        or stat.S_IMODE(metadata.st_mode) != 0o400
    ):
        raise SystemExit("v6 persisted admission sidecar metadata differs")
    content = b""
    while True:
        chunk = os.read(descriptor, 65536)
        if not chunk:
            break
        content += chunk
finally:
    os.close(descriptor)
try:
    value = json.loads(content)
except json.JSONDecodeError as exc:
    raise SystemExit("v6 persisted admission is not JSON") from exc
exact_keys = {
    "schema", "job_id", "node", "boot_id", "envelope_sha256",
    "launch_archive_sha256", "environment_archive_sha256", "zstd_sha256",
    "verifier_sha256", "critical_manifest_sha256", "storage_nonce",
    "storage_issued_at_utc", "storage_expires_at_utc", "raw_result_sha256",
    "admission_wall_time_ns", "admission_monotonic_ns", "job_nonce",
}
if not isinstance(value, dict) or set(value) != exact_keys:
    raise SystemExit("v6 persisted admission fields differ")
boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
expected = {
    "schema": "dexonomy-v6-persisted-job-admission-v1",
    "job_id": job_id,
    "node": node,
    "boot_id": boot_id,
    "envelope_sha256": envelope_sha,
    "launch_archive_sha256": launch_sha,
    "environment_archive_sha256": env_sha,
    "zstd_sha256": zstd_sha,
    "verifier_sha256": verifier_sha,
    "critical_manifest_sha256": critical_manifest_sha,
}
if any(value.get(key) != expected_value for key, expected_value in expected.items()):
    raise SystemExit("v6 persisted admission binding differs")
for key in ("admission_wall_time_ns", "admission_monotonic_ns"):
    item = value[key]
    if not isinstance(item, int) or isinstance(item, bool) or item <= 0:
        raise SystemExit(f"v6 persisted admission clock differs: {key}")
for key in ("job_nonce", "storage_nonce", "raw_result_sha256"):
    item = value[key]
    if not isinstance(item, str) or len(item) != 64 or any(c not in "0123456789abcdef" for c in item):
        raise SystemExit(f"v6 persisted admission SHA/nonce differs: {key}")
for key in (
    "admission_wall_time_ns", "admission_monotonic_ns", "boot_id", "job_nonce",
    "storage_nonce", "storage_issued_at_utc", "storage_expires_at_utc",
    "raw_result_sha256",
):
    print(value[key])
PY
  )
  [[ ${#restored_fields[@]} -eq 8 ]] || {
    echo "v6 persisted admission field count differs" >&2
    exit 1
  }
  export DEXONOMY_V6_ADMISSION_JOB_ID="$admission_job_id"
  export DEXONOMY_V6_ADMISSION_NODE="$admission_node"
  export DEXONOMY_V6_ADMISSION_WALL_TIME_NS=${restored_fields[0]}
  export DEXONOMY_V6_ADMISSION_MONOTONIC_NS=${restored_fields[1]}
  export DEXONOMY_V6_ADMISSION_BOOT_ID=${restored_fields[2]}
  export DEXONOMY_V6_JOB_NONCE=${restored_fields[3]}
  restored_proof_fields=("${restored_fields[@]:4:4}")
  admission_restored=1
  echo "v6 restored persisted admission for job $admission_job_id on $admission_node"
fi
readonly admission_restored

proof_json=$(
  "$generator_python" -I "$local_verifier" \
    --profile crane0 \
    --snapshot-root "$audited_snapshot" \
    --envelope "$local_envelope" \
    --expected-sha256 "$envelope_sha"
)
readonly proof_json
mapfile -t proof_fields < <(
  "$generator_python" -I - "$proof_json" <<'PY'
import json
import sys

value = json.loads(sys.argv[1])
for key in (
    "storage_nonce",
    "storage_issued_at_utc",
    "storage_expires_at_utc",
    "raw_result_sha256",
):
    item = value.get(key)
    if not isinstance(item, str) or "\n" in item:
        raise SystemExit(f"invalid storage proof field: {key}")
    print(item)
PY
)
[[ ${#proof_fields[@]} -eq 4 ]] || {
  echo "storage proof field count differs" >&2
  exit 1
}
export DEXONOMY_V6_STORAGE_NONCE=${proof_fields[0]}
export DEXONOMY_V6_STORAGE_ISSUED_AT_UTC=${proof_fields[1]}
export DEXONOMY_V6_STORAGE_EXPIRES_AT_UTC=${proof_fields[2]}
export DEXONOMY_V6_RAW_RESULT_SHA256=${proof_fields[3]}

if [[ $admission_restored -eq 1 ]]; then
  [[ "${restored_proof_fields[*]}" == "${proof_fields[*]}" ]] || {
    echo "v6 persisted storage proof fields differ from verified envelope" >&2
    exit 1
  }
else
  mapfile -t admission_fields < <(
    "$generator_python" -I - "$admission_job_id" <<'PY'
from pathlib import Path
import secrets
import socket
import sys
import time

print(sys.argv[1])
print(socket.gethostname().split(".", 1)[0])
print(time.time_ns())
print(time.monotonic_ns())
print(Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip())
print(secrets.token_hex(32))
PY
  )
  [[ ${#admission_fields[@]} -eq 6 ]] || {
    echo "job admission field count differs" >&2
    exit 1
  }
  export DEXONOMY_V6_ADMISSION_JOB_ID=${admission_fields[0]}
  export DEXONOMY_V6_ADMISSION_NODE=${admission_fields[1]}
  export DEXONOMY_V6_ADMISSION_WALL_TIME_NS=${admission_fields[2]}
  export DEXONOMY_V6_ADMISSION_MONOTONIC_NS=${admission_fields[3]}
  export DEXONOMY_V6_ADMISSION_BOOT_ID=${admission_fields[4]}
  export DEXONOMY_V6_JOB_NONCE=${admission_fields[5]}
  "$generator_python" -I - \
    "$admission_sidecar" "$admission_job_id" "$admission_node" \
    "$envelope_sha" "$archive_sha" "$env_archive_sha" "$zstd_sha" \
    "$verifier_sha" "$node_cache_critical_manifest_sha" \
    "${proof_fields[@]}" \
    "$DEXONOMY_V6_ADMISSION_WALL_TIME_NS" \
    "$DEXONOMY_V6_ADMISSION_MONOTONIC_NS" \
    "$DEXONOMY_V6_ADMISSION_BOOT_ID" "$DEXONOMY_V6_JOB_NONCE" <<'PY'
from pathlib import Path
import json
import os
import sys

(
    path_raw, job_id, node, envelope_sha, launch_sha, env_sha, zstd_sha,
    verifier_sha, critical_manifest_sha, storage_nonce, issued, expires,
    raw_result_sha, wall_ns, monotonic_ns, boot_id, job_nonce,
) = sys.argv[1:]
value = {
    "schema": "dexonomy-v6-persisted-job-admission-v1",
    "job_id": job_id,
    "node": node,
    "boot_id": boot_id,
    "envelope_sha256": envelope_sha,
    "launch_archive_sha256": launch_sha,
    "environment_archive_sha256": env_sha,
    "zstd_sha256": zstd_sha,
    "verifier_sha256": verifier_sha,
    "critical_manifest_sha256": critical_manifest_sha,
    "storage_nonce": storage_nonce,
    "storage_issued_at_utc": issued,
    "storage_expires_at_utc": expires,
    "raw_result_sha256": raw_result_sha,
    "admission_wall_time_ns": int(wall_ns),
    "admission_monotonic_ns": int(monotonic_ns),
    "job_nonce": job_nonce,
}
content = (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")
path = Path(path_raw)
flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
descriptor = os.open(path, flags, 0o400)
try:
    os.write(descriptor, content)
    os.fsync(descriptor)
finally:
    os.close(descriptor)
directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
try:
    os.fsync(directory_fd)
finally:
    os.close(directory_fd)
PY
  echo "v6 persisted fresh admission for job $admission_job_id on $admission_node"
fi

# A first launch now re-verifies through the same persisted admission path that
# a later Slurm requeue will use after the short storage envelope has expired.
sealed_proof_json=$(
  "$generator_python" -I "$local_verifier" \
    --profile crane0 \
    --snapshot-root "$audited_snapshot" \
    --envelope "$local_envelope" \
    --expected-sha256 "$envelope_sha"
)
"$generator_python" -I - "$sealed_proof_json" \
  "$admission_job_id" "$admission_node" \
  "$DEXONOMY_V6_ADMISSION_WALL_TIME_NS" \
  "$DEXONOMY_V6_ADMISSION_MONOTONIC_NS" \
  "$DEXONOMY_V6_ADMISSION_BOOT_ID" "$DEXONOMY_V6_JOB_NONCE" <<'PY'
import json
import sys

value = json.loads(sys.argv[1])
expected = {
    "admission_job_id": sys.argv[2],
    "admission_node": sys.argv[3],
    "admission_wall_time_ns": int(sys.argv[4]),
    "admission_monotonic_ns": int(sys.argv[5]),
    "admission_boot_id": sys.argv[6],
    "job_nonce": sys.argv[7],
}
if value.get("passed") is not True or any(value.get(k) != v for k, v in expected.items()):
    raise SystemExit("v6 sealed admission proof binding differs")
PY

# Prefer the fixed, independently attested crane0 cache.  The provenance job ID
# in STAGE_READY is deliberately not reused as the current job admission; the
# new admission fields above bind this launch to its own Slurm job and boot.
readonly cache_verifier="$local_code_root/tools/verify_node_local_stage_v6.py"
set +e
cache_proof=$(
  "$generator_python" -I "$cache_verifier" \
    --cache-root "$node_cache_root" \
    --marker-sha256 "$node_cache_marker_sha" \
    --critical-manifest-sha256 "$node_cache_critical_manifest_sha" \
    --env-archive-sha256 "$env_archive_sha" \
    --source-archive-sha256 "$source_archive_sha" \
    --zstd-sha256 "$zstd_sha" \
    --cache-python-sha256 "$node_cache_python_sha" \
    --dexrun-sha256 "$expected_local_dexrun_sha" \
    --dexrun-body-sha256 "$expected_local_dexrun_body_sha" \
    --snapshot-name "$snapshot_name"
)
cache_status=$?
set -e

if [[ $cache_status -eq 0 ]]; then
  local_env_root=$(
    "$generator_python" -I - "$cache_proof" <<'PY'
import json
from pathlib import Path
import sys

value = json.loads(sys.argv[1])
if value.get("passed") is not True:
    raise SystemExit("node-cache proof did not pass")
root = value.get("env_root")
if root != "/tmp/jiaxuan-dexonomy-stage/env-conda-pack-20260829":
    raise SystemExit("node-cache environment proof path differs")
print(root)
PY
  )
  echo "v6 admitted fixed crane0 node-local environment cache"
else
  echo "v6 fixed environment cache unavailable; using pinned NFS archive fallback" >&2
  stage_payload environment "$env_archive_source" \
    "$node_cache_root/dexonomy-gpu-20260829.tar.zst" \
    "$local_env_archive" "$env_archive_sha"
  mkdir -m 700 "$fallback_env_root"
  "$local_zstd" -dc -- "$local_env_archive" |
    tar --extract --file - --directory "$fallback_env_root" \
      --no-same-owner --no-same-permissions
  local_env_root=$fallback_env_root

  "$generator_python" -I - "$local_env_root" <<'PY'
import os
from pathlib import Path
import stat
import sys


root_input = Path(sys.argv[1])
if root_input.is_symlink() or not root_input.is_dir():
    raise SystemExit("extracted local environment root is absent or unsafe")
root = root_input.resolve()
if not str(root).startswith("/tmp/"):
    raise SystemExit("extracted local environment root is not job-local")

regular_inodes: dict[tuple[int, int], list[object]] = {}
for path in (root, *root.rglob("*")):
    value = os.lstat(path)
    if stat.S_ISLNK(value.st_mode):
        target = os.readlink(path)
        if os.path.isabs(target):
            raise SystemExit(f"local environment has an absolute symlink: {path}")
        try:
            resolved = (path.parent / target).resolve(strict=True)
            resolved.relative_to(root)
        except (OSError, ValueError) as exc:
            raise SystemExit(
                f"local environment symlink escapes or is broken: {path}"
            ) from exc
    elif stat.S_ISREG(value.st_mode):
        key = (value.st_dev, value.st_ino)
        entry = regular_inodes.setdefault(key, [value.st_nlink, 0])
        if entry[0] != value.st_nlink:
            raise SystemExit(f"local environment hard-link count changed: {path}")
        entry[1] = int(entry[1]) + 1
    elif not stat.S_ISDIR(value.st_mode):
        raise SystemExit(f"local environment contains a special entry: {path}")
for links, observed in regular_inodes.values():
    if links != observed:
        raise SystemExit("local environment has a hard link outside its root")
PY

  env -i \
    HOME="$stage_root" \
    TMPDIR="$stage_root" \
    PATH="$local_env_root/bin:/usr/bin:/bin" \
    PYTHONDONTWRITEBYTECODE=1 \
    "$local_env_root/bin/conda-unpack"

  "$generator_python" -I - \
    "$local_env_root" "$expected_local_dexrun_sha" \
    "$expected_local_dexrun_body_sha" <<'PY'
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
import sys


root = Path(sys.argv[1]).resolve(strict=True)
expected_dexrun_sha = sys.argv[2]
expected_dexrun_body_sha = sys.argv[3]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


python_link = root / "bin/python"
try:
    python_target = python_link.resolve(strict=True)
    python_target.relative_to(root)
except (OSError, ValueError) as exc:
    raise SystemExit("relocated local Python escapes or is absent") from exc
if not python_target.is_file() or not os.access(python_target, os.X_OK):
    raise SystemExit("relocated local Python is not executable")

dexrun = root / "bin/dexrun"
if dexrun.is_symlink() or not dexrun.is_file() or not os.access(dexrun, os.X_OK):
    raise SystemExit("relocated local dexrun is absent or unsafe")
content = dexrun.read_bytes()
if hashlib.sha256(content).hexdigest() != expected_dexrun_sha:
    raise SystemExit("relocated local dexrun full SHA changed")
first_line, separator, body = content.partition(b"\n")
if separator != b"\n" or first_line != b"#!/usr/bin/env python":
    raise SystemExit("relocated local dexrun shebang differs")
body_sha = hashlib.sha256(body).hexdigest()
if body_sha != expected_dexrun_body_sha:
    raise SystemExit(
        f"relocated local dexrun body SHA changed: "
        f"{body_sha} != {expected_dexrun_body_sha}"
    )

for path in sorted((root, *root.rglob("*")), key=lambda item: len(item.parts), reverse=True):
    value = os.lstat(path)
    if stat.S_ISLNK(value.st_mode):
        continue
    if stat.S_ISDIR(value.st_mode):
        os.chmod(path, 0o500)
    elif stat.S_ISREG(value.st_mode):
        executable = bool(value.st_mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH))
        os.chmod(path, 0o500 if executable else 0o400)
    else:
        raise SystemExit(f"relocated local environment has a special entry: {path}")

print(
    "v6 local environment admitted: "
    f"prefix={root} dexrun_body_sha256={body_sha}",
    flush=True,
)
PY
  rm -- "$local_env_archive"
fi

readonly local_env_root
rm -- "$local_archive"
export DEXONOMY_V6_LOCAL_ENV_ROOT="$local_env_root"
export DEXONOMY_V6_ENV_ARCHIVE_SHA256="$env_archive_sha"
export DEXONOMY_V6_LOCAL_SNAPSHOT_ROOT="$local_code_root/output/production/source_snapshots/$snapshot_name"

env -i \
  HOME="$stage_root" \
  PATH="$local_env_root/bin:/usr/bin:/bin" \
  PYTHONDONTWRITEBYTECODE=1 \
  "$local_env_root/bin/python" -I - "$local_env_root" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve(strict=True)
legacy = "~/miniconda3/envs/dexonomy-gpu"
if Path(sys.prefix).resolve() != root:
    raise SystemExit("local Python sys.prefix differs")
if Path(sys.executable).resolve() != (root / "bin/python").resolve(strict=True):
    raise SystemExit("local Python sys.executable differs")
if any(legacy in value for value in sys.path):
    raise SystemExit("legacy NFS environment is present in local Python sys.path")
maps = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
if legacy in maps:
    raise SystemExit("legacy NFS environment is present in local Python mappings")
PY

"$generator_python" -I - \
  "$source" "$generated" "$expected_source_sha" "$expected_generated_sha" <<'PY'
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
import sys


source_path = Path(sys.argv[1])
generated_path = Path(sys.argv[2])
expected_source_sha = sys.argv[3]
expected_generated_sha = sys.argv[4]


def read_regular(path: Path) -> bytes:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise SystemExit(f"supervisor source is not regular: {path}")
        chunks = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                return b"".join(chunks)
            chunks.append(chunk)
    finally:
        os.close(descriptor)


source = read_regular(source_path)
source_sha = hashlib.sha256(source).hexdigest()
if source_sha != expected_source_sha:
    raise SystemExit(
        f"pinned supervisor mismatch: expected={expected_source_sha} actual={source_sha}"
    )
replacements = (
    (
        b"readonly env_root=~/miniconda3/envs/dexonomy-gpu\n",
        b'readonly env_root="${DEXONOMY_V6_LOCAL_ENV_ROOT:?}"\n',
    ),
    (
        b'readonly dexrun_bin="$env_root/bin/dexrun"\n',
        b'readonly dexrun_bin=~/miniconda3/envs/dexonomy-gpu/bin/dexrun\n',
    ),
    (
        b'readonly auditor="$repo/tools/audit_sharpa_production_v5.py"\n',
        b'readonly auditor="${DEXONOMY_V6_LOCAL_CODE_ROOT:?}/tools/verify_sharpa_storage_audit_envelope_v6.py"\n',
    ),
    (
        b'readonly dispatcher="$repo/tools/run_epoch_pipeline_family_dispatch_v5.py"\n',
        b'readonly dispatcher="${DEXONOMY_V6_LOCAL_CODE_ROOT:?}/tools/run_epoch_pipeline_family_dispatch_v6_attested.py"\n',
    ),
    (
        b'readonly queue_runner="$repo/tools/run_template_parallel_queue.py"\n',
        b'readonly queue_runner="${DEXONOMY_V6_LOCAL_CODE_ROOT:?}/tools/run_template_parallel_queue_v6_attested.py"\n',
    ),
    (
        b'readonly mps_wrapper="$repo/tools/run_with_cuda_mps_v4.sh"\n',
        b'readonly mps_wrapper="${DEXONOMY_V6_LOCAL_CODE_ROOT:?}/tools/run_with_cuda_mps_v4.sh"\n',
    ),
    (
        b'readonly smoke="$repo/output/optimization/production_resume_validation/mps_spawn_cuda_warp_smoke.py"\n',
        b'readonly smoke="${DEXONOMY_V6_LOCAL_CODE_ROOT:?}/output/optimization/production_resume_validation/mps_spawn_cuda_warp_smoke.py"\n',
    ),
    (
        b'readonly snapshot_root="$repo/output/production/source_snapshots/dexonomy-v5-sharpa-218c129e486d6e08314dcb3c869ffb86bb40f20594d312d039f943c2cf8bcc2b"\n',
        b'readonly snapshot_root="${DEXONOMY_V6_LOCAL_CODE_ROOT:?}/output/production/source_snapshots/dexonomy-v5-sharpa-218c129e486d6e08314dcb3c869ffb86bb40f20594d312d039f943c2cf8bcc2b"\n',
    ),
    (
        b'export PYTHONPATH="$snapshot_root"\n',
        b'export PYTHONPATH="${DEXONOMY_V6_LOCAL_CODE_ROOT:?}:$snapshot_root"\n',
    ),
    (
        b'cd "$repo"\n',
        b'cd /tmp\n',
    ),
    (
        b'  "$python_bin" "$auditor" \\\n',
        b'  /usr/bin/python3 -I "$auditor" \\\n',
    ),
    (
        b'  [[ -x "$python_bin" && -x "$dexrun_bin" && -x "$mps_wrapper" ]] || return 1\n',
        b'  [[ -x "$python_bin" && -x "$env_root/bin/dexrun" && -x "$mps_wrapper" ]] || return 1\n',
    ),
    (
        b'    --snapshot-root "$snapshot_root"\n}\n',
        b'    --snapshot-root "$snapshot_root" || return 1\n'
        b'  "$python_bin" "${DEXONOMY_V6_LOCAL_CODE_ROOT:?}/tools/verify_local_launch_imports_v6.py" \\\n'
        b'    --local-code-root "${DEXONOMY_V6_LOCAL_CODE_ROOT:?}" \\\n'
        b'    --data-repo "$repo"\n}\n',
    ),
    (
        b"    timeout --signal=TERM 180s env \\\n",
        b"    timeout --signal=TERM 1800s env \\\n",
    ),
)
generated = source
for old, new in replacements:
    if generated.count(old) != 1 or new in generated:
        raise SystemExit("v6 supervisor replacement site is not unique and pristine")
    generated = generated.replace(old, new)
for old, new in replacements:
    if old in generated or generated.count(new) != 1:
        raise SystemExit("v6 supervisor replacement count differs from one")
generated_sha = hashlib.sha256(generated).hexdigest()
if generated_sha != expected_generated_sha:
    raise SystemExit(
        f"generated supervisor mismatch: {generated_sha} != {expected_generated_sha}"
    )
descriptor = os.open(generated_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o500)
try:
    os.write(descriptor, generated)
    os.fsync(descriptor)
finally:
    os.close(descriptor)
PY

bash -n "$generated"
actual_generated_sha=$(sha256sum -- "$generated" | awk '{print $1}')
readonly actual_generated_sha
[[ "$actual_generated_sha" == "$expected_generated_sha" ]] || {
  echo "generated v6 supervisor SHA changed" >&2
  exit 1
}

bash "$generated" "$@"
