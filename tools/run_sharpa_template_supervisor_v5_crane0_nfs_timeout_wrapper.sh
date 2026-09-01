#!/usr/bin/env bash
set -euo pipefail

# Generate an exact temporary copy of the pinned supervisor.  The only two
# permitted byte changes are the timeout-only auditor path and the per-GPU
# smoke timeout.  The production supervisor and auditor remain untouched.
readonly repo=.
# This generator only uses the standard library.  Keep it off the unhealthy
# crane0 NFS Conda path; the generated supervisor still runs the pinned Conda
# interpreter for every scientific check and worker.
readonly generator_python=/usr/bin/python3
readonly source="$repo/tools/run_sharpa_template_supervisor_v5.sh"
readonly auditor="$repo/tools/audit_sharpa_production_v5_crane0_nfs_timeout_wrapper.py"
readonly expected_source_sha=177a1132a835f9cd3e0db7ab5c2c7792d14c175657919a15e213e26e4e4d3e2c
readonly expected_generated_sha=316e7bf3a4aff7ad8e16ad85e98aefbdb46a6c975656501306077a09ea5cdefc

umask 077
generated=$(mktemp /tmp/dexonomy-v5-crane0-nfs-supervisor.XXXXXX.sh)
readonly generated
trap 'rm -f -- "$generated"' EXIT

"$generator_python" -I - \
  "$source" "$generated" "$auditor" \
  "$expected_source_sha" "$expected_generated_sha" <<'PY'
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
import sys


source_path = Path(sys.argv[1])
generated_path = Path(sys.argv[2])
auditor_path = Path(sys.argv[3])
expected_source_sha = sys.argv[4]
expected_generated_sha = sys.argv[5]
expected_auditor = Path(
    ""
    "tools/audit_sharpa_production_v5_crane0_nfs_timeout_wrapper.py"
)
if auditor_path != expected_auditor:
    raise SystemExit(f"unexpected timeout-only auditor path: {auditor_path}")


def read_regular(path: Path) -> bytes:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise SystemExit(f"source is not a regular file: {path}")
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

old_auditor = b'readonly auditor="$repo/tools/audit_sharpa_production_v5.py"\n'
new_auditor = (
    b'readonly auditor="$repo/tools/'
    b'audit_sharpa_production_v5_crane0_nfs_timeout_wrapper.py"\n'
)
old_smoke = b"    timeout --signal=TERM 180s env \\\n"
new_smoke = b"    timeout --signal=TERM 1800s env \\\n"
for label, old, new in (
    ("auditor", old_auditor, new_auditor),
    ("smoke timeout", old_smoke, new_smoke),
):
    if source.count(old) != 1 or new in source:
        raise SystemExit(f"{label} replacement site is not unique and pristine")

generated = source.replace(old_auditor, new_auditor).replace(old_smoke, new_smoke)
for label, old, new in (
    ("auditor", old_auditor, new_auditor),
    ("smoke timeout", old_smoke, new_smoke),
):
    if old in generated or generated.count(new) != 1:
        raise SystemExit(f"{label} replacement count differs from one")
generated_sha = hashlib.sha256(generated).hexdigest()
if generated_sha != expected_generated_sha:
    raise SystemExit(
        "generated supervisor mismatch: "
        f"expected={expected_generated_sha} actual={generated_sha}"
    )

flags = os.O_WRONLY | os.O_TRUNC
if hasattr(os, "O_NOFOLLOW"):
    flags |= os.O_NOFOLLOW
descriptor = os.open(generated_path, flags)
try:
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        raise SystemExit(f"temporary supervisor is not regular: {generated_path}")
    with os.fdopen(descriptor, "wb", closefd=False) as stream:
        stream.write(generated)
        stream.flush()
        os.fsync(stream.fileno())
    os.fchmod(descriptor, 0o500)
finally:
    os.close(descriptor)
PY

bash -n "$generated"
actual_generated_sha=$(sha256sum -- "$generated" | awk '{print $1}')
readonly actual_generated_sha
if [[ "$actual_generated_sha" != "$expected_generated_sha" ]]; then
  echo "generated supervisor changed after validation: expected=$expected_generated_sha actual=$actual_generated_sha" >&2
  exit 1
fi

bash "$generated" "$@"
