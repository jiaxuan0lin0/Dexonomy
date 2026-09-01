#!/usr/bin/env bash
set -euo pipefail

# Generate an exact temporary supervisor from the pinned v5 source.  The four
# byte substitutions select the v6 auditor/queue/dispatcher and retain crane0's
# NFS-safe smoke timeout.  No existing launcher or scientific runner is edited.
readonly repo=.
readonly generator_python=/usr/bin/python3
readonly source="$repo/tools/run_sharpa_template_supervisor_v5.sh"
readonly auditor="$repo/tools/audit_sharpa_production_v6_attested.py"
readonly dispatcher="$repo/tools/run_epoch_pipeline_family_dispatch_v6_attested.py"
readonly queue_runner="$repo/tools/run_template_parallel_queue_v6_attested.py"
readonly expected_source_sha=177a1132a835f9cd3e0db7ab5c2c7792d14c175657919a15e213e26e4e4d3e2c
readonly expected_generated_sha=8cf221e62b1f716912165415a90863177aeb4e78b8080499f8ca95e8b85072e2

umask 077
generated=$(mktemp /tmp/dexonomy-v6-attested-crane0-supervisor.XXXXXX.sh)
readonly generated
trap 'rm -f -- "$generated"' EXIT

"$generator_python" -I - \
  "$source" "$generated" "$auditor" "$dispatcher" "$queue_runner" \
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
dispatcher_path = Path(sys.argv[4])
queue_path = Path(sys.argv[5])
expected_source_sha = sys.argv[6]
expected_generated_sha = sys.argv[7]
expected_paths = {
    "auditor": Path(
        "tools/"
        "audit_sharpa_production_v6_attested.py"
    ),
    "dispatcher": Path(
        "tools/"
        "run_epoch_pipeline_family_dispatch_v6_attested.py"
    ),
    "queue": Path(
        "tools/"
        "run_template_parallel_queue_v6_attested.py"
    ),
}
for label, observed in (
    ("auditor", auditor_path),
    ("dispatcher", dispatcher_path),
    ("queue", queue_path),
):
    if observed != expected_paths[label]:
        raise SystemExit(f"unexpected v6 {label} path: {observed}")


def reject_symlink_components(path: Path) -> None:
    absolute = path.absolute()
    current = Path(absolute.anchor)
    for component in absolute.parts[1:]:
        current /= component
        mode = os.lstat(current).st_mode
        if stat.S_ISLNK(mode):
            raise SystemExit(f"pinned source component is a symlink: {current}")


def read_regular(path: Path) -> bytes:
    reject_symlink_components(path)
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

replacements = (
    (
        "auditor",
        b'readonly auditor="$repo/tools/audit_sharpa_production_v5.py"\n',
        b'readonly auditor="$repo/tools/audit_sharpa_production_v6_attested.py"\n',
    ),
    (
        "dispatcher",
        b'readonly dispatcher="$repo/tools/run_epoch_pipeline_family_dispatch_v5.py"\n',
        b'readonly dispatcher="$repo/tools/run_epoch_pipeline_family_dispatch_v6_attested.py"\n',
    ),
    (
        "queue",
        b'readonly queue_runner="$repo/tools/run_template_parallel_queue.py"\n',
        b'readonly queue_runner="$repo/tools/run_template_parallel_queue_v6_attested.py"\n',
    ),
    (
        "smoke timeout",
        b"    timeout --signal=TERM 180s env \\\n",
        b"    timeout --signal=TERM 1800s env \\\n",
    ),
)
for label, old, new in replacements:
    if source.count(old) != 1 or new in source:
        raise SystemExit(f"{label} replacement site is not unique and pristine")

generated = source
for _label, old, new in replacements:
    generated = generated.replace(old, new)
for label, old, new in replacements:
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
  echo "generated v6 supervisor changed after validation: expected=$expected_generated_sha actual=$actual_generated_sha" >&2
  exit 1
fi

bash "$generated" "$@"
