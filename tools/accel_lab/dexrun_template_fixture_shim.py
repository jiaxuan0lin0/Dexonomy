#!/usr/bin/env python3
"""Exec the real ``dexrun`` with one audited lab-only template directory.

The epoch runner intentionally treats ``--template-dir`` as its immutable
inventory/guard path; Dexonomy's Hydra configuration has a separate
``init_tmpl_dir`` value.  This tiny executable makes those two paths identical
for the isolated integration gate without changing production Python sources.
Every invocation is appended to a persistent JSONL audit before ``exec``.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import time
from pathlib import Path


class ShimError(RuntimeError):
    """A fail-closed launch-contract violation."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _required_absolute_path(name: str) -> Path:
    raw = os.environ.get(name, "")
    path = Path(raw).expanduser()
    if not raw or not path.is_absolute() or ".." in path.parts:
        raise ShimError(f"{name} must name a canonical absolute path")
    return path.resolve(strict=True)


def _confined(path: Path, root: Path, *, label: str) -> None:
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ShimError(f"{label} escapes lab artifact root: {path}") from exc


def _append_audit(path: Path, payload: dict[str, object]) -> None:
    if path.exists() and (path.is_symlink() or not path.is_file()):
        raise ShimError(f"shim audit destination is unsafe: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid():
            raise ShimError(f"shim audit destination is not user-owned regular file: {path}")
        written = os.write(descriptor, encoded)
        if written != len(encoded):
            raise ShimError(f"short write to shim audit: {path}")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def main() -> int:
    try:
        artifact_root = _required_absolute_path("DEXONOMY_LAB_ARTIFACT_ROOT")
        template_dir = _required_absolute_path("DEXONOMY_LAB_TEMPLATE_DIR")
        real_dexrun = _required_absolute_path("DEXONOMY_REAL_DEXRUN")
        audit_path = Path(os.environ.get("DEXONOMY_LAB_SHIM_AUDIT_LOG", "")).expanduser()
        if not audit_path.is_absolute() or ".." in audit_path.parts:
            raise ShimError("DEXONOMY_LAB_SHIM_AUDIT_LOG must be an absolute path")
        audit_path = audit_path.resolve(strict=False)
        _confined(template_dir, artifact_root, label="template fixture")
        _confined(audit_path, artifact_root, label="shim audit")
        if not template_dir.is_dir() or template_dir.is_symlink():
            raise ShimError(f"template fixture is not a real directory: {template_dir}")
        templates = sorted(template_dir.glob("*.npy"))
        if len(templates) != 1 or templates[0].is_symlink() or not templates[0].is_file():
            raise ShimError("template fixture must contain exactly one regular .npy file")
        if not real_dexrun.is_file() or not os.access(real_dexrun, os.X_OK):
            raise ShimError(f"real dexrun is not executable: {real_dexrun}")
        if real_dexrun == Path(__file__).resolve():
            raise ShimError("real dexrun resolves to the lab shim")

        canonical_keys = {
            argument.split("=", 1)[0].lstrip("+~")
            for argument in sys.argv[1:]
            if "=" in argument
        }
        if "init_tmpl_dir" in canonical_keys:
            raise ShimError("caller already supplied init_tmpl_dir; refusing ambiguity")
        injected = f"init_tmpl_dir={template_dir}"
        argv = [str(real_dexrun), *sys.argv[1:], injected]
        _append_audit(
            audit_path,
            {
                "schema_version": 1,
                "kind": "dexonomy_lab_template_fixture_dexrun_invocation",
                "unix_seconds": time.time(),
                "pid": os.getpid(),
                "cwd": os.getcwd(),
                "real_dexrun": str(real_dexrun),
                "template_dir": str(template_dir),
                "template_name": templates[0].name,
                "template_sha256": _sha256(templates[0]),
                "argv": argv,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            },
        )
        os.execve(real_dexrun, argv, os.environ.copy())
        raise AssertionError("os.execve returned")
    except (OSError, ShimError) as exc:
        print(f"dexrun fixture shim error: {exc}", file=sys.stderr, flush=True)
        return 126


if __name__ == "__main__":
    raise SystemExit(main())
