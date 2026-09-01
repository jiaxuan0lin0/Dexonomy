#!/usr/bin/env python3
"""Strict read-only verifier for the crane0 content-addressed stage cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import stat
import subprocess
import sys
from typing import Sequence


MARKER_KEYS = frozenset(
    {
        "schema",
        "created",
        "host",
        "job_id",
        "env_archive_sha256",
        "source_archive_sha256",
        "zstd_sha256",
        "env_dir",
        "source_dir",
        "transfer_env_ms",
        "transfer_source_ms",
        "extract_env_ms",
        "conda_unpack_ms",
        "extract_source_ms",
        "import_gpu_smoke_ms",
        "dexrun_smoke_ms",
        "mps_spawn_smoke_ms",
        "status",
    }
)
KEY_PATTERN = re.compile(r"[a-z][a-z0-9_]*\Z")
SHA_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
LEGACY_ENV_ROOT = "~/miniconda3/envs/dexonomy-gpu"


class VerificationError(RuntimeError):
    pass


def _reject_symlink_components(path: Path) -> None:
    absolute = path.absolute()
    current = Path(absolute.anchor)
    for component in absolute.parts[1:]:
        current /= component
        try:
            value = os.lstat(current)
        except FileNotFoundError as exc:
            raise VerificationError(f"node-cache path component is absent: {current}") from exc
        if stat.S_ISLNK(value.st_mode):
            raise VerificationError(f"node-cache path component is a symlink: {current}")


def _read_regular(path: Path) -> bytes:
    _reject_symlink_components(path)
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise VerificationError(f"node-cache path is not regular: {path}")
        chunks = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                return b"".join(chunks)
            chunks.append(chunk)
    finally:
        os.close(descriptor)


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _sha256_regular(path: Path) -> str:
    digest = hashlib.sha256()
    _reject_symlink_components(path)
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise VerificationError(f"node-cache path is not regular: {path}")
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)
    finally:
        os.close(descriptor)


def _parse_marker(content: bytes) -> dict[str, str]:
    try:
        text = content.decode("ascii")
    except UnicodeDecodeError as exc:
        raise VerificationError("node-cache marker is not ASCII") from exc
    if not text.endswith("\n") or "\r" in text or "\x00" in text:
        raise VerificationError("node-cache marker line encoding differs")
    result: dict[str, str] = {}
    for line in text[:-1].split("\n"):
        if line.count("=") != 1:
            raise VerificationError("node-cache marker line is not canonical key=value")
        key, value = line.split("=", 1)
        if not KEY_PATTERN.fullmatch(key) or not value or key in result:
            raise VerificationError("node-cache marker key/value is invalid or duplicated")
        result[key] = value
    if set(result) != MARKER_KEYS:
        raise VerificationError("node-cache marker fields differ")
    return result


def _contained_executable(path: Path, root: Path, *, label: str) -> Path:
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise VerificationError(f"node-cache {label} escapes or is absent") from exc
    if not resolved.is_file() or not os.access(resolved, os.X_OK):
        raise VerificationError(f"node-cache {label} is not executable")
    return resolved


def _probe_python(python: Path, env_root: Path) -> dict[str, object]:
    code = r'''
import json
from pathlib import Path
import sys

legacy = "~/miniconda3/envs/dexonomy-gpu"
maps = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
print(json.dumps({
    "executable": str(Path(sys.executable).resolve()),
    "prefix": str(Path(sys.prefix).resolve()),
    "legacy_in_sys_path": any(legacy in value for value in sys.path),
    "legacy_in_maps": legacy in maps,
}, sort_keys=True))
'''
    environment = {
        "HOME": "/tmp",
        "PATH": f"{env_root}/bin:/usr/bin:/bin",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }
    result = subprocess.run(
        [str(python), "-I", "-c", code],
        cwd="/tmp",
        env=environment,
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )
    if result.returncode != 0:
        raise VerificationError(
            "node-cache Python probe failed: "
            + (result.stderr.strip() or f"exit {result.returncode}")
        )
    try:
        value = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise VerificationError("node-cache Python probe did not return JSON") from exc
    if not isinstance(value, dict):
        raise VerificationError("node-cache Python probe result is not an object")
    return value


def verify(args: argparse.Namespace) -> dict[str, object]:
    cache_input = args.cache_root.absolute()
    if cache_input.is_symlink() or not cache_input.is_dir():
        raise VerificationError("node-cache root is absent or unsafe")
    cache = cache_input.resolve()
    if cache != Path("/tmp/jiaxuan-dexonomy-stage"):
        raise VerificationError("node-cache root differs from the admitted fixed root")
    if socket.gethostname().split(".", 1)[0] != "crane0":
        raise VerificationError("node-cache verifier is not running on crane0")

    marker_path = cache / "STAGE_READY"
    marker_content = _read_regular(marker_path)
    marker_sha = _sha256_bytes(marker_content)
    if marker_sha != args.marker_sha256:
        raise VerificationError(
            f"node-cache marker SHA changed: {marker_sha} != {args.marker_sha256}"
        )
    marker = _parse_marker(marker_content)
    critical_manifest = cache / "ENV_RUNTIME_CRITICAL_MANIFEST.json"
    critical_manifest_content = _read_regular(critical_manifest)
    critical_manifest_sha = _sha256_bytes(critical_manifest_content)
    if critical_manifest_sha != args.critical_manifest_sha256:
        raise VerificationError(
            "node-cache critical manifest SHA changed: "
            f"{critical_manifest_sha} != {args.critical_manifest_sha256}"
        )
    try:
        critical = json.loads(critical_manifest_content)
    except json.JSONDecodeError as exc:
        raise VerificationError("node-cache critical manifest is not JSON") from exc
    if not isinstance(critical, dict) or set(critical) != {
        "boot_id",
        "critical_files",
        "dexrun",
        "directories",
        "generated_at_utc",
        "job_id",
        "node",
        "python_link",
        "schema",
        "stage_root",
    }:
        raise VerificationError("node-cache critical manifest fields differ")
    if (
        critical["schema"] != "dexonomy-node-local-critical-runtime-manifest-v1"
        or critical["node"] != "crane0"
        or critical["stage_root"] != str(cache)
        or critical["job_id"] != marker["job_id"]
        or critical["boot_id"]
        != Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
        or critical["dexrun"]
        != {
            "body_sha256": args.dexrun_body_sha256,
            "first_line": "#!/usr/bin/env python",
            "full_sha256": args.dexrun_sha256,
        }
        or critical["python_link"]
        != {
            "relative_path": "env-conda-pack-20260829/bin/python",
            "resolved_relative_path": "env-conda-pack-20260829/bin/python3.10",
            "target": "python3.10",
        }
    ):
        raise VerificationError("node-cache critical manifest identity differs")

    records = critical["critical_files"]
    if not isinstance(records, list):
        raise VerificationError("node-cache critical file records are invalid")
    observed_relative: set[str] = set()
    for record in records:
        if not isinstance(record, dict) or set(record) != {
            "gid", "mode", "relative_path", "sha256", "size", "uid"
        }:
            raise VerificationError("node-cache critical file record fields differ")
        relative_raw = record["relative_path"]
        relative = Path(relative_raw) if isinstance(relative_raw, str) else Path("/")
        if (
            relative.is_absolute()
            or not relative.parts
            or ".." in relative.parts
            or relative_raw in observed_relative
        ):
            raise VerificationError("node-cache critical file path is unsafe or duplicated")
        observed_relative.add(relative_raw)
        candidate = cache / relative
        _reject_symlink_components(candidate)
        value = os.stat(candidate, follow_symlinks=False)
        if (
            not stat.S_ISREG(value.st_mode)
            or value.st_uid != record["uid"]
            or value.st_gid != record["gid"]
            or value.st_size != record["size"]
            or f"{stat.S_IMODE(value.st_mode):04o}" != record["mode"]
            or _sha256_regular(candidate) != record["sha256"]
        ):
            raise VerificationError(
                f"node-cache critical file identity differs: {relative_raw}"
            )
    required_critical = {
        "STAGE_READY",
        "dexonomy-gpu-20260829.tar.zst",
        "zstd",
        "env-conda-pack-20260829/bin/python3.10",
        "env-conda-pack-20260829/bin/dexrun",
        "env-conda-pack-20260829/lib/python3.10/site-packages/torch/__init__.py",
        "env-conda-pack-20260829/lib/python3.10/site-packages/warp/__init__.py",
        "env-conda-pack-20260829/lib/python3.10/site-packages/clarabel/__init__.py",
        f"{args.snapshot_name}/dexonomy/main.py",
        f"{args.snapshot_name}/dexonomy/config/base.yaml",
        f"{args.snapshot_name}/assets/hand/sharpa/right.xml",
        f"{args.snapshot_name}/assets/hand/sharpa/skeleton.yaml",
    }
    if not required_critical.issubset(observed_relative):
        raise VerificationError("node-cache critical file coverage is incomplete")

    directories = critical["directories"]
    if not isinstance(directories, list):
        raise VerificationError("node-cache critical directory records are invalid")
    for record in directories:
        if not isinstance(record, dict) or set(record) != {
            "gid", "mode", "relative_path", "uid"
        }:
            raise VerificationError("node-cache critical directory fields differ")
        relative = Path(record["relative_path"])
        candidate = cache if relative == Path(".") else cache / relative
        if candidate.is_symlink() or not candidate.is_dir():
            raise VerificationError("node-cache critical directory is absent or unsafe")
        value = os.stat(candidate, follow_symlinks=False)
        if (
            value.st_uid != record["uid"]
            or value.st_gid != record["gid"]
            or f"{stat.S_IMODE(value.st_mode):04o}" != record["mode"]
        ):
            raise VerificationError("node-cache critical directory identity differs")
    expected_marker = {
        "schema": "dexonomy-node-local-env-stage-v1",
        "host": "crane0",
        "env_archive_sha256": args.env_archive_sha256,
        "source_archive_sha256": args.source_archive_sha256,
        "zstd_sha256": args.zstd_sha256,
        "env_dir": str(cache / "env-conda-pack-20260829"),
        "source_dir": str(cache / args.snapshot_name),
        "status": "passed",
    }
    for key, expected in expected_marker.items():
        if marker.get(key) != expected:
            raise VerificationError(f"node-cache marker binding differs: {key}")
    if not marker["job_id"].isdigit() or str(int(marker["job_id"])) != marker["job_id"]:
        raise VerificationError("node-cache provenance job ID is not canonical")
    for key in MARKER_KEYS:
        if key.endswith("_ms") and (
            not marker[key].isdigit() or str(int(marker[key])) != marker[key]
        ):
            raise VerificationError(f"node-cache timing field is not canonical: {key}")

    zstd = cache / "zstd"
    if _sha256_regular(zstd) != args.zstd_sha256 or not os.access(zstd, os.X_OK):
        raise VerificationError("node-cache zstd identity differs")

    env_input = Path(marker["env_dir"])
    if env_input.is_symlink() or not env_input.is_dir():
        raise VerificationError("node-cache environment root is absent or unsafe")
    env_root = env_input.resolve()
    if env_root.parent != cache:
        raise VerificationError("node-cache environment root escapes the cache")
    python = _contained_executable(env_root / "bin/python", env_root, label="Python")
    python_sha = _sha256_regular(python)
    if python_sha != args.cache_python_sha256:
        raise VerificationError(
            f"node-cache Python SHA changed: {python_sha} != {args.cache_python_sha256}"
        )
    dexrun = env_root / "bin/dexrun"
    content = _read_regular(dexrun)
    dexrun_sha = _sha256_bytes(content)
    if dexrun_sha != args.dexrun_sha256:
        raise VerificationError(
            f"node-cache dexrun SHA changed: {dexrun_sha} != {args.dexrun_sha256}"
        )
    first_line, separator, body = content.partition(b"\n")
    if separator != b"\n" or first_line != b"#!/usr/bin/env python":
        raise VerificationError("node-cache dexrun shebang differs")
    body_sha = _sha256_bytes(body)
    if body_sha != args.dexrun_body_sha256:
        raise VerificationError("node-cache dexrun body SHA differs")

    probe = _probe_python(env_root / "bin/python", env_root)
    expected_probe = {
        "executable": str(python),
        "prefix": str(env_root),
        "legacy_in_sys_path": False,
        "legacy_in_maps": False,
    }
    if probe != expected_probe:
        raise VerificationError("node-cache Python prefix/path/map binding differs")

    source_input = Path(marker["source_dir"])
    if source_input.is_symlink() or not source_input.is_dir():
        raise VerificationError("node-cache source root is absent or unsafe")
    source = source_input.resolve()
    if source.parent != cache:
        raise VerificationError("node-cache source root escapes the cache")
    for relative in (
        "dexonomy/main.py",
        "assets/hand/sharpa/right.xml",
        "assets/hand/sharpa/skeleton.yaml",
        "third_party/mujoco_menagerie/sharpa_wave/assets/right",
    ):
        candidate = source / relative
        if candidate.is_symlink() or not candidate.exists():
            raise VerificationError(f"node-cache source closure is incomplete: {relative}")

    return {
        "schema": "dexonomy-node-local-env-stage-verification-v1",
        "passed": True,
        "cache_root": str(cache),
        "provenance_job_id": marker["job_id"],
        "env_root": str(env_root),
        "source_root": str(source),
        "zstd": str(zstd),
        "marker_sha256": marker_sha,
        "critical_manifest_sha256": critical_manifest_sha,
        "python_sha256": python_sha,
        "dexrun_sha256": dexrun_sha,
        "dexrun_body_sha256": body_sha,
    }


def _sha_argument(raw: str) -> str:
    if not SHA_PATTERN.fullmatch(raw):
        raise argparse.ArgumentTypeError("expected lowercase canonical SHA256")
    return raw


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--marker-sha256", type=_sha_argument, required=True)
    parser.add_argument("--critical-manifest-sha256", type=_sha_argument, required=True)
    parser.add_argument("--env-archive-sha256", type=_sha_argument, required=True)
    parser.add_argument("--source-archive-sha256", type=_sha_argument, required=True)
    parser.add_argument("--zstd-sha256", type=_sha_argument, required=True)
    parser.add_argument("--cache-python-sha256", type=_sha_argument, required=True)
    parser.add_argument("--dexrun-sha256", type=_sha_argument, required=True)
    parser.add_argument("--dexrun-body-sha256", type=_sha_argument, required=True)
    parser.add_argument("--snapshot-name", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        print(json.dumps(verify(parse_args(argv)), sort_keys=True))
        return 0
    except (OSError, ValueError, VerificationError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
