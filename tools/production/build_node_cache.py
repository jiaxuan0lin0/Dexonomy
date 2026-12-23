#!/usr/bin/env python3
"""Build the read-only archives that compute nodes unpack onto local disk.

Every Dexonomy stage reads thousands of small files: ~29k stat/open calls to
import the conda environment, and per scene the scene config, object meshes,
convex pieces, and 54 hand STL meshes.  Over NFS this is the dominant
small-file load.  ``tools/production/run_node_local.sh`` copies these archives to the
node once (one large sequential read per archive), unpacks them on local NVMe
and bind-mounts them back over their original paths, so every path string the
pipeline records or hashes stays identical.

Run this whenever the conda environment or the assets change, best on the
machine that has the shared storage as a local disk.  Archives are content-addressed; the newest
set is published atomically in ``<out>/current.json``.  Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ENV = os.environ.get("DEXONOMY_ENV") or os.environ.get("CONDA_PREFIX")

# Read-only trees under the repository that stages open per sample.  Paths are
# relative to the repository root and are bind-mounted back to the same place.
ASSET_TREES = (
    "assets/object/DGN_5k",
    "assets/object/objaverse_5k",
    "assets/hand/sharpa",
    "assets/hand/sharpa_rl",
    "third_party/mujoco_menagerie/sharpa_wave",
)
# Large files no stage opens (the pipeline uses mesh/simplified.obj, the URDF/MJCF
# convex pieces and info/*.json).  Excluding them halves the archive.
ASSET_EXCLUDES = (
    "assets/object/DGN_5k/processed_data/*/mesh/normalized.obj",
    "assets/object/objaverse_5k/processed_data/*/mesh/normalized.obj",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_summary(root: Path, relative_trees, excludes) -> dict:
    """Count non-directory entries and their lstat bytes, like ``find ! -type d``.

    ``run_node_local.sh`` recomputes the same two numbers after unpacking.
    """
    import fnmatch

    digest = hashlib.sha256()
    files = 0
    size = 0

    def visit(directory: Path) -> None:
        nonlocal files, size
        with os.scandir(directory) as scanner:
            entries = sorted(scanner, key=lambda entry: entry.name)
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                visit(Path(entry.path))
                continue
            relative = Path(entry.path).relative_to(root).as_posix()
            if any(fnmatch.fnmatch(relative, pattern) for pattern in excludes):
                continue
            stat = entry.stat(follow_symlinks=False)
            files += 1
            size += stat.st_size
            digest.update(f"{relative}\0{stat.st_size}\0{int(stat.st_mtime)}\n".encode())

    for tree in relative_trees:
        visit(root / tree)
    return {"files": files, "bytes": size, "listing_sha256": digest.hexdigest()}


def _build_archive(
    *, out: Path, kind: str, base: Path, members, excludes=(), threads: int
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    descriptor, partial = tempfile.mkstemp(prefix=f".{kind}-", suffix=".tar.zst.partial", dir=out)
    os.close(descriptor)
    tar_command = ["tar", "-C", str(base), "--sort=name", "--numeric-owner", "-cf", "-"]
    tar_command += [f"--exclude={pattern}" for pattern in excludes]
    tar_command += list(members)
    started = time.time()
    try:
        with open(partial, "wb") as sink:
            tar = subprocess.Popen(tar_command, stdout=subprocess.PIPE)
            zstd = subprocess.Popen(
                ["zstd", f"-T{threads}", "-3", "-q", "-c"], stdin=tar.stdout, stdout=sink
            )
            tar.stdout.close()
            if zstd.wait() != 0 or tar.wait() != 0:
                raise RuntimeError(f"{kind} archive failed: tar={tar.returncode} zstd={zstd.returncode}")
        digest = _sha256(Path(partial))
        final = out / f"{kind}-{digest[:16]}.tar.zst"
        if final.exists():
            os.unlink(partial)
        else:
            os.chmod(partial, 0o444)
            os.replace(partial, final)
    finally:
        if os.path.exists(partial):
            os.unlink(partial)
    return {
        "archive": final.name,
        "sha256": digest,
        "archive_bytes": final.stat().st_size,
        "build_seconds": round(time.time() - started, 1),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--env",
        type=Path,
        default=DEFAULT_ENV,
        help="conda environment to archive (default: $DEXONOMY_ENV or the activated one)",
    )
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--out", type=Path, default=REPO / "output" / "node_cache")
    parser.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--only", choices=("env", "assets"), help="rebuild one archive only")
    parser.add_argument(
        "--source-root",
        type=Path,
        help="read the asset trees from this local copy laid out like the repository instead of "
        "from the repository itself (build on a compute node's local disk without NFS small-file "
        "reads); the archive is still bind-mounted at --repo",
    )
    args = parser.parse_args(argv)

    if args.only != "assets" and args.env is None:
        parser.error("activate the conda environment or pass --env")
    repo = args.repo.resolve()
    current_path = args.out / "current.json"
    current = json.loads(current_path.read_text()) if current_path.is_file() else {}

    if args.only in (None, "env"):
        env = args.env.resolve()
        print(f"Archiving environment {env} ...", flush=True)
        summary = _tree_summary(env.parent, [env.name], ())
        entry = _build_archive(
            out=args.out, kind="env", base=env.parent, members=[env.name], threads=args.threads
        )
        current["env"] = {**entry, **summary, "logical_path": str(env), "member": env.name}
        print(json.dumps(current["env"], indent=1), flush=True)
    if args.only in (None, "assets"):
        print(f"Archiving assets {', '.join(ASSET_TREES)} ...", flush=True)
        source = args.source_root.resolve() if args.source_root else repo
        summary = _tree_summary(source, ASSET_TREES, ASSET_EXCLUDES)
        entry = _build_archive(
            out=args.out,
            kind="assets",
            base=source,
            members=ASSET_TREES,
            excludes=ASSET_EXCLUDES,
            threads=args.threads,
        )
        current["assets"] = {
            **entry,
            **summary,
            "repo": str(repo),
            "trees": list(ASSET_TREES),
            "excludes": list(ASSET_EXCLUDES),
        }
        print(json.dumps(current["assets"], indent=1), flush=True)

    current["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    # The compute-node script is plain bash; give it the fields as assignments.
    shell_fields = {}
    for kind in ("env", "assets"):
        entry = current.get(kind)
        if entry:
            for key in ("archive", "sha256", "files", "bytes"):
                shell_fields[f"{kind}_{key}"] = entry[key]
    if "env" in current:
        shell_fields["env_logical_path"] = current["env"]["logical_path"]
        shell_fields["env_member"] = current["env"]["member"]
    if "assets" in current:
        shell_fields["assets_trees"] = " ".join(current["assets"]["trees"])
    shell_text = "".join(f"{key}='{value}'\n" for key, value in sorted(shell_fields.items()))

    for name, text in (
        ("current.json", json.dumps(current, indent=2, sort_keys=True) + "\n"),
        ("current.env", shell_text),
    ):
        descriptor, partial = tempfile.mkstemp(prefix=f".{name}-", dir=args.out)
        with os.fdopen(descriptor, "w") as stream:
            stream.write(text)
        os.chmod(partial, 0o644)
        os.replace(partial, args.out / name)
    print(f"Published {current_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
