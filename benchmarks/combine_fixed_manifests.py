#!/usr/bin/env python3
"""Combine checked fixed-input manifests into one hard-linked source tree."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        action="append",
        nargs=2,
        metavar=("MANIFEST", "SOURCE_ROOT"),
        required=True,
    )
    parser.add_argument("--dest-root", required=True, type=Path)
    parser.add_argument("--output-manifest", required=True, type=Path)
    args = parser.parse_args()

    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("ERROR: manifest combination must run inside Slurm")
    if os.uname().nodename.split(".")[0] != "crane7":
        raise SystemExit("ERROR: H200 manifests must be combined on crane7")
    if args.dest_root.exists() and any(args.dest_root.iterdir()):
        raise SystemExit(f"ERROR: destination is not empty: {args.dest_root}")

    combined: dict[str, dict[str, str]] = {}
    sources = []
    for manifest_arg, source_arg in args.input:
        manifest_path = Path(manifest_arg)
        source_root = Path(source_arg).resolve()
        manifest = json.loads(manifest_path.read_text())
        sources.append(
            {
                "manifest": manifest_path.as_posix(),
                "source_root": Path(source_arg).as_posix(),
                "selected_files": manifest["selected_files"],
            }
        )
        for entry in manifest["entries"]:
            relative = Path(entry["path"])
            source = source_root / relative
            actual_hash = sha256(source)
            if actual_hash != entry["sha256"]:
                raise ValueError(f"checksum mismatch: {source}")
            key = relative.as_posix()
            if key in combined:
                raise ValueError(f"duplicate relative path: {key}")
            destination = args.dest_root.resolve() / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, destination)
            combined[key] = {"path": key, "sha256": actual_hash}

    entries = [combined[key] for key in sorted(combined)]
    template_counts = Counter(Path(entry["path"]).parts[0] for entry in entries)
    payload = {
        "schema_version": 1,
        "created_in_slurm_job": os.environ["SLURM_JOB_ID"],
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "sources": sources,
        "selected_files": len(entries),
        "template_counts": dict(sorted(template_counts.items())),
        "entries": entries,
    }
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"combined {len(entries)} files across {len(template_counts)} templates "
        f"in {args.dest_root.resolve()}"
    )


if __name__ == "__main__":
    main()
