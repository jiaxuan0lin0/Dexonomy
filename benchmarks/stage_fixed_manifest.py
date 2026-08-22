#!/usr/bin/env python3
"""Stage a manifest as a hard-linked initialization tree."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path


def require_slurm() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("ERROR: benchmark must run inside a Slurm allocation")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def balanced_prefix(entries: list[dict], limit: int | None) -> list[dict]:
    """Select a deterministic round-robin prefix across template directories."""
    if limit is None or limit >= len(entries):
        return entries
    groups: OrderedDict[str, list[dict]] = OrderedDict()
    for entry in entries:
        template = Path(entry["path"]).parts[0]
        groups.setdefault(template, []).append(entry)
    selected = []
    row = 0
    while len(selected) < limit:
        added = False
        for group in groups.values():
            if row < len(group):
                selected.append(group[row])
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
        row += 1
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--dest-root", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    require_slurm()
    manifest = json.loads(args.manifest.read_text())
    source_root = args.source_root.resolve()
    dest_root = args.dest_root.resolve()
    if dest_root.exists() and any(dest_root.iterdir()):
        raise SystemExit(f"ERROR: destination is not empty: {dest_root}")

    entries = balanced_prefix(manifest["entries"], args.limit)
    for entry in entries:
        relative = Path(entry["path"])
        source = source_root / relative
        if not source.is_file():
            raise FileNotFoundError(source)
        if sha256(source) != entry["sha256"]:
            raise ValueError(f"checksum mismatch: {source}")
        destination = dest_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.link(source, destination)

    staged = sum(1 for _ in dest_root.rglob("*.npy"))
    expected = len(entries)
    if staged != expected:
        raise ValueError(f"staged {staged} files, expected {expected}")
    print(f"staged {staged} files in {dest_root}")


if __name__ == "__main__":
    main()
