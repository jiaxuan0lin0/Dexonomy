#!/usr/bin/env python3
"""Hard-link one manifest into an init_data tree without overwriting files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_relative(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe manifest path: {value}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--dest-root", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    entries = json.loads(args.manifest.read_text())["entries"]
    source_root = args.source_root.resolve()
    dest_root = args.dest_root.resolve()
    if dest_root.exists() and any(dest_root.iterdir()) and not args.resume:
        raise SystemExit(f"refusing to overwrite non-empty {dest_root}; use --resume")
    linked = existing = 0
    for entry in entries:
        relative = safe_relative(entry["path"])
        source = source_root / relative
        if not source.is_file():
            raise FileNotFoundError(source)
        expected = entry.get("sha256")
        if expected and sha256(source) != expected:
            raise ValueError(f"source checksum mismatch: {source}")
        destination = dest_root / relative
        if destination.exists():
            if not destination.is_file() or sha256(destination) != sha256(source):
                raise ValueError(f"existing destination differs: {destination}")
            existing += 1
            continue
        if not args.dry_run:
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, destination)
        linked += 1
    print(json.dumps({"entries": len(entries), "linked": linked, "existing": existing,
                      "dry_run": args.dry_run}, sort_keys=True))


if __name__ == "__main__":
    main()
