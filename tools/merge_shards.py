#!/usr/bin/env python3
"""Deterministically merge independent shard outputs using verified hard links."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    roots = sorted(path for path in args.shard_root.glob("gpu_*") if path.is_dir())
    if not roots:
        raise SystemExit(f"no gpu_* shard directories below {args.shard_root}")
    merged = existing = 0
    counts = {}
    for category in ("init_data", "grasp_data", "succ_grasp"):
        sources: dict[str, list[Path]] = defaultdict(list)
        for root in roots:
            base = root / category
            if base.is_dir():
                for path in base.rglob("*.npy"):
                    sources[path.relative_to(base).as_posix()].append(path)
        for relative, candidates in sorted(sources.items()):
            hashes = {sha256(path) for path in candidates}
            if len(hashes) != 1:
                raise ValueError(f"conflicting shard outputs: {category}/{relative}")
            destination = args.output_root / category / relative
            if destination.exists():
                if not args.resume:
                    raise SystemExit(f"refusing to overwrite {destination}; use --resume")
                if sha256(destination) != next(iter(hashes)):
                    raise ValueError(f"existing merged output differs: {destination}")
                existing += 1
                continue
            if not args.dry_run:
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.link(candidates[0], destination)
            merged += 1
        counts[category] = len(sources)
    print(json.dumps({"shards": len(roots), "counts": counts, "linked": merged,
                      "existing": existing, "dry_run": args.dry_run}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
