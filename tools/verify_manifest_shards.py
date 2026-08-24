#!/usr/bin/env python3
"""Verify manifest shards have an exact, duplicate-free union."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--shard-dir", required=True, type=Path)
    parser.add_argument("--shards", type=int, default=4)
    args = parser.parse_args()
    if args.shards < 1:
        parser.error("--shards must be at least 1")

    source = json.loads(args.manifest.read_text())
    expected = {entry["path"] for entry in source["entries"]}
    seen: list[str] = []
    counts = []
    for index in range(args.shards):
        path = args.shard_dir / f"gpu_{index}.json"
        shard = json.loads(path.read_text())
        if shard.get("shard_index") != index or shard.get("shard_count") != args.shards:
            raise ValueError(f"invalid shard metadata: {path}")
        paths = [entry["path"] for entry in shard["entries"]]
        counts.append(len(paths))
        seen.extend(paths)
    union = set(seen)
    result = {
        "source_count": len(expected),
        "shard_counts": counts,
        "union_count": len(union),
        "duplicate_count": len(seen) - len(union),
        "missing_count": len(expected - union),
        "extra_count": len(union - expected),
        "valid": len(seen) == len(union) and union == expected,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if result["valid"] else 1)


if __name__ == "__main__":
    main()
