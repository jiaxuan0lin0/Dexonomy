#!/usr/bin/env python3
"""Read-only integrity check for shard or merged Dexonomy outputs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--shard-root", required=True, type=Path)
    args = parser.parse_args()
    expected = {entry["path"] for entry in json.loads(args.manifest.read_text())["entries"]}
    roots = sorted(path for path in args.shard_root.glob("gpu_*") if path.is_dir())
    if not roots and (args.shard_root / "init_data").is_dir():
        roots = [args.shard_root]
    categories = {}
    valid = bool(roots)
    for category in ("init_data", "grasp_data", "succ_grasp"):
        found: dict[str, list[Path]] = defaultdict(list)
        for root in roots:
            base = root / category
            if base.is_dir():
                for path in base.rglob("*.npy"):
                    found[path.relative_to(base).as_posix()].append(path)
        duplicates = sum(len(paths) - 1 for paths in found.values())
        corrupt = sum(any(path.stat().st_size == 0 for path in paths) for paths in found.values())
        item = {"count": len(found), "duplicate_count": duplicates, "empty_file_count": corrupt}
        if category == "init_data":
            item.update(missing_count=len(expected - set(found)), extra_count=len(set(found) - expected))
            valid &= not duplicates and not corrupt and set(found) == expected
        else:
            valid &= not duplicates and not corrupt
        categories[category] = item
    result = {"shard_count": len(roots), "expected_inputs": len(expected),
              "categories": categories, "valid": bool(valid)}
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if result["valid"] else 1)


if __name__ == "__main__":
    main()
