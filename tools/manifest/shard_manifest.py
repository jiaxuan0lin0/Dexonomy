#!/usr/bin/env python3
"""Deterministically split a Dexonomy input manifest across GPU shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from dexonomy.util.file_util import load_scene_cfg


def sample_id(entry: dict) -> str:
    value = entry["path"] + "\0" + entry.get("sha256", "")
    return hashlib.sha256(value.encode()).hexdigest()


def load_entries(path: Path) -> list[dict]:
    payload = json.loads(path.read_text())
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("manifest must contain a non-empty entries list")
    paths = [entry.get("path") for entry in entries]
    if any(not isinstance(path, str) or not path for path in paths):
        raise ValueError("every manifest entry needs a non-empty path")
    if len(paths) != len(set(paths)):
        raise ValueError("manifest contains duplicate paths")
    return entries


def canonical(value) -> tuple:
    return tuple(np.asarray(value).reshape(-1).tolist())


def mesh_key(source: Path) -> tuple:
    data = np.load(source, allow_pickle=True).item()
    scene = data["scene_cfg"]["scene"] if data.get("scene_cfg") is not None \
        else load_scene_cfg(data["scene_path"])["scene"]
    if len(scene) != 1:
        raise ValueError(f"expected one scene object: {source}")
    config = next(iter(scene.values()))
    return (os.path.abspath(config["file_path"]), canonical(config["scale"]),
            canonical(config["pose"]))


def assign(entries: list[dict], source_root: Path, shards: int = 4) -> list[list[dict]]:
    """Keep mesh-cache groups whole and balance groups with deterministic LPT."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for entry in entries:
        source = source_root / entry["path"]
        if not source.is_file():
            raise FileNotFoundError(source)
        groups[mesh_key(source)].append(dict(entry, sample_id=sample_id(entry)))
    output = [[] for _ in range(shards)]
    loads = [0] * shards
    for key in sorted(groups, key=lambda value: (-len(groups[value]), repr(value))):
        index = min(range(shards), key=lambda shard: (loads[shard], shard))
        selected = sorted(groups[key], key=lambda entry: (entry["sample_id"], entry["path"]))
        output[index].extend(selected)
        loads[index] += len(selected)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.shards < 1:
        parser.error("--shards must be at least 1")

    entries = load_entries(args.manifest)
    shards = assign(entries, args.source_root.resolve(), args.shards)
    union = {entry["path"] for shard in shards for entry in shard}
    summary = {
        "schema_version": 1,
        "source_manifest": str(args.manifest.resolve()),
        "input_count": len(entries),
        "shard_count": args.shards,
        "strategy": "mesh_key_grouped_lpt",
        "shard_counts": [len(shard) for shard in shards],
        "union_count": len(union),
        "overlap_count": sum(len(shard) for shard in shards) - len(union),
        "valid": len(union) == len(entries),
        "dry_run": args.dry_run,
    }
    if not args.dry_run:
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise SystemExit(f"refusing to overwrite non-empty {args.output_dir}")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for index, selected in enumerate(shards):
            payload = {
                "schema_version": 1,
                "source_manifest": str(args.manifest.resolve()),
                "shard_index": index,
                "shard_count": args.shards,
                "selected_files": len(selected),
                "entries": selected,
            }
            (args.output_dir / f"gpu_{index}.json").write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n"
            )
        (args.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
    print(json.dumps(summary, indent=2, sort_keys=True))
    raise SystemExit(0 if summary["valid"] else 1)


if __name__ == "__main__":
    main()
