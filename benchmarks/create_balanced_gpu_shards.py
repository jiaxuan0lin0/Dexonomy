#!/usr/bin/env python3
"""Create four cache-key-sticky LPT shards for H200 mesh-query runs."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from dexonomy.util.file_util import load_scene_cfg


def require_compute_node() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("ERROR: shard creation must run inside Slurm")
    if os.uname().nodename.split(".")[0] != "crane7":
        raise SystemExit("ERROR: H200 shard creation must run on crane7")


def canonical(value: Any) -> list[Any]:
    return np.asarray(value).reshape(-1).tolist()


def input_cache_key(source: Path) -> tuple[str, tuple[Any, ...], tuple[Any, ...]]:
    data = np.load(source, allow_pickle=True).item()
    if data.get("scene_cfg") is not None:
        scene = data["scene_cfg"]["scene"]
    else:
        scene = load_scene_cfg(data["scene_path"])["scene"]
    if len(scene) != 1:
        raise ValueError(f"expected one scene object: {source}")
    config = next(iter(scene.values()))
    return (
        os.path.abspath(config["file_path"]),
        tuple(canonical(config["scale"])),
        tuple(canonical(config["pose"])),
    )


def key_record(key: tuple[str, tuple[Any, ...], tuple[Any, ...]]) -> dict[str, Any]:
    return {"mesh_path": key[0], "scale": list(key[1]), "pose": list(key[2])}


def lpt_assign(
    groups: dict[tuple, list[dict[str, Any]]],
    shard_count: int,
    path_costs: dict[str, float],
    fallback_seconds: float,
) -> tuple[list[list[tuple]], list[float]]:
    costs = {
        key: sum(path_costs.get(entry["path"], fallback_seconds) for entry in entries)
        for key, entries in groups.items()
    }
    shard_groups: list[list[tuple]] = [[] for _ in range(shard_count)]
    shard_costs = [0.0] * shard_count
    for key in sorted(groups, key=lambda item: (-costs[item], item)):
        shard = min(range(shard_count), key=lambda index: (shard_costs[index], index))
        shard_groups[shard].append(key)
        shard_costs[shard] += costs[key]
    return shard_groups, shard_costs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--fallback-seconds-per-input", type=float, default=0.2045)
    parser.add_argument("--history-json", type=Path)
    parser.add_argument("--shards", type=int, default=4, choices=[4])
    args = parser.parse_args()
    require_compute_node()

    manifest = json.loads(args.manifest.read_text())
    entries = manifest["entries"]
    paths = [entry["path"] for entry in entries]
    if len(paths) != len(set(paths)):
        raise ValueError("source manifest contains duplicate input paths")

    path_costs: dict[str, float] = {}
    if args.history_json:
        history = json.loads(args.history_json.read_text())
        path_costs = {str(key): float(value) for key, value in history.items()}

    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        source = args.source_root / entry["path"]
        if not source.is_file():
            raise FileNotFoundError(source)
        groups[input_cache_key(source)].append(entry)

    shard_groups, shard_costs = lpt_assign(
        groups, args.shards, path_costs, args.fallback_seconds_per_input
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shard_path_sets = []
    shard_summaries = []
    for shard, keys in enumerate(shard_groups):
        shard_entries = []
        group_records = []
        for key in keys:
            grouped_entries = sorted(groups[key], key=lambda entry: entry["path"])
            shard_entries.extend(grouped_entries)
            group_records.append(
                {
                    "cache_key": key_record(key),
                    "input_count": len(grouped_entries),
                    "estimated_cost_seconds": sum(
                        path_costs.get(entry["path"], args.fallback_seconds_per_input)
                        for entry in grouped_entries
                    ),
                }
            )
        shard_paths = {entry["path"] for entry in shard_entries}
        shard_path_sets.append(shard_paths)
        payload = {
            "schema_version": 1,
            "source_manifest": args.manifest.as_posix(),
            "shard_strategy": "cache_key_grouped_lpt",
            "shard_index": shard,
            "shard_count": args.shards,
            "selected_files": len(shard_entries),
            "cache_group_count": len(keys),
            "estimated_cost_seconds": shard_costs[shard],
            "fallback_seconds_per_input": args.fallback_seconds_per_input,
            "history_cost_count": sum(entry["path"] in path_costs for entry in shard_entries),
            "groups": group_records,
            "entries": shard_entries,
        }
        output = args.output_dir / f"gpu_{shard}.json"
        output.write_text(json.dumps(payload, indent=2) + "\n")
        shard_summaries.append(
            {
                "shard": shard,
                "manifest": output.as_posix(),
                "input_count": len(shard_entries),
                "cache_group_count": len(keys),
                "estimated_cost_seconds": shard_costs[shard],
            }
        )

    union = set().union(*shard_path_sets)
    overlap_count = sum(len(left & right) for index, left in enumerate(shard_path_sets) for right in shard_path_sets[index + 1 :])
    source_paths = set(paths)
    if overlap_count or union != source_paths:
        raise ValueError(
            f"invalid shards: overlap={overlap_count}, missing={len(source_paths - union)}, "
            f"extra={len(union - source_paths)}"
        )
    min_cost, max_cost = min(shard_costs), max(shard_costs)
    summary = {
        "schema_version": 1,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "source_manifest": args.manifest.as_posix(),
        "input_count": len(entries),
        "unique_input_count": len(source_paths),
        "cache_group_count": len(groups),
        "shard_count": args.shards,
        "shard_intersection_count": overlap_count,
        "shard_union_count": len(union),
        "missing_input_count": len(source_paths - union),
        "extra_input_count": len(union - source_paths),
        "estimated_cost_min_seconds": min_cost,
        "estimated_cost_max_seconds": max_cost,
        "estimated_cost_spread_seconds": max_cost - min_cost,
        "estimated_cost_spread_percent_of_mean": 100
        * (max_cost - min_cost)
        / (sum(shard_costs) / len(shard_costs)),
        "cost_source": (
            "per-input history with fallback"
            if path_costs
            else "fallback group input count times global average"
        ),
        "shards": shard_summaries,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
