#!/usr/bin/env python3
"""Aggregate process-local ADMM mesh-query counters into one small report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics_dir", type=Path)
    parser.add_argument("--elapsed-seconds", required=True, type=float)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    workers = [json.loads(path.read_text()) for path in args.metrics_dir.glob("*.json")]
    if not workers:
        raise SystemExit(f"ERROR: no worker metrics under {args.metrics_dir}")
    backends = {worker["backend"] for worker in workers}
    if len(backends) != 1:
        raise ValueError(f"mixed backends in worker metrics: {backends}")

    counts: dict[str, int] = {}
    timings: dict[str, float] = {}
    dtypes: dict[str, list[dict]] = {}
    for worker in workers:
        for key, value in worker["counts"].items():
            counts[key] = counts.get(key, 0) + value
        for key, value in worker["timings_seconds"].items():
            timings[key] = timings.get(key, 0.0) + value
        for key, descriptions in worker["dtypes"].items():
            combined = dtypes.setdefault(key, [])
            for description in descriptions:
                if description not in combined:
                    combined.append(description)

    cache_requests = counts.get("cache_hit", 0) + counts.get("cache_miss", 0)
    grasp_count = counts.get("grasp_count", 0)
    query_count = counts.get("query_count", 0)
    report = {
        "schema_version": 1,
        "backend": next(iter(backends)),
        "worker_count": len(workers),
        "elapsed_seconds": args.elapsed_seconds,
        "counts": counts,
        "timings_seconds_sum_across_workers": timings,
        "query_per_grasp": query_count / grasp_count if grasp_count else 0.0,
        "cache_hit_rate": (
            counts.get("cache_hit", 0) / cache_requests if cache_requests else 0.0
        ),
        "cache_entries": sum(worker["cache_entries"] for worker in workers),
        "cache_tensor_bytes": sum(
            worker["cache_tensor_bytes"] for worker in workers
        ),
        "torch_cuda_memory_allocated_sum": sum(
            worker["torch_cuda_memory_allocated"] for worker in workers
        ),
        "torch_cuda_memory_reserved_sum": sum(
            worker["torch_cuda_memory_reserved"] for worker in workers
        ),
        "torch_cuda_max_memory_allocated_sum": sum(
            worker["torch_cuda_max_memory_allocated"] for worker in workers
        ),
        "dtypes": dtypes,
        "timing_note": (
            "mesh_query_host_seconds and refine_host_seconds measure host dispatch; "
            "GPU work is asynchronous and is reflected in end-to-end elapsed time"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
