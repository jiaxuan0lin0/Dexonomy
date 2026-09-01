#!/usr/bin/env python3
"""Run the exact unrolled CUDA-Graph gate across all real Sharpa NC/B shapes."""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--batch-sizes",
        default="1,2,8,31,32",
        help="Comma-separated fixed graph batches; 31 is the worst-case tail for B32",
    )
    parser.add_argument("--timing-repeats", type=int, default=20)
    return parser.parse_args()


def main():
    args = parse_args()
    batch_sizes = tuple(
        dict.fromkeys(int(value) for value in args.batch_sizes.split(","))
    )
    if not batch_sizes or min(batch_sizes) < 1:
        raise SystemExit("batch sizes must be positive")
    counts = set()
    for path in glob.glob(str(args.input_root.resolve() / "**" / "*.npy"), recursive=True):
        data = np.load(path, allow_pickle=True).item()
        counts.add(len(data["hand_cbody"]))
    counts = tuple(sorted(counts))
    if not counts:
        raise SystemExit("No real inputs found")

    diagnostic = Path(__file__).with_name("diagnose_qp_batch_residual.py")
    results = []
    failures = []
    for count in counts:
        for batch_size in batch_sizes:
            command = [
                sys.executable,
                str(diagnostic),
                str(args.input_root),
                "--device",
                args.device,
                "--contact-count",
                str(count),
                "--batch-size",
                str(batch_size),
                "--timing-repeats",
                str(args.timing_repeats),
            ]
            completed = subprocess.run(
                command, capture_output=True, text=True, check=False
            )
            try:
                report = json.loads(completed.stdout)
            except json.JSONDecodeError:
                report = {
                    "contact_count": count,
                    "batch_size": batch_size,
                    "parse_error": True,
                    "stdout": completed.stdout,
                }
            exact = bool(
                report.get("exact_candidates", {}).get(
                    "unrolled_cuda_graph", False
                )
            )
            item = {
                "contact_count": count,
                "batch_size": batch_size,
                "returncode": completed.returncode,
                "unrolled_cuda_graph_bitwise": exact,
                "first_fully_batched_divergence": report.get(
                    "first_fully_batched_divergence"
                ),
                "unrolled_graph_timing": report.get("timing", {}).get(
                    "unrolled_cuda_graph"
                ),
                "unrolled_eager_timing": report.get("timing", {}).get(
                    "unrolled_eager"
                ),
            }
            results.append(item)
            if completed.returncode != 0 or not exact:
                failures.append(
                    {
                        **item,
                        "stderr": completed.stderr,
                        "full_report": report,
                    }
                )
            print(
                f"NC={count:02d} B={batch_size:02d} "
                f"exact={exact} returncode={completed.returncode}",
                file=sys.stderr,
                flush=True,
            )

    speedups = []
    for item in results:
        timing = item["unrolled_graph_timing"]
        if timing is not None:
            speedups.append(timing["speedup_vs_exact_unrolled_eager"])
    output = {
        "device": args.device,
        "contact_counts": counts,
        "missing_contact_counts_2_to_16": tuple(
            count for count in range(2, 17) if count not in counts
        ),
        "batch_sizes": batch_sizes,
        "tail_policy": (
            "B31 validates the largest non-full tail for a fixed B32 owner; "
            "B1/B2/B8 cover smaller tails"
        ),
        "cases": len(results),
        "all_unrolled_cuda_graph_bitwise": not failures,
        "failure_count": len(failures),
        "min_graph_speedup_vs_unrolled_eager": min(speedups) if speedups else None,
        "max_graph_speedup_vs_unrolled_eager": max(speedups) if speedups else None,
        "results": results,
        "failures": failures,
    }
    print(json.dumps(output, indent=2, sort_keys=True))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
