#!/usr/bin/env python3
"""Build a compact CSV from ignored H200 baseline telemetry artifacts."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


def parse_key_values(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    return values


def parse_time(path: Path) -> dict[str, str]:
    wanted = {
        "Percent of CPU this job got": "cpu_percent_job",
        "Maximum resident set size (kbytes)": "max_rss_kib",
        "Voluntary context switches": "voluntary_context_switches",
        "Involuntary context switches": "involuntary_context_switches",
        "File system inputs": "filesystem_inputs",
        "File system outputs": "filesystem_outputs",
    }
    result: dict[str, str] = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        for source, target in wanted.items():
            prefix = f"{source}: "
            if line.startswith(prefix):
                result[target] = line.removeprefix(prefix).removesuffix("%")
    return result


def parse_mpstat(path: Path) -> dict[str, str]:
    aggregate_busy: list[float] = []
    aggregate_iowait: list[float] = []
    per_core_busy: dict[int, list[float]] = {}
    row = re.compile(
        r"^\S+\s+(all|\d+)\s+"
        r"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+"
        r"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+"
        r"([\d.]+)\s+([\d.]+)$"
    )
    for line in path.read_text().splitlines():
        match = row.match(line)
        if not match:
            continue
        cpu = match.group(1)
        iowait = float(match.group(5))
        busy = 100.0 - float(match.group(11))
        if cpu == "all":
            aggregate_busy.append(busy)
            aggregate_iowait.append(iowait)
        else:
            per_core_busy.setdefault(int(cpu), []).append(busy)

    core_means = [sum(samples) / len(samples) for samples in per_core_busy.values()]
    return {
        "cpu_busy_percent_mean": f"{sum(aggregate_busy) / len(aggregate_busy):.3f}",
        "cpu_iowait_percent_mean": f"{sum(aggregate_iowait) / len(aggregate_iowait):.3f}",
        "busiest_core_percent_mean": f"{max(core_means):.3f}",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rows = []
    for summary_path in sorted(args.artifact_root.glob("*/summary.txt")):
        run_dir = summary_path.parent
        row = {"experiment": run_dir.name}
        row.update(parse_key_values(summary_path))
        row.update(parse_time(run_dir / "time.txt"))
        row.update(parse_mpstat(run_dir / "mpstat.txt"))
        if int(row["process_per_gpu"]):
            row["peak_gpu_mib_per_process"] = (
                f"{float(row['gpu_fb_mib_max']) / int(row['process_per_gpu']):.3f}"
            )
        rows.append(row)

    fields = [
        "experiment",
        "status",
        "process_per_gpu",
        "input_count",
        "success_count",
        "elapsed_seconds",
        "initialization_per_second",
        "successful_grasp_per_second",
        "cpu_percent_job",
        "cpu_busy_percent_mean",
        "busiest_core_percent_mean",
        "cpu_iowait_percent_mean",
        "voluntary_context_switches",
        "involuntary_context_switches",
        "max_rss_kib",
        "filesystem_inputs",
        "filesystem_outputs",
        "gpu_power_w_mean",
        "gpu_sm_percent_mean",
        "gpu_sm_percent_max",
        "gpu_fb_mib_mean",
        "gpu_fb_mib_max",
        "peak_gpu_mib_per_process",
    ]
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        stream = args.output.open("w", newline="")
    else:
        import sys

        stream = sys.stdout
    try:
        writer = csv.DictWriter(
            stream,
            fieldnames=fields,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if args.output:
            stream.close()


if __name__ == "__main__":
    main()
