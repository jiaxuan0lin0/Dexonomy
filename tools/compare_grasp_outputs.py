#!/usr/bin/env python3
"""Compare two grasp-output trees without relying on file byte equality.

The grasp files are NumPy pickles containing nested dictionaries, arrays and
metadata.  Re-serializing an equivalent dictionary need not produce identical
bytes, so this tool compares relative path sets and every stored value.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument(
        "--path-policy",
        choices=("equal", "candidate-superset"),
        default="equal",
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--max-examples", type=int, default=100)
    return parser.parse_args()


def relative_files(root: Path) -> dict[str, Path]:
    return {
        str(path.relative_to(root)): path
        for path in sorted(root.rglob("*.npy"))
        if path.is_file()
    }


class Comparison:
    def __init__(self, atol: float, rtol: float, max_examples: int):
        self.atol = atol
        self.rtol = rtol
        self.max_examples = max_examples
        self.numeric_values = 0
        self.metadata_values = 0
        self.max_abs_error = 0.0
        self.max_rel_error = 0.0
        self.mismatches: list[str] = []

    def mismatch(self, message: str) -> None:
        if len(self.mismatches) < self.max_examples:
            self.mismatches.append(message)

    def compare(self, baseline: Any, candidate: Any, where: str) -> None:
        if isinstance(baseline, dict):
            if not isinstance(candidate, dict):
                self.mismatch(f"{where}: candidate is not a dict")
                return
            baseline_keys = set(baseline)
            candidate_keys = set(candidate)
            if baseline_keys != candidate_keys:
                self.mismatch(
                    f"{where}: key mismatch baseline_only="
                    f"{sorted(baseline_keys - candidate_keys)} candidate_only="
                    f"{sorted(candidate_keys - baseline_keys)}"
                )
            for key in sorted(baseline_keys & candidate_keys, key=str):
                self.compare(baseline[key], candidate[key], f"{where}.{key}")
            return

        if isinstance(baseline, (list, tuple)):
            if not isinstance(candidate, type(baseline)):
                self.mismatch(
                    f"{where}: sequence type {type(baseline).__name__} != "
                    f"{type(candidate).__name__}"
                )
                return
            if len(baseline) != len(candidate):
                self.mismatch(f"{where}: sequence length {len(baseline)} != {len(candidate)}")
                return
            for index, (left, right) in enumerate(zip(baseline, candidate)):
                self.compare(left, right, f"{where}[{index}]")
            return

        if isinstance(baseline, np.ndarray):
            if not isinstance(candidate, np.ndarray):
                self.mismatch(f"{where}: candidate is not an ndarray")
                return
            if baseline.shape != candidate.shape:
                self.mismatch(f"{where}: shape {baseline.shape} != {candidate.shape}")
                return
            if baseline.dtype != candidate.dtype:
                self.mismatch(f"{where}: dtype {baseline.dtype} != {candidate.dtype}")
                return
            if baseline.dtype.kind in "biufc":
                self._compare_numeric(baseline, candidate, where)
            else:
                self.metadata_values += int(baseline.size)
                if not np.array_equal(baseline, candidate):
                    self.mismatch(f"{where}: nonnumeric array differs")
            return

        if isinstance(baseline, np.generic):
            if isinstance(baseline, (np.number, np.bool_)):
                self._compare_numeric(np.asarray(baseline), np.asarray(candidate), where)
            elif baseline != candidate:
                self.mismatch(f"{where}: {baseline!r} != {candidate!r}")
            else:
                self.metadata_values += 1
            return

        self.metadata_values += 1
        if type(baseline) is not type(candidate) or baseline != candidate:
            self.mismatch(f"{where}: {baseline!r} != {candidate!r}")

    def _compare_numeric(
        self, baseline: np.ndarray, candidate: np.ndarray, where: str
    ) -> None:
        try:
            candidate = np.asarray(candidate, dtype=baseline.dtype)
        except (TypeError, ValueError):
            self.mismatch(f"{where}: candidate is not numeric-compatible")
            return
        if baseline.shape != candidate.shape:
            self.mismatch(f"{where}: numeric shape mismatch")
            return
        self.numeric_values += int(baseline.size)
        if baseline.size:
            difference = np.abs(candidate - baseline)
            finite = np.isfinite(difference)
            if np.any(finite):
                self.max_abs_error = max(
                    self.max_abs_error, float(np.max(difference[finite]))
                )
                denominator = np.maximum(np.abs(baseline), np.finfo(np.float64).tiny)
                relative = difference / denominator
                finite_relative = np.isfinite(relative)
                if np.any(finite_relative):
                    self.max_rel_error = max(
                        self.max_rel_error, float(np.max(relative[finite_relative]))
                    )
        if not np.allclose(
            baseline, candidate, atol=self.atol, rtol=self.rtol, equal_nan=True
        ):
            local_max = float(np.nanmax(np.abs(candidate - baseline)))
            self.mismatch(f"{where}: numeric max_abs_error={local_max:.9g}")


def main() -> int:
    args = parse_args()
    baseline_files = relative_files(args.baseline)
    candidate_files = relative_files(args.candidate)
    baseline_paths = set(baseline_files)
    candidate_paths = set(candidate_files)
    missing = sorted(baseline_paths - candidate_paths)
    extra = sorted(candidate_paths - baseline_paths)

    path_ok = not missing and (
        not extra or args.path_policy == "candidate-superset"
    )
    comparison = Comparison(args.atol, args.rtol, args.max_examples)
    for relative_path in sorted(baseline_paths & candidate_paths):
        baseline = np.load(baseline_files[relative_path], allow_pickle=True).item()
        candidate = np.load(candidate_files[relative_path], allow_pickle=True).item()
        comparison.compare(baseline, candidate, relative_path)

    report = {
        "schema_version": 1,
        "baseline": str(args.baseline.resolve()),
        "candidate": str(args.candidate.resolve()),
        "path_policy": args.path_policy,
        "atol": args.atol,
        "rtol": args.rtol,
        "baseline_file_count": len(baseline_files),
        "candidate_file_count": len(candidate_files),
        "missing_file_count": len(missing),
        "extra_file_count": len(extra),
        "missing_file_examples": missing[: args.max_examples],
        "extra_file_examples": extra[: args.max_examples],
        "numeric_value_count": comparison.numeric_values,
        "metadata_value_count": comparison.metadata_values,
        "max_abs_error": comparison.max_abs_error,
        "max_rel_error": comparison.max_rel_error,
        "value_mismatch_count_capped": len(comparison.mismatches),
        "value_mismatch_examples": comparison.mismatches,
        "passed": path_ok and not comparison.mismatches,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    print(rendered, end="")
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
