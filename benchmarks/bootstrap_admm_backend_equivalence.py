#!/usr/bin/env python3
"""Paired, manifest-level bootstrap for ADMM backend equivalence metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from compare_admm_mesh_backends import output_metrics
from stage_fixed_manifest import balanced_prefix


PERCENTILES = (50, 95, 99)


def interval(values: np.ndarray) -> dict[str, float]:
    low, high = np.percentile(values, (2.5, 97.5))
    return {
        "lower": float(low),
        "upper": float(high),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--baseline-root", required=True, type=Path)
    parser.add_argument("--candidate-root", required=True, type=Path)
    parser.add_argument("--baseline-eval-root", required=True, type=Path)
    parser.add_argument("--candidate-eval-root", required=True, type=Path)
    parser.add_argument("--iterations", default=10_000, type=int)
    parser.add_argument("--seed", default=20260822, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    entries = balanced_prefix(manifest["entries"], None)
    expected = [Path(entry["path"]) for entry in entries]
    count = len(expected)

    baseline_success = np.asarray(
        [(args.baseline_root / path).is_file() for path in expected], dtype=bool
    )
    candidate_success = np.asarray(
        [(args.candidate_root / path).is_file() for path in expected], dtype=bool
    )
    baseline_eval = np.asarray(
        [(args.baseline_eval_root / path).is_file() for path in expected], dtype=bool
    )
    candidate_eval = np.asarray(
        [(args.candidate_eval_root / path).is_file() for path in expected], dtype=bool
    )

    common_indices = np.flatnonzero(baseline_success & candidate_success)
    common_map = np.full(count, -1, dtype=np.int64)
    common_map[common_indices] = np.arange(len(common_indices))
    baseline_contacts: list[np.ndarray] = []
    candidate_contacts: list[np.ndarray] = []
    baseline_qp = np.empty(len(common_indices), dtype=np.float64)
    candidate_qp = np.empty(len(common_indices), dtype=np.float64)
    for compact_index, input_index in enumerate(common_indices):
        relative = expected[input_index]
        baseline = np.load(args.baseline_root / relative, allow_pickle=True).item()
        candidate = np.load(args.candidate_root / relative, allow_pickle=True).item()
        baseline_metric = output_metrics(baseline)
        candidate_metric = output_metrics(candidate)
        baseline_contacts.append(np.abs(baseline_metric["contact_distance"]))
        candidate_contacts.append(np.abs(candidate_metric["contact_distance"]))
        baseline_qp[compact_index] = baseline_metric["qp_residual"]
        candidate_qp[compact_index] = candidate_metric["qp_residual"]

    observed: dict[str, float] = {
        "grasp_success_rate_difference_percentage_points": float(
            100 * (candidate_success.mean() - baseline_success.mean())
        ),
        "eval_success_rate_difference_percentage_points": float(
            100 * (candidate_eval.mean() - baseline_eval.mean())
        ),
    }
    baseline_contact_all = np.concatenate(baseline_contacts)
    candidate_contact_all = np.concatenate(candidate_contacts)
    for percentile in PERCENTILES:
        observed[f"contact_distance_p{percentile}_difference_m"] = float(
            np.percentile(candidate_contact_all, percentile)
            - np.percentile(baseline_contact_all, percentile)
        )
        observed[f"qp_residual_p{percentile}_difference"] = float(
            np.percentile(candidate_qp, percentile)
            - np.percentile(baseline_qp, percentile)
        )

    samples = {
        key: np.empty(args.iterations, dtype=np.float64) for key in observed
    }
    rng = np.random.default_rng(args.seed)
    for iteration in range(args.iterations):
        selected = rng.integers(0, count, size=count)
        samples["grasp_success_rate_difference_percentage_points"][iteration] = (
            100
            * (
                candidate_success[selected].mean()
                - baseline_success[selected].mean()
            )
        )
        samples["eval_success_rate_difference_percentage_points"][iteration] = (
            100
            * (candidate_eval[selected].mean() - baseline_eval[selected].mean())
        )
        selected_common = common_map[selected]
        selected_common = selected_common[selected_common >= 0]
        sampled_baseline_contact = np.concatenate(
            [baseline_contacts[index] for index in selected_common]
        )
        sampled_candidate_contact = np.concatenate(
            [candidate_contacts[index] for index in selected_common]
        )
        sampled_baseline_qp = baseline_qp[selected_common]
        sampled_candidate_qp = candidate_qp[selected_common]
        for percentile in PERCENTILES:
            samples[f"contact_distance_p{percentile}_difference_m"][iteration] = (
                np.percentile(sampled_candidate_contact, percentile)
                - np.percentile(sampled_baseline_contact, percentile)
            )
            samples[f"qp_residual_p{percentile}_difference"][iteration] = (
                np.percentile(sampled_candidate_qp, percentile)
                - np.percentile(sampled_baseline_qp, percentile)
            )

    report = {
        "schema_version": 1,
        "iterations": args.iterations,
        "seed": args.seed,
        "resampling_unit": "fixed-manifest input",
        "confidence_level": 0.95,
        "total_inputs": count,
        "common_success_inputs": int(len(common_indices)),
        "interpretation": (
            "Representative uncertainty for this fixed manifest, not run-to-run "
            "randomness and not a replacement for deterministic per-input checks."
        ),
        "metrics": {
            key: {
                "observed_difference": observed[key],
                "bootstrap_mean_difference": float(values.mean()),
                "confidence_interval_95": interval(values),
            }
            for key, values in samples.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
