#!/usr/bin/env python3
"""Summarize epoch checkpoints of every family in a production campaign.

    python tools/production/campaign_status.py output/production/sharpa_dgn_full_e10_catalog_v3_onegpu --target 5

Only ``epochs/epoch_XX/checkpoint.json`` files are read (a few hundred small
files), never the data trees.  Exit status 1 when some family is below target.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def family_status(root: Path) -> tuple[int, str, dict]:
    """Return (consecutive completed epochs, state of the next epoch, its counts)."""
    completed = 0
    last_counts: dict = {}
    for epoch in range(10):
        path = root / "epochs" / f"epoch_{epoch:02d}" / "checkpoint.json"
        if not path.is_file():
            return completed, "-", last_counts
        try:
            checkpoint = json.loads(path.read_text())
        except (OSError, ValueError):
            return completed, "unreadable", last_counts
        status = checkpoint.get("status", "?")
        if status != "completed":
            return completed, status, last_counts
        completed += 1
        last_counts = checkpoint.get("counts") or {}
    return completed, "-", last_counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign", type=Path, help="campaign root containing families/")
    parser.add_argument("--target", type=int, default=5, help="epochs each family needs")
    args = parser.parse_args(argv)
    families = sorted(path for path in (args.campaign / "families").iterdir() if path.is_dir())
    behind = []
    print(f"{'family':32} {'done':>4}  {'next':10} {'catalog total':>13}")
    for root in families:
        done, state, counts = family_status(root)
        total = counts.get("published_templates_total", "")
        flag = "" if done >= args.target else "  <- below target"
        print(f"{root.name:32} {done:>4}  {state:10} {total:>13}{flag}")
        if done < args.target:
            behind.append(root.name)
    print(f"\n{len(families) - len(behind)}/{len(families)} families have >= {args.target} epochs")
    if behind:
        print("below target: " + ", ".join(behind))
    return 1 if behind else 0


if __name__ == "__main__":
    sys.exit(main())
