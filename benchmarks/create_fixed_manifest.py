#!/usr/bin/env python3
"""Create deterministic, template-balanced manifests for H200 experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess


def require_slurm() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("ERROR: benchmark must run inside a Slurm allocation")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()


def balanced_sample(
    grouped: dict[str, list[Path]], count: int, seed: int
) -> list[Path]:
    templates = sorted(grouped)
    if not templates:
        raise ValueError("no templates found")
    if count < len(templates):
        raise ValueError(
            f"count {count} cannot cover all {len(templates)} templates"
        )

    quotient, remainder = divmod(count, len(templates))
    selected: list[Path] = []
    for index, template in enumerate(templates):
        candidates = sorted(grouped[template])
        rng = random.Random(f"{seed}:{template}")
        rng.shuffle(candidates)
        take = quotient + (1 if index < remainder else 0)
        if len(candidates) < take:
            raise ValueError(
                f"template {template} has {len(candidates)} inputs, needs {take}"
            )
        selected.extend(candidates[:take])
    return sorted(selected)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--count", required=True, type=int)
    parser.add_argument("--seed", default=12, type=int)
    args = parser.parse_args()

    require_slurm()
    root = args.init_root.resolve()
    paths = sorted(root.rglob("*.npy"))
    grouped: dict[str, list[Path]] = {}
    for path in paths:
        relative = path.relative_to(root)
        if len(relative.parts) < 2:
            raise ValueError(f"unexpected initialization path: {relative}")
        grouped.setdefault(relative.parts[0], []).append(path)

    selected = balanced_sample(grouped, args.count, args.seed)
    entries = [
        {
            "path": path.relative_to(root).as_posix(),
            "sha256": sha256(path),
        }
        for path in selected
    ]
    template_counts: dict[str, int] = {}
    for entry in entries:
        template = Path(entry["path"]).parts[0]
        template_counts[template] = template_counts.get(template, 0) + 1

    payload = {
        "schema_version": 1,
        "created_in_slurm_job": os.environ["SLURM_JOB_ID"],
        "git_commit": git_head(),
        "seed": args.seed,
        "source_root_hint": args.init_root.as_posix(),
        "total_source_files": len(paths),
        "selected_files": len(entries),
        "template_counts": template_counts,
        "entries": entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"wrote {args.output}: {len(entries)} files across "
        f"{len(template_counts)} templates"
    )


if __name__ == "__main__":
    main()
