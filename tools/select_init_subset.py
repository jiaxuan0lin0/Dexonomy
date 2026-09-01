#!/usr/bin/env python3
"""Create an isolated, deterministic hard-linked initialization subset."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--dest-root", type=Path, required=True)
    parser.add_argument("--per-template", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.per_template < 1:
        raise ValueError("--per-template must be positive")
    source_root = args.source_root.resolve()
    dest_root = args.dest_root.resolve()
    if source_root == dest_root or source_root in dest_root.parents:
        raise ValueError("destination must not be the source or a child of it")

    template_dirs = sorted(path for path in source_root.iterdir() if path.is_dir())
    if not template_dirs:
        raise ValueError(f"no template directories under {source_root}")

    selected = 0
    for template_dir in template_dirs:
        paths = sorted(template_dir.rglob("*.npy"))[: args.per_template]
        if len(paths) != args.per_template:
            raise ValueError(
                f"{template_dir.name}: requested {args.per_template}, found {len(paths)}"
            )
        for source_path in paths:
            relative_path = source_path.relative_to(source_root)
            dest_path = dest_root / relative_path
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            if dest_path.exists():
                if not args.resume or not os.path.samefile(source_path, dest_path):
                    raise FileExistsError(dest_path)
            else:
                os.link(source_path, dest_path)
            selected += 1

    print(
        {
            "source_root": str(source_root),
            "dest_root": str(dest_root),
            "template_count": len(template_dirs),
            "per_template": args.per_template,
            "selected_count": selected,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
