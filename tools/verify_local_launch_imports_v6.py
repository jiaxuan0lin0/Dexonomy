#!/usr/bin/env python3
"""Prove every launch/runner import resolves inside the verified local bundle."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
from pathlib import Path
import sys
from typing import Sequence


MODULES = (
    "tools.run_template_parallel_queue",
    "tools.run_template_parallel_queue_v6_attested",
    "tools.run_epoch_pipeline",
    "tools.run_epoch_pipeline_family_dispatch",
    "tools.run_epoch_pipeline_family_dispatch_v5",
    "tools.run_epoch_pipeline_family_dispatch_v6_attested",
    "tools.run_epoch_pipeline_family_shard_v5",
    "tools.run_epoch_pipeline_family_shard_v6_local",
    "tools.verify_node_local_stage_v6",
)
LOGICAL_REPO = Path(".")


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def verify(local_code_root: Path, data_repo: Path) -> None:
    root_input = local_code_root.expanduser()
    if root_input.is_symlink() or not root_input.is_dir():
        raise RuntimeError("local code root is absent or unsafe")
    root = root_input.resolve()
    repo_input = data_repo.expanduser()
    if repo_input != LOGICAL_REPO:
        raise RuntimeError(
            f"logical NFS data root differs: {repo_input} != {LOGICAL_REPO}"
        )
    repo = LOGICAL_REPO
    if not str(root).startswith("/tmp/") or root == repo:
        raise RuntimeError("local code and NFS data roots are not separated")

    resolved_entries: list[Path] = []
    for raw in sys.path:
        lexical = Path(os.path.abspath(os.path.expanduser(raw or ".")))
        # Reject/locate a logical NFS entry without realpath/stat.  All launch
        # archive paths are independently proven symlink-free before this
        # verifier runs, so non-NFS entries can still be resolved strictly.
        candidate = lexical if _within(lexical, repo) else lexical.resolve()
        resolved_entries.append(candidate)
    try:
        local_index = resolved_entries.index(root)
    except ValueError as exc:
        raise RuntimeError("local code root is absent from sys.path") from exc
    nfs_indices = [
        index
        for index, candidate in enumerate(resolved_entries)
        if _within(candidate, repo)
    ]
    if nfs_indices and min(nfs_indices) < local_index:
        raise RuntimeError("NFS repository precedes local code root on sys.path")

    for name in MODULES:
        module = importlib.import_module(name)
        raw_file = getattr(module, "__file__", None)
        if not raw_file:
            raise RuntimeError(f"launch module lacks __file__: {name}")
        origin = Path(raw_file).resolve()
        if not _within(origin, root):
            raise RuntimeError(f"launch module resolved outside local bundle: {name}={origin}")

    spec = importlib.util.find_spec("dexonomy.main")
    if spec is None or spec.origin is None:
        raise RuntimeError("dexonomy.main has no import origin")
    dexonomy_origin = Path(spec.origin).resolve()
    expected_snapshot = (
        root
        / "output/production/source_snapshots/"
        "dexonomy-v5-sharpa-218c129e486d6e08314dcb3c869ffb86bb40f20594d312d039f943c2cf8bcc2b"
    )
    if not _within(dexonomy_origin, expected_snapshot):
        raise RuntimeError(
            f"dexonomy.main resolved outside local source snapshot: {dexonomy_origin}"
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--local-code-root", type=Path, required=True)
    parser.add_argument("--data-repo", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        verify(args.local_code_root, args.data_repo)
        print("v6 local launch import provenance passed", flush=True)
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
