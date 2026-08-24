#!/usr/bin/env python3
"""Build a deterministic, checksummed manifest from Dexonomy initializations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Iterator


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_initializations(root: Path) -> Iterator[Path]:
    """Yield regular .npy files in a stable directory and filename order."""
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for filename in sorted(filenames):
            if not filename.endswith(".npy"):
                continue
            path = Path(directory) / filename
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"manifest source must be a regular file: {path}")
            yield path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    source_root = args.source_root.resolve()
    output = args.output.resolve()
    if not source_root.is_dir():
        parser.error(f"source root is not a directory: {source_root}")
    if output.exists():
        parser.error(f"refusing to overwrite existing manifest: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: Path | None = None
    count = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write('{"schema_version":1,"source_root":')
            stream.write(json.dumps(str(source_root)))
            stream.write(',"entries":[')
            for path in iter_initializations(source_root):
                if count:
                    stream.write(",")
                relative = path.relative_to(source_root).as_posix()
                stream.write(
                    json.dumps(
                        {"path": relative, "sha256": sha256(path)},
                        separators=(",", ":"),
                        sort_keys=True,
                    )
                )
                count += 1
            stream.write(f'],"input_count":{count}}}\n')
            stream.flush()
            os.fsync(stream.fileno())
        if count == 0:
            raise ValueError(f"no .npy initializations found below {source_root}")
        os.replace(temporary_path, output)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    print(
        json.dumps(
            {"source_root": str(source_root), "manifest": str(output), "input_count": count},
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
