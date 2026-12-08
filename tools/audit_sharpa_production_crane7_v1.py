#!/usr/bin/env python3
"""Read-only launch audit for crane7 families 26--32.

The frozen v5 campaign auditor intentionally treats 26--32 as unassigned.
This extension reuses that complete source/input/checkpoint audit for the
existing 0--25 campaign, while allowing the new crane7 roots to be created.
Their scientific and resume state is validated by the pinned v5 family
dispatcher under a per-family flock before every execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Sequence

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools import audit_sharpa_production_v5 as base


EXPECTED_BASE_AUDITOR_SHA256 = (
    "788ad35e60873e155f47a83b98846e5122924c46bc7ebcdd0ebf768a94f46e6c"
)
CRANE7_ORDINALS = tuple(range(26, 33))
EXPECTED_TEMPLATES = {
    26: ("27_Quadpod.npy", "b3963a5338bbcda4f792580347fcdaa33cc2840a9cf2f16ae04fc1ca9edea105"),
    27: ("28_Sphere_3_Finger.npy", "3bb32bc4aa8fc05697f6fe7ebef8f46c36294f82c67ed753e8e2a1cfd873b154"),
    28: ("29_Stick.npy", "47014c0747d17cdb6832a3d5a618b374b690e5048b43c409523fd9b8b39bfe4b"),
    29: ("30_Palmar.npy", "249fe52b837366a49a20fe0c5bf089eee1eb841d29f41db41433a2aa0d8be6e0"),
    30: ("31_Ring.npy", "46739c4dc8bca146384886825507c92394c360666829e211a189aa901da3287d"),
    31: ("32_Ventral.npy", "c381c31d054a70f0c67d1338e927735544a1c27a1aca7a15dec5efedafc3b7de"),
    32: ("33_Inferior_Pincer.npy", "f3056a11868f61a1b4d396853f683110939344bc9d8d65f5c37ecadef6218250"),
}


class Crane7AuditError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise Crane7AuditError(f"path is absent or unsafe: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _audit_static_inputs(snapshot_root: Path) -> dict[str, Any]:
    base_path = Path(base.__file__).resolve()
    actual = _sha256(base_path)
    if actual != EXPECTED_BASE_AUDITOR_SHA256:
        raise Crane7AuditError(
            f"base v5 auditor changed: {actual} != {EXPECTED_BASE_AUDITOR_SHA256}"
        )

    for relative, expected in base.PINNED_FILES.items():
        actual = _sha256(base.REPO / relative)
        if actual != expected:
            raise Crane7AuditError(
                f"pinned production source changed: {relative} {actual} != {expected}"
            )
    dexrun_digest = _sha256(base.DEXRUN_PATH)
    if dexrun_digest != base.EXPECTED_DEXRUN_SHA256:
        raise Crane7AuditError(
            f"pinned dexrun changed: {dexrun_digest} != {base.EXPECTED_DEXRUN_SHA256}"
        )

    snapshot_root = snapshot_root.resolve()
    base._audit_read_only_snapshot(snapshot_root)
    live_digest, live_count = base._runtime_aggregate(base.REPO)
    snapshot_digest, snapshot_count = base._runtime_aggregate(snapshot_root)
    live_sharpa = base._sharpa_closure_aggregate(
        base.REPO, exact_snapshot_layout=False
    )
    snapshot_sharpa = base._sharpa_closure_aggregate(
        snapshot_root, exact_snapshot_layout=True
    )
    template_digest, template_count = base._template_aggregate()
    if (live_digest, live_count) != (
        base.EXPECTED_RUNTIME_AGGREGATE,
        base.EXPECTED_RUNTIME_FILES,
    ):
        raise Crane7AuditError("live Dexonomy runtime aggregate changed")
    if (snapshot_digest, snapshot_count) != (live_digest, live_count):
        raise Crane7AuditError("read-only runtime snapshot differs from live runtime")
    expected_sharpa = (
        base.EXPECTED_SHARPA_CLOSURE_AGGREGATE,
        base.EXPECTED_SHARPA_CLOSURE_FILES,
        base.EXPECTED_SHARPA_CLOSURE_BYTES,
    )
    if live_sharpa != expected_sharpa or snapshot_sharpa != live_sharpa:
        raise Crane7AuditError("Sharpa runtime asset closure changed")
    if (template_digest, template_count) != (
        base.EXPECTED_TEMPLATE_AGGREGATE,
        base.EXPECTED_TEMPLATE_FILES,
    ):
        raise Crane7AuditError("original 33 Sharpa templates changed")
    if base.BOOTSTRAP_CAMPAIGN.is_symlink() or not base.BOOTSTRAP_CAMPAIGN.is_dir():
        raise Crane7AuditError("bootstrap campaign root is absent or unsafe")
    import_origin = base._audit_snapshot_import(snapshot_root)
    return {
        "runtime_aggregate": live_digest,
        "snapshot_root": str(snapshot_root),
        "snapshot_import_origin": import_origin,
        "template_aggregate": template_digest,
    }


def _audit_new_family_paths() -> list[dict[str, object]]:
    states: list[dict[str, object]] = []
    families_root = base.CAMPAIGN / "families"
    claims_root = base.CAMPAIGN / ".whole-family-claims"
    locks_root = base.CAMPAIGN / ".whole-family-locks"
    for ordinal in CRANE7_ORDINALS:
        filename, expected_sha = EXPECTED_TEMPLATES[ordinal]
        template = base.TEMPLATE_ROOT / filename
        actual_sha = _sha256(template)
        if actual_sha != expected_sha:
            raise Crane7AuditError(
                f"family {ordinal} template changed: {actual_sha} != {expected_sha}"
            )

        matches = tuple(families_root.glob(f"{ordinal:02d}_*"))
        if len(matches) > 1:
            raise Crane7AuditError(f"family {ordinal} has duplicate run roots")
        root = matches[0] if matches else None
        if root is not None and (root.is_symlink() or not root.is_dir()):
            raise Crane7AuditError(f"family {ordinal} run root is unsafe: {root}")

        claim = claims_root / f"family_{ordinal:02d}.json"
        if claim.exists() or claim.is_symlink():
            if claim.is_symlink() or not claim.is_file():
                raise Crane7AuditError(f"family {ordinal} claim is unsafe: {claim}")

        lock = locks_root / f"family_{ordinal:02d}.lock"
        if lock.exists() or lock.is_symlink():
            if lock.is_symlink() or not lock.is_file():
                raise Crane7AuditError(f"family {ordinal} lock is unsafe: {lock}")

        states.append(
            {
                "ordinal": ordinal,
                "template": filename,
                "template_sha256": actual_sha,
                "run_root": None if root is None else str(root),
                "claim_exists": claim.exists(),
                "lock_exists": lock.exists(),
            }
        )
    return states


def audit(snapshot_root: Path) -> dict[str, object]:
    static_report = _audit_static_inputs(snapshot_root)
    return {
        "schema": "dexonomy-sharpa-crane7-production-v1-read-only-audit",
        "profile": "crane7",
        "profile_templates": list(CRANE7_ORDINALS),
        "static_v5_inputs_passed": True,
        "runtime_aggregate": static_report.get("runtime_aggregate"),
        "snapshot_root": static_report.get("snapshot_root"),
        "snapshot_import_origin": static_report.get("snapshot_import_origin"),
        "template_aggregate": static_report.get("template_aggregate"),
        "new_families": _audit_new_family_paths(),
        "passed": True,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--profile", choices=("crane7",), required=True)
    parser.add_argument("--snapshot-root", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        print(json.dumps(audit(args.snapshot_root), indent=2, sort_keys=True))
        return 0
    except (
        base.AuditError,
        Crane7AuditError,
        OSError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
