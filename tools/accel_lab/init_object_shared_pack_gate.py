#!/usr/bin/env python3
"""Exact lab gate for sharing one deterministic object sample across templates.

Every template in one epoch receives the same deterministic object blocks.  The
production loader nevertheless walks the scene tree, parses meshes and samples
the surface again for every template.  This gate materializes those original
B=10 blocks once, stores their literal ``numpy.save`` bytes in the existing
DXNP container, and proves that independent consumers recover the same object
state.  The optional GPU phase feeds the original and packed copies through the
same cumulative lazy-filter + ReLUQP-segment-graph path and compares matcher,
filter and complete output payloads byte for byte.

This file is lab-only.  It never changes the production loader or a template.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterable

REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

import numpy as np
import torch

from tools.accel_lab.init_exact_lab import (
    ALLOWED_OUTPUT_ROOT,
    StageBook,
    _base_cfg,
    _environment_report,
    _family_sample_key,
    _import_production,
    _load_object_cache,
    _new_template_loader,
    _object_block_fingerprint,
    _to_device,
    _write_json_create,
)
from tools.accel_lab.init_filter_lazy_index_gate import (
    LazyIndexInitFilter,
    _compare_filtered_tensors,
)
from tools.accel_lab.init_filter_qp_segment_graph_gate import (
    CachedQPFilterMethod,
    FixedShapeQPBank,
    _run_filter_variant,
)
from tools.accel_lab.init_object_superbatch_gate import (
    CANONICAL_B,
    DEFAULT_GPU_UUID,
    OFFICIAL_H,
    _assert_gpu,
    _compare_payload_records,
    _mapping_fingerprint,
    _sha256_file,
)
from tools.exact_npy_pack import PackReader, create_bundle_from_raw_records


DEFAULT_FAMILY = "12_Precision_Disk"
DEFAULT_SCENES = 20
CONSUMER_COUNTS = (4, 16, 33)


class GateError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise GateError(message)


def _validate_output(path: Path) -> Path:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ALLOWED_OUTPUT_ROOT)
    except ValueError as error:
        raise GateError(f"output escapes lab root: {resolved}") from error
    require(
        bool(relative.parts)
        and relative.parts[0].startswith("init_object_shared_pack"),
        "output directory must start with init_object_shared_pack",
    )
    require(not resolved.exists() and not resolved.is_symlink(), "output exists")
    return resolved


def _encode_block(block: dict[str, Any]) -> bytes:
    stream = io.BytesIO()
    np.save(stream, block)
    payload = stream.getvalue()
    require(bool(payload), "empty serialized object block")
    return payload


def _logical_path(index: int) -> str:
    return f"epoch-000/block-{index:06d}.npy"


def _read_sequence(
    bundle: Path, logical_paths: Iterable[str]
) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
    started = time.perf_counter()
    with PackReader(bundle, use_mmap=True) as reader:
        summary = reader.summary()
        values = [reader.load_dict(path) for path in logical_paths]
    return values, time.perf_counter() - started, summary


def _template_snapshot() -> dict[str, Any]:
    root = REPOSITORY / "assets" / "hand" / "sharpa" / "init_tmpl"
    paths = sorted(root.glob("*.npy"))
    digest = hashlib.sha256(b"DEXONOMY-SHARPA-TEMPLATE-SNAPSHOT-V1\0")
    for path in paths:
        raw = path.read_bytes()
        digest.update(path.name.encode("utf-8"))
        digest.update(hashlib.sha256(raw).digest())
    return {"count": len(paths), "sha256": digest.hexdigest()}


def _child(bundle: Path, paths: tuple[str, ...]) -> int:
    values, elapsed, summary = _read_sequence(bundle, paths)
    payload = {
        "fingerprints": [_object_block_fingerprint(value) for value in values],
        "elapsed_s": elapsed,
        "bundle": summary,
        "pid": os.getpid(),
    }
    print(json.dumps(payload, sort_keys=True))
    return 0


def _fresh_child(bundle: Path, paths: tuple[str, ...]) -> dict[str, Any]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "child",
        str(bundle),
        *paths,
    ]
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=REPOSITORY,
        text=True,
        capture_output=True,
        check=False,
    )
    wall = time.perf_counter() - started
    if completed.returncode:
        raise GateError(
            "fresh packed consumer failed\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    require(bool(lines), "fresh packed consumer emitted no JSON")
    result = json.loads(lines[-1])
    result["process_wall_s"] = wall
    result["stderr_tail"] = completed.stderr.splitlines()[-8:]
    return result


def _projection(
    *,
    direct_s: float,
    build_and_publish_s: float,
    packed_consume_s: float,
) -> dict[str, Any]:
    rows = {}
    for consumers in CONSUMER_COUNTS:
        repeated = direct_s * consumers
        shared = build_and_publish_s + packed_consume_s * consumers
        rows[str(consumers)] = {
            "consumers": consumers,
            "repeated_direct_seconds": repeated,
            "shared_pack_seconds": shared,
            "object_preparation_speedup": repeated / shared,
        }
    return {
        "rows": rows,
        "scope": "object preparation only; matcher/filter/grasp/eval are excluded",
        "assumptions": [
            "one producer builds the exact epoch pack once",
            "each template independently reads the same number of packed blocks",
            "the measured selected-scene storage/cache state is representative",
        ],
    }


def _gpu_variant(
    *,
    name: str,
    output_root: Path,
    block: dict[str, Any],
    cfg: Any,
    family: str,
    template_cpu: dict[str, Any],
    sample_key: str,
    prod: dict[str, Any],
) -> dict[str, Any]:
    from dexonomy.op.gen_init import valid_index_padding

    obj_sample = _to_device(block, "cuda:0")
    tmpl_sample = _to_device(template_cpu, "cuda:0")
    collision = prod["WarpCollisionEnv"]("cuda:0")
    collision.load(obj_sample["col_plane"], obj_sample["col_mesh"])
    matcher = prod["HandObjMatcher"](cfg.op.matcher, "cuda:0", collision)
    oracle = prod["InitFilter"](cfg.op.filter, "cuda:0", collision)
    bank = FixedShapeQPBank(use_cuda_graph=True)
    oracle._qp_filter = CachedQPFilterMethod(oracle, bank)
    cumulative_filter = LazyIndexInitFilter(oracle, valid_index_padding)

    torch.cuda.synchronize()
    started = time.perf_counter()
    matched = matcher.forward(tmpl_sample, obj_sample)
    torch.cuda.synchronize()
    matcher_s = time.perf_counter() - started
    matched = {key: value.detach() for key, value in matched.items()}
    filter_seed = prod["stable_seed"](
        int(cfg.tmpl_snapshot_seed), "filter", sample_key
    )
    telemetry, filtered, payload = _run_filter_variant(
        name=f"{name}_cumulative_filter",
        output_root=output_root,
        matched=matched,
        filter_seed=filter_seed,
        lazy_filter=cumulative_filter,
        cfg=cfg,
        family=family,
        tmpl_sample=tmpl_sample,
        obj_sample=obj_sample,
        prod=prod,
    )
    return {
        "matched": matched,
        "filtered": filtered,
        "payload": payload,
        "matcher_s": matcher_s,
        "filter": telemetry,
        "qp_bank": bank.stats(),
        "template_fingerprint": _mapping_fingerprint(tmpl_sample),
    }


def _gpu_gate(
    *,
    output_root: Path,
    direct: dict[str, Any],
    packed: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    gpu = _assert_gpu(args.expected_gpu_uuid)
    prod = _import_production()
    cfg = _base_cfg(
        scenes=CANONICAL_B,
        workers=args.workers,
        seed=args.seed,
        output_root=output_root,
    )
    cfg.tmpl_name = args.family
    sample_key = _family_sample_key(cfg, args.family, direct, prod)
    loader = _new_template_loader(cfg, args.family, prod)
    try:
        template_cpu = loader.get_batched_data(
            direct["rot_o2c_init"].shape[:2], "cpu", sample_key=sample_key
        )
    finally:
        loader.stop()
    require(
        tuple(template_cpu["hand_cpn_c"].shape[:2])
        == (CANONICAL_B, OFFICIAL_H),
        "template sample is not B10/H8192",
    )

    direct_result = _gpu_variant(
        name="direct",
        output_root=output_root,
        block=direct,
        cfg=cfg,
        family=args.family,
        template_cpu=template_cpu,
        sample_key=sample_key,
        prod=prod,
    )
    packed_result = _gpu_variant(
        name="packed",
        output_root=output_root,
        block=packed,
        cfg=cfg,
        family=args.family,
        template_cpu=template_cpu,
        sample_key=sample_key,
        prod=prod,
    )
    matched = _compare_filtered_tensors(
        direct_result["matched"], packed_result["matched"]
    )
    filtered = _compare_filtered_tensors(
        direct_result["filtered"], packed_result["filtered"]
    )
    payload = _compare_payload_records(
        direct_result["payload"], packed_result["payload"]
    )
    exact = bool(matched["passed"] and filtered["passed"] and payload["passed"])
    return {
        "passed": exact,
        "gpu": gpu,
        "cumulative_path": "lazy index filter + cached 25-step ReLUQP CUDA graph",
        "matcher_raw": matched,
        "filtered_raw": filtered,
        "complete_payload_raw": payload,
        "direct": {
            "matcher_s": direct_result["matcher_s"],
            "filter": direct_result["filter"],
            "qp_bank": direct_result["qp_bank"],
        },
        "packed": {
            "matcher_s": packed_result["matcher_s"],
            "filter": packed_result["filter"],
            "qp_bank": packed_result["qp_bank"],
        },
        "template_fingerprint_exact": (
            direct_result["template_fingerprint"]
            == packed_result["template_fingerprint"]
        ),
    }


def _run(args: argparse.Namespace) -> int:
    output_root = _validate_output(args.output_root)
    require(
        args.scenes >= 2 * CANONICAL_B and args.scenes % CANONICAL_B == 0,
        "scenes must be a B10 multiple of at least 20",
    )
    require(0 <= args.workers <= 30, "workers must stay in 0..30")
    template = (
        REPOSITORY
        / "assets"
        / "hand"
        / "sharpa"
        / "init_tmpl"
        / f"{args.family}.npy"
    )
    require(template.is_file(), f"unknown Sharpa template {args.family}")
    protected = [
        template,
        REPOSITORY / "dexonomy" / "data" / "obj_loader.py",
        REPOSITORY / "dexonomy" / "op" / "gen_init.py",
    ]
    protected_before = {str(path): _sha256_file(path) for path in protected}
    template_before = _template_snapshot()
    output_root.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "kind": "dexonomy_init_object_shared_pack_exact_gate",
        "status": "running",
        "family": args.family,
        "scenes": args.scenes,
        "epoch": 0,
        "seed": args.seed,
        "gpu_gate_requested": bool(args.gpu_full_output),
    }
    try:
        prod = _import_production()
        cfg = _base_cfg(
            scenes=args.scenes,
            workers=args.workers,
            seed=args.seed,
            output_root=output_root,
        )
        cfg.tmpl_name = args.family
        book = StageBook()
        direct_started = time.perf_counter()
        blocks, direct_fingerprints = _load_object_cache(cfg, prod, book)
        direct_s = time.perf_counter() - direct_started
        require(len(blocks) == args.scenes // CANONICAL_B, "object block count drifted")
        require(
            all(len(block["scene_path"]) == CANONICAL_B for block in blocks),
            "gate requires complete B10 blocks",
        )

        encode_started = time.perf_counter()
        records = [
            (_logical_path(index), _encode_block(block))
            for index, block in enumerate(blocks)
        ]
        encode_s = time.perf_counter() - encode_started
        bundle = output_root / "object-epoch000.dxnp"
        publish_started = time.perf_counter()
        bundle_summary = create_bundle_from_raw_records(records, bundle)
        publish_s = time.perf_counter() - publish_started

        aba_paths = (_logical_path(0), _logical_path(1), _logical_path(0))
        restored, packed_s, reader_summary = _read_sequence(bundle, aba_paths)
        restored_fingerprints = [
            _object_block_fingerprint(value) for value in restored
        ]
        expected_aba = [
            direct_fingerprints[0],
            direct_fingerprints[1],
            direct_fingerprints[0],
        ]
        child = _fresh_child(bundle, aba_paths)
        in_process_exact = restored_fingerprints == expected_aba
        child_exact = child["fingerprints"] == expected_aba
        report["object_preparation"] = {
            "direct_seconds": direct_s,
            "direct_stages": book.summary(),
            "encode_seconds": encode_s,
            "atomic_publish_seconds": publish_s,
            "packed_aba_open_read_decode_seconds": packed_s,
            "packed_seconds_per_block": packed_s / len(aba_paths),
            "direct_seconds_per_block": direct_s / len(blocks),
            "warm_consumer_component_speedup": (
                (direct_s / len(blocks)) / (packed_s / len(aba_paths))
            ),
            "bundle": bundle_summary,
            "reader": reader_summary,
        }
        report["gates"] = {
            "in_process_a_b_a_fingerprint_exact": in_process_exact,
            "fresh_process_a_b_a_fingerprint_exact": child_exact,
            "bundle_identity_exact": reader_summary["bundle_id"]
            == bundle_summary["bundle_id"],
            "logical_order_exact": reader_summary["record_count"] == len(blocks),
        }
        report["fresh_process"] = child
        build_s = direct_s + encode_s + publish_s
        per_consumer_s = (packed_s / len(aba_paths)) * len(blocks)
        fresh_per_consumer_s = (
            float(child["elapsed_s"]) / len(aba_paths) * len(blocks)
        )
        report["multi_template_projection"] = {
            "warm_in_process": _projection(
                direct_s=direct_s,
                build_and_publish_s=build_s,
                packed_consume_s=per_consumer_s,
            ),
            "fresh_process_conservative": _projection(
                direct_s=direct_s,
                build_and_publish_s=build_s,
                packed_consume_s=fresh_per_consumer_s,
            ),
            "interpretation": (
                "Production consumers are long-lived, so steady state should lie "
                "between the first-consumer and warm-mmap brackets. Import/process "
                "startup is excluded from both because the init process exists either way."
            ),
        }

        if args.gpu_full_output:
            report["gpu_full_output"] = _gpu_gate(
                output_root=output_root,
                direct=blocks[0],
                packed=restored[0],
                args=args,
            )
            report["gates"]["gpu_cumulative_complete_output_raw_exact"] = bool(
                report["gpu_full_output"]["passed"]
            )

        protected_after = {str(path): _sha256_file(path) for path in protected}
        template_after = _template_snapshot()
        report["protected_sha256"] = protected_after
        report["gates"]["production_sources_immutable"] = (
            protected_before == protected_after
        )
        report["gates"]["original_33_templates_immutable"] = (
            template_before == template_after and template_after["count"] == 33
        )
        passed = all(bool(value) for value in report["gates"].values())
        report["status"] = "go_exact_shared_object_pack" if passed else "no_go"
    except Exception as error:
        report["status"] = "error"
        report["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
    _write_json_create(output_root / "report.json", report)
    return 0 if report["status"] == "go_exact_shared_object_pack" else 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    child = subparsers.add_parser("child")
    child.add_argument("bundle", type=Path)
    child.add_argument("paths", nargs="+")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--family", default=DEFAULT_FAMILY)
    parser.add_argument("--scenes", type=int, default=DEFAULT_SCENES)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--gpu-full-output", action="store_true")
    parser.add_argument("--expected-gpu-uuid", default=DEFAULT_GPU_UUID)
    return parser


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    if args.command == "child":
        return _child(args.bundle, tuple(args.paths))
    if args.output_root is None:
        parser.error("--output-root is required")
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
