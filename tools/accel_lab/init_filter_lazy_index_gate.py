#!/usr/bin/env python3
"""Lab-only exact gate for lazy InitFilter indexing.

The production eager filter gathers every matcher field after every filter.
This candidate keeps one global active-index vector, gathers only the fields
consumed by the next filter, and gathers the complete result exactly once at
the end.  All production filter methods, valid-index padding, per-B10 private
RNG state, filter order and FPS order remain unchanged.

The runtime gate freezes one real Sharpa B10 matcher output and measures the
warm order eager-A -> lazy-A -> lazy-B -> eager-B.  It never writes production
init outputs; complete logical paths and serialized .npy bytes are retained in
memory solely for strict comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from tools.accel_lab.init_exact_lab import (
    ALLOWED_OUTPUT_ROOT,
    StageBook,
    _base_cfg,
    _build_payloads,
    _environment_report,
    _family_sample_key,
    _import_production,
    _load_object_cache,
    _new_template_loader,
    _object_block_fingerprint,
    _to_device,
    _validate_output_root,
    _variant_telemetry,
    _write_json_create,
)
from tools.accel_lab.init_object_superbatch_gate import (
    CANONICAL_B,
    DEFAULT_FAMILY,
    DEFAULT_GPU_UUID,
    MemoryPayloadSink,
    OFFICIAL_H,
    _compare_payload_records,
    _mapping_fingerprint,
    _normal_uuid,
    _record_identity,
    _sha256_file,
)


FILTER_FIELDS: dict[str, tuple[str, ...]] = {
    "pose": ("obj_id", "grasp_pose", "obj_pose"),
    "loss": ("obj_id", "loss_normal", "loss_dist"),
    "collision": (
        "obj_id",
        "hand_skt_h",
        "grasp_pose",
        "obj_pose",
        "obj_scale",
    ),
    "qp": ("obj_id", "obj_cp_w", "obj_cn_w", "ext_wrench", "ext_center"),
    "fps": ("obj_id", "obj_cp_w", "obj_pose"),
}


def _assert_gpu(expected_uuid: str) -> dict[str, object]:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("gate requires exactly one visible CUDA device")
    # A one-GPU Slurm child step remaps its assigned physical board to
    # logical device 0; the UUID check below pins the intended H100.
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError(
            "fail-closed child-step pin requires CUDA_VISIBLE_DEVICES=0, got "
            f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    props = torch.cuda.get_device_properties(0)
    actual = str(props.uuid)
    if _normal_uuid(actual) != _normal_uuid(expected_uuid):
        raise RuntimeError(f"GPU UUID mismatch: {actual} != {expected_uuid}")
    return {
        "actual_uuid": actual,
        "expected_uuid": expected_uuid,
        "name": props.name,
        "total_memory_bytes": int(props.total_memory),
    }


def _tensor_dict_contract(data: dict[str, torch.Tensor]) -> dict[str, object]:
    result = {}
    for key, value in data.items():
        result[key] = {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
            "stride": list(value.stride()),
            "data_ptr": int(value.data_ptr()),
            "version": int(value._version),
        }
    return result


def _raw_tensor_identity(value: torch.Tensor) -> dict[str, object]:
    host = value.detach().cpu().contiguous()
    raw = host.numpy().tobytes(order="C")
    return {
        "shape": list(host.shape),
        "dtype": str(host.dtype),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _compare_filtered_tensors(
    reference: dict[str, torch.Tensor], candidate: dict[str, torch.Tensor]
) -> dict[str, object]:
    missing = sorted(set(reference) - set(candidate))
    extra = sorted(set(candidate) - set(reference))
    key_order_exact = list(reference) == list(candidate)
    fields = {}
    first_difference = None
    for key in reference:
        if key not in candidate:
            continue
        left = reference[key].detach().cpu().contiguous()
        right = candidate[key].detach().cpu().contiguous()
        left_raw = left.numpy().tobytes(order="C")
        right_raw = right.numpy().tobytes(order="C")
        exact = (
            left.shape == right.shape
            and left.dtype == right.dtype
            and left_raw == right_raw
        )
        fields[key] = {
            "exact": exact,
            "reference": _raw_tensor_identity(left),
            "candidate": _raw_tensor_identity(right),
        }
        if not exact and first_difference is None:
            left_u8 = np.frombuffer(left_raw, dtype=np.uint8)
            right_u8 = np.frombuffer(right_raw, dtype=np.uint8)
            if len(left_u8) == len(right_u8):
                ids = np.flatnonzero(left_u8 != right_u8)
            else:
                ids = np.array([], dtype=np.int64)
            first_difference = {
                "field": key,
                "first_byte": int(ids[0]) if len(ids) else None,
                "mismatch_bytes": int(len(ids)),
            }
    passed = (
        key_order_exact
        and not missing
        and not extra
        and fields
        and all(bool(value["exact"]) for value in fields.values())
    )
    return {
        "passed": bool(passed),
        "key_order_exact": key_order_exact,
        "missing": missing,
        "extra": extra,
        "field_count": len(fields),
        "raw_exact_field_count": sum(
            bool(value["exact"]) for value in fields.values()
        ),
        "first_difference": first_difference,
        "fields": fields,
    }


class LazyIndexInitFilter:
    """Exact semantic wrapper around one production InitFilter instance."""

    def __init__(self, oracle: Any, valid_index_padding_fn: Callable[..., torch.Tensor]):
        self.oracle = oracle
        self.valid_index_padding = valid_index_padding_fn
        unknown = sorted(set(oracle.valid_filter) - set(FILTER_FIELDS))
        if unknown:
            raise RuntimeError(f"unknown filters cannot be lazily indexed: {unknown}")

    def forward(
        self, data: dict[str, torch.Tensor], deterministic_seed: int
    ) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
        if deterministic_seed is None:
            raise ValueError("exact lab requires a deterministic filter seed")
        leading = int(data["obj_id"].shape[0])
        if any(int(value.shape[0]) != leading for value in data.values()):
            raise ValueError("matcher result fields do not share one leading axis")
        active = torch.arange(leading, device=data["obj_id"].device)
        self.oracle._torch_generator = torch.Generator(device="cpu")
        self.oracle._torch_generator.manual_seed(int(deterministic_seed))
        self.oracle._python_rng = random.Random(int(deterministic_seed))
        telemetry: dict[str, object] = {
            "initial_count": leading,
            "filters": [],
            "source_fields": len(data),
            "full_field_gathers": 0,
        }
        try:
            for filter_index, filter_name in enumerate(self.oracle.valid_filter):
                fields = FILTER_FIELDS[filter_name]
                missing = sorted(set(fields) - set(data))
                if missing:
                    raise RuntimeError(
                        f"filter {filter_name} source fields missing: {missing}"
                    )
                before = int(active.shape[0])
                stage_data = {key: data[key][active] for key in fields}
                valid_bool = getattr(self.oracle, f"_{filter_name}_filter")(
                    stage_data
                )
                if valid_bool.shape != stage_data["obj_id"].shape:
                    raise RuntimeError(
                        f"filter {filter_name} mask shape changed: {valid_bool.shape}"
                    )
                remaining = len(self.oracle.valid_filter) - filter_index - 1
                gen_cfg = self.oracle.cfg.general
                n_min = int(
                    gen_cfg.n_final
                    / ((1 - gen_cfg.min_ratio) ** remaining)
                )
                n_max = int(
                    gen_cfg.n_final
                    / ((1 - gen_cfg.max_ratio) ** remaining)
                )
                local_valid_idx = self.valid_index_padding(
                    stage_data["obj_id"],
                    valid_bool,
                    n_min,
                    n_max,
                    generator=self.oracle._torch_generator,
                )
                active = active[local_valid_idx]
                telemetry["filters"].append(
                    {
                        "name": filter_name,
                        "input_count": before,
                        "output_count": int(active.shape[0]),
                        "gathered_fields": list(fields),
                        "gathered_field_count": len(fields),
                        "eager_field_count": len(data),
                    }
                )
            # Preserve production mapping key order and perform the sole full
            # gather only after every filter and RNG decision has completed.
            result = {key: value[active] for key, value in data.items()}
            telemetry["full_field_gathers"] = 1
            telemetry["final_count"] = int(active.shape[0])
            return result, telemetry
        finally:
            self.oracle._torch_generator = None
            self.oracle._python_rng = None


def _static_source_audit() -> dict[str, object]:
    gen_path = REPO_ROOT / "dexonomy" / "op" / "gen_init.py"
    text = gen_path.read_text()
    method_contracts = {
        "pose": (
            'data["grasp_pose"]',
            'data["obj_pose"]',
        ),
        "loss": ('data["loss_normal"]', 'data["loss_dist"]'),
        "collision": (
            'data["hand_skt_h"]',
            'data["grasp_pose"]',
            'data["obj_pose"]',
            'data["obj_scale"]',
            'data["obj_id"]',
        ),
        "qp": (
            'data["obj_cp_w"]',
            'data["obj_cn_w"]',
            'data["ext_wrench"]',
            'data["ext_center"]',
        ),
        "fps": ('data["obj_cp_w"]', 'data["obj_pose"]', 'data["obj_id"]'),
    }
    checks = {
        "eager_currently_gathers_all_fields_each_filter": (
            'for k, v in data.items():\n            data[k] = v[valid_idx]' in text
        ),
        "filter_order_is_config_driven": "self.valid_filter.append(k)" in text,
        "one_private_torch_generator_per_forward": (
            'self._torch_generator = torch.Generator(device="cpu")' in text
        ),
        "one_private_python_rng_per_forward": (
            "self._python_rng = random.Random(int(deterministic_seed))" in text
        ),
        "padding_accepts_generator": "generator=self._torch_generator" in text,
        "fps_uses_private_python_rng": (
            "self._python_rng.randint(0, all_points.shape[0] - 1)" in text
        ),
    }
    field_checks = {
        name: all(token in text for token in tokens)
        for name, tokens in method_contracts.items()
    }
    return {
        "passed": all(checks.values()) and all(field_checks.values()),
        "checks": checks,
        "filter_field_contract_checks": field_checks,
        "filter_fields": {key: list(value) for key, value in FILTER_FIELDS.items()},
        "gen_init_sha256": _sha256_file(gen_path),
        "composition_contract": (
            "candidate remains per-canonical-B10; after a future object "
            "superbatch matcher, split/remap each B10 before this filter"
        ),
    }


def _cpu_valid_index_padding(
    obj_id: torch.Tensor,
    valid_bool: torch.Tensor,
    n_min: int,
    n_max: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    padded = []
    for object_id in range(1 + int(obj_id.max())):
        old = torch.where(obj_id == object_id)[0]
        new = torch.where(valid_bool & (obj_id == object_id))[0]
        if len(new) < n_min:
            other = old[~torch.isin(old, new)]
            new = torch.cat(
                [
                    new,
                    other[
                        torch.randperm(len(other), generator=generator)[
                            : n_min - len(new)
                        ]
                    ],
                ]
            )
        elif len(new) > n_max:
            new = new[
                torch.randperm(len(new), generator=generator)[:n_max]
            ]
        padded.extend(new)
    return torch.tensor(padded, device=valid_bool.device)


class _CpuOracle:
    def __init__(self):
        self.valid_filter = ["pose", "loss", "fps"]
        self._torch_generator = None
        self._python_rng = None
        general = type("General", (), {})()
        general.n_final = 2
        general.min_ratio = 0.5
        general.max_ratio = 0.75
        self.cfg = type("Cfg", (), {"general": general})()

    def _pose_filter(self, data):
        return data["grasp_pose"][:, 0] > -0.2

    def _loss_filter(self, data):
        return (data["loss_normal"].max(dim=-1)[0] < 0.8) & (
            data["loss_dist"].max(dim=-1)[0] < 0.8
        )

    def _fps_filter(self, data):
        valid = torch.zeros(len(data["obj_id"]), dtype=torch.bool)
        for object_id in range(2):
            ids = torch.where(data["obj_id"] == object_id)[0]
            selected = self._python_rng.randint(0, len(ids) - 1)
            valid[ids[selected]] = True
        return valid


def _cpu_eager_forward(
    oracle: _CpuOracle, data: dict[str, torch.Tensor], seed: int
) -> dict[str, torch.Tensor]:
    oracle._torch_generator = torch.Generator(device="cpu")
    oracle._torch_generator.manual_seed(seed)
    oracle._python_rng = random.Random(seed)
    try:
        for index, name in enumerate(oracle.valid_filter):
            valid = getattr(oracle, f"_{name}_filter")(data)
            remaining = len(oracle.valid_filter) - index - 1
            general = oracle.cfg.general
            n_min = int(
                general.n_final / ((1 - general.min_ratio) ** remaining)
            )
            n_max = int(
                general.n_final / ((1 - general.max_ratio) ** remaining)
            )
            ids = _cpu_valid_index_padding(
                data["obj_id"],
                valid,
                n_min,
                n_max,
                generator=oracle._torch_generator,
            )
            data = {key: value[ids] for key, value in data.items()}
        return data
    finally:
        oracle._torch_generator = None
        oracle._python_rng = None


def _cpu_smoke() -> dict[str, object]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(991)
    count = 24
    obj_id = torch.arange(count) // 12
    data = {
        "obj_id": obj_id,
        "grasp_pose": torch.randn((count, 7), generator=generator),
        "obj_pose": torch.randn((count, 7), generator=generator),
        "loss_normal": torch.rand((count, 7), generator=generator),
        "loss_dist": torch.rand((count, 7), generator=generator),
        "obj_cp_w": torch.randn((count, 7, 3), generator=generator),
        "large_unused": torch.randn((count, 101, 6), generator=generator),
    }
    seed = 71203
    eager = _cpu_eager_forward(_CpuOracle(), dict(data), seed)
    lazy, telemetry = LazyIndexInitFilter(
        _CpuOracle(), _cpu_valid_index_padding
    ).forward(dict(data), seed)
    gate = _compare_filtered_tensors(eager, lazy)
    eager_gather_field_uses = len(data) * 3
    lazy_gather_field_uses = sum(
        int(stage["gathered_field_count"]) for stage in telemetry["filters"]
    ) + len(data)
    checks = {
        "all_filtered_fields_raw_exact": bool(gate["passed"]),
        "key_order_exact": bool(gate["key_order_exact"]),
        "single_final_full_gather": telemetry["full_field_gathers"] == 1,
        "unused_large_field_not_gathered_per_stage": all(
            "large_unused" not in stage["gathered_fields"]
            for stage in telemetry["filters"]
        ),
        "fewer_field_gather_uses": lazy_gather_field_uses
        < eager_gather_field_uses,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "raw_gate": gate,
        "telemetry": telemetry,
        "eager_gather_field_uses": eager_gather_field_uses,
        "lazy_gather_field_uses": lazy_gather_field_uses,
    }


def _launcher() -> str:
    python = (
        REPO_ROOT.parent.parent
        / "miniconda3"
        / "envs"
        / "dexonomy-gpu"
        / "bin"
        / "python"
    )
    tool = REPO_ROOT / "tools" / "accel_lab" / "init_filter_lazy_index_gate.py"
    output = (
        ALLOWED_OUTPUT_ROOT / "init_filter_lazy_b10_job62495_runtime_r1"
    )
    return (
        "srun --jobid=62495 --overlap --exact -w crane5 -N1 -n1 "
        "--cpus-per-task=8 --mem=96G --gres=gpu:1 "
        "bash -lc '"
        f"{python} {tool} --output-root {output} --workers 8'"
    )


def _run_static(args: argparse.Namespace) -> int:
    output_root = _validate_output_root(args.output_root)
    output_root.mkdir(parents=True, exist_ok=False)
    source = _static_source_audit()
    cpu = _cpu_smoke()
    report = {
        "kind": "dexonomy_init_filter_lazy_static_gate",
        "status": "static_pass" if source["passed"] and cpu["passed"] else "static_fail",
        "source_audit": source,
        "cpu_smoke": cpu,
        "launcher_not_executed": _launcher(),
        "estimated_one_gpu_wall": "2-4 minutes",
    }
    _write_json_create(output_root / "report.json", report)
    return 0 if report["status"] == "static_pass" else 2


def _run_filter_variant(
    *,
    name: str,
    output_root: Path,
    matched: dict[str, torch.Tensor],
    filter_seed: int,
    eager_filter: Any,
    lazy_filter: LazyIndexInitFilter,
    cfg: Any,
    family: str,
    tmpl_sample: dict[str, Any],
    obj_sample: dict[str, Any],
    prod: dict[str, Any],
    lazy: bool,
) -> tuple[dict[str, object], dict[str, torch.Tensor], MemoryPayloadSink]:
    book = StageBook()
    sink = MemoryPayloadSink()
    with _variant_telemetry(name, output_root) as telemetry:
        started = time.perf_counter()
        with book.measure("filter", synchronize=True):
            if lazy:
                filtered, lazy_detail = lazy_filter.forward(
                    dict(matched), deterministic_seed=filter_seed
                )
            else:
                filtered = eager_filter.forward(
                    dict(matched), deterministic_seed=filter_seed
                )
                lazy_detail = None
        filter_elapsed = time.perf_counter() - started
        with book.measure("complete_payload", synchronize=True):
            _build_payloads(
                cfg=cfg,
                family=family,
                extra=tmpl_sample,
                filtered=filtered,
                obj_sample=obj_sample,
                sink=sink,
                prod=prod,
                book=book,
            )
    telemetry["filter_elapsed_s"] = filter_elapsed
    telemetry["stages"] = book.summary()
    telemetry["lazy_detail"] = lazy_detail
    telemetry["record_identity"] = _record_identity(sink.records)
    return telemetry, filtered, sink


def run(args: argparse.Namespace) -> int:
    if args.static_only:
        return _run_static(args)
    output_root = _validate_output_root(args.output_root)
    if args.workers < 1 or args.workers > 30:
        raise ValueError("workers must stay in 1..30")
    gpu = _assert_gpu(args.expected_gpu_uuid)
    template_path = (
        REPO_ROOT
        / "assets"
        / "hand"
        / "sharpa"
        / "init_tmpl"
        / f"{args.family}.npy"
    )
    if not template_path.is_file():
        raise ValueError(f"unknown Sharpa template {args.family}")
    protected = [
        template_path,
        REPO_ROOT / "dexonomy" / "op" / "gen_init.py",
        REPO_ROOT / "dexonomy" / "data" / "obj_loader.py",
        REPO_ROOT / "dexonomy" / "data" / "hand_loader.py",
    ]
    protected_before = {str(path): _sha256_file(path) for path in protected}
    output_root.mkdir(parents=True, exist_ok=False)
    _write_json_create(output_root / "environment.json", _environment_report(args))
    report: dict[str, Any] = {
        "kind": "dexonomy_init_filter_lazy_exact_gate",
        "status": "running",
        "family": args.family,
        "scenes": CANONICAL_B,
        "h": OFFICIAL_H,
        "order": ["warmup_eager", "eager_a", "lazy_a", "lazy_b", "eager_b"],
        "gpu": gpu,
        "source_audit": _static_source_audit(),
        "variants": {},
        "gates": {},
    }
    try:
        if not report["source_audit"]["passed"]:
            raise RuntimeError("filter source contract changed")
        prod = _import_production()
        from dexonomy.op.gen_init import valid_index_padding

        cfg = _base_cfg(
            scenes=CANONICAL_B,
            workers=args.workers,
            seed=args.seed,
            output_root=output_root,
        )
        cfg.tmpl_name = args.family
        if int(cfg.op.object.batch_size) != CANONICAL_B:
            raise RuntimeError("canonical object batch is no longer B10")
        cache_book = StageBook()
        with _variant_telemetry("object_cache", output_root) as cache_telemetry:
            blocks, fingerprints = _load_object_cache(cfg, prod, cache_book)
        cache_telemetry["stages"] = cache_book.summary()
        if len(blocks) != 1 or len(blocks[0]["scene_path"]) != CANONICAL_B:
            raise RuntimeError("gate requires exactly one full real B10 block")
        report["variants"]["object_cache"] = cache_telemetry
        block = blocks[0]
        object_before = fingerprints[0]

        loader = _new_template_loader(cfg, args.family, prod)
        sample_key = _family_sample_key(cfg, args.family, block, prod)
        try:
            obj_sample = _to_device(block, "cuda:0")
            tmpl_sample = loader.get_batched_data(
                obj_sample["rot_o2c_init"].shape[:2],
                "cuda:0",
                sample_key=sample_key,
            )
        finally:
            loader.stop()
        if tuple(obj_sample["rot_o2c_init"].shape[:2]) != (
            CANONICAL_B,
            OFFICIAL_H,
        ):
            raise RuntimeError("real matcher input is not B10x8192")
        template_before = _mapping_fingerprint(tmpl_sample)

        coll_env = prod["WarpCollisionEnv"]("cuda:0")
        coll_env.load(obj_sample["col_plane"], obj_sample["col_mesh"])
        matcher = prod["HandObjMatcher"](cfg.op.matcher, "cuda:0", coll_env)
        eager_filter = prod["InitFilter"](cfg.op.filter, "cuda:0", coll_env)
        lazy_oracle = prod["InitFilter"](cfg.op.filter, "cuda:0", coll_env)
        lazy_filter = LazyIndexInitFilter(lazy_oracle, valid_index_padding)
        with _variant_telemetry("matcher_once", output_root) as matcher_telemetry:
            book = StageBook()
            with book.measure("matcher_100step", synchronize=True):
                matched = matcher.forward(tmpl_sample, obj_sample)
        matcher_telemetry["stages"] = book.summary()
        report["variants"]["matcher_once"] = matcher_telemetry
        # Filter timing consumes one frozen matcher result.  Production reaches
        # this boundary without retaining matcher autograd state; detach every
        # field once so eager and lazy variants receive the same immutable
        # leaf tensors and the unchanged payload serializer can call numpy().
        matched = {key: value.detach() for key, value in matched.items()}
        matched_contract_before = _tensor_dict_contract(matched)
        filter_seed = prod["stable_seed"](
            int(cfg.tmpl_snapshot_seed), "filter", sample_key
        )

        variants = {}
        filtered_outputs = {}
        payload_outputs = {}
        for name, lazy in (
            ("warmup_eager", False),
            ("eager_a", False),
            ("lazy_a", True),
            ("lazy_b", True),
            ("eager_b", False),
        ):
            telemetry, filtered, sink = _run_filter_variant(
                name=name,
                output_root=output_root,
                matched=matched,
                filter_seed=filter_seed,
                eager_filter=eager_filter,
                lazy_filter=lazy_filter,
                cfg=cfg,
                family=args.family,
                tmpl_sample=tmpl_sample,
                obj_sample=obj_sample,
                prod=prod,
                lazy=lazy,
            )
            variants[name] = telemetry
            filtered_outputs[name] = filtered
            payload_outputs[name] = sink.records
            report["variants"][name] = telemetry

        oracle_filtered = filtered_outputs["eager_a"]
        oracle_payload = payload_outputs["eager_a"]
        exact_gates = {}
        for name in ("warmup_eager", "lazy_a", "lazy_b", "eager_b"):
            exact_gates[name] = {
                "filtered_tensor_raw": _compare_filtered_tensors(
                    oracle_filtered, filtered_outputs[name]
                ),
                "complete_payload_raw": _compare_payload_records(
                    oracle_payload, payload_outputs[name]
                ),
            }
            exact_gates[name]["passed"] = bool(
                exact_gates[name]["filtered_tensor_raw"]["passed"]
                and exact_gates[name]["complete_payload_raw"]["passed"]
            )
        report["gates"]["exact"] = {
            "passed": all(value["passed"] for value in exact_gates.values()),
            "variants": exact_gates,
        }

        eager_mean = statistics.mean(
            [variants["eager_a"]["filter_elapsed_s"], variants["eager_b"]["filter_elapsed_s"]]
        )
        lazy_median = statistics.median(
            [variants["lazy_a"]["filter_elapsed_s"], variants["lazy_b"]["filter_elapsed_s"]]
        )
        eager_full = statistics.mean(
            [variants["eager_a"]["elapsed_s"], variants["eager_b"]["elapsed_s"]]
        )
        lazy_full = statistics.median(
            [variants["lazy_a"]["elapsed_s"], variants["lazy_b"]["elapsed_s"]]
        )
        report["timings"] = {
            "eager_bracket_mean_filter_s": eager_mean,
            "lazy_pair_median_filter_s": lazy_median,
            "filter_speedup": eager_mean / lazy_median,
            "eager_bracket_mean_filter_plus_payload_s": eager_full,
            "lazy_pair_median_filter_plus_payload_s": lazy_full,
            "filter_plus_payload_speedup": eager_full / lazy_full,
        }

        matched_contract_after = _tensor_dict_contract(matched)
        invariants = {
            "matched_source_no_inplace_change": matched_contract_after
            == matched_contract_before,
            "object_block_immutable": _object_block_fingerprint(block)
            == object_before,
            "template_sample_immutable": _mapping_fingerprint(tmpl_sample)
            == template_before,
            "production_and_original_template_immutable": {
                str(path): _sha256_file(path) for path in protected
            }
            == protected_before,
            "gpu_uuid_still_expected": _normal_uuid(
                torch.cuda.get_device_properties(0).uuid
            )
            == _normal_uuid(args.expected_gpu_uuid),
        }
        report["gates"]["invariants"] = {
            "passed": all(invariants.values()),
            **invariants,
        }
        report["sample"] = {
            "sample_key": sample_key,
            "object_fingerprint": object_before,
            "template_fingerprint": template_before,
            "matched_contract": matched_contract_before,
        }
        report["protected_sha256"] = protected_before
        passed = bool(
            report["gates"]["exact"]["passed"]
            and report["gates"]["invariants"]["passed"]
        )
        report["status"] = "go_exact_timing" if passed else "no_go_exactness"
        return 0 if passed else 3
    except BaseException as exc:
        report["status"] = "error"
        report["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        raise
    finally:
        _write_json_create(output_root / "report.json", report)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--family", default=DEFAULT_FAMILY)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--expected-gpu-uuid", default=DEFAULT_GPU_UUID)
    return parser


def main() -> int:
    args = _parser().parse_args()
    args.output_root = args.output_root.resolve()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
