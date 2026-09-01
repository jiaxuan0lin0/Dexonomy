#!/usr/bin/env python3
"""Exact gate for splitting one H=8192 init family across CUDA streams.

This is an isolated lab executable.  The production matcher and immutable
oracle are used for the scalar reference, while the candidate changes only
the hypothesis execution layout:

* the object and template random samples are generated exactly once;
* H is sliced in its original order into equal, independent CUDA lanes;
* each lane owns its Warp buffers, Adam state, and CUDA stream;
* each lane uses ``sum(local_h_loss) / global_H``.  Consequently every
  hypothesis retains the production ``1 / global_H`` gradient weight instead
  of the incorrect ``1 / local_H`` weight;
* lane results are concatenated back in [B, H] order before the unmodified
  production filter and payload builder run.

The fixed measured order is warmup -> scalar A -> shard2 -> shard4 -> scalar
B.  Shard8 is attempted only when the first two shard gates are byte-exact and
at least one has a matcher-only speedup over the scalar A/B bracket.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from dexonomy.util.torch_util import (
    torch_matrix_to_quaternion,
    torch_multiply_pose,
    torch_normalize_vector,
    torch_quaternion_to_matrix,
    torch_transform_points,
)
from tools.accel_lab.init_exact_lab import (
    ALLOWED_OUTPUT_ROOT,
    PayloadSink,
    StageBook,
    _base_cfg,
    _build_payloads,
    _compare_trees,
    _environment_report,
    _family_sample_key,
    _import_production,
    _load_object_cache,
    _new_template_loader,
    _object_block_fingerprint,
    _to_device,
    _tree_sha_snapshot,
    _validate_output_root,
    _variant_telemetry,
    _write_json_create,
)


DEFAULT_FAMILY = "12_Precision_Disk"
DEFAULT_GPU_UUID = "GPU-72c40760-0a8c-35d5-450a-de42413b0031"


def _normal_uuid(value: object) -> str:
    return str(value).strip().lower().removeprefix("gpu-")


def _assert_gpu(expected_uuid: str) -> dict[str, object]:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            "this gate requires exactly one visible CUDA device (job-local GPU1)"
        )
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError(
            "fail-closed GPU pin requires CUDA_VISIBLE_DEVICES=1, got "
            f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    props = torch.cuda.get_device_properties(0)
    actual = str(props.uuid)
    if _normal_uuid(actual) != _normal_uuid(expected_uuid):
        raise RuntimeError(
            f"visible GPU UUID mismatch: {actual} != expected {expected_uuid}"
        )
    return {
        "logical_device": 0,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "actual_uuid": actual,
        "expected_uuid": expected_uuid,
        "name": props.name,
        "total_memory_bytes": int(props.total_memory),
    }


def _safe_reference(path: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(ALLOWED_OUTPUT_ROOT)
    except ValueError as exc:
        raise ValueError(f"oracle must stay below {ALLOWED_OUTPUT_ROOT}") from exc
    if resolved.is_symlink() or not resolved.is_dir():
        raise ValueError(f"unsafe oracle root: {resolved}")
    return resolved


def _tensor_bytes(value: torch.Tensor) -> bytes:
    host = value.detach().cpu().contiguous()
    return host.numpy().tobytes(order="C")


def _sample_fingerprint(data: dict[str, Any]) -> str:
    digest = hashlib.sha256(b"DEXONOMY-H-SHARD-SAMPLE-V1\0")
    for key in sorted(data):
        encoded = str(key).encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "little"))
        digest.update(encoded)
        value = data[key]
        if isinstance(value, torch.Tensor):
            meta = json.dumps(
                {
                    "dtype": str(value.dtype),
                    "shape": list(value.shape),
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            raw = _tensor_bytes(value)
            digest.update(b"T")
            digest.update(len(meta).to_bytes(4, "little"))
            digest.update(meta)
            digest.update(len(raw).to_bytes(8, "little"))
            digest.update(raw)
        else:
            raw = repr(value).encode("utf-8")
            digest.update(b"R")
            digest.update(len(raw).to_bytes(8, "little"))
            digest.update(raw)
    return digest.hexdigest()


def _host_tensor_snapshot(data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    torch.cuda.synchronize()
    return {
        key: value.detach().cpu().contiguous().clone()
        for key, value in data.items()
    }


def _tensor_identity(value: torch.Tensor) -> dict[str, object]:
    raw = value.contiguous().numpy().tobytes(order="C")
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _first_raw_difference(
    reference: torch.Tensor, candidate: torch.Tensor
) -> dict[str, object]:
    if reference.shape != candidate.shape or reference.dtype != candidate.dtype:
        return {
            "reference_shape": list(reference.shape),
            "candidate_shape": list(candidate.shape),
            "reference_dtype": str(reference.dtype),
            "candidate_dtype": str(candidate.dtype),
        }
    left = reference.contiguous().numpy()
    right = candidate.contiguous().numpy()
    left_raw = np.frombuffer(left.tobytes(order="C"), dtype=np.uint8)
    right_raw = np.frombuffer(right.tobytes(order="C"), dtype=np.uint8)
    byte_ids = np.flatnonzero(left_raw != right_raw)
    if not len(byte_ids):
        return {}
    first_byte = int(byte_ids[0])
    element_size = int(left.dtype.itemsize)
    element_index = first_byte // element_size
    result: dict[str, object] = {
        "first_byte": first_byte,
        "first_flat_element": element_index,
        "raw_mismatch_bytes": int(len(byte_ids)),
    }
    try:
        result["reference_value"] = left.reshape(-1)[element_index].item()
        result["candidate_value"] = right.reshape(-1)[element_index].item()
    except Exception:
        pass
    return result


def _compare_matcher_snapshots(
    reference: dict[str, torch.Tensor], candidate: dict[str, torch.Tensor]
) -> dict[str, object]:
    missing = sorted(set(reference) - set(candidate))
    extra = sorted(set(candidate) - set(reference))
    fields: dict[str, object] = {}
    first_difference = None
    for key in reference:
        if key not in candidate:
            continue
        left = reference[key]
        right = candidate[key]
        left_id = _tensor_identity(left)
        right_id = _tensor_identity(right)
        exact = left_id == right_id
        fields[key] = {
            "exact": exact,
            "reference": left_id,
            "candidate": right_id,
        }
        if not exact and first_difference is None:
            first_difference = {
                "field": key,
                **_first_raw_difference(left, right),
            }
    passed = not missing and not extra and all(
        bool(value["exact"]) for value in fields.values()
    )
    return {
        "passed": passed,
        "missing": missing,
        "extra": extra,
        "field_count": len(fields),
        "exact_field_count": sum(bool(value["exact"]) for value in fields.values()),
        "first_difference": first_difference,
        "fields": fields,
    }


def _clone_matcher_object_sample(obj_sample: dict[str, Any]) -> dict[str, Any]:
    result = dict(obj_sample)
    result["rot_o2c_init"] = obj_sample["rot_o2c_init"].clone()
    result["trans_o2c_init"] = obj_sample["trans_o2c_init"].clone()
    return result


def _slice_template_sample(
    tmpl_sample: dict[str, Any], start: int, stop: int, *, b: int, h: int
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in tmpl_sample.items():
        if (
            isinstance(value, torch.Tensor)
            and value.ndim >= 2
            and tuple(value.shape[:2]) == (b, h)
        ):
            result[key] = value[:, start:stop].contiguous()
        else:
            result[key] = value
    return result


def _slice_object_sample(
    obj_sample: dict[str, Any], start: int, stop: int
) -> dict[str, Any]:
    result = dict(obj_sample)
    result["rot_o2c_init"] = obj_sample["rot_o2c_init"][:, start:stop].contiguous()
    result["trans_o2c_init"] = obj_sample["trans_o2c_init"][
        :, start:stop
    ].contiguous()
    return result


class GlobalMeanShardMatcher:
    """Lab copy of HandObjMatcher with an explicit global-H loss divisor."""

    def __init__(self, cfg: Any, device: torch.device, coll_env: Any, global_h: int):
        self.cfg = cfg
        self.device = device
        self.coll_env = coll_env
        self.global_h = int(global_h)

    def forward(self, tmpl_sample: dict[str, Any], obj_sample: dict[str, Any]):
        opt_q = torch_matrix_to_quaternion(obj_sample["rot_o2c_init"])
        opt_t = obj_sample["trans_o2c_init"]
        opt_q.requires_grad_()
        opt_t.requires_grad_()
        optimizer = torch.optim.Adam(
            [{"params": opt_q, "lr": 1e-2}, {"params": opt_t, "lr": 1e-2}]
        )

        b, local_h = opt_t.shape[:-1]
        if self.global_h % local_h:
            raise RuntimeError(
                f"global H={self.global_h} is not divisible by local H={local_h}"
            )
        obj_scale = obj_sample["obj_scale"].view(b, 1, 1, 3)
        h_cpn_c = tmpl_sample["hand_cpn_c"]

        for step in range(self.cfg.opt_step):
            optimizer.zero_grad()
            opt_r = torch_quaternion_to_matrix(opt_q)
            h_cpn_o = torch_transform_points(
                h_cpn_c, opt_r, opt_t.view(b, local_h, 1, 3), 1 / obj_scale
            )
            o_cp_o, o_cn_o = self.coll_env.query_point(h_cpn_o[..., :3])
            loss_dist = ((obj_scale * (o_cp_o - h_cpn_o[..., :3])) ** 2).sum(
                dim=-1
            )
            loss_normal = ((o_cn_o - h_cpn_o[..., 3:]) ** 2).sum(dim=-1)
            # Production: sum_b(mean_H(mean_N(contact_loss))).  Summing this
            # shard and dividing by the original global H gives each local
            # hypothesis exactly the same 1/H backward multiplier.  A local
            # mean without this correction would enlarge Adam gradients by the
            # shard factor and is intentionally forbidden.
            per_hypothesis = (1000 * loss_dist + loss_normal).mean(dim=-1)
            loss = per_hypothesis.sum() / self.global_h
            if step == self.cfg.opt_step - 1:
                break
            loss.backward()
            optimizer.step()

        quat_so2c = torch_normalize_vector(opt_q)
        rot_so2c = torch_quaternion_to_matrix(quat_so2c)
        trans_so2c = opt_t.view(b, local_h, 1, 3) * obj_scale

        pose_w2so = obj_sample["pose_w2so"]
        rot_w2so = torch_quaternion_to_matrix(pose_w2so[..., 3:]).view(
            b, 1, 3, 3
        )
        trans_w2so = pose_w2so[..., :3].view(b, 1, 1, 3)
        rot_w2c, trans_w2c = torch_multiply_pose(
            rot_w2so, trans_w2so, rot_so2c, trans_so2c
        )

        h_cpn_w = torch_transform_points(
            h_cpn_o, rot_w2so, trans_w2so, obj_scale
        )
        o_cp_w = torch_transform_points(o_cp_o, rot_w2so, trans_w2so, obj_scale)
        o_cn_w = torch_transform_points(o_cn_o, rot_w2so)

        rot_c2h = tmpl_sample["rot_c2h"]
        trans_c2h = tmpl_sample["trans_c2h"].unsqueeze(-2)
        rot_w2h, trans_w2h = torch_multiply_pose(
            rot_w2c, trans_w2c, rot_c2h, trans_c2h
        )
        quat_w2h = torch_matrix_to_quaternion(rot_w2h)
        trans_w2h = trans_w2h.squeeze(-2)

        return {
            "loss_normal": loss_normal.view(b * local_h, -1),
            "loss_dist": loss_dist.view(b * local_h, -1),
            "grasp_pose": torch.cat([trans_w2h, quat_w2h], dim=-1).view(
                b * local_h, 7
            ),
            "hand_cpn_w": h_cpn_w.view(b * local_h, -1, 6),
            "hand_skt_h": tmpl_sample["hand_skt_h"].view(b * local_h, -1, 3),
            "grasp_qpos": tmpl_sample["grasp_qpos"][..., 7:].view(
                b * local_h, -1
            ),
            "n_evo": tmpl_sample["n_evo"].view(b * local_h),
            "obj_cp_w": o_cp_w.view(b * local_h, -1, 3),
            "obj_cn_w": o_cn_w.view(b * local_h, -1, 3),
            "obj_scale": obj_scale.repeat(1, local_h, 1, 1).view(
                b * local_h, 3
            ),
            "obj_id": torch.arange(
                b * local_h, device=self.device
            )
            // local_h,
            "obj_pose": pose_w2so.repeat_interleave(local_h, dim=0),
            "ext_center": obj_sample["ext_center"].repeat_interleave(
                local_h, dim=0
            ),
            "ext_wrench": obj_sample["ext_wrench"].repeat_interleave(
                local_h, dim=0
            ),
        }


def _merge_shard_results(
    shards: Sequence[dict[str, torch.Tensor]], *, b: int, widths: Sequence[int]
) -> dict[str, torch.Tensor]:
    if len(shards) != len(widths):
        raise RuntimeError("shard result/width count differs")
    if any(list(shard) != list(shards[0]) for shard in shards[1:]):
        raise RuntimeError("shard result key/order differs")
    total_h = sum(widths)
    merged: dict[str, torch.Tensor] = {}
    for key in shards[0]:
        pieces = []
        tail = shards[0][key].shape[1:]
        for shard, width in zip(shards, widths):
            value = shard[key]
            if value.shape[0] != b * width or value.shape[1:] != tail:
                raise RuntimeError(
                    f"cannot merge {key}: value={value.shape}, b={b}, width={width}"
                )
            pieces.append(value.reshape(b, width, *tail))
        merged[key] = torch.cat(pieces, dim=1).contiguous().reshape(
            b * total_h, *tail
        )
    return merged


def _loss_and_adam_scale_audit(global_h: int, factors: Sequence[int]) -> dict:
    """Prove the replacement graph retains exact mean-backward/Adam scaling."""
    generator = torch.Generator(device="cuda")
    generator.manual_seed(71203)
    b, n = 2, 7
    source = torch.randn(
        (b, global_h, n), generator=generator, device="cuda", dtype=torch.float32
    )
    ref = source.clone().requires_grad_(True)
    ref.mean(dim=-1).mean(dim=-1).sum().backward()
    ref_grad = ref.grad.detach().cpu().contiguous()
    result: dict[str, object] = {}
    for factor in factors:
        local_h = global_h // factor
        pieces = []
        for lane in range(factor):
            local = source[:, lane * local_h : (lane + 1) * local_h].clone()
            local.requires_grad_(True)
            (local.mean(dim=-1).sum() / global_h).backward()
            pieces.append(local.grad)
        candidate_grad = torch.cat(pieces, dim=1).detach().cpu().contiguous()

        q_ref = torch.randn(
            (b, global_h, 4), generator=generator, device="cuda"
        ).requires_grad_(True)
        t_ref = torch.randn(
            (b, global_h, 3), generator=generator, device="cuda"
        ).requires_grad_(True)
        q_initial = q_ref.detach().clone()
        t_initial = t_ref.detach().clone()
        q_grad = torch.randn(q_ref.shape, generator=generator, device="cuda")
        t_grad = torch.randn(t_ref.shape, generator=generator, device="cuda")
        q_ref.grad = q_grad.clone()
        t_ref.grad = t_grad.clone()
        ref_opt = torch.optim.Adam(
            [{"params": q_ref, "lr": 1e-2}, {"params": t_ref, "lr": 1e-2}]
        )
        ref_opt.step()

        q_parts = []
        t_parts = []
        for lane in range(factor):
            start, stop = lane * local_h, (lane + 1) * local_h
            q_local = q_initial[:, start:stop].clone().requires_grad_(True)
            t_local = t_initial[:, start:stop].clone().requires_grad_(True)
            q_local.grad = q_grad[:, start:stop].clone()
            t_local.grad = t_grad[:, start:stop].clone()
            opt = torch.optim.Adam(
                [
                    {"params": q_local, "lr": 1e-2},
                    {"params": t_local, "lr": 1e-2},
                ]
            )
            opt.step()
            q_parts.append(q_local.detach())
            t_parts.append(t_local.detach())
        q_candidate = torch.cat(q_parts, dim=1)
        t_candidate = torch.cat(t_parts, dim=1)
        torch.cuda.synchronize()
        result[str(factor)] = {
            "global_h": global_h,
            "local_h": local_h,
            "loss_formula": "sum(local mean_N loss) / global_H",
            "effective_hypothesis_weight": 1.0 / global_h,
            "gradient_raw_exact": _tensor_bytes(ref_grad)
            == _tensor_bytes(candidate_grad),
            "adam_q_raw_exact": _tensor_bytes(q_ref.detach())
            == _tensor_bytes(q_candidate),
            "adam_t_raw_exact": _tensor_bytes(t_ref.detach())
            == _tensor_bytes(t_candidate),
        }
    result["passed"] = all(
        all(
            bool(entry[key])
            for key in ("gradient_raw_exact", "adam_q_raw_exact", "adam_t_raw_exact")
        )
        for factor, entry in result.items()
        if factor != "passed"
    )
    return result


def _prepare_shards(
    *,
    factor: int,
    tmpl_sample: dict[str, Any],
    obj_sample: dict[str, Any],
    cfg: Any,
    prod: dict[str, Any],
) -> dict[str, Any]:
    b, global_h = obj_sample["trans_o2c_init"].shape[:2]
    if global_h % factor:
        raise RuntimeError(f"H={global_h} is not divisible by factor={factor}")
    local_h = global_h // factor
    streams = [torch.cuda.Stream(device=0) for _ in range(factor)]
    envs = [prod["WarpCollisionEnv"]("cuda:0") for _ in range(factor)]
    matchers = [
        GlobalMeanShardMatcher(cfg.op.matcher, "cuda:0", env, global_h)
        for env in envs
    ]
    for env in envs:
        env.load(obj_sample["col_plane"], obj_sample["col_mesh"])
    templates = []
    objects = []
    for lane in range(factor):
        start, stop = lane * local_h, (lane + 1) * local_h
        templates.append(
            _slice_template_sample(tmpl_sample, start, stop, b=b, h=global_h)
        )
        objects.append(_slice_object_sample(obj_sample, start, stop))
    torch.cuda.synchronize()
    return {
        "factor": factor,
        "b": b,
        "global_h": global_h,
        "local_h": local_h,
        "streams": streams,
        "envs": envs,
        "matchers": matchers,
        "templates": templates,
        "objects": objects,
    }


def _run_shards(prepared: dict[str, Any]) -> dict[str, torch.Tensor]:
    parent = torch.cuda.current_stream(0)
    results = []
    for lane in range(prepared["factor"]):
        stream = prepared["streams"][lane]
        stream.wait_stream(parent)
        with torch.cuda.stream(stream):
            results.append(
                prepared["matchers"][lane].forward(
                    prepared["templates"][lane], prepared["objects"][lane]
                )
            )
    for stream in prepared["streams"]:
        parent.wait_stream(stream)
    return _merge_shard_results(
        results,
        b=prepared["b"],
        widths=[prepared["local_h"]] * prepared["factor"],
    )


def _run_variant(
    *,
    name: str,
    output_root: Path,
    factor: int,
    scalar_matcher: Any,
    prepared: dict[str, Any] | None,
    tmpl_sample: dict[str, Any],
    obj_sample: dict[str, Any],
    init_filter: Any,
    filter_seed: int,
    cfg: Any,
    family: str,
    prod: dict[str, Any],
    baseline: dict[str, torch.Tensor] | None,
) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    variant_root = output_root / name / "init_data"
    book = StageBook()
    sink = PayloadSink(variant_root, retain_bytes=False, stage_book=book)

    if factor == 1:
        matcher_obj = _clone_matcher_object_sample(obj_sample)
    else:
        if prepared is None or prepared["factor"] != factor:
            raise RuntimeError("invalid prepared shard state")
        # The prepared tensors were sampled/sliced once but Adam mutates local
        # translations.  Refresh only the two optimizer inputs before timing.
        for lane in range(factor):
            start = lane * prepared["local_h"]
            stop = start + prepared["local_h"]
            prepared["objects"][lane] = _slice_object_sample(
                obj_sample, start, stop
            )
        matcher_obj = obj_sample
    torch.cuda.synchronize()

    matcher_stage = "matcher_100step_scalar" if factor == 1 else f"matcher_100step_shard{factor}"
    with _variant_telemetry(name, output_root) as telemetry:
        with book.measure(matcher_stage, synchronize=True):
            if factor == 1:
                matched = scalar_matcher.forward(tmpl_sample, matcher_obj)
            else:
                matched = _run_shards(prepared)
    telemetry["matcher_only_s"] = book.summary()[matcher_stage]["total_s"]
    telemetry["factor"] = factor
    telemetry["global_h"] = int(obj_sample["trans_o2c_init"].shape[1])
    telemetry["local_h"] = int(
        obj_sample["trans_o2c_init"].shape[1] // factor
    )

    snapshot = _host_tensor_snapshot(matched)
    matcher_gate = (
        {"passed": True, "baseline": True}
        if baseline is None
        else _compare_matcher_snapshots(baseline, snapshot)
    )

    with book.measure("filter", synchronize=True):
        filtered = init_filter.forward(matched, deterministic_seed=filter_seed)
    _build_payloads(
        cfg=cfg,
        family=family,
        extra=tmpl_sample,
        filtered=filtered,
        obj_sample=matcher_obj,
        sink=sink,
        prod=prod,
        book=book,
    )
    telemetry["stages"] = book.summary()
    result = {
        "name": name,
        "factor": factor,
        "telemetry": telemetry,
        "matcher_exact": matcher_gate,
        "record_count": sink.record_count,
        "payload_bytes": sink.payload_bytes,
    }
    return result, snapshot


def _matcher_seconds(variant: dict[str, object]) -> float:
    return float(variant["telemetry"]["matcher_only_s"])


def run(args: argparse.Namespace) -> int:
    output_root = _validate_output_root(args.output_root)
    oracle_root = _safe_reference(args.oracle_root)
    gpu_gate = _assert_gpu(args.expected_gpu_uuid)
    if args.scenes < 1 or args.scenes > 8:
        raise ValueError("this small gate requires 1..8 scenes")
    if args.workers < 1 or args.workers > 30:
        raise ValueError("workers must stay within 1..30")

    init_tmpl = REPO_ROOT / "assets" / "hand" / "sharpa" / "init_tmpl" / f"{args.family}.npy"
    if not init_tmpl.is_file():
        raise ValueError(f"unknown Sharpa family: {args.family}")

    output_root.mkdir(parents=True, exist_ok=False)
    _write_json_create(output_root / "environment.json", _environment_report(args))
    oracle_before = _tree_sha_snapshot(oracle_root)
    _write_json_create(output_root / "oracle_snapshot_before.json", oracle_before)

    report: dict[str, object] = {
        "status": "running",
        "family": args.family,
        "scenes": args.scenes,
        "order": ["warmup", "scalar_a", "shard2", "shard4", "scalar_b"],
        "gpu_gate": gpu_gate,
        "loss_semantics": {
            "production": "sum_b(mean_global_H(mean_contacts(loss)))",
            "candidate_per_shard": "sum_bh(local mean_contacts(loss)) / global_H",
            "reason": "preserves exact 1/global_H gradient before Adam",
        },
        "gates": {},
        "variants": {},
    }

    prod = _import_production()
    cfg = _base_cfg(
        scenes=args.scenes,
        workers=args.workers,
        seed=args.seed,
        output_root=output_root,
    )
    cfg.tmpl_name = args.family
    cache_book = StageBook()
    with _variant_telemetry("object_cache", output_root) as cache_telemetry:
        blocks, object_fingerprints = _load_object_cache(cfg, prod, cache_book)
    cache_telemetry["stages"] = cache_book.summary()
    if len(blocks) != 1:
        raise RuntimeError(
            f"small gate expects one semantic scene block, got {len(blocks)}"
        )
    report["variants"]["object_cache"] = cache_telemetry

    obj_sample = _to_device(blocks[0], "cuda:0")
    b, global_h = obj_sample["trans_o2c_init"].shape[:2]
    if global_h != 8192:
        raise RuntimeError(f"expected official H=8192, got {global_h}")
    sample_key = _family_sample_key(cfg, args.family, blocks[0], prod)
    loader = _new_template_loader(cfg, args.family, prod)
    try:
        tmpl_sample = loader.get_batched_data(
            obj_sample["rot_o2c_init"].shape[:2],
            "cuda:0",
            sample_key=sample_key,
        )
    finally:
        loader.stop()
    torch.cuda.synchronize()
    pristine_fingerprints = {
        "object_block": object_fingerprints[0],
        "object_gpu": _sample_fingerprint(obj_sample),
        "template_gpu": _sample_fingerprint(tmpl_sample),
    }
    report["sample"] = {
        "b": int(b),
        "global_h": int(global_h),
        "sample_key": sample_key,
        "fingerprints_before": pristine_fingerprints,
    }

    scale_audit = _loss_and_adam_scale_audit(global_h, (2, 4, 8))
    report["gates"]["loss_and_adam_scale"] = scale_audit
    if not scale_audit["passed"]:
        report["status"] = "no_go_scale_audit"
        _write_json_create(output_root / "report.json", report)
        return 2

    scalar_env = prod["WarpCollisionEnv"]("cuda:0")
    scalar_env.load(obj_sample["col_plane"], obj_sample["col_mesh"])
    scalar_matcher = prod["HandObjMatcher"](cfg.op.matcher, "cuda:0", scalar_env)
    init_filter = prod["InitFilter"](cfg.op.filter, "cuda:0", scalar_env)
    filter_seed = prod["stable_seed"](
        int(cfg.tmpl_snapshot_seed), "filter", sample_key
    )

    warm_obj = _clone_matcher_object_sample(obj_sample)
    warm_book = StageBook()
    with _variant_telemetry("warmup", output_root) as warm_telemetry:
        with warm_book.measure("matcher_100step_scalar", synchronize=True):
            warm_result = scalar_matcher.forward(tmpl_sample, warm_obj)
    warm_telemetry["stages"] = warm_book.summary()
    del warm_result, warm_obj
    report["variants"]["warmup"] = warm_telemetry

    scalar_a, baseline = _run_variant(
        name="scalar_a",
        output_root=output_root,
        factor=1,
        scalar_matcher=scalar_matcher,
        prepared=None,
        tmpl_sample=tmpl_sample,
        obj_sample=obj_sample,
        init_filter=init_filter,
        filter_seed=filter_seed,
        cfg=cfg,
        family=args.family,
        prod=prod,
        baseline=None,
    )
    scalar_a["payload_exact"] = _compare_trees(
        oracle_root, output_root / "scalar_a" / "init_data", families=[args.family]
    )
    report["variants"]["scalar_a"] = scalar_a

    shard_variants: dict[int, dict[str, object]] = {}
    for factor in (2, 4):
        prep_started = time.perf_counter()
        prepared = _prepare_shards(
            factor=factor,
            tmpl_sample=tmpl_sample,
            obj_sample=obj_sample,
            cfg=cfg,
            prod=prod,
        )
        prepare_s = time.perf_counter() - prep_started
        variant, candidate = _run_variant(
            name=f"shard{factor}",
            output_root=output_root,
            factor=factor,
            scalar_matcher=scalar_matcher,
            prepared=prepared,
            tmpl_sample=tmpl_sample,
            obj_sample=obj_sample,
            init_filter=init_filter,
            filter_seed=filter_seed,
            cfg=cfg,
            family=args.family,
            prod=prod,
            baseline=baseline,
        )
        variant["prepare_shards_s"] = prepare_s
        variant["payload_exact"] = _compare_trees(
            oracle_root,
            output_root / f"shard{factor}" / "init_data",
            families=[args.family],
        )
        report["variants"][f"shard{factor}"] = variant
        shard_variants[factor] = variant
        del candidate, prepared

    scalar_b, scalar_b_snapshot = _run_variant(
        name="scalar_b",
        output_root=output_root,
        factor=1,
        scalar_matcher=scalar_matcher,
        prepared=None,
        tmpl_sample=tmpl_sample,
        obj_sample=obj_sample,
        init_filter=init_filter,
        filter_seed=filter_seed,
        cfg=cfg,
        family=args.family,
        prod=prod,
        baseline=baseline,
    )
    scalar_b["payload_exact"] = _compare_trees(
        oracle_root, output_root / "scalar_b" / "init_data", families=[args.family]
    )
    report["variants"]["scalar_b"] = scalar_b
    del scalar_b_snapshot

    scalar_mean = (_matcher_seconds(scalar_a) + _matcher_seconds(scalar_b)) / 2.0
    report["timings"] = {
        "scalar_a_matcher_s": _matcher_seconds(scalar_a),
        "scalar_b_matcher_s": _matcher_seconds(scalar_b),
        "scalar_bracket_mean_matcher_s": scalar_mean,
        "scalar_b_over_a": _matcher_seconds(scalar_b) / _matcher_seconds(scalar_a),
    }
    exact_and_faster = False
    for factor, variant in shard_variants.items():
        seconds = _matcher_seconds(variant)
        speedup = scalar_mean / seconds
        report["timings"][f"shard{factor}_matcher_s"] = seconds
        report["timings"][f"shard{factor}_speedup"] = speedup
        exact = bool(variant["matcher_exact"]["passed"]) and bool(
            variant["payload_exact"]["passed"]
        )
        exact_and_faster |= exact and speedup > 1.0

    first_gates_pass = all(
        bool(variant["matcher_exact"]["passed"])
        and bool(variant["payload_exact"]["passed"])
        for variant in shard_variants.values()
    )
    if first_gates_pass and exact_and_faster:
        report["order"].append("shard8")
        prep_started = time.perf_counter()
        prepared8 = _prepare_shards(
            factor=8,
            tmpl_sample=tmpl_sample,
            obj_sample=obj_sample,
            cfg=cfg,
            prod=prod,
        )
        variant8, candidate8 = _run_variant(
            name="shard8",
            output_root=output_root,
            factor=8,
            scalar_matcher=scalar_matcher,
            prepared=prepared8,
            tmpl_sample=tmpl_sample,
            obj_sample=obj_sample,
            init_filter=init_filter,
            filter_seed=filter_seed,
            cfg=cfg,
            family=args.family,
            prod=prod,
            baseline=baseline,
        )
        variant8["prepare_shards_s"] = time.perf_counter() - prep_started
        variant8["payload_exact"] = _compare_trees(
            oracle_root,
            output_root / "shard8" / "init_data",
            families=[args.family],
        )
        report["variants"]["shard8"] = variant8
        report["timings"]["shard8_matcher_s"] = _matcher_seconds(variant8)
        report["timings"]["shard8_speedup"] = scalar_mean / _matcher_seconds(variant8)
        del candidate8, prepared8

    sample_after = {
        "object_block": _object_block_fingerprint(blocks[0]),
        "object_gpu": _sample_fingerprint(obj_sample),
        "template_gpu": _sample_fingerprint(tmpl_sample),
    }
    oracle_after = _tree_sha_snapshot(oracle_root)
    invariants = {
        "samples_immutable": sample_after == pristine_fingerprints,
        "oracle_immutable": oracle_after == oracle_before,
        "gpu_uuid_still_expected": _normal_uuid(
            torch.cuda.get_device_properties(0).uuid
        )
        == _normal_uuid(args.expected_gpu_uuid),
    }
    report["sample"]["fingerprints_after"] = sample_after
    report["gates"]["invariants"] = {"passed": all(invariants.values()), **invariants}

    all_variants_exact = bool(scalar_a["payload_exact"]["passed"]) and bool(
        scalar_b["payload_exact"]["passed"]
    )
    for key, variant in report["variants"].items():
        if not key.startswith("shard"):
            continue
        all_variants_exact &= bool(variant["matcher_exact"]["passed"]) and bool(
            variant["payload_exact"]["passed"]
        )
    report["status"] = (
        "go_exact_timing"
        if all_variants_exact and all(invariants.values())
        else "no_go_exactness"
    )
    _write_json_create(output_root / "report.json", report)
    return 0 if report["status"] == "go_exact_timing" else 3


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--oracle-root", required=True, type=Path)
    parser.add_argument("--family", default=DEFAULT_FAMILY)
    parser.add_argument("--scenes", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--expected-gpu-uuid", default=DEFAULT_GPU_UUID)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
