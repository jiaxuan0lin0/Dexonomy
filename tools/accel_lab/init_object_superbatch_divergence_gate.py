#!/usr/bin/env python3
"""Locate the first raw divergence caused by widening Sharpa init B10 to B20.

This is a lab-only, one-step scientific gate.  It keeps two independently
sampled canonical B10 blocks and compares four execution shapes:

* reference: every operation is executed independently at B10;
* full_b20: every operation is executed once at B20;
* separate_pre_b20_query: B10 Torch arithmetic, one B20 Warp mesh query;
* b20_pre_separate_query: B20 Torch arithmetic, two independent B10 queries.

The split variants identify whether the first changed gradient comes from the
Torch batched matmul/reduction shape or from widening Warp's mesh query.  No
production file or original template is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from dexonomy.util.torch_util import (
    torch_matrix_to_quaternion,
    torch_quaternion_to_matrix,
    torch_transform_points,
)
from tools.accel_lab.init_exact_lab import (
    ALLOWED_OUTPUT_ROOT,
    _base_cfg,
    _family_sample_key,
    _import_production,
    _load_object_cache,
    _new_template_loader,
    _to_device,
    _validate_output_root,
    _write_json_create,
    StageBook,
)
from tools.accel_lab.init_object_superbatch_gate import (
    CANONICAL_B,
    DEFAULT_FAMILY,
    DEFAULT_GPU_UUID,
    OFFICIAL_H,
    _assert_gpu,
    _combine_object_blocks,
    _combine_template_blocks,
)


STAGE_ORDER = (
    "initial_q",
    "initial_t",
    "opt_r",
    "h_cpn_o",
    "o_cp_o",
    "o_cn_o",
    "loss_dist",
    "loss_normal",
    "q_grad",
    "t_grad",
)


def _raw(value: torch.Tensor) -> tuple[dict[str, Any], bytes]:
    host = value.detach().cpu().contiguous()
    raw = host.numpy().tobytes(order="C")
    return (
        {
            "shape": list(host.shape),
            "dtype": str(host.dtype),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        raw,
    )


def _capture(mapping: dict[str, torch.Tensor]) -> dict[str, tuple[dict, bytes]]:
    if tuple(mapping) != STAGE_ORDER:
        raise RuntimeError(f"unexpected capture order: {tuple(mapping)}")
    return {name: _raw(value) for name, value in mapping.items()}


def _one_block(
    obj: dict[str, Any],
    tmpl: dict[str, Any],
    coll_env: Any,
) -> dict[str, tuple[dict, bytes]]:
    obj = _to_device(obj, "cuda:0")
    tmpl = _to_device(tmpl, "cuda:0")
    coll_env.load(obj["col_plane"], obj["col_mesh"])
    q = torch_matrix_to_quaternion(obj["rot_o2c_init"]).detach().requires_grad_(True)
    t = obj["trans_o2c_init"].detach().requires_grad_(True)
    b, h = t.shape[:2]
    if (int(b), int(h)) != (CANONICAL_B, OFFICIAL_H):
        raise RuntimeError(f"reference is not B10x8192: {tuple(t.shape)}")
    scale = obj["obj_scale"].view(b, 1, 1, 3)
    opt_r = torch_quaternion_to_matrix(q)
    h_cpn_o = torch_transform_points(
        tmpl["hand_cpn_c"], opt_r, t.view(b, h, 1, 3), 1 / scale
    )
    o_cp_o, o_cn_o = coll_env.query_point(h_cpn_o[..., :3])
    loss_dist = ((scale * (o_cp_o - h_cpn_o[..., :3])) ** 2).sum(dim=-1)
    loss_normal = ((o_cn_o - h_cpn_o[..., 3:]) ** 2).sum(dim=-1)
    loss = (1000 * loss_dist + loss_normal).mean(dim=-1).mean(dim=-1).sum()
    loss.backward()
    torch.cuda.synchronize()
    return _capture(
        {
            "initial_q": q,
            "initial_t": t,
            "opt_r": opt_r,
            "h_cpn_o": h_cpn_o,
            "o_cp_o": o_cp_o,
            "o_cn_o": o_cn_o,
            "loss_dist": loss_dist,
            "loss_normal": loss_normal,
            "q_grad": q.grad,
            "t_grad": t.grad,
        }
    )


def _full_b20(
    objects: Sequence[dict[str, Any]],
    templates: Sequence[dict[str, Any]],
    coll_env: Any,
    prod: dict[str, Any],
) -> list[dict[str, tuple[dict, bytes]]]:
    obj = _to_device(_combine_object_blocks(objects), "cuda:0")
    tmpl = _to_device(_combine_template_blocks(templates), "cuda:0")
    coll_env.load(obj["col_plane"], obj["col_mesh"])
    q = torch_matrix_to_quaternion(obj["rot_o2c_init"]).detach().requires_grad_(True)
    t = obj["trans_o2c_init"].detach().requires_grad_(True)
    b, h = t.shape[:2]
    scale = obj["obj_scale"].view(b, 1, 1, 3)
    opt_r = torch_quaternion_to_matrix(q)
    h_cpn_o = torch_transform_points(
        tmpl["hand_cpn_c"], opt_r, t.view(b, h, 1, 3), 1 / scale
    )
    o_cp_o, o_cn_o = coll_env.query_point(h_cpn_o[..., :3])
    loss_dist = ((scale * (o_cp_o - h_cpn_o[..., :3])) ** 2).sum(dim=-1)
    loss_normal = ((o_cn_o - h_cpn_o[..., 3:]) ** 2).sum(dim=-1)
    loss = (1000 * loss_dist + loss_normal).mean(dim=-1).mean(dim=-1).sum()
    loss.backward()
    torch.cuda.synchronize()
    fields = {
        "initial_q": q,
        "initial_t": t,
        "opt_r": opt_r,
        "h_cpn_o": h_cpn_o,
        "o_cp_o": o_cp_o,
        "o_cn_o": o_cn_o,
        "loss_dist": loss_dist,
        "loss_normal": loss_normal,
        "q_grad": q.grad,
        "t_grad": t.grad,
    }
    return [_capture({name: value[i * 10 : (i + 1) * 10] for name, value in fields.items()}) for i in range(2)]


def _separate_pre_b20_query(
    objects: Sequence[dict[str, Any]],
    templates: Sequence[dict[str, Any]],
    coll_env: Any,
) -> list[dict[str, tuple[dict, bytes]]]:
    objs = [_to_device(value, "cuda:0") for value in objects]
    tmpls = [_to_device(value, "cuda:0") for value in templates]
    qs: list[torch.Tensor] = []
    ts: list[torch.Tensor] = []
    rots: list[torch.Tensor] = []
    points: list[torch.Tensor] = []
    scales: list[torch.Tensor] = []
    for obj, tmpl in zip(objs, tmpls):
        q = torch_matrix_to_quaternion(obj["rot_o2c_init"]).detach().requires_grad_(True)
        t = obj["trans_o2c_init"].detach().requires_grad_(True)
        scale = obj["obj_scale"].view(CANONICAL_B, 1, 1, 3)
        rot = torch_quaternion_to_matrix(q)
        point = torch_transform_points(
            tmpl["hand_cpn_c"], rot, t.view(CANONICAL_B, OFFICIAL_H, 1, 3), 1 / scale
        )
        qs.append(q); ts.append(t); rots.append(rot); points.append(point); scales.append(scale)
    combined_obj = _combine_object_blocks(objects)
    coll_env.load(combined_obj["col_plane"], combined_obj["col_mesh"])
    combined_points = torch.cat(points, dim=0)
    combined_cp, combined_cn = coll_env.query_point(combined_points[..., :3])
    cps = list(combined_cp.split(CANONICAL_B, dim=0))
    cns = list(combined_cn.split(CANONICAL_B, dim=0))
    dists = []
    normals = []
    losses = []
    for point, cp, cn, scale in zip(points, cps, cns, scales):
        dist = ((scale * (cp - point[..., :3])) ** 2).sum(dim=-1)
        normal = ((cn - point[..., 3:]) ** 2).sum(dim=-1)
        dists.append(dist); normals.append(normal)
        losses.append((1000 * dist + normal).mean(dim=-1).mean(dim=-1).sum())
    torch.autograd.backward(losses)
    torch.cuda.synchronize()
    return [
        _capture(
            {
                "initial_q": qs[i], "initial_t": ts[i], "opt_r": rots[i],
                "h_cpn_o": points[i], "o_cp_o": cps[i], "o_cn_o": cns[i],
                "loss_dist": dists[i], "loss_normal": normals[i],
                "q_grad": qs[i].grad, "t_grad": ts[i].grad,
            }
        )
        for i in range(2)
    ]


def _b20_pre_separate_query(
    objects: Sequence[dict[str, Any]],
    templates: Sequence[dict[str, Any]],
    envs: Sequence[Any],
) -> list[dict[str, tuple[dict, bytes]]]:
    obj = _to_device(_combine_object_blocks(objects), "cuda:0")
    tmpl = _to_device(_combine_template_blocks(templates), "cuda:0")
    q = torch_matrix_to_quaternion(obj["rot_o2c_init"]).detach().requires_grad_(True)
    t = obj["trans_o2c_init"].detach().requires_grad_(True)
    scale = obj["obj_scale"].view(20, 1, 1, 3)
    opt_r = torch_quaternion_to_matrix(q)
    points = torch_transform_points(
        tmpl["hand_cpn_c"], opt_r, t.view(20, OFFICIAL_H, 1, 3), 1 / scale
    )
    cps = []
    cns = []
    for index, env in enumerate(envs):
        local_obj = _to_device(objects[index], "cuda:0")
        env.load(local_obj["col_plane"], local_obj["col_mesh"])
        cp, cn = env.query_point(points[index * 10 : (index + 1) * 10, ..., :3])
        cps.append(cp); cns.append(cn)
    cp = torch.cat(cps, dim=0)
    cn = torch.cat(cns, dim=0)
    loss_dist = ((scale * (cp - points[..., :3])) ** 2).sum(dim=-1)
    loss_normal = ((cn - points[..., 3:]) ** 2).sum(dim=-1)
    loss = (1000 * loss_dist + loss_normal).mean(dim=-1).mean(dim=-1).sum()
    loss.backward()
    torch.cuda.synchronize()
    fields = {
        "initial_q": q, "initial_t": t, "opt_r": opt_r, "h_cpn_o": points,
        "o_cp_o": cp, "o_cn_o": cn, "loss_dist": loss_dist,
        "loss_normal": loss_normal, "q_grad": q.grad, "t_grad": t.grad,
    }
    return [_capture({name: value[i * 10 : (i + 1) * 10] for name, value in fields.items()}) for i in range(2)]


def _compare(
    reference: Sequence[dict[str, tuple[dict, bytes]]],
    candidate: Sequence[dict[str, tuple[dict, bytes]]],
) -> dict[str, Any]:
    stages: dict[str, Any] = {}
    first = None
    all_exact = True
    for stage in STAGE_ORDER:
        blocks = []
        for block_id in range(2):
            left_meta, left_raw = reference[block_id][stage]
            right_meta, right_raw = candidate[block_id][stage]
            exact = left_meta == right_meta and left_raw == right_raw
            all_exact &= exact
            detail: dict[str, Any] = {"block": block_id, "raw_exact": exact}
            if not exact:
                left = np.frombuffer(left_raw, dtype=np.dtype(left_meta["dtype"].replace("torch.", "")))
                right = np.frombuffer(right_raw, dtype=np.dtype(right_meta["dtype"].replace("torch.", "")))
                delta = np.abs(left.astype(np.float64) - right.astype(np.float64))
                ids = np.flatnonzero(left.view(np.uint8) != right.view(np.uint8))
                detail.update(
                    first_byte=int(ids[0]) if len(ids) else None,
                    mismatch_bytes=int(len(ids)),
                    max_abs=float(delta.max(initial=0.0)),
                )
                if first is None:
                    first = {"stage": stage, **detail}
            blocks.append(detail)
        stages[stage] = {"passed": all(item["raw_exact"] for item in blocks), "blocks": blocks}
    return {"passed": all_exact, "first_divergence": first, "stages": stages}


def run(args: argparse.Namespace) -> int:
    output = _validate_output_root(args.output_root)
    gpu = _assert_gpu(args.expected_gpu_uuid)
    output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "status": "running", "kind": "dexonomy_init_b20_divergence_gate",
        "gpu": gpu, "family": args.family, "scenes": 20,
        "h": OFFICIAL_H, "steps": 1,
    }
    try:
        prod = _import_production()
        cfg = _base_cfg(scenes=20, workers=args.workers, seed=args.seed, output_root=output)
        cfg.tmpl_name = args.family
        book = StageBook()
        objects, fingerprints = _load_object_cache(cfg, prod, book)
        if len(objects) != 2:
            raise RuntimeError(f"expected two B10 blocks, got {len(objects)}")
        loader = _new_template_loader(cfg, args.family, prod)
        templates = []
        try:
            for obj in objects:
                key = _family_sample_key(cfg, args.family, obj, prod)
                templates.append(loader.get_batched_data(obj["rot_o2c_init"].shape[:2], "cpu", sample_key=key))
        finally:
            loader.stop()
        reference_env = prod["WarpCollisionEnv"]("cuda:0")
        reference = [_one_block(obj, tmpl, reference_env) for obj, tmpl in zip(objects, templates)]
        full = _full_b20(objects, templates, prod["WarpCollisionEnv"]("cuda:0"), prod)
        separate_pre = _separate_pre_b20_query(objects, templates, prod["WarpCollisionEnv"]("cuda:0"))
        separate_query = _b20_pre_separate_query(
            objects, templates,
            [prod["WarpCollisionEnv"]("cuda:0"), prod["WarpCollisionEnv"]("cuda:0")],
        )
        report["comparisons"] = {
            "full_b20": _compare(reference, full),
            "separate_pre_b20_query": _compare(reference, separate_pre),
            "b20_pre_separate_query": _compare(reference, separate_query),
        }
        report["object_fingerprints"] = fingerprints
        report["status"] = "scientific_complete"
        return 0
    except BaseException as exc:
        report["status"] = "error"
        report["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        raise
    finally:
        _write_json_create(output / "report.json", report)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--family", default=DEFAULT_FAMILY)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--expected-gpu-uuid", default=DEFAULT_GPU_UUID)
    args = parser.parse_args()
    args.output_root = args.output_root.resolve()
    if args.workers < 1 or args.workers > 30:
        raise ValueError("workers must be in 1..30")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
