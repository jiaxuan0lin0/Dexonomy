#!/usr/bin/env python3
"""Full-100-step exact gate for a B20-only Warp query broker.

Two canonical Sharpa B10 lanes retain independent Torch arithmetic, loss
reductions, autograd graphs, Adam objects and update order.  At each of the
100 official matcher steps, only their already-computed contact query points
are concatenated for one B20 ``WarpCollisionEnv.query_point`` call and split
back into the original B10 order.  The shared custom-autograd query therefore
also executes one combined Warp adjoint launch during backward.

The gate compares step 0/1/49/98 q/t gradients and post-Adam states, final
step q/t/loss tensors, every filtered field and complete logical .npy payload
bytes.  Runtime order is warm(reference+hybrid), reference-A, hybrid-A,
hybrid-B, reference-B.  This file is lab-only and never writes production
initialization data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
import time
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
    torch_multiply_pose,
    torch_normalize_vector,
    torch_quaternion_to_matrix,
    torch_transform_points,
)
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
from tools.accel_lab.init_filter_lazy_index_gate import _compare_filtered_tensors
from tools.accel_lab.init_object_superbatch_gate import (
    AuditedMatcher,
    CANONICAL_B,
    CHECKPOINT_STEPS,
    DEFAULT_FAMILY,
    DEFAULT_GPU_UUID,
    MemoryPayloadSink,
    OFFICIAL_H,
    OFFICIAL_OPT_STEPS,
    RawCheckpointRecorder,
    _combine_object_blocks,
    _compare_checkpoints,
    _compare_payload_records,
    _mapping_fingerprint,
    _merge_checkpoint_recorders,
    _normal_uuid,
    _record_identity,
    _sha256_file,
)


def _assert_gpu(expected_uuid: str) -> dict[str, object]:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("gate requires exactly one visible CUDA device")
    # Slurm remaps the one GPU assigned to this child step to logical 0;
    # the physical board is pinned by UUID immediately below.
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


def _capture_pair(
    recorder: RawCheckpointRecorder | None,
    label: str,
    **fields: Sequence[torch.Tensor],
) -> None:
    if recorder is None:
        return
    combined = {}
    for key, values in fields.items():
        if len(values) != 2:
            raise ValueError(f"checkpoint {label}/{key} does not have two lanes")
        combined[key] = torch.cat(tuple(values), dim=0)
    recorder.capture(label, **combined)


def _postprocess_lane(
    *,
    q: torch.Tensor,
    t: torch.Tensor,
    tmpl: dict[str, Any],
    obj: dict[str, Any],
    h_cpn_o: torch.Tensor,
    o_cp_o: torch.Tensor,
    o_cn_o: torch.Tensor,
    loss_dist: torch.Tensor,
    loss_normal: torch.Tensor,
    device: str,
) -> dict[str, torch.Tensor]:
    b, h = t.shape[:-1]
    if (int(b), int(h)) != (CANONICAL_B, OFFICIAL_H):
        raise RuntimeError(f"lane shape is not B10x8192: {tuple(t.shape)}")
    obj_scale = obj["obj_scale"].view(b, 1, 1, 3)
    quat_so2c = torch_normalize_vector(q)
    rot_so2c = torch_quaternion_to_matrix(quat_so2c)
    trans_so2c = t.view(b, h, 1, 3) * obj_scale
    pose_w2so = obj["pose_w2so"]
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
    rot_c2h = tmpl["rot_c2h"]
    trans_c2h = tmpl["trans_c2h"].unsqueeze(-2)
    rot_w2h, trans_w2h = torch_multiply_pose(
        rot_w2c, trans_w2c, rot_c2h, trans_c2h
    )
    quat_w2h = torch_matrix_to_quaternion(rot_w2h)
    trans_w2h = trans_w2h.squeeze(-2)
    return {
        "loss_normal": loss_normal.view(b * h, -1),
        "loss_dist": loss_dist.view(b * h, -1),
        "grasp_pose": torch.cat([trans_w2h, quat_w2h], dim=-1).view(b * h, 7),
        "hand_cpn_w": h_cpn_w.view(b * h, -1, 6),
        "hand_skt_h": tmpl["hand_skt_h"].view(b * h, -1, 3),
        "grasp_qpos": tmpl["grasp_qpos"][..., 7:].view(b * h, -1),
        "n_evo": tmpl["n_evo"].view(b * h),
        "obj_cp_w": o_cp_w.view(b * h, -1, 3),
        "obj_cn_w": o_cn_w.view(b * h, -1, 3),
        "obj_scale": obj_scale.repeat(1, h, 1, 1).view(b * h, 3),
        "obj_id": torch.arange(b * h, device=device) // h,
        "obj_pose": pose_w2so.repeat_interleave(h, dim=0),
        "ext_center": obj["ext_center"].repeat_interleave(h, dim=0),
        "ext_wrench": obj["ext_wrench"].repeat_interleave(h, dim=0),
    }


class HybridQueryB20Matcher:
    """Two independent B10 Torch/Adam lanes with one B20 Warp query."""

    def __init__(self, cfg: Any, device: str, coll_env: Any):
        self.cfg = cfg
        self.device = device
        self.coll_env = coll_env

    def forward(
        self,
        templates: Sequence[dict[str, Any]],
        objects: Sequence[dict[str, Any]],
        recorder: RawCheckpointRecorder | None = None,
    ) -> list[dict[str, torch.Tensor]]:
        if len(templates) != 2 or len(objects) != 2:
            raise ValueError("hybrid query matcher requires exactly two B10 lanes")
        qs = [torch_matrix_to_quaternion(obj["rot_o2c_init"]) for obj in objects]
        ts = [obj["trans_o2c_init"] for obj in objects]
        for value in (*qs, *ts):
            value.requires_grad_()
        optimizers = [
            torch.optim.Adam(
                [{"params": qs[lane], "lr": 1e-2}, {"params": ts[lane], "lr": 1e-2}]
            )
            for lane in range(2)
        ]
        scales = [obj["obj_scale"].view(CANONICAL_B, 1, 1, 3) for obj in objects]
        _capture_pair(recorder, "initial", q=qs, t=ts)

        final_points: list[torch.Tensor] = []
        final_cp: list[torch.Tensor] = []
        final_cn: list[torch.Tensor] = []
        final_dist: list[torch.Tensor] = []
        final_normal: list[torch.Tensor] = []
        for step in range(self.cfg.opt_step):
            for optimizer in optimizers:
                optimizer.zero_grad()
            points = []
            for lane in range(2):
                rot = torch_quaternion_to_matrix(qs[lane])
                points.append(
                    torch_transform_points(
                        templates[lane]["hand_cpn_c"],
                        rot,
                        ts[lane].view(CANONICAL_B, OFFICIAL_H, 1, 3),
                        1 / scales[lane],
                    )
                )

            combined_points = torch.cat(points, dim=0)
            combined_cp, combined_cn = self.coll_env.query_point(
                combined_points[..., :3]
            )
            cps = list(combined_cp.split(CANONICAL_B, dim=0))
            cns = list(combined_cn.split(CANONICAL_B, dim=0))
            dists = []
            normals = []
            losses = []
            for lane in range(2):
                dist = (
                    (scales[lane] * (cps[lane] - points[lane][..., :3])) ** 2
                ).sum(dim=-1)
                normal = ((cns[lane] - points[lane][..., 3:]) ** 2).sum(dim=-1)
                dists.append(dist)
                normals.append(normal)
                losses.append(
                    (1000 * dist + normal).mean(dim=-1).mean(dim=-1).sum()
                )
            if step == self.cfg.opt_step - 1:
                _capture_pair(
                    recorder,
                    "final_step_99",
                    q=qs,
                    t=ts,
                    loss_dist=dists,
                    loss_normal=normals,
                )
                final_points = points
                final_cp = cps
                final_cn = cns
                final_dist = dists
                final_normal = normals
                break
            # The one-step isolation gate proved this multi-root backward keeps
            # both B10 q/t gradients raw-identical while the Warp custom
            # autograd node performs one B20 adjoint launch.
            torch.autograd.backward(losses)
            if step in CHECKPOINT_STEPS:
                _capture_pair(
                    recorder,
                    f"step_{step:02d}_grad",
                    q_grad=[value.grad for value in qs],
                    t_grad=[value.grad for value in ts],
                )
            for optimizer in optimizers:
                optimizer.step()
            if step in CHECKPOINT_STEPS:
                _capture_pair(recorder, f"step_{step:02d}_post", q=qs, t=ts)

        return [
            _postprocess_lane(
                q=qs[lane],
                t=ts[lane],
                tmpl=templates[lane],
                obj=objects[lane],
                h_cpn_o=final_points[lane],
                o_cp_o=final_cp[lane],
                o_cn_o=final_cn[lane],
                loss_dist=final_dist[lane],
                loss_normal=final_normal[lane],
                device=self.device,
            )
            for lane in range(2)
        ]


def _static_source_audit() -> dict[str, object]:
    paths = {
        "gen_init": REPO_ROOT / "dexonomy" / "op" / "gen_init.py",
        "warp_util": REPO_ROOT / "dexonomy" / "util" / "warp_util.py",
        "one_step_gate": REPO_ROOT
        / "tools"
        / "accel_lab"
        / "init_object_superbatch_divergence_gate.py",
    }
    texts = {name: path.read_text() for name, path in paths.items()}
    checks = {
        "official_100step_loop": "for i in range(self.cfg.opt_step)" in texts["gen_init"],
        "official_last_step_has_no_adam": "if i == self.cfg.opt_step - 1:\n                break"
        in texts["gen_init"],
        "official_loss_reduction": ".mean(dim=-1).mean(dim=-1).sum()"
        in texts["gen_init"],
        "warp_query_uses_b_axis": "bid = tid // single_batch_num"
        in texts["warp_util"],
        "warp_query_launch_is_shape_generic": "dim=b * h * n"
        in texts["warp_util"],
        "one_step_exact_variant_present": "_separate_pre_b20_query"
        in texts["one_step_gate"],
        "one_step_combines_only_query_points": "combined_points = torch.cat(points, dim=0)"
        in texts["one_step_gate"],
        "one_step_keeps_lane_losses": "torch.autograd.backward(losses)"
        in texts["one_step_gate"],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "source_sha256": {name: _sha256_file(path) for name, path in paths.items()},
        "semantic_boundary": {
            "combined": "only Warp query input/output and its autograd node",
            "independent_per_b10": [
                "template RNG/sample",
                "q/t tensors",
                "quaternion and point Torch arithmetic",
                "loss arithmetic and reductions",
                "Adam state and step order",
                "filter RNG/order and payload publication order",
            ],
        },
    }


def _cpu_smoke() -> dict[str, object]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(8817)
    initial = [
        torch.randn((10, 32, 4), generator=generator),
        torch.randn((10, 32, 4), generator=generator),
    ]
    constants = [
        torch.randn((10, 32, 4), generator=generator),
        torch.randn((10, 32, 4), generator=generator),
    ]
    checkpoints = (0, 1, 49, 98)

    def reference_lane(source, constant):
        value = source.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([value], lr=1e-2)
        captures = {}
        for step in range(100):
            optimizer.zero_grad()
            point = value * constant + 0.25
            # Stand-in for a deterministic elementwise query.  Reference calls
            # it on B10, while hybrid calls it once on concatenated B20.
            queried = point.square() - point * 0.125
            loss = queried.square().mean(dim=-1).mean(dim=-1).sum()
            if step == 99:
                captures["final"] = value.detach().clone()
                break
            loss.backward()
            if step in checkpoints:
                captures[f"g{step}"] = value.grad.detach().clone()
            optimizer.step()
            if step in checkpoints:
                captures[f"p{step}"] = value.detach().clone()
        return value.detach(), captures

    reference = [reference_lane(initial[i], constants[i]) for i in range(2)]
    values = [value.clone().requires_grad_(True) for value in initial]
    optimizers = [torch.optim.Adam([value], lr=1e-2) for value in values]
    hybrid_captures = [{}, {}]
    for step in range(100):
        for optimizer in optimizers:
            optimizer.zero_grad()
        points = [values[i] * constants[i] + 0.25 for i in range(2)]
        combined = torch.cat(points, dim=0)
        queried = combined.square() - combined * 0.125
        splits = queried.split(10, dim=0)
        losses = [split.square().mean(dim=-1).mean(dim=-1).sum() for split in splits]
        if step == 99:
            for lane in range(2):
                hybrid_captures[lane]["final"] = values[lane].detach().clone()
            break
        torch.autograd.backward(losses)
        if step in checkpoints:
            for lane in range(2):
                hybrid_captures[lane][f"g{step}"] = values[lane].grad.detach().clone()
        for optimizer in optimizers:
            optimizer.step()
        if step in checkpoints:
            for lane in range(2):
                hybrid_captures[lane][f"p{step}"] = values[lane].detach().clone()
    exact = True
    comparisons = 0
    for lane in range(2):
        ref_final, ref_capture = reference[lane]
        exact &= torch.equal(ref_final, values[lane].detach())
        for key in ref_capture:
            comparisons += 1
            exact &= torch.equal(ref_capture[key], hybrid_captures[lane][key])
    checks = {
        "two_independent_adam_states": optimizers[0] is not optimizers[1],
        "full_100step_raw_exact": bool(exact),
        "checkpoint_comparisons_nonzero": comparisons == 18,
        "official_checkpoint_steps": checkpoints == CHECKPOINT_STEPS,
    }
    return {"passed": all(checks.values()), "checks": checks, "comparisons": comparisons}


def _launcher() -> str:
    python = (
        REPO_ROOT.parent.parent
        / "miniconda3"
        / "envs"
        / "dexonomy-gpu"
        / "bin"
        / "python"
    )
    tool = REPO_ROOT / "tools" / "accel_lab" / "init_hybrid_query_b20_gate.py"
    output = ALLOWED_OUTPUT_ROOT / "init_hybrid_query_b20_job62495_runtime_r1"
    return (
        "srun --jobid=62495 --overlap --exact -w crane5 -N1 -n1 "
        "--cpus-per-task=8 --mem=128G --gres=gpu:1 "
        "bash -lc '"
        f"{python} {tool} --output-root {output} --workers 8'"
    )


def _run_static(args: argparse.Namespace) -> int:
    output = _validate_output_root(args.output_root)
    output.mkdir(parents=True, exist_ok=False)
    source = _static_source_audit()
    cpu = _cpu_smoke()
    report = {
        "kind": "dexonomy_init_hybrid_query_b20_static_gate",
        "status": "static_pass" if source["passed"] and cpu["passed"] else "static_fail",
        "source_audit": source,
        "cpu_smoke": cpu,
        "launcher_not_executed": _launcher(),
        "estimated_one_gpu_wall": "3-6 minutes",
    }
    _write_json_create(output / "report.json", report)
    return 0 if report["status"] == "static_pass" else 2


class GateRunner:
    def __init__(
        self,
        *,
        cfg: Any,
        family: str,
        objects: Sequence[dict[str, Any]],
        templates: Sequence[dict[str, Any]],
        sample_keys: Sequence[str],
        prod: dict[str, Any],
    ):
        self.cfg = cfg
        self.family = family
        self.objects = tuple(objects)
        self.templates = tuple(templates)
        self.sample_keys = tuple(sample_keys)
        self.prod = prod
        self.device = "cuda:0"
        self.reference_env = prod["WarpCollisionEnv"](self.device)
        self.hybrid_env = prod["WarpCollisionEnv"](self.device)
        self.reference_filter = prod["InitFilter"](
            cfg.op.filter, self.device, self.reference_env
        )
        self.hybrid_filter = prod["InitFilter"](
            cfg.op.filter, self.device, self.hybrid_env
        )

    def _filter_payload(
        self,
        *,
        matched: Sequence[dict[str, torch.Tensor]],
        gpu_objects: Sequence[dict[str, Any]],
        filter_obj: Any,
        env: Any,
        sink: MemoryPayloadSink,
        book: StageBook,
    ) -> list[dict[str, torch.Tensor]]:
        filtered_outputs = []
        for lane in range(2):
            with book.measure("filter_collision_load", synchronize=True):
                env.load(
                    gpu_objects[lane]["col_plane"], gpu_objects[lane]["col_mesh"]
                )
            seed = self.prod["stable_seed"](
                int(self.cfg.tmpl_snapshot_seed), "filter", self.sample_keys[lane]
            )
            with book.measure("filter_b10", synchronize=True):
                filtered = filter_obj.forward(
                    dict(matched[lane]), deterministic_seed=seed
                )
            with book.measure("complete_payload", synchronize=True):
                _build_payloads(
                    cfg=self.cfg,
                    family=self.family,
                    extra=self.templates[lane],
                    filtered=filtered,
                    obj_sample=gpu_objects[lane],
                    sink=sink,
                    prod=self.prod,
                    book=book,
                )
            filtered_outputs.append(filtered)
        return filtered_outputs

    def execute(
        self, *, hybrid: bool, capture: bool
    ) -> tuple[dict[str, object], list[dict[str, torch.Tensor]], MemoryPayloadSink, dict]:
        book = StageBook()
        sink = MemoryPayloadSink()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with book.measure("h2d", synchronize=True):
            gpu_objects = [_to_device(value, self.device) for value in self.objects]
            gpu_templates = [_to_device(value, self.device) for value in self.templates]
        if hybrid:
            planes = [value["col_plane"] for value in gpu_objects]
            if all(value is None for value in planes):
                combined_plane = None
            elif any(value is None for value in planes):
                raise RuntimeError("cannot combine mixed plane/no-plane B10 lanes")
            else:
                combined_plane = torch.cat(planes, dim=0).contiguous()
            combined_mesh = [
                mesh for value in gpu_objects for mesh in value["col_mesh"]
            ]
            with book.measure("matcher_collision_load", synchronize=True):
                self.hybrid_env.load(
                    combined_plane,
                    combined_mesh,
                )
            recorder = RawCheckpointRecorder((0, 1)) if capture else None
            matcher = HybridQueryB20Matcher(
                self.cfg.op.matcher, self.device, self.hybrid_env
            )
            with book.measure("matcher_100step", synchronize=True):
                matched = matcher.forward(gpu_templates, gpu_objects, recorder)
            checkpoints = recorder.raw if recorder is not None else {}
            filtered = self._filter_payload(
                matched=matched,
                gpu_objects=gpu_objects,
                filter_obj=self.hybrid_filter,
                env=self.hybrid_env,
                sink=sink,
                book=book,
            )
        else:
            matched = []
            recorders = []
            for lane in range(2):
                with book.measure("matcher_collision_load", synchronize=True):
                    self.reference_env.load(
                        gpu_objects[lane]["col_plane"], gpu_objects[lane]["col_mesh"]
                    )
                if capture:
                    recorder = RawCheckpointRecorder((lane,))
                    matcher = AuditedMatcher(
                        self.cfg.op.matcher, self.device, self.reference_env
                    )
                    with book.measure("matcher_100step", synchronize=True):
                        matched.append(
                            matcher.forward(
                                gpu_templates[lane], gpu_objects[lane], recorder
                            )
                        )
                    recorders.append(recorder)
                else:
                    matcher = self.prod["HandObjMatcher"](
                        self.cfg.op.matcher, self.device, self.reference_env
                    )
                    with book.measure("matcher_100step", synchronize=True):
                        matched.append(
                            matcher.forward(gpu_templates[lane], gpu_objects[lane])
                        )
            checkpoints = (
                _merge_checkpoint_recorders(recorders) if capture else {}
            )
            filtered = self._filter_payload(
                matched=matched,
                gpu_objects=gpu_objects,
                filter_obj=self.reference_filter,
                env=self.reference_env,
                sink=sink,
                book=book,
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        expected = 20 * int(self.cfg.op.filter.general.n_final)
        if sink.record_count != expected:
            raise RuntimeError(f"payload count {sink.record_count} != {expected}")
        return (
            {
                "kind": "hybrid_b20_query" if hybrid else "reference_two_b10",
                "elapsed_s": elapsed,
                "stages": book.summary(),
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                "record_identity": _record_identity(sink.records),
            },
            filtered,
            sink,
            checkpoints,
        )


def _compare_filtered_lanes(
    reference: Sequence[dict[str, torch.Tensor]],
    candidate: Sequence[dict[str, torch.Tensor]],
) -> dict[str, object]:
    lanes = [
        _compare_filtered_tensors(reference[lane], candidate[lane])
        for lane in range(2)
    ]
    return {"passed": all(lane["passed"] for lane in lanes), "lanes": lanes}


def run(args: argparse.Namespace) -> int:
    if args.static_only:
        return _run_static(args)
    output = _validate_output_root(args.output_root)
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
        REPO_ROOT / "dexonomy" / "util" / "warp_util.py",
    ]
    protected_before = {str(path): _sha256_file(path) for path in protected}
    output.mkdir(parents=True, exist_ok=False)
    _write_json_create(output / "environment.json", _environment_report(args))
    report: dict[str, Any] = {
        "kind": "dexonomy_init_hybrid_query_b20_exact_gate",
        "status": "running",
        "family": args.family,
        "scenes": 20,
        "canonical_lanes": [10, 10],
        "h": OFFICIAL_H,
        "opt_steps": OFFICIAL_OPT_STEPS,
        "order": [
            "warmup_reference",
            "warmup_hybrid",
            "audit_reference",
            "audit_hybrid",
            "reference_a",
            "hybrid_a",
            "hybrid_b",
            "reference_b",
        ],
        "gpu": gpu,
        "source_audit": _static_source_audit(),
        "variants": {},
        "gates": {},
    }
    try:
        if not report["source_audit"]["passed"]:
            raise RuntimeError("source contract changed")
        prod = _import_production()
        cfg = _base_cfg(
            scenes=20,
            workers=args.workers,
            seed=args.seed,
            output_root=output,
        )
        cfg.tmpl_name = args.family
        if int(cfg.op.matcher.opt_step) != OFFICIAL_OPT_STEPS:
            raise RuntimeError("matcher is no longer exactly 100 steps")
        cache_book = StageBook()
        with _variant_telemetry("object_cache", output) as cache_telemetry:
            objects, object_fingerprints = _load_object_cache(cfg, prod, cache_book)
        cache_telemetry["stages"] = cache_book.summary()
        report["variants"]["object_cache"] = cache_telemetry
        if len(objects) != 2 or any(len(obj["scene_path"]) != 10 for obj in objects):
            raise RuntimeError("gate requires two consecutive full B10 blocks")

        loader = _new_template_loader(cfg, args.family, prod)
        templates = []
        sample_keys = []
        try:
            for obj in objects:
                key = _family_sample_key(cfg, args.family, obj, prod)
                templates.append(
                    loader.get_batched_data(
                        obj["rot_o2c_init"].shape[:2], "cpu", sample_key=key
                    )
                )
                sample_keys.append(key)
        finally:
            loader.stop()
        template_fingerprints = [_mapping_fingerprint(value) for value in templates]
        runner = GateRunner(
            cfg=cfg,
            family=args.family,
            objects=objects,
            templates=templates,
            sample_keys=sample_keys,
            prod=prod,
        )

        outputs = {}
        for name, hybrid, capture in (
            ("warmup_reference", False, False),
            ("warmup_hybrid", True, False),
            ("audit_reference", False, True),
            ("audit_hybrid", True, True),
            ("reference_a", False, False),
            ("hybrid_a", True, False),
            ("hybrid_b", True, False),
            ("reference_b", False, False),
        ):
            with _variant_telemetry(name, output) as telemetry:
                result, filtered, sink, checkpoints = runner.execute(
                    hybrid=hybrid, capture=capture
                )
            telemetry["result"] = result
            report["variants"][name] = telemetry
            outputs[name] = {
                "filtered": filtered,
                "payload": sink.records,
                "checkpoints": checkpoints,
                "result": result,
            }

        checkpoint_gate = _compare_checkpoints(
            outputs["audit_reference"]["checkpoints"],
            outputs["audit_hybrid"]["checkpoints"],
        )
        oracle_filtered = outputs["audit_reference"]["filtered"]
        oracle_payload = outputs["audit_reference"]["payload"]
        exact_variants = {}
        for name in (
            "warmup_reference",
            "warmup_hybrid",
            "audit_hybrid",
            "reference_a",
            "hybrid_a",
            "hybrid_b",
            "reference_b",
        ):
            filtered_gate = _compare_filtered_lanes(
                oracle_filtered, outputs[name]["filtered"]
            )
            payload_gate = _compare_payload_records(
                oracle_payload, outputs[name]["payload"]
            )
            exact_variants[name] = {
                "passed": bool(filtered_gate["passed"] and payload_gate["passed"]),
                "filtered_tensor_raw": filtered_gate,
                "complete_payload_raw": payload_gate,
            }
        report["gates"]["matcher_checkpoints"] = checkpoint_gate
        report["gates"]["outputs"] = {
            "passed": all(value["passed"] for value in exact_variants.values()),
            "variants": exact_variants,
        }

        reference_matcher = statistics.mean(
            [
                outputs["reference_a"]["result"]["stages"]["matcher_100step"]["total_s"],
                outputs["reference_b"]["result"]["stages"]["matcher_100step"]["total_s"],
            ]
        )
        hybrid_matcher = statistics.median(
            [
                outputs["hybrid_a"]["result"]["stages"]["matcher_100step"]["total_s"],
                outputs["hybrid_b"]["result"]["stages"]["matcher_100step"]["total_s"],
            ]
        )
        reference_full = statistics.mean(
            [
                outputs["reference_a"]["result"]["elapsed_s"],
                outputs["reference_b"]["result"]["elapsed_s"],
            ]
        )
        hybrid_full = statistics.median(
            [
                outputs["hybrid_a"]["result"]["elapsed_s"],
                outputs["hybrid_b"]["result"]["elapsed_s"],
            ]
        )
        report["timings"] = {
            "reference_bracket_mean_matcher_s": reference_matcher,
            "hybrid_pair_median_matcher_s": hybrid_matcher,
            "matcher_speedup": reference_matcher / hybrid_matcher,
            "reference_bracket_mean_full_s": reference_full,
            "hybrid_pair_median_full_s": hybrid_full,
            "full_speedup": reference_full / hybrid_full,
        }

        invariants = {
            "object_blocks_immutable": [
                _object_block_fingerprint(value) for value in objects
            ]
            == object_fingerprints,
            "template_samples_immutable": [
                _mapping_fingerprint(value) for value in templates
            ]
            == template_fingerprints,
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
            "sample_keys": sample_keys,
            "object_fingerprints": object_fingerprints,
            "template_fingerprints": template_fingerprints,
        }
        passed = bool(
            checkpoint_gate["passed"]
            and report["gates"]["outputs"]["passed"]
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
        _write_json_create(output / "report.json", report)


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
