#!/usr/bin/env python3
"""Lab-only exact gate for caching Warp mesh-query hits across backward.

Warp normally replays the whole kernel before executing its adjoint.  The
``cached_mesh_query`` function below keeps the original native forward and
native adjoint but supplies a ``func_replay`` which restores the forward
MeshQueryPoint from arrays.  Consequently backward does not traverse the BVH.
"""

from __future__ import annotations

import argparse
import builtins
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import warp as wp
from warp.types import MeshQueryPoint as WarpMeshQueryPoint

# Warp 1.8.1 resolves native-snippet return annotations through ``eval``
# without the defining module globals.  Publishing only this kernel-only type
# makes that resolver deterministic; it does not alter Warp or production.
builtins.WarpMeshQueryPoint = WarpMeshQueryPoint

from tools.accel_lab.init_exact_lab import (
    ALLOWED_OUTPUT_ROOT, StageBook, _base_cfg, _build_payloads,
    _environment_report, _family_sample_key, _import_production,
    _load_object_cache, _new_template_loader, _to_device,
    _validate_output_root, _variant_telemetry, _write_json_create,
)
from tools.accel_lab.init_filter_lazy_index_gate import (
    LazyIndexInitFilter, _compare_filtered_tensors,
    _cpu_smoke as _lazy_cpu_smoke,
    _static_source_audit as _lazy_source_audit,
)
from dexonomy.op.gen_init import valid_index_padding
from tools.accel_lab.init_hybrid_query_b20_gate import _assert_gpu
from tools.accel_lab.init_object_superbatch_gate import (
    AuditedMatcher, DEFAULT_FAMILY, DEFAULT_GPU_UUID, MemoryPayloadSink,
    OFFICIAL_H, OFFICIAL_OPT_STEPS, RawCheckpointRecorder,
    _compare_checkpoints, _compare_payload_records, _mapping_fingerprint,
    _object_block_fingerprint, _record_identity, _sha256_file,
)


_QUERY_FORWARD = r"""
    wp::mesh_query_point_t query = wp::mesh_query_point(mesh, point, max_distance);
    results[tid] = query.result;
    signs[tid] = query.sign;
    faces[tid] = query.face;
    us[tid] = query.u;
    vs[tid] = query.v;
    return query;
"""
_QUERY_REPLAY = r"""
    wp::mesh_query_point_t query;
    query.result = results[tid];
    query.sign = signs[tid];
    query.face = faces[tid];
    query.u = us[tid];
    query.v = vs[tid];
    return query;
"""
_QUERY_ADJOINT = r"""
    wp::mesh_query_point_t query;
    query.result = results[tid];
    query.sign = signs[tid];
    query.face = faces[tid];
    query.u = us[tid];
    query.v = vs[tid];
    wp::adj_mesh_query_point(mesh, point, max_distance, query,
                             adj_mesh, adj_point, adj_max_distance, adj_ret);
"""


@wp.func_native(_QUERY_FORWARD, adj_snippet=_QUERY_ADJOINT,
                replay_snippet=_QUERY_REPLAY)
def cached_mesh_query(
    mesh: wp.uint64, point: wp.vec3, max_distance: float,
    results: wp.array(dtype=wp.bool), signs: wp.array(dtype=float),
    faces: wp.array(dtype=int), us: wp.array(dtype=float),
    vs: wp.array(dtype=float), tid: int,
) -> WarpMeshQueryPoint:
    ...


@wp.kernel
def get_closest_point_cached(
    points: wp.array(dtype=wp.vec3), mesh_idx: wp.array(dtype=wp.uint64),
    single_batch_num: wp.int32, out_points: wp.array(dtype=wp.vec3),
    out_normals: wp.array(dtype=wp.vec3), results: wp.array(dtype=wp.bool),
    signs: wp.array(dtype=float), faces: wp.array(dtype=int),
    us: wp.array(dtype=float), vs: wp.array(dtype=float),
):
    tid = wp.tid()
    bid = tid // single_batch_num
    point = points[tid]
    query = cached_mesh_query(
        mesh_idx[bid], point, 100.0, results, signs, faces, us, vs, tid
    )
    if query.result:
        cl_pt = wp.mesh_eval_position(mesh_idx[bid], query.face, query.u, query.v)
        vn1 = wp.mesh_get_velocity(mesh_idx[bid], query.face * 3 + 0)
        vn2 = wp.mesh_get_velocity(mesh_idx[bid], query.face * 3 + 1)
        vn3 = wp.mesh_get_velocity(mesh_idx[bid], query.face * 3 + 2)
        normal = wp.normalize(
            query.u * vn1 + query.v * vn2
            + (1.0 - query.u - query.v) * vn3
        )
        out_points[tid] = cl_pt
        out_normals[tid] = -normal


class ReplayMeshQueryPoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points, out_points, out_normals, adj_points, mesh_idx):
        out_points.zero_(); out_normals.zero_()
        b, h, n, _ = points.shape
        count = b * h * n
        results = torch.empty(count, dtype=torch.bool, device=points.device)
        signs = torch.empty(count, dtype=torch.float32, device=points.device)
        faces = torch.empty(count, dtype=torch.int32, device=points.device)
        us = torch.empty(count, dtype=torch.float32, device=points.device)
        vs = torch.empty(count, dtype=torch.float32, device=points.device)
        ctx.b, ctx.h, ctx.n = b, h, n
        ctx.save_for_backward(
            points, out_points, out_normals, adj_points, mesh_idx,
            results, signs, faces, us, vs,
        )
        wp.launch(
            get_closest_point_cached, dim=count,
            inputs=[wp.from_torch(points.detach().view(-1, 3), dtype=wp.vec3),
                    wp.from_torch(mesh_idx, dtype=wp.uint64), h * n],
            outputs=[wp.from_torch(out_points.view(-1, 3), dtype=wp.vec3),
                     wp.from_torch(out_normals.view(-1, 3), dtype=wp.vec3),
                     wp.from_torch(results, dtype=wp.bool),
                     wp.from_torch(signs), wp.from_torch(faces),
                     wp.from_torch(us), wp.from_torch(vs)],
            stream=wp.stream_from_torch(points.device),
        )
        return out_points, out_normals

    @staticmethod
    def backward(ctx, grad_cp, grad_cn):
        saved = ctx.saved_tensors
        points, out_points, out_normals, adj_points, mesh_idx = saved[:5]
        results, signs, faces, us, vs = saved[5:]
        adj_points.zero_()
        wp_adj_points = wp.from_torch(adj_points.view(-1, 3), dtype=wp.vec3)
        wp.launch(
            get_closest_point_cached, dim=ctx.b * ctx.h * ctx.n,
            inputs=[wp.from_torch(points.detach().view(-1, 3), dtype=wp.vec3,
                                  grad=wp_adj_points),
                    wp.from_torch(mesh_idx, dtype=wp.uint64), ctx.h * ctx.n],
            outputs=[wp.from_torch(out_points.view(-1, 3), dtype=wp.vec3,
                                   grad=wp.from_torch(grad_cp.contiguous().view(-1, 3), dtype=wp.vec3)),
                     wp.from_torch(out_normals.view(-1, 3), dtype=wp.vec3,
                                   grad=wp.from_torch(grad_cn.contiguous().view(-1, 3), dtype=wp.vec3)),
                     wp.from_torch(results, dtype=wp.bool), wp.from_torch(signs),
                     wp.from_torch(faces), wp.from_torch(us), wp.from_torch(vs)],
            adj_inputs=[None, None, ctx.h * ctx.n],
            adj_outputs=[None] * 7, adjoint=True,
            stream=wp.stream_from_torch(points.device),
        )
        return adj_points if ctx.needs_input_grad[0] else None, None, None, None, None


class ReplayCollisionEnv:
    """Composition wrapper; production object and caches remain untouched."""
    def __init__(self, inner):
        self.inner = inner
    def __getattr__(self, name):
        return getattr(self.inner, name)
    def query_point(self, points):
        if self.inner._out_points.shape != points.shape:
            self.inner._out_points = torch.zeros(points.shape, device=points.device)
            self.inner._out_normals = torch.zeros(points.shape, device=points.device)
            self.inner._adj_points = torch.zeros(points.shape, device=points.device)
        return ReplayMeshQueryPoint.apply(
            points.contiguous(), self.inner._out_points, self.inner._out_normals,
            self.inner._adj_points, self.inner._col_mesh,
        )


def _source_audit():
    warp_util = REPO_ROOT / "dexonomy/util/warp_util.py"
    native_mesh = Path(wp.__file__).resolve().parent / "native/mesh.h"
    codegen = Path(wp.__file__).resolve().parent / "codegen.py"
    texts = {"warp_util": warp_util.read_text(), "mesh_h": native_mesh.read_text(),
             "codegen": codegen.read_text(), "gate": Path(__file__).read_text()}
    checks = {
        "production_adjoint_replays_kernel": "adjoint=True" in texts["warp_util"],
        "native_adjoint_uses_saved_face_uv": "face is determined by BVH in forward pass" in texts["mesh_h"],
        "native_adjoint_triangle_not_bvh": "adj_closest_point_to_triangle" in texts["mesh_h"],
        "warp_codegen_supports_custom_replay": "custom_replay_func" in texts["codegen"],
        "candidate_forward_same_builtin": "mesh_query_point(mesh, point, max_distance)" in texts["gate"],
        "candidate_replay_restores_all_query_fields": all(
            f"query.{field} =" in texts["gate"] for field in ("result", "sign", "face", "u", "v")
        ),
    }
    return {"passed": all(checks.values()), "checks": checks,
            "sha256": {"warp_util": _sha256_file(warp_util),
                       "native_mesh": _sha256_file(native_mesh),
                       "codegen": _sha256_file(codegen)}}


def _cpu_smoke():
    from dexonomy.util.warp_util import get_closest_point
    import numpy as np
    device = "cpu"
    vertices = wp.array(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32),
                        dtype=wp.vec3, device=device)
    velocities = wp.array(np.array([[0, 0, 1]] * 3, np.float32),
                          dtype=wp.vec3, device=device)
    indices = wp.array(np.array([0, 1, 2], np.int32), dtype=int, device=device)
    mesh = wp.Mesh(points=vertices, indices=indices, velocities=velocities)

    def one(candidate):
        points = wp.array(np.array([[0.2, 0.2, 0.3]], np.float32), dtype=wp.vec3,
                          device=device, requires_grad=True)
        mesh_ids = wp.array(np.array([mesh.id], np.uint64), dtype=wp.uint64, device=device)
        cp = wp.zeros(1, dtype=wp.vec3, device=device, requires_grad=True)
        cn = wp.zeros(1, dtype=wp.vec3, device=device, requires_grad=True)
        extras = []
        kernel = get_closest_point
        if candidate:
            kernel = get_closest_point_cached
            extras = [wp.zeros(1, dtype=wp.bool, device=device),
                      wp.zeros(1, dtype=float, device=device),
                      wp.zeros(1, dtype=int, device=device),
                      wp.zeros(1, dtype=float, device=device),
                      wp.zeros(1, dtype=float, device=device)]
        wp.launch(kernel, 1, inputs=[points, mesh_ids, 1],
                  outputs=[cp, cn, *extras], device=device)
        cp.grad = wp.array(np.array([[1, 2, 3]], np.float32), dtype=wp.vec3, device=device)
        cn.grad = wp.array(np.array([[0.5, -0.25, 0.75]], np.float32), dtype=wp.vec3, device=device)
        wp.launch(kernel, 1, inputs=[points, mesh_ids, 1], outputs=[cp, cn, *extras],
                  adj_inputs=[None, None, 1], adj_outputs=[None] * (2 + len(extras)),
                  adjoint=True, device=device)
        return cp.numpy(), cn.numpy(), points.grad.numpy()

    reference, candidate = one(False), one(True)
    checks = {"func_has_replay": cached_mesh_query.replay_snippet is not None,
              "kernel_cpu_compiled_and_ran": True,
              "forward_cp_raw_exact": np.array_equal(reference[0], candidate[0]),
              "forward_cn_raw_exact": np.array_equal(reference[1], candidate[1]),
              "point_grad_raw_exact": np.array_equal(reference[2], candidate[2]),
              "official_steps": OFFICIAL_OPT_STEPS == 100}
    return {"passed": all(checks.values()), "checks": checks,
            "reference_grad": reference[2].tolist(), "candidate_grad": candidate[2].tolist()}


def _launcher():
    py = REPO_ROOT.parent.parent / "miniconda3/envs/dexonomy-gpu/bin/python"
    tool = Path(__file__).resolve()
    out = ALLOWED_OUTPUT_ROOT / "init_mesh_query_replay_lazy_b10_job62495_runtime_r2"
    return ("srun --jobid=62495 --overlap --exact -w crane5 -N1 -n1 "
            "--cpus-per-task=8 --mem=128G --gres=gpu:1 bash -lc '"
            f"{py} {tool} --output-root {out} --workers 8'")


def _static(args):
    out = _validate_output_root(args.output_root); out.mkdir(parents=True, exist_ok=False)
    source, cpu, lazy_source, lazy_cpu = (
        _source_audit(), _cpu_smoke(), _lazy_source_audit(), _lazy_cpu_smoke()
    )
    passed = source["passed"] and cpu["passed"] and lazy_source["passed"] and lazy_cpu["passed"]
    report = {"kind": "dexonomy_init_mesh_query_replay_static_gate",
              "status": "static_pass" if passed else "static_fail",
              "source_audit": {"mesh_replay": source, "lazy_filter": lazy_source},
              "cpu_smoke": {"mesh_replay": cpu, "lazy_filter": lazy_cpu},
              "cumulative_contract": {
                  "reference": "original B10 matcher + LazyIndexInitFilter + full payload",
                  "candidate": "BVH replay B10 matcher + same LazyIndexInitFilter + full payload",
                  "eager": "audit-only co-exact oracle; excluded from performance samples",
                  "timed_pairs": 5,
              },
              "launcher_not_executed": _launcher(), "estimated_one_gpu_wall": "6-12 minutes"}
    _write_json_create(out / "report.json", report)
    return 0 if report["status"] == "static_pass" else 2


def run(args):
    if args.static_only: return _static(args)
    out = _validate_output_root(args.output_root)
    gpu = _assert_gpu(args.expected_gpu_uuid)
    protected = [REPO_ROOT / "dexonomy/op/gen_init.py", REPO_ROOT / "dexonomy/util/warp_util.py",
                 REPO_ROOT / f"assets/hand/sharpa/init_tmpl/{args.family}.npy"]
    before = {str(p): _sha256_file(p) for p in protected}
    out.mkdir(parents=True, exist_ok=False)
    _write_json_create(out / "environment.json", _environment_report(args))
    report: dict[str, Any] = {"kind": "dexonomy_init_mesh_query_replay_b10_exact_gate",
        "status": "running", "scenes": 10, "h": OFFICIAL_H, "opt_steps": OFFICIAL_OPT_STEPS,
        "gpu": gpu, "source_audit": _source_audit(), "variants": {}, "gates": {}}
    try:
        prod = _import_production(); cfg = _base_cfg(scenes=10, workers=args.workers, seed=args.seed, output_root=out)
        cfg.tmpl_name = args.family
        book = StageBook()
        objects, obj_fp = _load_object_cache(cfg, prod, book)
        obj = objects[0]
        key = _family_sample_key(cfg, args.family, obj, prod)
        loader = _new_template_loader(cfg, args.family, prod)
        try: tmpl = loader.get_batched_data(obj["rot_o2c_init"].shape[:2], "cpu", sample_key=key)
        finally: loader.stop()
        template_fp = _mapping_fingerprint(tmpl); object_fp = _object_block_fingerprint(obj)
        ref_env = prod["WarpCollisionEnv"]("cuda:0")
        cand_inner = prod["WarpCollisionEnv"]("cuda:0"); cand_env = ReplayCollisionEnv(cand_inner)
        ref_eager_filter = prod["InitFilter"](cfg.op.filter, "cuda:0", ref_env)
        cand_eager_filter = prod["InitFilter"](cfg.op.filter, "cuda:0", cand_env)
        ref_filter = LazyIndexInitFilter(ref_eager_filter, valid_index_padding)
        cand_filter = LazyIndexInitFilter(cand_eager_filter, valid_index_padding)

        def execute(name, candidate, capture, eager_guard=False):
            env = cand_env if candidate else ref_env; filt = cand_filter if candidate else ref_filter
            gpu_obj, gpu_tmpl = _to_device(obj, "cuda:0"), _to_device(tmpl, "cuda:0")
            env.load(gpu_obj["col_plane"], gpu_obj["col_mesh"])
            rec = RawCheckpointRecorder((0,)) if capture else None
            matcher = AuditedMatcher(cfg.op.matcher, "cuda:0", env) if capture else prod["HandObjMatcher"](cfg.op.matcher, "cuda:0", env)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); started = time.perf_counter()
            run_book = StageBook()
            with run_book.measure("matcher_100step", synchronize=True):
                matched = matcher.forward(gpu_tmpl, gpu_obj, rec) if capture else matcher.forward(gpu_tmpl, gpu_obj)
            # The post-matcher boundary is inference-only in production.  Give
            # eager and lazy filters the same frozen leaves so the unchanged
            # payload serializer can materialize NumPy records.
            frozen_matched = {key: value.detach() for key, value in matched.items()}
            seed = prod["stable_seed"](int(cfg.tmpl_snapshot_seed), "filter", key)
            eager_filtered = None
            if eager_guard:
                # Non-timed oracle only: proves the accumulated lazy baseline
                # remains co-exact with production eager on this real B10.
                eager_filtered = ref_eager_filter.forward(
                    dict(frozen_matched), deterministic_seed=seed
                )
            with run_book.measure("filter", synchronize=True):
                filtered, lazy_detail = filt.forward(
                    dict(frozen_matched), deterministic_seed=seed
                )
            sink = MemoryPayloadSink(); payload_book = StageBook()
            with run_book.measure("complete_payload", synchronize=True):
                _build_payloads(cfg=cfg, family=args.family, extra=tmpl, filtered=filtered,
                                obj_sample=gpu_obj, sink=sink, prod=prod, book=payload_book)
            torch.cuda.synchronize()
            result = {"elapsed_s": time.perf_counter()-started,
                      "stages": run_book.summary(),
                      "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                      "record_identity": _record_identity(sink.records)}
            return {"result": result, "filtered": filtered, "payload": sink.records,
                    "checkpoints": rec.raw if rec else {},
                    "eager_filtered": eager_filtered,
                    "lazy_detail": lazy_detail}

        outputs = {}
        schedule = [("warm_ref", False, False, False),
                    ("warm_replay", True, False, False),
                    ("audit_ref", False, True, True),
                    ("audit_replay", True, True, False)]
        schedule.extend(
            (name, candidate, False, False)
            for pair in range(5)
            for name, candidate in ((f"ref_{pair}", False),
                                    (f"replay_{pair}", True))
        )
        for name, candidate, capture, eager_guard in schedule:
            with _variant_telemetry(name, out) as telem: outputs[name] = execute(name,candidate,capture,eager_guard)
            telem["result"] = outputs[name]["result"]; report["variants"][name] = telem
        oracle = outputs["audit_ref"]
        report["gates"]["checkpoints"] = _compare_checkpoints(oracle["checkpoints"], outputs["audit_replay"]["checkpoints"])
        report["gates"]["eager_lazy_coexact_non_timed"] = _compare_filtered_tensors(
            oracle["eager_filtered"], oracle["filtered"]
        )
        exact = {}
        for name in outputs:
            if name == "audit_ref": continue
            exact[name] = {"filtered": _compare_filtered_tensors(oracle["filtered"], outputs[name]["filtered"]),
                           "payload": _compare_payload_records(oracle["payload"], outputs[name]["payload"])}
        report["gates"]["all_outputs"] = exact
        report["timing"] = {
            "order": [name for name, _, _, _ in schedule[4:]],
            "reference_s": [outputs[f"ref_{i}"]["result"]["elapsed_s"] for i in range(5)],
            "replay_s": [outputs[f"replay_{i}"]["result"]["elapsed_s"] for i in range(5)],
            "reference_matcher_s": [outputs[f"ref_{i}"]["result"]["stages"]["matcher_100step"]["total_s"] for i in range(5)],
            "replay_matcher_s": [outputs[f"replay_{i}"]["result"]["stages"]["matcher_100step"]["total_s"] for i in range(5)],
        }
        ref_s, replay_s = report["timing"]["reference_s"], report["timing"]["replay_s"]
        ref_m, replay_m = report["timing"]["reference_matcher_s"], report["timing"]["replay_matcher_s"]
        report["timing"]["summary"] = {
            "full_median_speedup": statistics.median(ref_s) / statistics.median(replay_s),
            "matcher_median_speedup": statistics.median(ref_m) / statistics.median(replay_m),
            "full_paired_speedups": [a / b for a, b in zip(ref_s, replay_s)],
            "matcher_paired_speedups": [a / b for a, b in zip(ref_m, replay_m)],
        }
        report["input_invariants"] = {"object": object_fp == _object_block_fingerprint(obj),
            "template": template_fp == _mapping_fingerprint(tmpl), "cache": obj_fp[0] == object_fp}
        report["protected_unchanged"] = before == {str(p): _sha256_file(p) for p in protected}
        passed = (report["gates"]["checkpoints"]["passed"]
                  and report["gates"]["eager_lazy_coexact_non_timed"]["passed"] and all(
            x["filtered"]["passed"] and x["payload"]["passed"] for x in exact.values()))
        report["status"] = "pass" if passed and report["protected_unchanged"] and all(report["input_invariants"].values()) else "fail"
    except Exception as exc:
        report["status"]="error"; report["error"]={"type":type(exc).__name__,"message":str(exc),"traceback":traceback.format_exc()}
    _write_json_create(out / "report.json", report)
    return 0 if report["status"] == "pass" else 2


def main():
    p=argparse.ArgumentParser(); p.add_argument("--output-root",type=Path,required=True)
    p.add_argument("--static-only",action="store_true"); p.add_argument("--workers",type=int,default=8)
    p.add_argument("--seed",type=int,default=71203); p.add_argument("--family",default=DEFAULT_FAMILY)
    p.add_argument("--expected-gpu-uuid",default=DEFAULT_GPU_UUID)
    raise SystemExit(run(p.parse_args()))

if __name__ == "__main__": main()
