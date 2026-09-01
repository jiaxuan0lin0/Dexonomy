#!/usr/bin/env python3
"""Locate the first CPU-FP64/GPU-FP64 Sharpa projection divergence."""

from __future__ import annotations

import argparse
import glob
import json
import time
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import torch

from dexonomy.op.gen_grasp_admm import create_hand_projection_oracle_context
from dexonomy.sim import HandCfg, MuJoCo_OptCfg, MuJoCo_OptEnv
from dexonomy.util.file_util import load_scene_cfg
from dexonomy.util.sharpa_projection_exact import (
    SharpaProjectionPlan,
    build_sharpa_projection_plan,
)
from dexonomy.util.sharpa_projection_fp64_oracle import (
    STAGE_NAMES,
    compare_fp64_stages,
    scalar_capsule_fp64_stages,
    torch_capsule_fp64_stages,
)


def _subset_plan(
    plan: SharpaProjectionPlan, indices: np.ndarray
) -> SharpaProjectionPlan:
    return replace(
        plan,
        hand_cbody=tuple(plan.hand_cbody[int(index)] for index in indices),
        body_ids=plan.body_ids[indices],
        geom_ids=plan.geom_ids[indices],
        geom_types=plan.geom_types[indices],
        geom_sizes=plan.geom_sizes[indices],
        geom_positions=plan.geom_positions[indices],
        geom_rotations=plan.geom_rotations[indices],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument(
        "--hand-xml", type=Path, default=Path("assets/hand/sharpa/right.xml")
    )
    return parser.parse_args()


def _stratified_paths(root: Path, limit: int) -> list[str]:
    """Round-robin real inputs across contact layouts, not pathname order."""
    all_paths = sorted(glob.glob(str(root.resolve() / "**" / "*.npy"), recursive=True))
    buckets = {}
    for path in all_paths:
        data = np.load(path, allow_pickle=True).item()
        buckets.setdefault(tuple(data["hand_cbody"]), []).append(path)
    selected = []
    depth = 0
    ordered_buckets = [buckets[key] for key in sorted(buckets, key=repr)]
    while len(selected) < limit:
        made_progress = False
        for bucket in ordered_buckets:
            if depth < len(bucket):
                selected.append(bucket[depth])
                made_progress = True
                if len(selected) == limit:
                    break
        if not made_progress:
            break
        depth += 1
    return selected


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    paths = _stratified_paths(args.input_root, args.limit)
    if not paths:
        raise SystemExit("No inputs found")

    env_by_scene = {}
    context_by_key = {}
    stage_totals = {
        name: {
            "bitwise_equal": True,
            "mismatched_cases": 0,
            "max_abs_error": 0.0,
            "max_ulp": 0,
            "first_mismatch": None,
        }
        for name in STAGE_NAMES
    }
    cpu_seconds = 0.0
    candidate_seconds_including_transfers = 0.0
    capsule_contacts = 0

    for path in paths:
        data = np.load(path, allow_pickle=True).item()
        scene_path = str(data["scene_path"])
        env = env_by_scene.get(scene_path)
        if env is None:
            env = MuJoCo_OptEnv(
                HandCfg(str(args.hand_xml.resolve()), freejoint=True),
                load_scene_cfg(scene_path),
                MuJoCo_OptCfg(obj_margin=0.045),
            )
            env_by_scene[scene_path] = env
        env.reset_qpos(data["grasp_qpos"][0])

        key = (scene_path, tuple(data["hand_cbody"]))
        context_plan = context_by_key.get(key)
        if context_plan is None:
            context = create_hand_projection_oracle_context(
                env,
                data["hand_cbody"],
                geom_filter="collision",
            )
            plan = build_sharpa_projection_plan(
                env,
                data["hand_cbody"],
                context.proxyes,
                context.selected_geom_ids,
            )
            capsule_indices = np.flatnonzero(
                plan.geom_types == mujoco.mjtGeom.mjGEOM_CAPSULE
            )
            context_plan = (capsule_indices, _subset_plan(plan, capsule_indices))
            context_by_key[key] = context_plan
        capsule_indices, capsule_plan = context_plan
        if capsule_indices.size == 0:
            continue

        points = np.asarray(
            data["obj_cpn_w"][capsule_indices, :3], dtype=np.float32
        )
        body_rotations = env._data.xmat[capsule_plan.body_ids].reshape(-1, 3, 3)
        body_positions = env._data.xpos[capsule_plan.body_ids]
        capsule_contacts += points.shape[0]

        start = time.perf_counter()
        reference = scalar_capsule_fp64_stages(
            points, body_rotations, body_positions, capsule_plan
        )
        cpu_seconds += time.perf_counter() - start
        start = time.perf_counter()
        candidate = torch_capsule_fp64_stages(
            points, body_rotations, body_positions, capsule_plan, device
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        candidate_seconds_including_transfers += time.perf_counter() - start

        comparison = compare_fp64_stages(reference, candidate)
        for stage_name, stage_report in comparison.items():
            total = stage_totals[stage_name]
            if not stage_report["bitwise_equal"]:
                total["bitwise_equal"] = False
                total["mismatched_cases"] += 1
                if total["first_mismatch"] is None:
                    total["first_mismatch"] = path
            error = stage_report["max_abs_error"]
            if error is not None:
                total["max_abs_error"] = max(total["max_abs_error"], error)
            ulp = stage_report["max_ulp"]
            if ulp is not None:
                total["max_ulp"] = max(total["max_ulp"], ulp)

    first_divergent_stage = next(
        (name for name in STAGE_NAMES if not stage_totals[name]["bitwise_equal"]),
        None,
    )
    print(
        json.dumps(
            {
                "device": str(device),
                "inputs": len(paths),
                "capsule_contacts": capsule_contacts,
                "cpu_scalar_seconds": cpu_seconds,
                "candidate_seconds_including_transfers": (
                    candidate_seconds_including_transfers
                ),
                "all_stages_bitwise_equal": first_divergent_stage is None,
                "first_divergent_stage": first_divergent_stage,
                "stages": stage_totals,
            },
            indent=2,
            sort_keys=True,
        )
    )
    if first_divergent_stage is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
