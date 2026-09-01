#!/usr/bin/env python3
"""Strict A/B benchmark for the independent Sharpa projection prototype."""

from __future__ import annotations

import argparse
from collections import Counter
import glob
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from dexonomy.op.gen_grasp_admm import (
    create_hand_projection_oracle_context,
    project_to_hand_scalar_oracle,
)
from dexonomy.sim import HandCfg, MuJoCo_OptCfg, MuJoCo_OptEnv
from dexonomy.util.file_util import load_scene_cfg
from dexonomy.util.sharpa_projection_exact import (
    ExactCachedProximityQuery,
    build_sharpa_projection_plan,
    project_to_sharpa_exact,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_root", type=Path)
    parser.add_argument(
        "--hand-xml", type=Path, default=Path("assets/hand/sharpa/right.xml")
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timing-repeats", type=int, default=0)
    parser.add_argument("--cached-mesh-tree", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = sorted(
        glob.glob(str(args.input_root.resolve() / "**" / "*.npy"), recursive=True)
    )
    if args.limit is not None:
        paths = paths[: args.limit]
    if not paths:
        raise SystemExit("No .npy inputs found")

    env_by_scene: dict[str, MuJoCo_OptEnv] = {}
    context_by_key = {}
    reference_seconds = 0.0
    candidate_seconds = 0.0
    values_compared = 0
    mismatch_count = 0
    bit_pattern_mismatch_count = 0
    max_abs_error = 0.0
    geometry_contact_counts: Counter[str] = Counter()

    timed_cases = []
    for path in paths:
        data = np.load(path, allow_pickle=True).item()
        if data.get("hand_name") != "sharpa":
            raise RuntimeError(f"Non-Sharpa input in benchmark: {path}")
        scene_path = str(data["scene_path"])
        env = env_by_scene.get(scene_path)
        if env is None:
            env = MuJoCo_OptEnv(
                HandCfg(xml_path=str(args.hand_xml.resolve()), freejoint=True),
                load_scene_cfg(scene_path),
                MuJoCo_OptCfg(obj_margin=0.045),
            )
            env_by_scene[scene_path] = env
        env.reset_qpos(data["grasp_qpos"][0])
        env.set_obj_margin(0.001)

        contact_key = (scene_path, tuple(data["hand_cbody"]))
        context_and_plan = context_by_key.get(contact_key)
        if context_and_plan is None:
            context = create_hand_projection_oracle_context(
                env,
                data["hand_cbody"],
                geom_filter="collision",
            )
            candidate_proxies = list(context.proxyes)
            if args.cached_mesh_tree:
                for geom_id in context.selected_geom_ids:
                    if context.meshes[geom_id] is not None:
                        candidate_proxies[geom_id] = ExactCachedProximityQuery(
                            context.meshes[geom_id]
                        )
            plan = build_sharpa_projection_plan(
                env,
                data["hand_cbody"],
                candidate_proxies,
                context.selected_geom_ids,
            )
            context_and_plan = (context, plan)
            context_by_key[contact_key] = context_and_plan
        context, plan = context_and_plan
        geometry_contact_counts.update(
            mujoco.mjtGeom(int(geom_type)).name.removeprefix("mjGEOM_").lower()
            for geom_type in plan.geom_types
        )
        points = np.asarray(data["obj_cpn_w"][:, :3], dtype=np.float32)

        start = time.perf_counter()
        reference = project_to_hand_scalar_oracle(
            points,
            data["hand_cbody"],
            env,
            context,
            geom_filter="collision",
        )
        reference_seconds += time.perf_counter() - start
        start = time.perf_counter()
        candidate = project_to_sharpa_exact(points, env, plan)
        candidate_seconds += time.perf_counter() - start
        timed_cases.append((env, data, context, plan, points))

        for reference_array, candidate_array in zip(reference, candidate):
            values_compared += reference_array.size
            reference_bits = np.ascontiguousarray(reference_array).reshape(-1).view(
                np.dtype((np.void, reference_array.dtype.itemsize))
            )
            candidate_bits = np.ascontiguousarray(candidate_array).reshape(-1).view(
                np.dtype((np.void, candidate_array.dtype.itemsize))
            )
            bit_pattern_mismatch_count += int(
                np.count_nonzero(reference_bits != candidate_bits)
            )
            if not np.array_equal(reference_array, candidate_array):
                mismatch_count += int(
                    np.count_nonzero(reference_array != candidate_array)
                )
                max_abs_error = max(
                    max_abs_error,
                    float(np.max(np.abs(reference_array - candidate_array))),
                )

    repeat_reference_seconds = 0.0
    repeat_candidate_seconds = 0.0
    if args.timing_repeats:
        # Cap repeated cases so large datasets do not make a timing-only pass
        # unexpectedly long.  Correctness above always covers every input.
        for env, data, context, plan, points in timed_cases[:100]:
            env.reset_qpos(data["grasp_qpos"][0])
            for _ in range(args.timing_repeats):
                start = time.perf_counter()
                project_to_hand_scalar_oracle(
                    points,
                    data["hand_cbody"],
                    env,
                    context,
                    geom_filter="collision",
                )
                repeat_reference_seconds += time.perf_counter() - start
                start = time.perf_counter()
                project_to_sharpa_exact(points, env, plan)
                repeat_candidate_seconds += time.perf_counter() - start

    report = {
        "inputs": len(paths),
        "scenes": len(env_by_scene),
        "contact_layouts": len(context_by_key),
        "values_compared": values_compared,
        "bitwise_equal": bit_pattern_mismatch_count == 0,
        "mismatch_count": mismatch_count,
        "bit_pattern_mismatch_count": bit_pattern_mismatch_count,
        "max_abs_error": max_abs_error,
        "geometry_contact_counts": dict(sorted(geometry_contact_counts.items())),
        "reference_seconds": reference_seconds,
        "candidate_seconds": candidate_seconds,
        "speedup": reference_seconds / candidate_seconds,
        "repeat_reference_seconds": repeat_reference_seconds,
        "repeat_candidate_seconds": repeat_candidate_seconds,
        "repeat_speedup": (
            repeat_reference_seconds / repeat_candidate_seconds
            if repeat_candidate_seconds
            else None
        ),
        "cached_mesh_tree": args.cached_mesh_tree,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if mismatch_count or bit_pattern_mismatch_count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
