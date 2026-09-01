#!/usr/bin/env python3
"""Static MJX 3.3.3 feasibility audit for one real Sharpa grasp state.

This is deliberately a lab-only, CPU-only audit.  It does not import JAX or
``mujoco.mjx``, install packages, submit Slurm work, or mutate a production
model.  The collision checks below mirror the fail-closed checks in the
official MuJoCo 3.3.3 MJX ``io.put_model`` and ``collision_driver`` sources so
that an incompatible production model is rejected before a large CUDA/JAX
environment is provisioned.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import mujoco
import numpy as np

from dexonomy.sim import HandCfg, MuJoCo_OptCfg, MuJoCo_OptEnv
from dexonomy.util.file_util import load_scene_cfg


SCHEMA = "dexonomy-sharpa-mjx-static-feasibility-v1"
OFFICIAL_TAG = "3.3.3"
OFFICIAL_SOURCES = {
    "documentation": "https://mujoco.readthedocs.io/en/3.3.3/mjx.html",
    "documentation_source": (
        "https://github.com/google-deepmind/mujoco/blob/3.3.3/doc/mjx.rst"
    ),
    "io_put_model": (
        "https://github.com/google-deepmind/mujoco/blob/3.3.3/"
        "mjx/mujoco/mjx/_src/io.py"
    ),
    "collision_driver": (
        "https://github.com/google-deepmind/mujoco/blob/3.3.3/"
        "mjx/mujoco/mjx/_src/collision_driver.py"
    ),
    "mesh_processing": (
        "https://github.com/google-deepmind/mujoco/blob/3.3.3/"
        "mjx/mujoco/mjx/_src/mesh.py"
    ),
    "official_cuda_requirements": (
        "https://github.com/google-deepmind/mujoco/blob/3.3.3/"
        "mjx/cuda_requirements.txt"
    ),
    "official_requirements": (
        "https://github.com/google-deepmind/mujoco/blob/3.3.3/"
        "mjx/requirements.txt"
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _template_tree_digest(root: Path) -> dict[str, Any]:
    paths = sorted(root.glob("*.npy"), key=lambda path: path.name)
    digest = hashlib.sha256()
    entries = []
    for path in paths:
        file_sha = _sha256(path)
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(file_sha))
        entries.append({"name": path.name, "sha256": file_sha})
    return {
        "root": str(root.resolve()),
        "count": len(paths),
        "aggregate_sha256": digest.hexdigest(),
        "entries": entries,
    }


def _enum_name(enum_type: Any, value: int) -> str:
    return enum_type(int(value)).name


def _counter_json(counter: Counter[Any]) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(counter.items())}


def _collision_pair_name(model: mujoco.MjModel, pair: tuple[int, int, int]) -> str:
    geom1, geom2, _ = pair
    type1 = _enum_name(mujoco.mjtGeom, int(model.geom_type[geom1]))
    type2 = _enum_name(mujoco.mjtGeom, int(model.geom_type[geom2]))
    return f"{type1} x {type2}"


def _geom_pairs(model: mujoco.MjModel) -> list[tuple[int, int, int]]:
    """Mirror MJX 3.3.3 collision_driver.geom_pairs.

    The final tuple member is the explicit pair index, or ``-1`` for a pair
    generated from body/geom collision masks.
    """

    pairs: set[tuple[int, int]] = set()
    result: list[tuple[int, int, int]] = []

    for pair_id in range(model.npair):
        geom1 = int(model.pair_geom1[pair_id])
        geom2 = int(model.pair_geom2[pair_id])
        if model.geom_type[geom1] > model.geom_type[geom2]:
            geom1, geom2 = geom2, geom1
        pairs.add((geom1, geom2))
        result.append((geom1, geom2, pair_id))

    exclude_signature = set(int(value) for value in model.exclude_signature)
    geom_con = model.geom_contype | model.geom_conaffinity
    filter_parent = not bool(
        int(model.opt.disableflags)
        & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    )
    body_start = model.body_geomadr
    body_end = body_start + model.body_geomnum

    for body1 in range(model.nbody):
        start1, end1 = int(body_start[body1]), int(body_end[body1])
        if not geom_con[start1:end1].any():
            continue
        weld1 = int(model.body_weldid[body1])
        weld_parent1 = int(model.body_weldid[int(model.body_parentid[weld1])])

        for body2 in range(body1, model.nbody):
            start2, end2 = int(body_start[body2]), int(body_end[body2])
            if not geom_con[start2:end2].any():
                continue
            signature = (body1 << 16) + body2
            if signature in exclude_signature:
                continue
            weld2 = int(model.body_weldid[body2])
            if weld1 == weld2:
                continue
            weld_parent2 = int(model.body_weldid[int(model.body_parentid[weld2])])
            if (
                filter_parent
                and weld1 != 0
                and weld2 != 0
                and (weld1 == weld_parent2 or weld2 == weld_parent1)
            ):
                continue

            geoms1 = [
                geom for geom in range(start1, end1) if bool(geom_con[geom])
            ]
            geoms2 = [
                geom for geom in range(start2, end2) if bool(geom_con[geom])
            ]
            for original1, original2 in itertools.product(geoms1, geoms2):
                geom1, geom2 = original1, original2
                type1 = int(model.geom_type[geom1])
                type2 = int(model.geom_type[geom2])
                if type1 > type2:
                    geom1, geom2 = geom2, geom1
                    type1, type2 = type2, type1
                if (type1, type2) in {
                    (
                        int(mujoco.mjtGeom.mjGEOM_PLANE),
                        int(mujoco.mjtGeom.mjGEOM_PLANE),
                    ),
                    (
                        int(mujoco.mjtGeom.mjGEOM_PLANE),
                        int(mujoco.mjtGeom.mjGEOM_HFIELD),
                    ),
                }:
                    continue
                mask = int(model.geom_contype[geom1]) & int(
                    model.geom_conaffinity[geom2]
                )
                mask |= int(model.geom_contype[geom2]) & int(
                    model.geom_conaffinity[geom1]
                )
                if not mask or (geom1, geom2) in pairs:
                    continue
                pairs.add((geom1, geom2))
                result.append((geom1, geom2, -1))
    return result


# Exact MJX 3.3.3 JAX collision table.  The audit needs only the number of
# statically emitted contacts, so the implementation functions are not loaded.
_G = mujoco.mjtGeom
_SUPPORTED_COLLISIONS: dict[tuple[int, int], int] = {
    (int(_G.mjGEOM_PLANE), int(_G.mjGEOM_SPHERE)): 1,
    (int(_G.mjGEOM_PLANE), int(_G.mjGEOM_CAPSULE)): 1,
    (int(_G.mjGEOM_PLANE), int(_G.mjGEOM_BOX)): 4,
    (int(_G.mjGEOM_PLANE), int(_G.mjGEOM_ELLIPSOID)): 1,
    (int(_G.mjGEOM_PLANE), int(_G.mjGEOM_CYLINDER)): 1,
    (int(_G.mjGEOM_PLANE), int(_G.mjGEOM_MESH)): 4,
    (int(_G.mjGEOM_HFIELD), int(_G.mjGEOM_SPHERE)): 4,
    (int(_G.mjGEOM_HFIELD), int(_G.mjGEOM_CAPSULE)): 4,
    (int(_G.mjGEOM_HFIELD), int(_G.mjGEOM_BOX)): 4,
    (int(_G.mjGEOM_HFIELD), int(_G.mjGEOM_MESH)): 4,
    (int(_G.mjGEOM_SPHERE), int(_G.mjGEOM_SPHERE)): 1,
    (int(_G.mjGEOM_SPHERE), int(_G.mjGEOM_CAPSULE)): 1,
    (int(_G.mjGEOM_SPHERE), int(_G.mjGEOM_CYLINDER)): 1,
    (int(_G.mjGEOM_SPHERE), int(_G.mjGEOM_ELLIPSOID)): 1,
    (int(_G.mjGEOM_SPHERE), int(_G.mjGEOM_BOX)): 1,
    (int(_G.mjGEOM_SPHERE), int(_G.mjGEOM_MESH)): 1,
    (int(_G.mjGEOM_CAPSULE), int(_G.mjGEOM_CAPSULE)): 1,
    (int(_G.mjGEOM_CAPSULE), int(_G.mjGEOM_BOX)): 2,
    (int(_G.mjGEOM_CAPSULE), int(_G.mjGEOM_ELLIPSOID)): 1,
    (int(_G.mjGEOM_CAPSULE), int(_G.mjGEOM_CYLINDER)): 1,
    (int(_G.mjGEOM_CAPSULE), int(_G.mjGEOM_MESH)): 2,
    (int(_G.mjGEOM_ELLIPSOID), int(_G.mjGEOM_ELLIPSOID)): 1,
    (int(_G.mjGEOM_ELLIPSOID), int(_G.mjGEOM_CYLINDER)): 1,
    (int(_G.mjGEOM_CYLINDER), int(_G.mjGEOM_CYLINDER)): 1,
    (int(_G.mjGEOM_BOX), int(_G.mjGEOM_BOX)): 4,
    (int(_G.mjGEOM_BOX), int(_G.mjGEOM_MESH)): 4,
    (int(_G.mjGEOM_MESH), int(_G.mjGEOM_MESH)): 4,
}


def _pair_types(model: mujoco.MjModel, pair: tuple[int, int, int]) -> tuple[int, int]:
    geom1, geom2, _ = pair
    return int(model.geom_type[geom1]), int(model.geom_type[geom2])


def _numeric_value(model: mujoco.MjModel, name: str) -> int | None:
    numeric_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, name)
    if numeric_id < 0:
        return None
    address = int(model.numeric_adr[numeric_id])
    return int(model.numeric_data[address])


def _mesh_hull_stats(
    model: mujoco.MjModel, mesh_ids: Iterable[int], pair_use: Counter[int]
) -> list[dict[str, Any]]:
    result = []
    for mesh_id in sorted(set(mesh_ids)):
        graph_address = int(model.mesh_graphadr[mesh_id])
        if graph_address < 0:
            hull_vertices = None
            hull_faces = None
        else:
            graph = model.mesh_graph[graph_address:]
            hull_vertices = int(graph[0])
            hull_faces = int(graph[1])
        result.append(
            {
                "mesh_id": mesh_id,
                "name": model.mesh(mesh_id).name,
                "hull_vertices": hull_vertices,
                "hull_faces": hull_faces,
                "candidate_pair_uses": int(pair_use[mesh_id]),
            }
        )
    return result


def _feature_audit(model: mujoco.MjModel) -> dict[str, Any]:
    joint = Counter(_enum_name(mujoco.mjtJoint, value) for value in model.jnt_type)
    geom = Counter(_enum_name(mujoco.mjtGeom, value) for value in model.geom_type)
    equality = Counter(_enum_name(mujoco.mjtEq, value) for value in model.eq_type)
    transmission = Counter(
        _enum_name(mujoco.mjtTrn, value) for value in model.actuator_trntype
    )
    dynamics = Counter(
        _enum_name(mujoco.mjtDyn, value) for value in model.actuator_dyntype
    )
    gain = Counter(
        _enum_name(mujoco.mjtGain, value) for value in model.actuator_gaintype
    )
    bias = Counter(
        _enum_name(mujoco.mjtBias, value) for value in model.actuator_biastype
    )
    active_geom_ids = np.flatnonzero(
        (model.geom_contype | model.geom_conaffinity) != 0
    )
    active_geom = Counter(
        _enum_name(mujoco.mjtGeom, model.geom_type[index])
        for index in active_geom_ids
    )
    fluid = {
        "density": float(model.opt.density),
        "viscosity": float(model.opt.viscosity),
        "wind": [float(value) for value in model.opt.wind],
    }
    return {
        "joint_types": _counter_json(joint),
        "geom_types_all": _counter_json(geom),
        "geom_types_collision_active": _counter_json(active_geom),
        "equality_types": _counter_json(equality),
        "actuator_transmission_types": _counter_json(transmission),
        "actuator_dynamics_types": _counter_json(dynamics),
        "actuator_gain_types": _counter_json(gain),
        "actuator_bias_types": _counter_json(bias),
        "integrator": _enum_name(mujoco.mjtIntegrator, model.opt.integrator),
        "solver": _enum_name(mujoco.mjtSolver, model.opt.solver),
        "cone": _enum_name(mujoco.mjtCone, model.opt.cone),
        "jacobian": _enum_name(mujoco.mjtJacobian, model.opt.jacobian),
        "timestep": float(model.opt.timestep),
        "solver_iterations": int(model.opt.iterations),
        "line_search_iterations": int(model.opt.ls_iterations),
        "disableflags": int(model.opt.disableflags),
        "enableflags": int(model.opt.enableflags),
        "fluid": fluid,
        "primitive_feature_gate": {
            "passed": (
                set(joint) <= {"mjJNT_FREE", "mjJNT_BALL", "mjJNT_SLIDE", "mjJNT_HINGE"}
                and set(equality)
                <= {"mjEQ_CONNECT", "mjEQ_WELD", "mjEQ_JOINT", "mjEQ_TENDON"}
                and set(transmission)
                <= {"mjTRN_JOINT", "mjTRN_JOINTINPARENT", "mjTRN_SITE", "mjTRN_TENDON"}
                and set(dynamics)
                <= {"mjDYN_NONE", "mjDYN_INTEGRATOR", "mjDYN_FILTER", "mjDYN_FILTEREXACT", "mjDYN_MUSCLE"}
                and set(gain) <= {"mjGAIN_FIXED", "mjGAIN_AFFINE", "mjGAIN_MUSCLE"}
                and set(bias) <= {"mjBIAS_NONE", "mjBIAS_AFFINE", "mjBIAS_MUSCLE"}
                and _enum_name(mujoco.mjtIntegrator, model.opt.integrator)
                in {"mjINT_EULER", "mjINT_RK4", "mjINT_IMPLICITFAST"}
                and _enum_name(mujoco.mjtSolver, model.opt.solver)
                in {"mjSOL_CG", "mjSOL_NEWTON"}
                and not (
                    model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
                    and (
                        model.opt.density > 0
                        or model.opt.viscosity > 0
                        or np.asarray(model.opt.wind).any()
                    )
                )
            ),
            "note": (
                "This gate covers enum/field support only. Collision-pair and "
                "mesh-margin gates are evaluated separately."
            ),
        },
    }


def _collision_audit(model: mujoco.MjModel) -> dict[str, Any]:
    pairs = _geom_pairs(model)
    pair_types = Counter(_collision_pair_name(model, pair) for pair in pairs)
    unsupported = [
        pair for pair in pairs if _pair_types(model, pair) not in _SUPPORTED_COLLISIONS
    ]
    unsupported_types = Counter(
        _collision_pair_name(model, pair) for pair in unsupported
    )
    mesh_type = int(mujoco.mjtGeom.mjGEOM_MESH)
    mesh_margin_pairs = []
    for geom1, geom2, pair_id in pairs:
        type1, type2 = int(model.geom_type[geom1]), int(model.geom_type[geom2])
        if mesh_type not in (type1, type2):
            continue
        if pair_id >= 0:
            has_margin_or_gap = bool(
                model.pair_margin[pair_id] + model.pair_gap[pair_id]
            )
        else:
            has_margin_or_gap = bool(
                model.geom_margin[geom1]
                + model.geom_margin[geom2]
                + model.geom_gap[geom1]
                + model.geom_gap[geom2]
            )
        if has_margin_or_gap:
            mesh_margin_pairs.append((geom1, geom2, pair_id))

    object_pairs = [
        pair
        for pair in pairs
        if model.geom(pair[0]).name.startswith("obj-")
        or model.geom(pair[1]).name.startswith("obj-")
    ]
    object_pair_types = Counter(
        _collision_pair_name(model, pair) for pair in object_pairs
    )

    mesh_ids: set[int] = set()
    mesh_pair_use: Counter[int] = Counter()
    for geom1, geom2, _ in pairs:
        for geom_id in (geom1, geom2):
            if int(model.geom_type[geom_id]) == mesh_type:
                mesh_id = int(model.geom_dataid[geom_id])
                mesh_ids.add(mesh_id)
                mesh_pair_use[mesh_id] += 1
    hulls = _mesh_hull_stats(model, mesh_ids, mesh_pair_use)
    valid_hull_vertices = [
        row["hull_vertices"]
        for row in hulls
        if row["hull_vertices"] is not None
    ]

    static_slots_by_type: defaultdict[str, int] = defaultdict(int)
    supported_pair_count = 0
    for pair in pairs:
        types = _pair_types(model, pair)
        if types in _SUPPORTED_COLLISIONS:
            supported_pair_count += 1
            static_slots_by_type[_collision_pair_name(model, pair)] += (
                _SUPPORTED_COLLISIONS[types]
            )

    return {
        "candidate_pair_count": len(pairs),
        "candidate_pairs_by_type": _counter_json(pair_types),
        "object_candidate_pair_count": len(object_pairs),
        "object_candidate_pairs_by_type": _counter_json(object_pair_types),
        "unsupported_collision_pair_count": len(unsupported),
        "unsupported_collision_pairs_by_type": _counter_json(unsupported_types),
        "mesh_pair_with_nonzero_margin_or_gap_count": len(mesh_margin_pairs),
        "supported_pair_count": supported_pair_count,
        "uncapped_static_contact_slots_for_supported_pairs": sum(
            static_slots_by_type.values()
        ),
        "static_contact_slots_by_type": dict(sorted(static_slots_by_type.items())),
        "max_geom_pairs_numeric": _numeric_value(model, "max_geom_pairs"),
        "max_contact_points_numeric": _numeric_value(model, "max_contact_points"),
        "active_mesh_count": len(hulls),
        "mesh_hull_summary": {
            "minimum_vertices": min(valid_hull_vertices),
            "median_vertices": float(np.median(valid_hull_vertices)),
            "maximum_vertices": max(valid_hull_vertices),
            "over_32_vertices": sum(value > 32 for value in valid_hull_vertices),
            "over_64_vertices": sum(value > 64 for value in valid_hull_vertices),
            "over_200_vertices": sum(value > 200 for value in valid_hull_vertices),
            "official_guidance": (
                "MJX 3.3.3 recommends fewer than 32 vertices for convex-convex "
                "collision, roughly 200 or fewer for convex mesh/primitive, "
                "and maxhullvert <= 64 for performance."
            ),
        },
        "mesh_hulls": sorted(
            hulls,
            key=lambda row: (
                row["hull_vertices"] is not None,
                row["hull_vertices"] or -1,
            ),
            reverse=True,
        ),
        "direct_mjx_put_model_expected_to_pass": (
            not unsupported and not mesh_margin_pairs
        ),
        "direct_blockers": [
            {
                "kind": "unsupported_collision_pair",
                "count": len(unsupported),
                "detail": _counter_json(unsupported_types),
            },
            {
                "kind": "mesh_margin_or_gap",
                "count": len(mesh_margin_pairs),
                "detail": (
                    "MJX 3.3.3 io.put_model explicitly rejects any candidate "
                    "collision involving MESH when its pair margin/gap is nonzero."
                ),
            },
        ],
    }


def _runtime_mapping(
    model: mujoco.MjModel, data: dict[str, Any]
) -> dict[str, Any]:
    body_ids = [
        int(model.body("hand-" + name).id) for name in data["hand_cbody"]
    ]
    return {
        "contact_count": len(body_ids),
        "contact_body_ids": body_ids,
        "transform_cpn_w2b": {
            "mapping": (
                "gather data.xmat/data.xpos by fixed contact_body_ids; "
                "local_position=(world_position-xpos)@xmat and "
                "local_normal=world_normal@xmat; cast the returned array to "
                "float32 exactly as np_array32 does in the CPU path"
            ),
            "batched_form": "vmap over state batch, vectorized gather over NC",
            "physics_step_required": False,
        },
        "transform_cpn_b2w": {
            "mapping": (
                "gather data.xmat/data.xpos; world_position=local_position@"
                "xmat.T+xpos and world_normal=local_normal@xmat.T; cast the "
                "returned array to float32"
            ),
            "batched_form": "vmap over state batch, vectorized gather over NC",
            "physics_step_required": False,
        },
        "apply_contact_forces_no_normal": {
            "mapping": [
                "zero qfrc_applied and xfrc_applied",
                "compute h_cp_w from current xmat/xpos and float32 hand_cp_b",
                "compute curr_diff in float64 then cast the returned vector to float32",
                "spring_force = (obj_cp_w - h_cp_w) * 500",
                "vmap mjx.apply_ft(model, data, force, zero_torque, h_cp_w, body_id)",
                "sum the NC generalized-force vectors into data.qfrc_applied",
                "recompute ctrl from current hand qpos with the fixed qpos-to-ctrl matrix",
                "set data.qvel to exact zero before stepping",
            ],
            "public_mjx_primitive": "mujoco.mjx.apply_ft",
            "important_ordering_constraint": (
                "A fused/reassociated GPU reduction over NC is not byte-equivalent "
                "to the CPU loop that accumulates mj_applyFT in contact order."
            ),
        },
        "step_sim": {
            "mapping": (
                "jax.lax.fori_loop(0, 10, lambda _, d: mjx.step(model, d), data)"
            ),
            "production_substeps": 10,
            "production_outer_iterations": 100,
            "mujoco_steps_per_grasp_admm": 1000,
            "integrator": _enum_name(mujoco.mjtIntegrator, model.opt.integrator),
            "solver": _enum_name(mujoco.mjtSolver, model.opt.solver),
            "solver_iterations": int(model.opt.iterations),
        },
        "filter_boundary": {
            "recommended_mapping": (
                "copy final candidate qpos/qvel into a pristine CPU MjData, run "
                "mj_forward, then keep the existing CPU GraspFilter, contact "
                "ordering, QP filter, hybrid-template update and pregrasp path"
            ),
            "reason": (
                "MJX uses fixed-size contact buffers and SAT for convex meshes, "
                "while the current filter and hybrid update consume CPU MuJoCo "
                "contact identities/order and temporarily change mesh margins."
            ),
        },
    }


def _ab_protocol(input_path: Path) -> dict[str, Any]:
    return {
        "run_allowed_now": False,
        "why_locked": (
            "The unmodified production model cannot pass mjx.put_model. A CUDA "
            "timing run before an explicitly reviewed collision/margin treatment "
            "would measure a different model, not Dexonomy."
        ),
        "correctness_widths": [2, 8],
        "sample_selection": {
            "seed_input": str(input_path.resolve()),
            "rule": (
                "Use two and then eight distinct real Sharpa records with the "
                "same scene/model; do not duplicate one state merely to fill B."
            ),
        },
        "gate_1_forced_input_hand_island": {
            "outer_iterations": 100,
            "substeps_per_outer": 10,
            "early_stop": False,
            "fallback": False,
            "procedure": (
                "Capture the CPU oracle's ordered hand_cp_b/obj_cp_w inputs for "
                "every outer iteration. Replay those identical inputs through "
                "CPU MuJoCo and the candidate MJX hand island from identical "
                "qpos/qvel/mocap/ctrl state."
            ),
        },
        "gate_2_closed_loop": {
            "procedure": (
                "Run the unchanged object projection, Clarabel QP/backward and "
                "dual update per sample; replace only the hand-force/10-step "
                "MuJoCo island with batched MJX, for all 100 outer iterations."
            ),
            "cpu_finalization": (
                "Transfer final state back to CPU MuJoCo before every official "
                "filter/template/pregrasp decision."
            ),
        },
        "trace_every_outer_iteration": [
            "qpos float64 raw bits and abs/rel error",
            "qvel float64 raw bits and abs/rel error",
            "ctrl and qfrc_applied",
            "float32 curr_diff returned by apply_contact_forces_no_normal",
            "float32 transformed hand contact points/normals",
            "active contact count plus canonical (geom1, geom2, dist, pos, frame)",
            "cp_o, cp_h and lam at the ADMM boundary",
        ],
        "final_compare": [
            "GraspFilter boolean and every ho_c leaf",
            "grasp_qpos, squeeze_qpos, pregrasp_qpos",
            "hybrid hand_cpn_w/body order",
            "success/failure classification and serialized output leaves",
        ],
        "repeatability": (
            "Run candidate B/B twice on the same physical H100 and compare raw "
            "traces before comparing candidate with CPU."
        ),
        "timing_unlock": (
            "Only after B=2 and B=8 scientific gates pass. Warm JIT outside the "
            "window, synchronize once around the full 100-outer trajectory, then "
            "probe B=16/32 and double until throughput plateaus or memory reaches "
            "a predeclared limit."
        ),
        "performance_claim_allowed": False,
    }


def _isolation_plan() -> dict[str, Any]:
    return {
        "mechanically_isolatable": True,
        "installed_by_this_audit": False,
        "current_dexonomy_environment": {
            "python": sys.version,
            "mujoco": mujoco.__version__,
            "jax_present": False,
            "mujoco_mjx_present": False,
        },
        "lab_only_environment": {
            "strategy": (
                "Create a fresh venv below a dedicated lab run root; never add it "
                "to the production conda environment or production launchers."
            ),
            "pins_from_official_3_3_3_requirements": {
                "mujoco": "3.3.3",
                "mujoco-mjx": "3.3.3",
                "jax": "0.4.34",
                "jaxlib": "0.4.34",
                "jax-cuda12-plugin": "0.4.34",
                "jax-cuda12-pjrt": "0.4.34",
            },
            "cuda_variant": (
                "The official 3.3.3 cuda_requirements uses jax[cuda12_local]. "
                "The compute-node preflight must prove the lab process can see "
                "CUDA 12 runtime, cuDNN >= 9.1, the H100, and no login-node driver."
            ),
            "required_process_environment": {
                "PYTHONNOUSERSITE": "1",
                "JAX_ENABLE_X64": "1",
                "JAX_DEFAULT_MATMUL_PRECISION": "highest",
                "XLA_FLAGS": "--xla_gpu_triton_gemm_any=true",
            },
            "preflight": [
                "assert import paths are all inside the lab venv",
                "assert mujoco, mujoco-mjx, jax and jaxlib pinned versions",
                "assert jax.config.x64_enabled",
                "assert exactly the requested physical GPU UUID is visible",
                "assert a float64 JAX kernel executes on H100",
                "run mjx.put_model on the original model and require the expected fail-closed blocker",
            ],
        },
        "scientific_isolation_caveat": (
            "Package isolation is feasible; that does not make the original "
            "Sharpa model MJX-compatible. Collision/margin semantics remain the "
            "blocking scientific issue."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument(
        "--hand-xml", type=Path, default=Path("assets/hand/sharpa/right.xml")
    )
    parser.add_argument(
        "--template-root",
        type=Path,
        default=Path("assets/hand/sharpa/init_tmpl"),
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input.resolve(strict=True)
    hand_xml = args.hand_xml.resolve(strict=True)
    template_root = args.template_root.resolve(strict=True)
    if mujoco.__version__ != OFFICIAL_TAG:
        raise RuntimeError(
            f"This audit is pinned to MuJoCo {OFFICIAL_TAG}, got {mujoco.__version__}"
        )

    source_before = {
        "input_sha256": _sha256(input_path),
        "hand_xml_sha256": _sha256(hand_xml),
        "original_templates": _template_tree_digest(template_root),
    }
    grasp_data = np.load(input_path, allow_pickle=True).item()
    if grasp_data.get("hand_name") != "sharpa":
        raise RuntimeError(f"Expected a Sharpa record, got {grasp_data.get('hand_name')!r}")
    scene_path = Path(str(grasp_data["scene_path"]))
    if not scene_path.is_absolute():
        scene_path = (Path.cwd() / scene_path).resolve(strict=True)
    scene_cfg = load_scene_cfg(str(scene_path))

    sim_env = MuJoCo_OptEnv(
        HandCfg(xml_path=str(hand_xml), freejoint=True),
        scene_cfg,
        MuJoCo_OptCfg(obj_margin=0.045),
    )
    sim_env.reset_qpos(grasp_data["grasp_qpos"][0])
    sim_env.set_obj_margin(0.001)
    mujoco.mj_forward(sim_env._model, sim_env._data)
    model, data = sim_env._model, sim_env._data

    collision = _collision_audit(model)
    feature = _feature_audit(model)
    model_dims = {
        name: int(getattr(model, name))
        for name in (
            "nq",
            "nv",
            "nu",
            "na",
            "nbody",
            "njnt",
            "ngeom",
            "nsite",
            "nmesh",
            "nmeshvert",
            "nmeshface",
            "npair",
            "nexclude",
            "neq",
            "ntendon",
            "nsensor",
            "nkey",
            "nmocap",
            "nplugin",
            "nskin",
            "nflex",
        )
    }
    source_after = {
        "input_sha256": _sha256(input_path),
        "hand_xml_sha256": _sha256(hand_xml),
        "original_templates": _template_tree_digest(template_root),
    }
    immutable = source_before == source_after
    if not immutable:
        raise RuntimeError("Source/template immutability check failed")

    direct_pass = bool(
        feature["primitive_feature_gate"]["passed"]
        and collision["direct_mjx_put_model_expected_to_pass"]
    )
    report = {
        "schema": SCHEMA,
        "status": "pass_static_audit",
        "scope": {
            "cpu_only": True,
            "jax_imported": False,
            "mjx_imported": False,
            "package_install_performed": False,
            "slurm_or_gpu_work_performed": False,
            "production_code_edited": False,
        },
        "hardware": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python_executable": sys.executable,
            "python": sys.version,
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
        },
        "input": {
            "path": str(input_path),
            "scene_path": str(scene_path),
            "hand_xml": str(hand_xml),
            "hand_name": grasp_data["hand_name"],
            "template_name": grasp_data.get("tmpl_name"),
            "sphere_label_note": (
                "26_Sphere_4_Finger is the grasp-template family label. The "
                "selected real DGN scene object is core_pillow and its compiled "
                "collision representation contains meshes, not mjGEOM_SPHERE."
            ),
            "contact_count": len(grasp_data["hand_cbody"]),
            "grasp_qpos_shape": list(grasp_data["grasp_qpos"].shape),
            "runtime_object_margin": 0.001,
        },
        "model_dimensions": model_dims,
        "actual_cpu_state_after_forward": {
            "ncon": int(data.ncon),
            "nefc": int(data.nefc),
            "qpos_dtype": str(data.qpos.dtype),
            "qvel_dtype": str(data.qvel.dtype),
        },
        "feature_audit": feature,
        "collision_audit": collision,
        "direct_original_model_gate": {
            "passed": direct_pass,
            "expected_mjx_put_model_result": "pass" if direct_pass else "fail_closed",
            "scientific_interpretation": (
                "The enum-level dynamics are supported, but the original model "
                "cannot be copied to MJX 3.3.3 without changing collision or "
                "mesh-margin semantics."
                if not direct_pass
                else "No static blocker found; a real put_model gate is still required."
            ),
        },
        "runtime_mapping": _runtime_mapping(model, grasp_data),
        "ab_protocol": _ab_protocol(input_path),
        "isolation": _isolation_plan(),
        "speedup_assessment": {
            "tens_fold_claim_supported": False,
            "reason": [
                "No MJX runtime was installed or timed in this static audit.",
                "The official MJX 3.3.3 documentation says one scene can be about 10x slower than CPU and that the strongest GPU throughput needs thousands or tens of thousands of parallel scenes.",
                "This model has uncapped candidate collision pairs and large convex meshes well beyond official guidance.",
                "Any collision simplification capable of making it fast changes the scientific model and needs a separate output-accuracy decision.",
            ],
            "possible_if_accuracy_contract_changes": (
                "A surrogate model with zero mesh margins, cylinder replacements, "
                "small <=32/64-vertex convex hulls and explicit collision pairs "
                "could be benchmarked, but it is not an exact Dexonomy replacement."
            ),
        },
        "source_invariants": {
            "passed": immutable,
            "before": source_before,
            "after": source_after,
        },
        "official_sources": OFFICIAL_SOURCES,
    }

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
