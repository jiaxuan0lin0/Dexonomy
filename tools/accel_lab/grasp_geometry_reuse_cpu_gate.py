#!/usr/bin/env python3
"""CPU-only exactness and Amdahl audit for grasp geometry reuse.

This lab gate never imports Warp, initializes CUDA, submits Slurm work, or
changes production code/templates.  It exercises three real Sharpa records:

* A and B use different contact layouts in the same scene;
* C uses A's contact layout in a different scene;
* A -> B -> A proves that a resettable live slot is not polluted by prior use.

The candidate shares only an immutable compiled ``MjModel``.  Every active
lane owns an independent ``MjData`` and independent Python/NumPy scratch.  The
gate also proves that an exact-byte object-geometry pack and an MJB compiled
model image reproduce their direct inputs before proposing a very small GPU
promotion gate.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from dexonomy.sim import HandCfg, MuJoCo_OptCfg, MuJoCo_OptEnv
from dexonomy.util.file_util import load_scene_cfg
from dexonomy.util.sharpa_projection_exact import (
    ExactCachedProximityQuery,
    SharpaProjectionPlan,
    build_sharpa_projection_plan,
    project_to_sharpa_exact,
)
from tools.exact_npy_pack import PackReader, create_bundle_from_raw_records


ALLOWED_OUTPUT_ROOT = (
    REPOSITORY / "output" / "optimization" / "crane5_accel_lab"
)
HAND_XML = REPOSITORY / "assets" / "hand" / "sharpa" / "right.xml"
ORIGINAL_TEMPLATES = REPOSITORY / "assets" / "hand" / "sharpa" / "init_tmpl"
INPUT_ROOT = (
    REPOSITORY
    / "output/optimization/crane6_62357/scene_local_init_n64_e1_r1/init_data"
)
PRODUCTION_PROFILE = (
    REPOSITORY
    / "output/optimization/crane5_accel_lab/grasp_worker_saturation/"
    "job62495_p24_p30_p24_packed_r1/report.json"
)

RECORDS = {
    "A": (
        "9_Palmar_Pinch/"
        "sem_Candle_89906b8bba22c83d80fa98b5eeb7036c/"
        "floating/scale017/0_40_grasp.npy"
    ),
    "B": (
        "15_Fixed_Hook/"
        "sem_Candle_89906b8bba22c83d80fa98b5eeb7036c/"
        "floating/scale017/0_45_grasp.npy"
    ),
    "C": (
        "15_Fixed_Hook/"
        "sem_VideoGameConsole_47267d5efe13508c566636e42679cc7f/"
        "floating/scale005/0_90_grasp.npy"
    ),
}

DATA_NESTED_LISTS = ("contact", "warning", "solver")
MODEL_RECORD = "models/candle.mjb"
OBJECT_RECORDS = {
    "A": "objects/candle.npy",
    "C": "objects/video-game-console.npy",
}


class GateError(RuntimeError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GateError(message)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument("--outer", type=int, default=10)
    parser.add_argument("--timing-repeats", type=int, default=20)
    return parser.parse_args()


def _fresh_output(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    allowed = ALLOWED_OUTPUT_ROOT.resolve()
    _require(allowed in resolved.parents, f"output escapes lab root: {resolved}")
    _require(
        resolved.name.startswith("grasp_geometry_reuse_cpu"),
        "artifact directory must start with grasp_geometry_reuse_cpu",
    )
    _require(not resolved.exists() and not resolved.is_symlink(), "output exists")
    resolved.mkdir(parents=True)
    return resolved


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _bytes_digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _array_digest(value: np.ndarray) -> str:
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(repr(value.shape).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def _array_equal(left: np.ndarray, right: np.ndarray) -> bool:
    return (
        left.dtype == right.dtype
        and left.shape == right.shape
        and left.strides == right.strides
        and left.tobytes(order="C") == right.tobytes(order="C")
    )


def _nested_equal(left: Any, right: Any) -> bool:
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return _array_equal(left, right)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _nested_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _nested_equal(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right


def _public_arrays(value: Any) -> dict[str, np.ndarray]:
    result = {}
    for name in dir(value):
        if name.startswith("_"):
            continue
        try:
            candidate = getattr(value, name)
        except Exception:
            continue
        if isinstance(candidate, np.ndarray):
            result[name] = candidate
    return result


def _public_scalars(value: Any) -> dict[str, int | float]:
    result = {}
    for name in dir(value):
        if name.startswith("_"):
            continue
        try:
            candidate = getattr(value, name)
        except Exception:
            continue
        if isinstance(candidate, (int, float, np.integer, np.floating)):
            result[name] = candidate.item() if hasattr(candidate, "item") else candidate
    return result


def _inactive_workspace(data: mujoco.MjData, name: str) -> bool:
    island = {
        "dof_island", "efc_island", "iLD", "iLDiagInv", "iM",
        "iM_colind", "iM_rowadr", "iM_rownnz", "iacc", "iacc_smooth",
        "iefc_D", "iefc_J", "iefc_JT", "iefc_JT_colind",
        "iefc_JT_rowadr", "iefc_JT_rownnz", "iefc_JT_rowsuper",
        "iefc_J_colind", "iefc_J_rowadr", "iefc_J_rownnz",
        "iefc_J_rowsuper", "iefc_R", "iefc_aref", "iefc_force",
        "iefc_frictionloss", "iefc_id", "iefc_state", "iefc_type",
        "ifrc_constraint", "ifrc_smooth", "island_dofadr", "island_idofadr",
        "island_iefcadr", "island_ne", "island_nefc", "island_nf",
        "island_nv", "map_dof2idof", "map_efc2iefc", "map_idof2dof",
        "map_iefc2efc",
    }
    if int(data.nisland) == 0 and int(data.nidof) == 0 and name in island:
        return True
    if data.efc_AR.size == 0 and name in {
        "efc_AR_colind", "efc_AR_rowadr", "efc_AR_rownnz"
    }:
        return True
    if name in {
        "efc_J_colind", "efc_J_rowadr", "efc_J_rownnz", "efc_J_rowsuper",
        "efc_JT_colind", "efc_JT_rowadr", "efc_JT_rownnz",
        "efc_JT_rowsuper",
    }:
        return True
    if int(data.threadpool) == 0 and name == "maxuse_threadstack":
        return True
    return False


def _compare_mjdata(left: mujoco.MjData, right: mujoco.MjData) -> dict[str, Any]:
    left_scalars, right_scalars = _public_scalars(left), _public_scalars(right)
    # These four values are documented high-water telemetry.  Reusing an
    # MjData slot intentionally retains prior maxima; they do not participate
    # in dynamics, contacts, solver inputs, or serialized grasp output.
    for telemetry_name in (
        "maxuse_arena", "maxuse_con", "maxuse_efc", "maxuse_stack"
    ):
        left_scalars.pop(telemetry_name, None)
        right_scalars.pop(telemetry_name, None)
    if left_scalars != right_scalars:
        names = sorted(
            name
            for name in left_scalars.keys() | right_scalars.keys()
            if left_scalars.get(name) != right_scalars.get(name)
        )
        return {
            "equal": False,
            "scope": "scalar",
            "differences": {
                name: {"left": left_scalars.get(name), "right": right_scalars.get(name)}
                for name in names
            },
        }
    compared_bytes = 0
    left_arrays, right_arrays = _public_arrays(left), _public_arrays(right)
    if left_arrays.keys() != right_arrays.keys():
        return {"equal": False, "scope": "array_keys"}
    for name in sorted(left_arrays):
        if _inactive_workspace(left, name):
            continue
        compared_bytes += left_arrays[name].nbytes
        if not _array_equal(left_arrays[name], right_arrays[name]):
            return {
                "equal": False,
                "scope": "array",
                "name": name,
                "left": _array_digest(left_arrays[name]),
                "right": _array_digest(right_arrays[name]),
            }
    for parent in DATA_NESTED_LISTS:
        left_arrays = _public_arrays(getattr(left, parent))
        right_arrays = _public_arrays(getattr(right, parent))
        if left_arrays.keys() != right_arrays.keys():
            return {"equal": False, "scope": parent + "_keys"}
        for name in sorted(left_arrays):
            compared_bytes += left_arrays[name].nbytes
            if not _array_equal(left_arrays[name], right_arrays[name]):
                return {"equal": False, "scope": parent, "name": name}
    return {
        "equal": True,
        "compared_bytes": compared_bytes,
        "excluded_scalar_telemetry": [
            "maxuse_arena", "maxuse_con", "maxuse_efc", "maxuse_stack"
        ],
    }


def _model_array_compare(left: mujoco.MjModel, right: mujoco.MjModel) -> dict:
    left_arrays, right_arrays = _public_arrays(left), _public_arrays(right)
    mismatches = []
    compared_bytes = 0
    for name in sorted(left_arrays.keys() & right_arrays.keys()):
        compared_bytes += left_arrays[name].nbytes
        if not _array_equal(left_arrays[name], right_arrays[name]):
            mismatches.append(name)
    return {
        "equal": left_arrays.keys() == right_arrays.keys() and not mismatches,
        "array_count": len(left_arrays),
        "compared_bytes": compared_bytes,
        "mismatches": mismatches,
    }


def _template_snapshot() -> dict[str, Any]:
    paths = sorted(ORIGINAL_TEMPLATES.glob("*.npy"))
    digest = hashlib.sha256(b"DEXONOMY-SHARPA-ORIGINAL-33-V1\0")
    for path in paths:
        digest.update(path.name.encode())
        digest.update(bytes.fromhex(_sha256(path)))
    return {"count": len(paths), "sha256": digest.hexdigest()}


def _load_records() -> dict[str, dict[str, Any]]:
    records = {}
    for name, relative in RECORDS.items():
        path = (INPUT_ROOT / relative).resolve()
        _require(path.is_file() and not path.is_symlink(), f"missing input: {path}")
        value = np.load(path, allow_pickle=True).item()
        _require(value["hand_name"] == "sharpa", f"not Sharpa: {path}")
        records[name] = {
            "path": path,
            "sha256": _sha256(path),
            "data": value,
            "scene": load_scene_cfg(value["scene_path"]),
            "scene_path": str(Path(value["scene_path"]).resolve()),
            "nc": len(value["hand_cbody"]),
        }
    _require(records["A"]["scene_path"] == records["B"]["scene_path"], "A/B scene")
    _require(records["A"]["scene_path"] != records["C"]["scene_path"], "A/C scene")
    _require(records["A"]["nc"] == 2, "A NC")
    _require(records["B"]["nc"] == records["C"]["nc"] == 16, "B/C NC")
    _require(
        tuple(records["B"]["data"]["hand_cbody"])
        == tuple(records["C"]["data"]["hand_cbody"]),
        "B/C hand layout",
    )
    return records


def _new_env(record: dict[str, Any]) -> MuJoCo_OptEnv:
    return MuJoCo_OptEnv(
        HandCfg(xml_path=str(HAND_XML), freejoint=True),
        record["scene"],
        MuJoCo_OptCfg(obj_margin=0.045),
    )


def _copy_wrapper_state(prototype: MuJoCo_OptEnv, model: mujoco.MjModel) -> MuJoCo_OptEnv:
    """Create an independent live environment around the supplied model."""
    result = object.__new__(type(prototype))
    for name, value in prototype.__dict__.items():
        if name in {"_model", "_data", "_spec"}:
            continue
        if name == "_cfg":
            value = copy.deepcopy(value)
        elif isinstance(value, np.ndarray):
            value = value.copy()
        elif isinstance(value, (list, dict, set)):
            value = copy.deepcopy(value)
        setattr(result, name, value)
    result._spec = None
    result._model = model
    result._data = mujoco.MjData(model)
    result.reset_qpos(result.get_hand_qpos(), set_ctrl=False)
    return result


def _shared_data_env(prototype: MuJoCo_OptEnv) -> MuJoCo_OptEnv:
    return _copy_wrapper_state(prototype, prototype._model)


def _reset_for_record(env: MuJoCo_OptEnv, record: dict[str, Any]) -> np.ndarray:
    data = record["data"]
    # The current isolated-model path resets/forwards while the model still has
    # the pregrasp margin (0.045), then changes it to the grasp margin without
    # another forward.  A shared model must restore that exact pre-reset margin
    # transactionally; otherwise an earlier lane's 0.001 margin changes the
    # next lane's initial contact workspace and its later trajectory.
    env.set_obj_margin(0.045)
    env.reset_qpos(data["grasp_qpos"][0])
    env.set_obj_margin(0.001)
    return env.transform_cpn_w2b(data["hand_cbody"], data["hand_cpn_w"])


def _create_geom_mesh(env: MuJoCo_OptEnv, geom_id: int) -> trimesh.Trimesh:
    model = env._model
    mesh_id = int(model.geom_dataid[geom_id])
    vertex_start = int(model.mesh_vertadr[mesh_id])
    vertex_num = int(model.mesh_vertnum[mesh_id])
    face_start = int(model.mesh_faceadr[mesh_id])
    face_num = int(model.mesh_facenum[mesh_id])
    return trimesh.Trimesh(
        vertices=model.mesh_vert[vertex_start : vertex_start + vertex_num],
        faces=model.mesh_face[face_start : face_start + face_num],
    )


def _projection_plan(env: MuJoCo_OptEnv, hand_cbody: Iterable[str]) -> SharpaProjectionPlan:
    names = tuple(str(name) for name in hand_cbody)
    selected = []
    for name in names:
        body_id = env._model.body(env._cfg.hand_prefix + name).id
        geom_ids = np.flatnonzero(env._model.geom_bodyid == body_id)
        chosen = None
        for raw_geom_id in geom_ids:
            geom_id = int(raw_geom_id)
            visual = (
                env._model.geom_contype[geom_id] == 0
                and env._model.geom_conaffinity[geom_id] == 0
            )
            if not visual:
                chosen = geom_id
                break
        _require(chosen is not None, f"no collision geom: {name}")
        selected.append(chosen)
    proxies: list[ExactCachedProximityQuery | None] = [None] * env._model.ngeom
    for geom_id in selected:
        if (
            int(env._model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_MESH)
            and proxies[geom_id] is None
        ):
            proxies[geom_id] = ExactCachedProximityQuery(_create_geom_mesh(env, geom_id))
    return build_sharpa_projection_plan(env, names, proxies, selected)


def _plan_fingerprint(plan: SharpaProjectionPlan) -> dict[str, Any]:
    return {
        "hand_cbody": list(plan.hand_cbody),
        "body_ids": _array_digest(plan.body_ids),
        "geom_ids": _array_digest(plan.geom_ids),
        "geom_types": _array_digest(plan.geom_types),
        "geom_sizes": _array_digest(plan.geom_sizes),
        "geom_positions": _array_digest(plan.geom_positions),
        "geom_rotations": _array_digest(plan.geom_rotations),
        "mesh_proxy_count": sum(proxy is not None for proxy in plan.mesh_proxies),
    }


def _compare_step(
    reference: MuJoCo_OptEnv,
    candidate: MuJoCo_OptEnv,
    record: dict[str, Any],
    reference_local: np.ndarray,
    candidate_local: np.ndarray,
    reference_plan: SharpaProjectionPlan,
    candidate_plan: SharpaProjectionPlan,
    step: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    data = record["data"]
    target = np.asarray(data["obj_cpn_w"][:, :3], dtype=np.float64).copy()
    # A deterministic changing target prevents an accidental constant-result
    # cache from passing while preserving identical scalar arithmetic in A/B.
    target[:, 0] += np.float64(step + 1) * np.float64(1e-7)
    target[:, 2] -= np.float64(step + 1) * np.float64(3e-8)

    reference_world, reference_body = project_to_sharpa_exact(
        target, reference, reference_plan
    )
    candidate_world, candidate_body = project_to_sharpa_exact(
        target, candidate, candidate_plan
    )
    if not _array_equal(reference_world, candidate_world) or not _array_equal(
        reference_body, candidate_body
    ):
        raise GateError(f"projection mismatch at step {step}")
    reference_local = reference_local.copy()
    candidate_local = candidate_local.copy()
    reference_local[:, :3] = reference_body
    candidate_local[:, :3] = candidate_body

    reference_diff = reference.apply_contact_forces_no_normal(
        data["hand_cbody"], reference_local, target
    )
    candidate_diff = candidate.apply_contact_forces_no_normal(
        data["hand_cbody"], candidate_local, target
    )
    if not _array_equal(reference_diff, candidate_diff):
        raise GateError(f"force result mismatch at step {step}")
    reference.step_sim(10)
    candidate.step_sim(10)
    reference_transform = reference.transform_cpn_b2w(
        data["hand_cbody"], reference_local
    )
    candidate_transform = candidate.transform_cpn_b2w(
        data["hand_cbody"], candidate_local
    )
    if not _array_equal(reference_transform, candidate_transform):
        raise GateError(f"transform mismatch at step {step}")
    state = _compare_mjdata(reference._data, candidate._data)
    if not state["equal"]:
        raise GateError(f"MjData mismatch at step {step}: {state}")
    return reference_local, candidate_local, state


def _run_lane_pair(
    reference: MuJoCo_OptEnv,
    candidate: MuJoCo_OptEnv,
    record: dict[str, Any],
    candidate_plan: SharpaProjectionPlan,
    outer: int,
) -> dict[str, Any]:
    reference_local = _reset_for_record(reference, record)
    candidate_local = _reset_for_record(candidate, record)
    _require(_array_equal(reference_local, candidate_local), "initial transform mismatch")
    reference_plan = _projection_plan(reference, record["data"]["hand_cbody"])
    compared = 0
    for step in range(outer):
        reference_local, candidate_local, state = _compare_step(
            reference,
            candidate,
            record,
            reference_local,
            candidate_local,
            reference_plan,
            candidate_plan,
            step,
        )
        compared += int(state["compared_bytes"])
    # Exercise the temporal margin/filter boundary and verify restoration.
    reference_contacts = reference.get_contacts(0.045)
    candidate_contacts = candidate.get_contacts(0.045)
    _require(_nested_equal(reference_contacts, candidate_contacts), "contacts mismatch")
    state = _compare_mjdata(reference._data, candidate._data)
    _require(state["equal"], f"post-filter state mismatch: {state}")
    return {
        "outer": outer,
        "substeps": outer * 10,
        "state_checkpoints": outer + 1,
        "compared_mjdata_bytes": compared + int(state["compared_bytes"]),
        "contact_payload_raw_exact": True,
        "final_qpos_sha256": _array_digest(reference._data.qpos),
    }


def _state_reuse_gate(records: dict[str, dict[str, Any]], outer: int) -> dict:
    # Baseline owns separate copied models.  Candidate A/B slots own separate
    # MjData but intentionally share one model, matching a scene-local pool.
    reference_prototype = _new_env(records["A"])
    candidate_prototype = _new_env(records["A"])
    reference_a = reference_prototype.clone_compiled_model()
    reference_b = reference_prototype.clone_compiled_model()
    candidate_a = _shared_data_env(candidate_prototype)
    candidate_b = _shared_data_env(candidate_prototype)
    _require(candidate_a._model is candidate_b._model, "candidate model not shared")
    _require(candidate_a._data is not candidate_b._data, "candidate data shared")

    # Prepare both before stepping either one.  B's reset mutates the shared
    # keyframe after A was initialized; A must nevertheless remain exact.
    reference_a_local = _reset_for_record(reference_a, records["A"])
    reference_b_local = _reset_for_record(reference_b, records["B"])
    candidate_a_local = _reset_for_record(candidate_a, records["A"])
    candidate_b_local = _reset_for_record(candidate_b, records["B"])
    plan_a = _projection_plan(candidate_a, records["A"]["data"]["hand_cbody"])
    plan_b = _projection_plan(candidate_b, records["B"]["data"]["hand_cbody"])
    reference_plan_a = _projection_plan(reference_a, records["A"]["data"]["hand_cbody"])
    reference_plan_b = _projection_plan(reference_b, records["B"]["data"]["hand_cbody"])
    compared = 0
    for step in range(outer):
        reference_a_local, candidate_a_local, state_a = _compare_step(
            reference_a, candidate_a, records["A"], reference_a_local,
            candidate_a_local, reference_plan_a, plan_a, step
        )
        reference_b_local, candidate_b_local, state_b = _compare_step(
            reference_b, candidate_b, records["B"], reference_b_local,
            candidate_b_local, reference_plan_b, plan_b, step
        )
        compared += int(state_a["compared_bytes"]) + int(state_b["compared_bytes"])

    # Reuse slot A after B, and compare it with a new copied-model oracle.
    reference_a2 = reference_prototype.clone_compiled_model()
    a2 = _run_lane_pair(reference_a2, candidate_a, records["A"], plan_a, outer)

    # Cross-scene plan reuse is tested separately with B's mesh-bearing layout.
    reference_c_prototype = _new_env(records["C"])
    reference_c = reference_c_prototype.clone_compiled_model()
    candidate_c = _shared_data_env(reference_c_prototype)
    local_c_plan = _projection_plan(candidate_c, records["C"]["data"]["hand_cbody"])
    _require(
        _plan_fingerprint(plan_b) == _plan_fingerprint(local_c_plan),
        "cross-scene hand projection metadata differs",
    )
    cross_scene = _run_lane_pair(reference_c, candidate_c, records["C"], plan_b, outer)

    return {
        "passed": True,
        "same_scene_interleaved": {
            "layouts": ["A:NC2", "B:NC16"],
            "outer_per_lane": outer,
            "substeps_per_lane": outer * 10,
            "candidate_model_shared": True,
            "candidate_mjdata_independent": True,
            "compared_mjdata_bytes": compared,
            "all_checkpoints_raw_exact": True,
        },
        "a_after_b_reset": a2,
        "cross_scene_projection_plan": {
            **cross_scene,
            "plan_fingerprint": _plan_fingerprint(plan_b),
            "raw_exact": True,
            "scope": "sequential read-only plan reuse; no thread-safety claim",
        },
    }


def _object_geometry(record: dict[str, Any]) -> dict[str, np.ndarray]:
    scene_cfg = record["scene"]["scene"]
    _require(len(scene_cfg) == 1, "object loader expects one object")
    _, obj_cfg = next(iter(scene_cfg.items()))
    _require(obj_cfg["type"] == "rigid_object", "object must be rigid")
    mesh = trimesh.load_mesh(obj_cfg["file_path"])
    mesh.apply_scale(obj_cfg["scale"])
    translation = obj_cfg["pose"][:3]
    quaternion = obj_cfg["pose"][3:]
    rotation = Rotation.from_quat(
        [quaternion[1], quaternion[2], quaternion[3], quaternion[0]]
    ).as_matrix()
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    mesh.apply_transform(transform)
    return {
        "vertices": np.asarray(mesh.vertices).copy(),
        "vertex_normals": np.asarray(mesh.vertex_normals).copy(),
        "faces": np.asarray(mesh.faces, dtype=np.int64).copy(),
    }


def _encode_npy(value: dict[str, Any]) -> bytes:
    stream = io.BytesIO()
    np.save(stream, value)
    return stream.getvalue()


def _mjb_bytes(model: mujoco.MjModel) -> tuple[bytes, float]:
    buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    started = time.perf_counter()
    mujoco.mj_saveModel(model, buffer=buffer)
    return buffer.tobytes(), time.perf_counter() - started


def _pack_gate(
    output: Path,
    records: dict[str, dict[str, Any]],
    model_prototype: MuJoCo_OptEnv,
) -> tuple[dict, bytes]:
    direct = {}
    payloads = []
    for name in ("A", "C"):
        started = time.perf_counter()
        geometry = _object_geometry(records[name])
        direct_seconds = time.perf_counter() - started
        payload = _encode_npy(geometry)
        direct[name] = {
            "seconds": direct_seconds,
            "payload_bytes": len(payload),
            "arrays": {key: _array_digest(value) for key, value in geometry.items()},
        }
        payloads.append((OBJECT_RECORDS[name], payload))
    mjb, save_seconds = _mjb_bytes(model_prototype._model)
    payloads.append((MODEL_RECORD, mjb))
    bundle = output / "geometry-and-model.dxnp"
    summary = create_bundle_from_raw_records(payloads, bundle)

    packed = {}
    with PackReader(bundle, use_mmap=True) as reader:
        for name in ("A", "C"):
            started = time.perf_counter()
            geometry = reader.load_dict(OBJECT_RECORDS[name])
            elapsed = time.perf_counter() - started
            expected = _object_geometry(records[name])
            _require(_nested_equal(expected, geometry), f"packed object mismatch: {name}")
            reconstructed = trimesh.Trimesh(
                vertices=geometry["vertices"],
                faces=geometry["faces"],
                process=False,
            )
            _require(
                _array_equal(np.asarray(reconstructed.vertices), geometry["vertices"])
                and _array_equal(np.asarray(reconstructed.faces), geometry["faces"]),
                f"reconstructed mesh mismatch: {name}",
            )
            packed[name] = {
                "seconds": elapsed,
                "raw_exact": True,
                "arrays": {key: _array_digest(value) for key, value in geometry.items()},
            }
        model_payload = reader.read_raw(MODEL_RECORD)
    _require(model_payload == mjb, "MJB bundle payload mismatch")
    loaded_model = mujoco.MjModel.from_binary_path(
        "scene.mjb", {"scene.mjb": model_payload}
    )
    model_compare = _model_array_compare(model_prototype._model, loaded_model)
    _require(model_compare["equal"], f"MJB model mismatch: {model_compare}")
    return {
        "passed": True,
        "bundle": summary,
        "direct": direct,
        "packed": packed,
        "mjb": {
            "bytes": len(mjb),
            "sha256": _bytes_digest(mjb),
            "save_seconds": save_seconds,
            "public_model_arrays": model_compare,
        },
    }, mjb


def _median(values: list[float]) -> float:
    return float(statistics.median(values))


def _timing_gate(
    record: dict[str, Any],
    prototype: MuJoCo_OptEnv,
    mjb: bytes,
    repeats: int,
) -> dict:
    repeats = max(5, int(repeats))
    direct_compile_times = []
    for _ in range(3):
        started = time.perf_counter()
        value = _new_env(record)
        direct_compile_times.append(time.perf_counter() - started)
        del value
    clone_times = []
    shared_data_times = []
    clone_reset_times = []
    shared_data_reset_times = []
    mjb_times = []
    plan_times = []
    reset_times = []
    reusable = _shared_data_env(prototype)
    for index in range(repeats + 1):
        started = time.perf_counter()
        value = prototype.clone_compiled_model()
        clone_elapsed = time.perf_counter() - started
        del value

        started = time.perf_counter()
        value = prototype.clone_compiled_model()
        _reset_for_record(value, record)
        clone_reset_elapsed = time.perf_counter() - started
        del value

        started = time.perf_counter()
        value = _shared_data_env(prototype)
        shared_elapsed = time.perf_counter() - started
        del value

        started = time.perf_counter()
        value = _shared_data_env(prototype)
        _reset_for_record(value, record)
        shared_reset_elapsed = time.perf_counter() - started
        del value

        started = time.perf_counter()
        model = mujoco.MjModel.from_binary_path(
            "scene.mjb", {"scene.mjb": mjb}
        )
        value = _copy_wrapper_state(prototype, model)
        mjb_elapsed = time.perf_counter() - started
        del value, model

        started = time.perf_counter()
        _reset_for_record(reusable, record)
        reset_elapsed = time.perf_counter() - started

        started = time.perf_counter()
        _projection_plan(reusable, record["data"]["hand_cbody"])
        plan_elapsed = time.perf_counter() - started
        if index:
            clone_times.append(clone_elapsed)
            clone_reset_times.append(clone_reset_elapsed)
            shared_data_times.append(shared_elapsed)
            shared_data_reset_times.append(shared_reset_elapsed)
            mjb_times.append(mjb_elapsed)
            reset_times.append(reset_elapsed)
            plan_times.append(plan_elapsed)
    clone = _median(clone_times)
    shared = _median(shared_data_times)
    clone_reset = _median(clone_reset_times)
    shared_reset = _median(shared_data_reset_times)
    reset = _median(reset_times)
    mjb_load = _median(mjb_times)
    plan = _median(plan_times)
    direct_compile = _median(direct_compile_times)
    return {
        "repeats": repeats,
        "current_compiled_model_clone_seconds": clone,
        "direct_xml_mesh_compile_seconds": direct_compile,
        "independent_mjdata_shared_model_seconds": shared,
        "current_clone_plus_sample_reset_seconds": clone_reset,
        "shared_model_new_mjdata_plus_sample_reset_seconds": shared_reset,
        "reused_slot_reset_seconds": reset,
        "mjb_model_and_wrapper_seconds": mjb_load,
        "projection_plan_build_seconds": plan,
        "component_speedups": {
            "shared_model_new_mjdata_vs_current_clone": clone / shared,
            "mjb_model_wrapper_vs_direct_xml_mesh_compile": direct_compile / mjb_load,
            "shared_model_plus_reset_vs_current_clone_plus_reset": (
                clone_reset / shared_reset
            ),
            "reused_slot_reset_vs_current_clone": clone / reset,
            "reused_slot_reset_vs_current_clone_plus_reset": clone_reset / reset,
            "cached_plan_hit_vs_rebuild_model": "plan lookup is O(1); measured build is reported",
        },
        "samples": {
            "direct_xml_mesh_compile": direct_compile_times,
            "clone": clone_times,
            "clone_plus_sample_reset": clone_reset_times,
            "shared_model_new_mjdata": shared_data_times,
            "shared_model_new_mjdata_plus_sample_reset": shared_data_reset_times,
            "reused_slot_reset": reset_times,
            "mjb_model_and_wrapper": mjb_times,
            "projection_plan_build": plan_times,
        },
    }


def _production_evidence() -> dict[str, Any]:
    report = json.loads(PRODUCTION_PROFILE.read_text())
    run = report["runs"]["a24_before"]
    metrics = run["runtime_metrics"]
    counts = metrics["counts"]
    timings = metrics["timings_seconds"]
    inputs = int(run["result_count"])
    selected = {
        name: float(timings[name]) / inputs
        for name in (
            "input_wall_seconds",
            "mesh_query_init_seconds",
            "mesh_load_seconds",
            "bvh_build_seconds",
            "mesh_query_host_seconds",
            "mujoco_init_reset_seconds",
            "mujoco_seconds",
            "hand_projection_init_seconds",
            "hand_projection_seconds",
        )
    }
    wall = selected["input_wall_seconds"]
    initialization = (
        selected["mesh_query_init_seconds"]
        + selected["mujoco_init_reset_seconds"]
        + selected["hand_projection_init_seconds"]
    )
    geometry_runtime = (
        selected["mesh_query_host_seconds"]
        + selected["mujoco_seconds"]
        + selected["hand_projection_seconds"]
    )
    return {
        "source": str(PRODUCTION_PROFILE),
        "source_sha256": _sha256(PRODUCTION_PROFILE),
        "run": "a24_before",
        "inputs": inputs,
        "workers": int(run["workers"]),
        "wall_seconds": float(run["wall_seconds"]),
        "counts": {
            "mesh_cache_hits": int(counts["cache_hit"]),
            "mesh_cache_misses": int(counts["cache_miss"]),
            "warp_mesh_builds": int(counts["wp_mesh_build_count"]),
            "mujoco_cache_hits": int(counts["mujoco_model_cache_hit_count"]),
            "mujoco_cache_misses": int(counts["mujoco_model_cache_miss_count"]),
            "projection_plan_builds": int(counts["hand_projection_plan_count"]),
            "projection_calls": int(counts["hand_projection_call_count"]),
            "mesh_queries": int(counts["query_count"]),
        },
        "per_input_worker_seconds": selected,
        "amdahl": {
            "initialization_fraction": initialization / wall,
            "infinite_initialization_speedup_upper_bound": wall / (wall - initialization),
            "all_selected_geometry_fraction": (initialization + geometry_runtime) / wall,
            "infinite_all_selected_geometry_speedup_upper_bound": (
                wall / (wall - initialization - geometry_runtime)
            ),
            "warning": (
                "worker-summed phase time is divided by logical inputs; it is an "
                "Amdahl model, not physical critical-path attribution"
            ),
        },
    }


def _state_semantics() -> dict[str, Any]:
    return {
        "never_cache_across_admm_steps": [
            "MjData qpos/qvel/ctrl/qfrc_applied/contact/solver workspaces",
            "cp_o, cp_h, lam and projected triangle identity",
            "Sharpa body xmat/xpos and projection outputs",
            "MuJoCo contact/filter results",
        ],
        "immutable_and_cacheable": {
            "per_scene": [
                "compiled model image after exact config",
                "transformed object vertices/normals/faces",
                "Warp BVH topology (but not mutable output scratch)",
            ],
            "per_hand_layout": [
                "body/geom ids, geom sizes/local poses and read-only mesh proxy",
            ],
        },
        "ownership": {
            "MjModel": (
                "may be shared only inside one exact scene/config pool while model "
                "mutations are serialized; current keyframe and margin writes make "
                "unlocked threaded sharing unsafe"
            ),
            "MjData": "one independent instance per active lane; never shared",
            "projection_plan": (
                "safe result proven for sequential A/B/A and cross-scene reuse; "
                "no concurrent R-tree thread-safety claim"
            ),
            "warp_query": (
                "immutable mesh may be shared, but out_points/out_faces/barycentric "
                "scratch must be lane-local or immediately consumed"
            ),
        },
    }


def _next_gpu_gate() -> dict[str, Any]:
    return {
        "scope": "one H100, two scenes, four real records total",
        "baseline": "current scene cache + direct object loader",
        "candidate": (
            "node-local exact object pack + two reusable independent MuJoCo env "
            "slots per scene + sequential projection-plan cache"
        ),
        "separate_cold_start_branch": (
            "test node-local MJB only under the observed multi-worker NFS load; "
            "the isolated warm CPU gate found MJB load slower than warm XML compile"
        ),
        "sequence": "A(NC2), B(NC16), A(NC2), then second-scene NC16; 100 ADMM steps each",
        "exactness": [
            "all 100 cp_o/cp_h/lam boundaries raw exact",
            "MuJoCo qpos/qvel/contact payload raw exact",
            "final success/failure and every serialized NPY leaf raw exact",
            "ordinary solver failure classification unchanged; no early stop added",
        ],
        "performance_promotion": [
            "preparation component at least 10x",
            "whole selected endpoint at least 2% faster in stable A/B/A bracket",
            "no unbounded model/data/plan cache growth",
        ],
        "stop_conditions": [
            "any raw mismatch",
            "shared-model mutation leaking between slots",
            "whole endpoint gain hidden by noise",
        ],
    }


def main() -> int:
    args = _parse_args()
    _require(args.outer > 0 and args.outer <= 20, "outer must be 1..20 for CPU gate")
    output = _fresh_output(args.artifact_root)
    templates_before = _template_snapshot()
    source_paths = [
        REPOSITORY / "dexonomy/sim/mujoco_env.py",
        REPOSITORY / "dexonomy/op/gen_grasp_admm.py",
        REPOSITORY / "dexonomy/util/admm_mesh_query.py",
        REPOSITORY / "dexonomy/util/sharpa_projection_exact.py",
    ]
    sources_before = {str(path.relative_to(REPOSITORY)): _sha256(path) for path in source_paths}
    records = _load_records()

    started = time.perf_counter()
    state_gate = _state_reuse_gate(records, args.outer)
    state_seconds = time.perf_counter() - started

    model_prototype = _new_env(records["A"])
    pack_gate, mjb = _pack_gate(output, records, model_prototype)
    timing = _timing_gate(records["A"], model_prototype, mjb, args.timing_repeats)
    production = _production_evidence()

    templates_after = _template_snapshot()
    sources_after = {str(path.relative_to(REPOSITORY)): _sha256(path) for path in source_paths}
    _require(templates_before == templates_after, "original templates changed")
    _require(sources_before == sources_after, "production sources changed")

    report = {
        "schema": "dexonomy-grasp-geometry-reuse-cpu-gate-v1",
        "passed": True,
        "decision": (
            "promote_node_local_geometry_pack_and_reusable_independent_env_slots_"
            "to_minimal_gpu_gate; keep_shared_model_and_mjb_lab_only; "
            "reject_tens_fold_endpoint_claim"
        ),
        "artifact_root": str(output),
        "cpu_only": True,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "records": {
            name: {
                "path": str(value["path"]),
                "sha256": value["sha256"],
                "scene_path": value["scene_path"],
                "nc": value["nc"],
            }
            for name, value in records.items()
        },
        "state_reuse_exactness": state_gate,
        "state_gate_seconds": state_seconds,
        "pack_exactness": pack_gate,
        "timing": timing,
        "production_evidence": production,
        "state_semantics": _state_semantics(),
        "next_minimal_gpu_gate": _next_gpu_gate(),
        "conclusion": {
            "quantity_component_wins": [
                "reusable independent env slots remove repeated copied-model cost",
                "shared MjModel with independent MjData is exact only with serialized margin transactions",
                "node-local exact object arrays remove repeated NFS mesh parse/normal work",
                "MJB remains conditional on a concurrent cold-start gate because warm loading was slower",
            ],
            "why_not_tens_fold_endpoint": (
                "the selected initialization and geometry phases occupy only the "
                "reported Amdahl fraction; mutable QP/backward and 1000 MuJoCo "
                "steps remain"
            ),
            "gpu_mujoco_status": (
                "MJX remains a separate semantic project: the audited Sharpa model "
                "has unsupported cylinder-mesh pairs and nonzero mesh margins/gaps"
            ),
        },
        "immutability": {
            "original_templates": templates_after,
            "production_sources": sources_after,
            "inputs": {name: value["sha256"] for name, value in records.items()},
        },
    }
    report_path = output / "report.json"
    temporary = report_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temporary.replace(report_path)
    print(json.dumps({"passed": True, "report": str(report_path)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
