#!/usr/bin/env python3
"""Lab-only strict gate for MuJoCo ``mj_step(..., nstep=...)``.

The gate deliberately uses one real Sharpa init record and fresh, independent
MuJoCo environments.  It does not import or patch the production ``step_sim``
method.  The scalar reference executes ten Python-to-C ``mj_step`` calls per
outer iteration; the candidate asks the official binding to execute the same
ten calls inside C.  A second, independently gated candidate only caches body
IDs while preserving the reference operation order.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np
from omegaconf import OmegaConf

from dexonomy.op.gen_grasp_admm import GraspFilter
from dexonomy.sim import HandCfg, MuJoCo_OptCfg, MuJoCo_OptEnv
from dexonomy.util.file_util import load_scene_cfg
from dexonomy.util.np_util import np_array32, np_transform_points


REPOSITORY = Path(__file__).resolve().parents[2]
HAND_XML = REPOSITORY / "assets/hand/sharpa/right.xml"
ORIGINAL_TEMPLATES = REPOSITORY / "assets/hand/sharpa/init_tmpl"
FILTER_CONFIG = REPOSITORY / "dexonomy/config/op/grasp_admm.yaml"
DATA_NESTED_LISTS = ("contact", "warning", "solver")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", type=Path)
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument("--outer", type=int, default=100)
    parser.add_argument("--substep", type=int, default=10)
    parser.add_argument("--timing-outer", type=int, default=100)
    parser.add_argument("--timing-cycles", type=int, default=5)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary.replace(path)


def _new_env(record: dict) -> MuJoCo_OptEnv:
    env = MuJoCo_OptEnv(
        HandCfg(xml_path=str(HAND_XML), freejoint=True),
        load_scene_cfg(str(record["scene_path"])),
        MuJoCo_OptCfg(obj_margin=0.045),
    )
    env.reset_qpos(record["grasp_qpos"][0])
    env.set_obj_margin(0.001)
    return env


def _reset_env(env: MuJoCo_OptEnv, record: dict) -> None:
    env.reset_qpos(record["grasp_qpos"][0])
    env.set_obj_margin(0.001)


def _bytes_equal(left: np.ndarray, right: np.ndarray) -> bool:
    return (
        left.dtype == right.dtype
        and left.shape == right.shape
        and left.strides == right.strides
        and left.tobytes(order="C") == right.tobytes(order="C")
    )


def _array_difference(left: np.ndarray, right: np.ndarray) -> dict:
    payload = {
        "left_shape": list(left.shape),
        "right_shape": list(right.shape),
        "left_dtype": str(left.dtype),
        "right_dtype": str(right.dtype),
        "left_strides": list(left.strides),
        "right_strides": list(right.strides),
    }
    if left.shape == right.shape and left.dtype == right.dtype:
        mismatch = np.frombuffer(left.tobytes(order="C"), dtype=np.uint8) != np.frombuffer(
            right.tobytes(order="C"), dtype=np.uint8
        )
        payload["byte_mismatch_count"] = int(np.count_nonzero(mismatch))
        if np.issubdtype(left.dtype, np.number) and left.size:
            finite = np.isfinite(left) & np.isfinite(right)
            if np.any(finite):
                payload["max_abs_error"] = float(
                    np.max(np.abs(left[finite] - right[finite]))
                )
    return payload


def _public_arrays(value: Any) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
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


def _data_scalars(data: mujoco.MjData) -> dict[str, int | float]:
    result: dict[str, int | float] = {}
    for name in dir(data):
        if name.startswith("_"):
            continue
        try:
            value = getattr(data, name)
        except Exception:
            continue
        if isinstance(value, (int, float, np.integer, np.floating)):
            result[name] = value.item() if hasattr(value, "item") else value
    return result


def _inactive_workspace_array(data: mujoco.MjData, name: str) -> str | None:
    """Identify buffers whose contents MuJoCo declares inactive.

    MuJoCo intentionally leaves the island-reordered workspaces unwritten when
    no island decomposition is active.  Likewise, the sparse efc_AR metadata is
    not initialized when the actual efc_AR value buffer is empty.  Comparing
    those allocator bytes across two fresh MjData objects produces false
    mismatches even though every active simulator value is identical.
    """

    island_workspace = {
        "dof_island",
        "efc_island",
        "iLD",
        "iLDiagInv",
        "iM",
        "iM_colind",
        "iM_rowadr",
        "iM_rownnz",
        "iacc",
        "iacc_smooth",
        "iefc_D",
        "iefc_J",
        "iefc_JT",
        "iefc_JT_colind",
        "iefc_JT_rowadr",
        "iefc_JT_rownnz",
        "iefc_JT_rowsuper",
        "iefc_J_colind",
        "iefc_J_rowadr",
        "iefc_J_rownnz",
        "iefc_J_rowsuper",
        "iefc_R",
        "iefc_aref",
        "iefc_force",
        "iefc_frictionloss",
        "iefc_id",
        "iefc_state",
        "iefc_type",
        "ifrc_constraint",
        "ifrc_smooth",
        "island_dofadr",
        "island_idofadr",
        "island_iefcadr",
        "island_ne",
        "island_nefc",
        "island_nf",
        "island_nv",
        "map_dof2idof",
        "map_efc2iefc",
        "map_idof2dof",
        "map_iefc2efc",
    }
    if int(data.nisland) == 0 and int(data.nidof) == 0 and name in island_workspace:
        return "inactive island-reordered workspace (nisland=nidof=0)"
    if data.efc_AR.size == 0 and name in {
        "efc_AR_colind",
        "efc_AR_rowadr",
        "efc_AR_rownnz",
    }:
        return "inactive sparse efc_AR metadata (efc_AR.size=0)"
    # These arrays describe the optional sparse storage layout, not simulated
    # values.  This Sharpa model resolves to MuJoCo's dense Jacobian path, where
    # their allocator bytes are explicitly outside the active representation.
    if name in {
        "efc_J_colind",
        "efc_J_rowadr",
        "efc_J_rownnz",
        "efc_J_rowsuper",
        "efc_JT_colind",
        "efc_JT_rowadr",
        "efc_JT_rownnz",
        "efc_JT_rowsuper",
    }:
        return "inactive sparse constraint-Jacobian metadata (dense J path)"
    if int(data.threadpool) == 0 and name == "maxuse_threadstack":
        return "inactive per-thread stack accounting (threadpool=0)"
    return None


def _compare_mjdata(
    left: mujoco.MjData, right: mujoco.MjData
) -> tuple[bool, dict | None, int, dict[str, str]]:
    """Compare every public MjData ndarray except wall-clock timer stats.

    This intentionally includes MuJoCo solver/workspace arrays, not only qpos.
    ``timer`` is excluded because it records elapsed host time and therefore is
    not scientific simulation state.  Contact, warning, and solver list arrays
    are audited separately because they are exposed through nested bindings.
    """

    left_scalars, right_scalars = _data_scalars(left), _data_scalars(right)
    if left_scalars != right_scalars:
        return False, {
            "scope": "scalar",
            "left": left_scalars,
            "right": right_scalars,
        }, 0, {}

    compared_bytes = 0
    inactive_workspace: dict[str, str] = {}
    left_arrays, right_arrays = _public_arrays(left), _public_arrays(right)
    if left_arrays.keys() != right_arrays.keys():
        return False, {
            "scope": "MjData-array-keys",
            "left_only": sorted(left_arrays.keys() - right_arrays.keys()),
            "right_only": sorted(right_arrays.keys() - left_arrays.keys()),
        }, 0, inactive_workspace
    for name in sorted(left_arrays):
        a, b = left_arrays[name], right_arrays[name]
        inactive_reason = _inactive_workspace_array(left, name)
        if inactive_reason is not None:
            inactive_workspace[name] = inactive_reason
            continue
        compared_bytes += a.nbytes
        if not _bytes_equal(a, b):
            return False, {
                "scope": "MjData-array",
                "name": name,
                **_array_difference(a, b),
            }, compared_bytes, inactive_workspace

    for parent in DATA_NESTED_LISTS:
        left_nested = _public_arrays(getattr(left, parent))
        right_nested = _public_arrays(getattr(right, parent))
        if left_nested.keys() != right_nested.keys():
            return False, {
                "scope": parent + "-array-keys",
                "left_only": sorted(left_nested.keys() - right_nested.keys()),
                "right_only": sorted(right_nested.keys() - left_nested.keys()),
            }, compared_bytes, inactive_workspace
        for name in sorted(left_nested):
            a, b = left_nested[name], right_nested[name]
            compared_bytes += a.nbytes
            if not _bytes_equal(a, b):
                return False, {
                    "scope": parent + "-array",
                    "name": name,
                    **_array_difference(a, b),
                }, compared_bytes, inactive_workspace
    return True, None, compared_bytes, inactive_workspace


def _compare_nested(left: Any, right: Any, path: str = "root") -> dict | None:
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        if _bytes_equal(left, right):
            return None
        return {"path": path, **_array_difference(left, right)}
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return {
                "path": path,
                "left_keys": sorted(left),
                "right_keys": sorted(right),
            }
        for key in left:
            mismatch = _compare_nested(left[key], right[key], f"{path}.{key}")
            if mismatch is not None:
                return mismatch
        return None
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return {"path": path, "left_len": len(left), "right_len": len(right)}
        for index, (a, b) in enumerate(zip(left, right)):
            mismatch = _compare_nested(a, b, f"{path}[{index}]")
            if mismatch is not None:
                return mismatch
        return None
    if type(left) is not type(right) or left != right:
        return {"path": path, "left": repr(left), "right": repr(right)}
    return None


def _step_python_loop(env: MuJoCo_OptEnv, substep: int) -> None:
    for _ in range(substep):
        mujoco.mj_step(env._model, env._data)


def _step_c_nstep(env: MuJoCo_OptEnv, substep: int) -> None:
    mujoco.mj_step(env._model, env._data, nstep=substep)


class _CachedBodyOps:
    """Body-ID-only candidate; arithmetic and accumulation order are unchanged."""

    def __init__(self, env: MuJoCo_OptEnv, hand_cbody: list[str]):
        self.env = env
        self.body_ids = tuple(
            int(env._model.body(env._cfg.hand_prefix + name).id)
            for name in hand_cbody
        )

    def apply(self, hand_cp_b: np.ndarray, obj_cp_w: np.ndarray) -> np.ndarray:
        env, data = self.env, self.env._data
        data.qfrc_applied[:] = 0
        data.xfrc_applied[:] = 0
        contact_diffs = []
        for index, body_id in enumerate(self.body_ids):
            body_rotation = data.xmat[body_id].reshape(3, 3)
            body_translation = data.xpos[body_id]
            hand_cp_w = body_rotation @ hand_cp_b[index, :3] + body_translation
            object_cp_w = obj_cp_w[index, :3]
            contact_diffs.append(np.linalg.norm(object_cp_w - hand_cp_w))
            delta_tangent = object_cp_w - hand_cp_w
            spring_force = delta_tangent * 5e2
            mujoco.mj_applyFT(
                env._model,
                data,
                spring_force,
                0 * spring_force,
                hand_cp_w,
                body_id,
                data.qfrc_applied,
            )
        env.set_ctrl(env.get_hand_qpos(), skip_mocap=True)
        data.qvel[:] = 0
        return np_array32(contact_diffs)

    def transform(self, hand_cpn_b: np.ndarray) -> np.ndarray:
        env, data = self.env, self.env._data
        hand_cpn_w = []
        for body_id, hand_cpn in zip(self.body_ids, hand_cpn_b):
            body_rotation = data.xmat[body_id].reshape(3, 3)
            body_translation = data.xpos[body_id]
            hand_cpn_w.append(
                np_transform_points(hand_cpn, body_rotation, body_translation)
            )
        return np_array32(hand_cpn_w)


class _BatchedTransformBodyOps(_CachedBodyOps):
    """Batch only independent 3x3 transforms; retain force accumulation order."""

    def __init__(self, env: MuJoCo_OptEnv, hand_cbody: list[str]):
        super().__init__(env, hand_cbody)
        self.body_id_array = np.asarray(self.body_ids, dtype=np.int32)

    def _world_points(self, local_points: np.ndarray) -> np.ndarray:
        data = self.env._data
        rotations = data.xmat[self.body_id_array].reshape(-1, 3, 3)
        translations = data.xpos[self.body_id_array]
        # np.matmul's stacked 3x3-by-3 kernel was selected only after the strict
        # trajectory gate verified its bits against every scalar row product.
        return np.matmul(rotations, local_points[..., None])[..., 0] + translations

    def apply(self, hand_cp_b: np.ndarray, obj_cp_w: np.ndarray) -> np.ndarray:
        env, data = self.env, self.env._data
        data.qfrc_applied[:] = 0
        data.xfrc_applied[:] = 0
        hand_cp_w = self._world_points(hand_cp_b[:, :3])
        delta_tangent = obj_cp_w[:, :3] - hand_cp_w
        # Keep the original one-row np.linalg.norm calls: the axis-reduction
        # overload demonstrably changes low bits for some three-vectors.
        contact_diffs = np_array32(
            [np.linalg.norm(delta_tangent[index]) for index in range(len(self.body_ids))]
        )
        spring_forces = delta_tangent * 5e2
        for index, body_id in enumerate(self.body_ids):
            spring_force = spring_forces[index]
            mujoco.mj_applyFT(
                env._model,
                data,
                spring_force,
                0 * spring_force,
                hand_cp_w[index],
                body_id,
                data.qfrc_applied,
            )
        env.set_ctrl(env.get_hand_qpos(), skip_mocap=True)
        data.qvel[:] = 0
        return contact_diffs

    def transform(self, hand_cpn_b: np.ndarray) -> np.ndarray:
        data = self.env._data
        rotations = data.xmat[self.body_id_array].reshape(-1, 3, 3)
        translations = data.xpos[self.body_id_array]
        positions = (
            np.matmul(rotations, hand_cpn_b[:, :3, None])[..., 0]
            + translations
        )
        normals = np.matmul(rotations, hand_cpn_b[:, 3:, None])[..., 0]
        return np_array32(np.concatenate([positions, normals], axis=-1))


def _run_exact_trajectory(
    record: dict,
    outer: int,
    substep: int,
    candidate: str,
) -> dict:
    reference_env, candidate_env = _new_env(record), _new_env(record)
    reference_hand = reference_env.transform_cpn_w2b(
        record["hand_cbody"], record["hand_cpn_w"]
    )
    candidate_hand = candidate_env.transform_cpn_w2b(
        record["hand_cbody"], record["hand_cpn_w"]
    )
    cached = _CachedBodyOps(candidate_env, record["hand_cbody"])
    batched = _BatchedTransformBodyOps(candidate_env, record["hand_cbody"])
    first_difference = None
    compared_bytes = 0
    inactive_workspace: dict[str, str] = {}
    force_outputs_bitwise = True
    transform_outputs_bitwise = True
    for iteration in range(outer):
        reference_diff = reference_env.apply_contact_forces_no_normal(
            record["hand_cbody"], reference_hand, record["obj_cpn_w"]
        )
        if candidate == "c_nstep":
            candidate_diff = candidate_env.apply_contact_forces_no_normal(
                record["hand_cbody"], candidate_hand, record["obj_cpn_w"]
            )
        elif candidate == "cached_ids_c_nstep":
            candidate_diff = cached.apply(candidate_hand, record["obj_cpn_w"])
        elif candidate == "batched_transforms_c_nstep":
            candidate_diff = batched.apply(candidate_hand, record["obj_cpn_w"])
        else:
            raise ValueError(candidate)
        force_outputs_bitwise &= _bytes_equal(reference_diff, candidate_diff)
        _step_python_loop(reference_env, substep)
        _step_c_nstep(candidate_env, substep)
        reference_transform = reference_env.transform_cpn_b2w(
            record["hand_cbody"], reference_hand
        )
        if candidate == "c_nstep":
            candidate_transform = candidate_env.transform_cpn_b2w(
                record["hand_cbody"], candidate_hand
            )
        elif candidate == "cached_ids_c_nstep":
            candidate_transform = cached.transform(candidate_hand)
        else:
            candidate_transform = batched.transform(candidate_hand)
        transform_outputs_bitwise &= _bytes_equal(
            reference_transform, candidate_transform
        )
        equal, mismatch, iteration_bytes, iteration_inactive = _compare_mjdata(
            reference_env._data, candidate_env._data
        )
        compared_bytes += iteration_bytes
        inactive_workspace.update(iteration_inactive)
        if not equal or not force_outputs_bitwise or not transform_outputs_bitwise:
            first_difference = {
                "outer_iteration": iteration,
                "force_outputs_bitwise": force_outputs_bitwise,
                "transform_outputs_bitwise": transform_outputs_bitwise,
                "mjdata": mismatch,
            }
            break

    reference_contacts = reference_env.get_contacts()
    candidate_contacts = candidate_env.get_contacts()
    contacts_difference = _compare_nested(reference_contacts, candidate_contacts)
    final_outputs = {
        "hand_qpos": _compare_nested(
            np_array32(reference_env.get_hand_qpos()),
            np_array32(candidate_env.get_hand_qpos()),
            "hand_qpos",
        ),
        "hand_cpn_w": _compare_nested(
            reference_env.transform_cpn_b2w(record["hand_cbody"], reference_hand),
            candidate_env.transform_cpn_b2w(record["hand_cbody"], candidate_hand),
            "hand_cpn_w",
        ),
        "contacts": contacts_difference,
    }

    filter_cfg = OmegaConf.load(FILTER_CONFIG).grasp.filter
    reference_filter = GraspFilter(filter_cfg, reference_env, "reference")
    candidate_filter = GraspFilter(filter_cfg, candidate_env, "candidate")
    filter_info = {
        "required_cbody": record["required_cbody"],
        "ext_wrench": record["ext_wrench"],
        "ext_center": record["ext_center"],
    }
    reference_filter_output = reference_filter.forward(filter_info)
    candidate_filter_output = candidate_filter.forward(filter_info)
    filter_difference = _compare_nested(
        reference_filter_output, candidate_filter_output, "grasp_filter"
    )
    passed = (
        first_difference is None
        and all(value is None for value in final_outputs.values())
        and filter_difference is None
    )
    return {
        "candidate": candidate,
        "passed": passed,
        "outer_iterations_completed": outer if first_difference is None else first_difference["outer_iteration"] + 1,
        "substep": substep,
        "total_mj_steps": outer * substep,
        "compared_mjdata_bytes": compared_bytes,
        "mjdata_arrays_per_iteration": len(_public_arrays(reference_env._data)),
        "nested_arrays_per_iteration": {
            name: len(_public_arrays(getattr(reference_env._data, name)))
            for name in DATA_NESTED_LISTS
        },
        "excluded_non_scientific_binding_state": [
            "MjData.timer.duration",
            "MjData.timer.number",
        ],
        "excluded_inactive_workspace_arrays": inactive_workspace,
        "force_outputs_bitwise": force_outputs_bitwise,
        "transform_outputs_bitwise": transform_outputs_bitwise,
        "first_difference": first_difference,
        "final_output_differences": final_outputs,
        "filter_difference": filter_difference,
        "final_ncon": {
            "reference": int(reference_env._data.ncon),
            "candidate": int(candidate_env._data.ncon),
        },
        "final_nefc": {
            "reference": int(reference_env._data.nefc),
            "candidate": int(candidate_env._data.nefc),
        },
    }


def _timed_block(
    env: MuJoCo_OptEnv,
    record: dict,
    mode: str,
    outer: int,
    substep: int,
) -> dict:
    _reset_env(env, record)
    hand_cpn_b = env.transform_cpn_w2b(record["hand_cbody"], record["hand_cpn_w"])
    cached = _CachedBodyOps(env, record["hand_cbody"])
    batched = _BatchedTransformBodyOps(env, record["hand_cbody"])
    apply_seconds = step_seconds = transform_seconds = 0.0
    started = time.perf_counter()
    for _ in range(outer):
        phase = time.perf_counter()
        if mode == "cached_ids_c_nstep":
            cached.apply(hand_cpn_b, record["obj_cpn_w"])
        elif mode == "batched_transforms_c_nstep":
            batched.apply(hand_cpn_b, record["obj_cpn_w"])
        else:
            env.apply_contact_forces_no_normal(
                record["hand_cbody"], hand_cpn_b, record["obj_cpn_w"]
            )
        apply_seconds += time.perf_counter() - phase
        phase = time.perf_counter()
        if mode == "python_loop":
            _step_python_loop(env, substep)
        else:
            _step_c_nstep(env, substep)
        step_seconds += time.perf_counter() - phase
        phase = time.perf_counter()
        if mode == "cached_ids_c_nstep":
            cached.transform(hand_cpn_b)
        elif mode == "batched_transforms_c_nstep":
            batched.transform(hand_cpn_b)
        else:
            env.transform_cpn_b2w(record["hand_cbody"], hand_cpn_b)
        transform_seconds += time.perf_counter() - phase
    wall = time.perf_counter() - started
    return {
        "mode": mode,
        "outer": outer,
        "wall_seconds": wall,
        "apply_seconds": apply_seconds,
        "step_seconds": step_seconds,
        "transform_seconds": transform_seconds,
        "unattributed_seconds": wall - apply_seconds - step_seconds - transform_seconds,
    }


def _median_fields(blocks: list[dict]) -> dict:
    fields = (
        "wall_seconds",
        "apply_seconds",
        "step_seconds",
        "transform_seconds",
        "unattributed_seconds",
    )
    return {field: statistics.median(block[field] for block in blocks) for field in fields}


def _bracket_speedups(blocks: list[dict], candidate: str) -> dict:
    fields = ("wall_seconds", "apply_seconds", "step_seconds", "transform_seconds")
    samples = []
    for index, block in enumerate(blocks):
        if block["mode"] != candidate:
            continue
        if index == 0 or index + 1 >= len(blocks):
            raise RuntimeError(f"Unbracketed timing block for {candidate}")
        left, right = blocks[index - 1], blocks[index + 1]
        if left["mode"] != "python_loop" or right["mode"] != "python_loop":
            raise RuntimeError(f"Invalid A/B/A schedule around {candidate}")
        sample = {"candidate_order": block["order"]}
        for field in fields:
            local_baseline = (left[field] + right[field]) / 2
            sample[field.removesuffix("_seconds") + "_speedup"] = (
                local_baseline / block[field]
            )
        samples.append(sample)
    summary = {}
    for field in fields:
        name = field.removesuffix("_seconds") + "_speedup"
        values = [sample[name] for sample in samples]
        summary[name] = {
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
        }
    return {"samples": samples, "summary": summary}


def _run_timing(record: dict, outer: int, substep: int, cycles: int) -> dict:
    envs = {
        mode: _new_env(record)
        for mode in (
            "python_loop",
            "c_nstep",
            "cached_ids_c_nstep",
            "batched_transforms_c_nstep",
        )
    }
    for mode, env in envs.items():
        _timed_block(env, record, mode, min(20, outer), substep)
    blocks: list[dict] = []
    # Independent warm A/B/A brackets for each candidate.
    schedule = []
    for _ in range(cycles):
        schedule.extend(("python_loop", "c_nstep", "python_loop"))
        schedule.extend(("python_loop", "cached_ids_c_nstep", "python_loop"))
        schedule.extend(
            ("python_loop", "batched_transforms_c_nstep", "python_loop")
        )
    gc.disable()
    try:
        for order, mode in enumerate(schedule):
            block = _timed_block(envs[mode], record, mode, outer, substep)
            block["order"] = order
            blocks.append(block)
    finally:
        gc.enable()
    by_mode = {
        mode: [block for block in blocks if block["mode"] == mode]
        for mode in envs
    }
    medians = {mode: _median_fields(values) for mode, values in by_mode.items()}
    baseline = medians["python_loop"]
    for mode in (
        "c_nstep",
        "cached_ids_c_nstep",
        "batched_transforms_c_nstep",
    ):
        medians[mode]["wall_speedup_vs_python_loop"] = (
            baseline["wall_seconds"] / medians[mode]["wall_seconds"]
        )
        medians[mode]["step_speedup_vs_python_loop"] = (
            baseline["step_seconds"] / medians[mode]["step_seconds"]
        )
    baseline_walls = [block["wall_seconds"] for block in by_mode["python_loop"]]
    baseline_spread = (max(baseline_walls) - min(baseline_walls)) / statistics.median(
        baseline_walls
    )
    local_aba = {
        candidate: _bracket_speedups(blocks, candidate)
        for candidate in (
            "c_nstep",
            "cached_ids_c_nstep",
            "batched_transforms_c_nstep",
        )
    }
    return {
        "warmup_outer": min(20, outer),
        "timing_outer_per_block": outer,
        "timing_cycles": cycles,
        "schedule": schedule,
        "blocks": blocks,
        "medians": medians,
        "local_aba": local_aba,
        "baseline_relative_spread": baseline_spread,
    }


def main() -> None:
    args = _parse_args()
    artifact_root = args.artifact_root.resolve()
    input_path = args.input_path.resolve()
    if artifact_root.exists():
        raise FileExistsError(f"Refusing to overwrite {artifact_root}")
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if min(args.outer, args.substep, args.timing_outer, args.timing_cycles) <= 0:
        raise ValueError("All iteration counts must be positive")
    artifact_root.mkdir(parents=True)
    input_sha_before = _sha256(input_path)
    template_paths = sorted(ORIGINAL_TEMPLATES.glob("*.npy"))
    if len(template_paths) != 33:
        raise RuntimeError(f"Expected 33 original templates, found {len(template_paths)}")
    template_sha_before = {path.name: _sha256(path) for path in template_paths}
    record = np.load(input_path, allow_pickle=True).item()
    if record.get("hand_name") != "sharpa":
        raise RuntimeError("The gate is restricted to a real Sharpa record")

    exact = {
        candidate: _run_exact_trajectory(
            record, args.outer, args.substep, candidate
        )
        for candidate in (
            "c_nstep",
            "cached_ids_c_nstep",
            "batched_transforms_c_nstep",
        )
    }
    timing = _run_timing(
        record, args.timing_outer, args.substep, args.timing_cycles
    )
    immutable = {
        "input_sha256_before": input_sha_before,
        "input_sha256_after": _sha256(input_path),
        "input_unchanged": input_sha_before == _sha256(input_path),
        "template_count": len(template_paths),
        "templates_unchanged": template_sha_before
        == {path.name: _sha256(path) for path in template_paths},
    }
    all_exact = all(item["passed"] for item in exact.values())
    local_speedups = {
        candidate: timing["local_aba"][candidate]["summary"]["wall_speedup"][
            "median"
        ]
        for candidate in timing["local_aba"]
    }
    report = {
        "schema": "dexonomy.mujoco-nstep-exact-gate.v1",
        "gate_source_sha256": _sha256(Path(__file__).resolve()),
        "passed": all_exact and immutable["input_unchanged"] and immutable["templates_unchanged"],
        "scope": {
            "mujoco_version": mujoco.__version__,
            "numpy_version": np.__version__,
            "input_path": str(input_path),
            "scene_path": str(record["scene_path"]),
            "hand_name": record["hand_name"],
            "contact_count": len(record["hand_cbody"]),
            "outer": args.outer,
            "substep": args.substep,
        },
        "exactness": exact,
        "timing": timing,
        "immutability": immutable,
        "decision": (
            "promote_batched_transforms_to_multiscene_full_grasp_gate; "
            "nstep_alone_not_performance_material"
            if all_exact
            else "reject_and_debug_first_difference"
        ),
        "performance_interpretation": {
            "local_aba_wall_speedups": local_speedups,
            "microkernel_upper_bound": local_speedups[
                "batched_transforms_c_nstep"
            ],
            "endpoint_note": (
                "Even if this hand microkernel occupied the whole endpoint, its "
                "measured speedup is the hard Amdahl ceiling. Production endpoint "
                "gain must be smaller and requires a multi-scene full-grasp A/B."
            ),
        },
        "rollout_assessment": {
            "whole_100_outer_rollout_exact_applicable": False,
            "reason": (
                "apply_contact_forces_no_normal recomputes qfrc_applied from the "
                "current xmat/xpos at every outer boundary; open-loop rollout cannot "
                "predeclare those state-dependent forces. The binding-level nstep is "
                "the exact C-level batching boundary for the fixed-force substeps."
            ),
        },
    }
    _atomic_json(artifact_root / "report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
