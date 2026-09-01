#!/usr/bin/env python3
"""Lab-only exactness gate for the family-1 MuJoCo arena overflow.

This tool never changes production artifacts.  Disposable environments use
the production ``SimCfg.arena_memory_bytes`` field directly, so the gate audits
the same assignment and construction order used by the real pipeline.

The real regression record is intentionally tiny: one control record and the
one record recovered from the production traceback/frontier.  The gate proves:

* the unmodified automatic 15 MiB arena reproduces the exact ``mj_stackAlloc``
  failure;
* two independently sufficient capacities produce byte-identical reset state,
  contacts, ADMM inputs, all Clarabel QP inputs/results, and final 100-step CPU
  ADMM/MuJoCo state;
* an ordinary record is byte-identical with the default and enlarged arenas;
* the trusted input and all 33 original templates are unchanged.

The 100-step replay deliberately uses the existing scalar CPU/Trimesh oracle.
It is not a GPU performance benchmark; it isolates arena capacity from every
scientific computation downstream of ``mj_forward``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Iterator

import mujoco
import numpy as np
import torch
from omegaconf import OmegaConf

from dexonomy.op import gen_grasp_admm as grasp
from dexonomy.sim import HandCfg, MuJoCo_OptCfg, MuJoCo_OptEnv
from dexonomy.util.file_util import load_scene_cfg


BAD_RECORD_RELATIVE = Path(
    "2_Small_Diameter"
    "/sem_Ball_f196e79de92e2e52fdddc29bb3e72366"
    "/floating/scale005/0_55_grasp.npy"
)
BOUNDARY_RECORD_RELATIVE = BAD_RECORD_RELATIVE.with_name("0_54_grasp.npy")
CONTROL_RECORD_RELATIVE = Path(
    "2_Small_Diameter"
    "/sem_Battery_1d8fb5872696c64b62fb74d013fec4f1"
    "/floating/scale005/0_30_grasp.npy"
)
EXPECTED_FATAL_FRAGMENTS = (
    "mj_stackAlloc: out of memory",
    "requested = 88248",
    "nefc = 11031",
    "ncon = 10992",
)
CONTACT_FIELDS = (
    "dist",
    "pos",
    "frame",
    "includemargin",
    "friction",
    "solref",
    "solimp",
    "dim",
    "geom1",
    "geom2",
    "geom",
    "flex",
    "elem",
    "vert",
    "exclude",
    "efc_address",
)
MODEL_FIELDS = (
    "body_pos",
    "body_quat",
    "geom_pos",
    "geom_quat",
    "geom_margin",
    "geom_solimp",
    "geom_solref",
    "jnt_solimp",
    "jnt_solref",
    "key_qpos",
    "key_qvel",
    "key_act",
    "key_ctrl",
    "key_mpos",
    "key_mquat",
)
DATA_FIELDS = (
    "qpos",
    "qvel",
    "qacc",
    "act",
    "ctrl",
    "mocap_pos",
    "mocap_quat",
    "xpos",
    "xquat",
    "xmat",
    "geom_xpos",
    "geom_xmat",
    "subtree_com",
    "cdof",
    "cinert",
    "crb",
    "cvel",
    "actuator_moment",
    "qfrc_bias",
    "qfrc_passive",
    "qfrc_actuator",
    "qfrc_smooth",
    "qfrc_constraint",
    "qfrc_inverse",
    "qfrc_applied",
    "xfrc_applied",
)
EFC_FIELDS = (
    "efc_type",
    "efc_id",
    "efc_J",
    "efc_D",
    "efc_R",
    "efc_aref",
    "efc_b",
    "efc_force",
    "efc_state",
)


class GateError(RuntimeError):
    """Raised when the arena-only scientific gate fails."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GateError(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _template_guard(template_dir: Path) -> dict[str, str]:
    paths = sorted(template_dir.glob("*.npy"), key=lambda path: path.name)
    _require(len(paths) == 33, f"expected 33 original templates, found {len(paths)}")
    return {path.name: _sha256(path) for path in paths}


class _MjSpecCapacityFactory:
    """Proxy only root ``MjSpec()`` construction; preserve ``from_file``."""

    def __init__(self, original: type, memory_bytes: int):
        self._original = original
        self._memory_bytes = int(memory_bytes)

    def __call__(self, *args, **kwargs):
        spec = self._original(*args, **kwargs)
        spec.memory = self._memory_bytes
        return spec

    def __getattr__(self, name: str):
        return getattr(self._original, name)


@contextlib.contextmanager
def _arena_capacity(memory_mib: int | None) -> Iterator[None]:
    """Temporarily inject only the root model's arena capacity."""

    original = mujoco.MjSpec
    if memory_mib is None:
        yield
        return
    _require(memory_mib > 0, "arena capacity must be positive")
    mujoco.MjSpec = _MjSpecCapacityFactory(  # type: ignore[assignment]
        original, memory_mib * 1024 * 1024
    )
    try:
        yield
    finally:
        mujoco.MjSpec = original  # type: ignore[assignment]


def _array_bytes(value) -> tuple[str, tuple[int, ...], bytes]:
    array = np.ascontiguousarray(np.asarray(value))
    return array.dtype.str, tuple(int(item) for item in array.shape), array.tobytes()


def _array_report(value) -> dict[str, object]:
    dtype, shape, payload = _array_bytes(value)
    return {
        "dtype": dtype,
        "shape": list(shape),
        "nbytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _snapshot_env(env: MuJoCo_OptEnv) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    arrays: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for name in MODEL_FIELDS:
        arrays[f"model.{name}"] = _array_bytes(getattr(env._model, name))
    for name in DATA_FIELDS:
        arrays[f"data.{name}"] = _array_bytes(getattr(env._data, name))
    for name in EFC_FIELDS:
        value = getattr(env._data, name)
        arrays[f"data.{name}"] = _array_bytes(value[: env._data.nefc])
    for name in CONTACT_FIELDS:
        arrays[f"contact.{name}"] = _array_bytes(getattr(env._data.contact, name))
    return arrays


def _snapshot_report(
    snapshot: dict[str, tuple[str, tuple[int, ...], bytes]]
) -> dict[str, dict[str, object]]:
    return {
        name: {
            "dtype": dtype,
            "shape": list(shape),
            "nbytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        for name, (dtype, shape, payload) in sorted(snapshot.items())
    }


def _assert_snapshots_equal(
    left: dict[str, tuple[str, tuple[int, ...], bytes]],
    right: dict[str, tuple[str, tuple[int, ...], bytes]],
    *,
    label: str,
) -> None:
    _require(left.keys() == right.keys(), f"{label}: snapshot field sets differ")
    mismatches = [name for name in left if left[name] != right[name]]
    _require(not mismatches, f"{label}: raw arrays differ: {mismatches[:8]}")


def _load_record(path: Path) -> dict:
    value = np.load(path, allow_pickle=True).item()
    _require(isinstance(value, dict), f"record is not a dictionary: {path}")
    return value


def _build_env(repo: Path, record: dict, memory_mib: int | None) -> MuJoCo_OptEnv:
    scene_cfg = load_scene_cfg(record["scene_path"])
    return MuJoCo_OptEnv(
        HandCfg(
            xml_path=str(repo / "assets/hand/sharpa/right.xml"),
            freejoint=True,
        ),
        scene_cfg,
        MuJoCo_OptCfg(
            obj_margin=0.045,
            arena_memory_bytes=(
                None if memory_mib is None else memory_mib * 1024 * 1024
            ),
        ),
        False,
        False,
    )


def _admm_inputs(env: MuJoCo_OptEnv, record: dict) -> dict[str, object]:
    hand_cpn_b = env.transform_cpn_w2b(
        record["hand_cbody"], record["hand_cpn_w"]
    )
    nc = len(hand_cpn_b)
    return {
        "hand_cpn_b": hand_cpn_b,
        "hand_cpn_w": record["hand_cpn_w"],
        "obj_cpn_w": record["obj_cpn_w"],
        "ext_center": record["ext_center"],
        "ext_wrench": record["ext_wrench"],
        "cp_o": np.asarray(record["obj_cpn_w"])[:, :3],
        "cp_h": np.asarray(record["hand_cpn_w"])[:, :3],
        "lam": np.zeros((nc, 3), dtype=np.float32),
    }


def _snapshot_mapping(values: dict[str, object]):
    return {name: _array_bytes(value) for name, value in values.items()}


def _reset_case(
    repo: Path, path: Path, memory_mib: int | None
) -> tuple[MuJoCo_OptEnv, dict[str, tuple[str, tuple[int, ...], bytes]], dict]:
    record = _load_record(path)
    env = _build_env(repo, record, memory_mib)
    env.reset_qpos(record["grasp_qpos"][0])
    snapshot = _snapshot_env(env)
    snapshot.update(
        {
            f"admm_input.{name}": value
            for name, value in _snapshot_mapping(_admm_inputs(env, record)).items()
        }
    )
    return env, snapshot, record


def _full_cpu_admm_case(
    *,
    repo: Path,
    epoch_root: Path,
    record_path: Path,
    memory_mib: int,
    admm_steps: int,
) -> dict[str, object]:
    """Run the real scalar body and trace every QP boundary without altering it."""

    hydra_cfg = epoch_root / "log/grasp_admm_0/.hydra/config.yaml"
    cfg = OmegaConf.load(hydra_cfg)
    cfg.init_dir = str(epoch_root / "init_data")
    cfg.hand.xml_path = str(repo / "assets/hand/sharpa/right.xml")
    cfg.op.grasp.device = "cpu"
    cfg.op.grasp.mesh_query_backend = "trimesh"
    cfg.op.grasp.mujoco_model_backend = "fresh_compile"
    cfg.op.grasp.runtime_backend = "baseline"
    cfg.op.grasp.step = int(admm_steps)
    cfg.debug_view = False
    cfg.debug_render = False

    environments: list[MuJoCo_OptEnv] = []
    qp_trace: list[dict[str, tuple[str, tuple[int, ...], bytes] | None]] = []
    original_acquire = grasp._acquire_mujoco_env
    original_solve = grasp.ContactQPTorch.solve
    original_opt_cfg = grasp.MuJoCo_OptCfg

    def traced_acquire(*args, **kwargs):
        value = original_acquire(*args, **kwargs)
        environments.append(value[0])
        return value

    def traced_solve(self, position, normal, ext_wrench, ext_center):
        call = {
            "position": _array_bytes(position.detach().cpu().numpy()),
            "normal": _array_bytes(normal.detach().cpu().numpy()),
            "ext_wrench": _array_bytes(ext_wrench),
            "ext_center": _array_bytes(ext_center),
            "result": None,
        }
        result = original_solve(self, position, normal, ext_wrench, ext_center)
        if result is not None:
            call["result"] = _array_bytes(result.detach().cpu().numpy())
        qp_trace.append(call)
        return result

    def capacity_opt_cfg(*args, **kwargs):
        kwargs["arena_memory_bytes"] = memory_mib * 1024 * 1024
        return original_opt_cfg(*args, **kwargs)

    before_cuda = torch.cuda.is_initialized()
    with tempfile.TemporaryDirectory(prefix="dexonomy-arena-gate-") as directory:
        scratch = Path(directory)
        cfg.grasp_dir = str(scratch / "grasp")
        cfg.debug_dir = str(scratch / "debug")
        torch.set_default_device("cpu")
        grasp.reset_worker_mujoco_model_cache()
        grasp.reset_worker_mesh_query_runtime()
        grasp._acquire_mujoco_env = traced_acquire
        grasp.ContactQPTorch.solve = traced_solve
        grasp.MuJoCo_OptCfg = capacity_opt_cfg
        try:
            started = time.perf_counter()
            result_path = grasp._single_grasp_impl((str(record_path), cfg, 0))
            elapsed = time.perf_counter() - started
        finally:
            grasp.MuJoCo_OptCfg = original_opt_cfg
            grasp.ContactQPTorch.solve = original_solve
            grasp._acquire_mujoco_env = original_acquire
            grasp.reset_worker_mujoco_model_cache()
            grasp.reset_worker_mesh_query_runtime()

        output_path = Path(str(record_path).replace(cfg.init_dir, cfg.grasp_dir))
        output_payload = output_path.read_bytes() if output_path.is_file() else None

    _require(len(environments) == 1, "full ADMM gate expected one MuJoCo environment")
    return {
        "memory_mib": memory_mib,
        "admm_steps": admm_steps,
        "elapsed_seconds": elapsed,
        "result_path": str(result_path),
        "output_payload": output_payload,
        "final_snapshot": _snapshot_env(environments[0]),
        "qp_trace": qp_trace,
        "cuda_initialized_before": before_cuda,
        "cuda_initialized_after": torch.cuda.is_initialized(),
    }


def _trace_report(trace) -> list[dict[str, object]]:
    result = []
    for call in trace:
        item = {}
        for name, value in call.items():
            if value is None:
                item[name] = None
            else:
                dtype, shape, payload = value
                item[name] = {
                    "dtype": dtype,
                    "shape": list(shape),
                    "nbytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
        result.append(item)
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument(
        "--epoch-root",
        type=Path,
        default=Path(
            "output/production/sharpa_dgn_full_e10_catalog_v3_onegpu"
            "/families/01_2_Small_Diameter/epochs/epoch_00"
        ),
    )
    parser.add_argument("--candidate-mib", type=int, default=32)
    parser.add_argument("--guard-mib", type=int, default=64)
    parser.add_argument("--admm-steps", type=int, default=100)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(
            "output/optimization/crane5_accel_lab"
            "/mujoco_arena_capacity_cpu_r1/report.json"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    repo = args.repo.expanduser().resolve()
    epoch_root = (
        args.epoch_root.expanduser().resolve()
        if args.epoch_root.is_absolute()
        else (repo / args.epoch_root).resolve()
    )
    report_path = (
        args.report.expanduser().resolve()
        if args.report.is_absolute()
        else (repo / args.report).resolve()
    )
    _require(args.candidate_mib >= 16, "candidate arena must be at least 16 MiB")
    _require(args.guard_mib > args.candidate_mib, "guard arena must exceed candidate")
    _require(args.admm_steps == 100, "scientific gate requires exactly 100 ADMM steps")

    init_root = epoch_root / "init_data"
    bad_path = init_root / BAD_RECORD_RELATIVE
    boundary_path = init_root / BOUNDARY_RECORD_RELATIVE
    control_path = init_root / CONTROL_RECORD_RELATIVE
    _require(bad_path.is_file(), f"missing bad record: {bad_path}")
    _require(boundary_path.is_file(), f"missing boundary record: {boundary_path}")
    _require(control_path.is_file(), f"missing control record: {control_path}")
    input_guard_before = {
        str(path.relative_to(repo)): _sha256(path)
        for path in (bad_path, boundary_path, control_path)
    }
    templates_before = _template_guard(repo / "assets/hand/sharpa/init_tmpl")

    bad_record = _load_record(bad_path)
    default_env = _build_env(repo, bad_record, None)
    default_narena = int(default_env._model.narena)
    default_error = None
    try:
        default_env.reset_qpos(bad_record["grasp_qpos"][0])
    except mujoco.FatalError as exc:
        default_error = str(exc)
    _require(default_error is not None, "default arena unexpectedly accepted bad record")
    for fragment in EXPECTED_FATAL_FRAGMENTS:
        _require(fragment in default_error, f"default failure lost fragment: {fragment}")

    candidate_env, candidate_reset, _ = _reset_case(
        repo, bad_path, args.candidate_mib
    )
    guard_env, guard_reset, _ = _reset_case(repo, bad_path, args.guard_mib)
    _assert_snapshots_equal(
        candidate_reset, guard_reset, label="bad-record sufficient-capacity reset"
    )

    # This adjacent real record does not raise, but the default arena emits an
    # insufficient-arena warning and silently returns a truncated/different
    # constraint state.  Two sufficient capacities must still agree exactly.
    boundary_default_env, boundary_default, _ = _reset_case(
        repo, boundary_path, None
    )
    boundary_candidate_env, boundary_candidate, _ = _reset_case(
        repo, boundary_path, args.candidate_mib
    )
    boundary_guard_env, boundary_guard, _ = _reset_case(
        repo, boundary_path, args.guard_mib
    )
    _require(
        boundary_default != boundary_candidate,
        "boundary record unexpectedly hid the default insufficient-arena state",
    )
    _assert_snapshots_equal(
        boundary_candidate,
        boundary_guard,
        label="boundary sufficient-capacity reset",
    )

    control_default_env, control_default, _ = _reset_case(repo, control_path, None)
    control_candidate_env, control_candidate, _ = _reset_case(
        repo, control_path, args.candidate_mib
    )
    control_guard_env, control_guard, _ = _reset_case(
        repo, control_path, args.guard_mib
    )
    _assert_snapshots_equal(
        control_default, control_candidate, label="control default/candidate reset"
    )
    _assert_snapshots_equal(
        control_default, control_guard, label="control default/guard reset"
    )

    candidate_full = _full_cpu_admm_case(
        repo=repo,
        epoch_root=epoch_root,
        record_path=bad_path,
        memory_mib=args.candidate_mib,
        admm_steps=args.admm_steps,
    )
    guard_full = _full_cpu_admm_case(
        repo=repo,
        epoch_root=epoch_root,
        record_path=bad_path,
        memory_mib=args.guard_mib,
        admm_steps=args.admm_steps,
    )
    _assert_snapshots_equal(
        candidate_full["final_snapshot"],
        guard_full["final_snapshot"],
        label="full 100-step final state",
    )
    _require(
        candidate_full["qp_trace"] == guard_full["qp_trace"],
        "full 100-step QP input/result traces differ",
    )
    _require(
        candidate_full["output_payload"] == guard_full["output_payload"],
        "full 100-step output payloads differ",
    )

    input_guard_after = {
        str(path.relative_to(repo)): _sha256(path)
        for path in (bad_path, boundary_path, control_path)
    }
    templates_after = _template_guard(repo / "assets/hand/sharpa/init_tmpl")
    _require(input_guard_before == input_guard_after, "trusted records changed")
    _require(templates_before == templates_after, "original templates changed")

    report = {
        "status": "PASS",
        "scope": "lab_only_cpu_no_slurm_no_gpu",
        "record": str(bad_path.relative_to(repo)),
        "boundary_record": str(boundary_path.relative_to(repo)),
        "control_record": str(control_path.relative_to(repo)),
        "default": {
            "narena_bytes": default_narena,
            "fatal_error": default_error,
        },
        "candidate": {
            "memory_mib": args.candidate_mib,
            "narena_bytes": int(candidate_env._model.narena),
            "ncon": int(candidate_env._data.ncon),
            "nefc": int(candidate_env._data.nefc),
            "maxuse_arena_bytes": int(candidate_env._data.maxuse_arena),
            "reset_snapshot": _snapshot_report(candidate_reset),
            "full_admm": {
                "steps": args.admm_steps,
                "elapsed_seconds": candidate_full["elapsed_seconds"],
                "qp_call_count": len(candidate_full["qp_trace"]),
                "qp_trace": _trace_report(candidate_full["qp_trace"]),
                "final_snapshot": _snapshot_report(
                    candidate_full["final_snapshot"]
                ),
                "output_npy_sha256": (
                    hashlib.sha256(candidate_full["output_payload"]).hexdigest()
                    if candidate_full["output_payload"] is not None
                    else None
                ),
                "output_npy_present": candidate_full["output_payload"] is not None,
            },
        },
        "guard": {
            "memory_mib": args.guard_mib,
            "narena_bytes": int(guard_env._model.narena),
            "ncon": int(guard_env._data.ncon),
            "nefc": int(guard_env._data.nefc),
            "maxuse_arena_bytes": int(guard_env._data.maxuse_arena),
            "full_admm_elapsed_seconds": guard_full["elapsed_seconds"],
        },
        "control": {
            "default_narena_bytes": int(control_default_env._model.narena),
            "candidate_narena_bytes": int(control_candidate_env._model.narena),
            "guard_narena_bytes": int(control_guard_env._model.narena),
            "ncon": int(control_default_env._data.ncon),
            "nefc": int(control_default_env._data.nefc),
        },
        "boundary": {
            "default_narena_bytes": int(boundary_default_env._model.narena),
            "candidate_narena_bytes": int(boundary_candidate_env._model.narena),
            "guard_narena_bytes": int(boundary_guard_env._model.narena),
            "default_ncon": int(boundary_default_env._data.ncon),
            "default_nefc": int(boundary_default_env._data.nefc),
            "candidate_ncon": int(boundary_candidate_env._data.ncon),
            "candidate_nefc": int(boundary_candidate_env._data.nefc),
        },
        "raw_exact": {
            "control_default_candidate": True,
            "control_default_guard": True,
            "bad_candidate_guard_reset": True,
            "boundary_default_is_incomplete": True,
            "boundary_candidate_guard_reset": True,
            "bad_candidate_guard_qp_trace": True,
            "bad_candidate_guard_final_state": True,
            "bad_candidate_guard_output_transaction": True,
        },
        "cuda_initialized": {
            "candidate_before": candidate_full["cuda_initialized_before"],
            "candidate_after": candidate_full["cuda_initialized_after"],
            "guard_before": guard_full["cuda_initialized_before"],
            "guard_after": guard_full["cuda_initialized_after"],
        },
        "input_sha256": input_guard_after,
        "original_template_sha256": templates_after,
        "production_patch_candidate": {
            "implemented": True,
            "field": "MuJoCo_OptCfg.arena_memory_bytes",
            "value_bytes": args.candidate_mib * 1024 * 1024,
            "injection_point": (
                "MuJoCo_BaseEnv.__init__: immediately after root mujoco.MjSpec() "
                "and before child attachment/compile"
            ),
            "scientific_change": "arena capacity only",
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = report_path.with_name(f".{report_path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, report_path)
    print(json.dumps({"status": "PASS", "report": str(report_path)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GateError as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, sort_keys=True))
        raise SystemExit(1)
