#!/usr/bin/env python3
"""Lab-only full-grasp promotion gate for exact Sharpa body transforms.

The production reference is the current private B=2 Sharpa pipeline.  The
candidate changes only two MuJoCo Python helpers at runtime:

* cache body-name -> body-id lookups per live environment/contact layout;
* batch independent 3x3 point/normal transforms with ``numpy.matmul``.

The candidate intentionally retains the original one-row ``numpy.linalg.norm``
calls and the original ordered ``mujoco.mj_applyFT`` accumulation.  It does not
change ``step_sim`` or use the unprofitable ``mj_step(nstep=...)`` experiment.
No production source or hand template is edited by this driver.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import multiprocessing as mp
import os
import queue as queue_module
import statistics
import sys
import time
import traceback
import weakref
from collections import Counter
from pathlib import Path
from typing import Any

import mujoco
import numpy as np


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

ALLOWED_OUTPUT_PARENT = REPOSITORY / "output/optimization/crane5_accel_lab"
INPUT_ROOT = (
    REPOSITORY
    / "output/optimization/crane6_62357/scene_local_init_n64_e1_r1/init_data"
)
PROFILE = (
    REPOSITORY
    / "output/optimization/crane6_62357/"
    "c4_scene_local_cache1_p12_split8_benchmark_n64_21120/"
    "log/grasp/.hydra/config.yaml"
)
CLASSIFICATION_ROOT = (
    REPOSITORY
    / "output/optimization/crane6_62366/"
    "scene_local_64_ab_exact_r1/serial/grasp_data"
)
ORIGINAL_TEMPLATES = REPOSITORY / "assets/hand/sharpa/init_tmpl"
CHECKPOINTS = (1, 2, 10, 50, 100)
MEASURED_REPEATS = 3

# Three real B=2 pairs: low/mid/high NC and three different scenes.  The first
# pair deliberately includes one known no-output result, so exactness is not
# inferred only from successful serialization.
# Hashes freeze exact source bytes rather than dynamically selecting easy cases.
FROZEN_PAIRS = (
    (
        (
            "16_Lateral/core_cellphone_34e36249166b8c6bc3f912172873d52f/"
            "floating/scale011/0_0_grasp.npy",
            "74645d429005fc89b21645eb974ba9f0688c2c8969eedfd0f1a8d4780fe6eeed",
        ),
        (
            "16_Lateral/core_cellphone_34e36249166b8c6bc3f912172873d52f/"
            "floating/scale011/0_2_grasp.npy",
            "a3919b0efab0e939cd0d77996f31d508b8a8d53a36068f4e787ffb915ad4e2d8",
        ),
    ),
    (
        (
            "12_Precision_Disk/core_bottle_5cbf1e8f31bae4cd67d1cb27b1ca00d7/"
            "floating/scale017/0_80_grasp.npy",
            "6d8b3cbb9519f1564d8f8b49b8d6117e145b6d18256468bd2ccbba36aef604da",
        ),
        (
            "12_Precision_Disk/core_bottle_5cbf1e8f31bae4cd67d1cb27b1ca00d7/"
            "floating/scale017/0_81_grasp.npy",
            "adabe08a76ab7f16c6c45c56966d087ce37a63703eeacbb07bf5f630edb8ab86",
        ),
    ),
    (
        (
            "15_Fixed_Hook/sem_Candle_89906b8bba22c83d80fa98b5eeb7036c/"
            "floating/scale017/0_45_grasp.npy",
            "e97b1c2810ae756d21a654df9235b2beb193f4cfa30327985d3865f0ed1cca24",
        ),
        (
            "15_Fixed_Hook/sem_Candle_89906b8bba22c83d80fa98b5eeb7036c/"
            "floating/scale017/0_46_grasp.npy",
            "3a8d793f72347778d11c6d07c9587c8713aaf913f4b5660bafc54da2e10c2970",
        ),
    ),
)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--expected-gpu-uuid")
    parser.add_argument("--expected-job-id")
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--cpu-kernel-smoke", action="store_true")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(value: np.ndarray) -> str:
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(repr(value.shape).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _fresh_output(path: Path) -> Path:
    path = path.expanduser().resolve()
    allowed = ALLOWED_OUTPUT_PARENT.resolve()
    if path == allowed or allowed not in path.parents:
        raise ValueError(f"artifact_root must be a child of {allowed}: {path}")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.mkdir(parents=True)
    return path


def _normal_uuid(value: str) -> str:
    return str(value).lower().removeprefix("gpu-").replace("-", "")


def _assert_torch_uuid(expected: str) -> str:
    import torch

    actual = f"GPU-{torch.cuda.get_device_properties(torch.cuda.current_device()).uuid}"
    if _normal_uuid(actual) != _normal_uuid(expected):
        raise RuntimeError(f"CUDA UUID mismatch: expected {expected}, observed {actual}")
    return actual


def _frozen_paths() -> tuple[tuple[Path, Path], ...]:
    return tuple(
        tuple((INPUT_ROOT / relative).resolve() for relative, _ in pair)
        for pair in FROZEN_PAIRS
    )


def _template_snapshot() -> dict[str, str]:
    paths = sorted(ORIGINAL_TEMPLATES.glob("*.npy"))
    if len(paths) != 33:
        raise RuntimeError(f"Expected 33 original templates, found {len(paths)}")
    return {path.name: _sha256(path) for path in paths}


def _production_snapshot() -> dict[str, str]:
    paths = (
        REPOSITORY / "dexonomy/sim/mujoco_env.py",
        REPOSITORY / "dexonomy/op/gen_grasp_admm.py",
        REPOSITORY / "dexonomy/qp/qp_single.py",
        REPOSITORY / "dexonomy/qp/qp_batch2_exact.py",
        REPOSITORY / "tools/check_grasp_batch2_full_tree_exact.py",
    )
    return {str(path.relative_to(REPOSITORY)): _sha256(path) for path in paths}


def _static_audit(output: Path) -> dict:
    if not INPUT_ROOT.is_dir() or not PROFILE.is_file() or not CLASSIFICATION_ROOT.is_dir():
        raise FileNotFoundError("Frozen input, profile, or classification root is missing")
    records = []
    scene_keys = []
    contact_counts = []
    for pair_index, pair in enumerate(FROZEN_PAIRS):
        pair_records = []
        for relative, expected_sha in pair:
            path = (INPUT_ROOT / relative).resolve()
            if path.is_symlink() or not path.is_file():
                raise FileNotFoundError(f"Frozen input is not a regular file: {path}")
            actual_sha = _sha256(path)
            if actual_sha != expected_sha:
                raise RuntimeError(f"Frozen input SHA changed: {path}")
            data = np.load(path, allow_pickle=True).item()
            count = len(data["hand_cbody"])
            if data.get("hand_name") != "sharpa":
                raise RuntimeError(f"Non-Sharpa frozen input: {path}")
            if np.shape(data["hand_cpn_w"]) != (count, 6) or np.shape(
                data["obj_cpn_w"]
            ) != (count, 6):
                raise RuntimeError(f"Malformed contact arrays: {path}")
            pair_records.append(
                {
                    "path": str(path),
                    "relative": relative,
                    "sha256": actual_sha,
                    "contact_count": count,
                    "scene_path": str(data["scene_path"]),
                    "known_scalar_output": (
                        CLASSIFICATION_ROOT / relative
                    ).is_file(),
                }
            )
        if pair_records[0]["contact_count"] != pair_records[1]["contact_count"]:
            raise RuntimeError(f"Pair {pair_index} has mixed NC internally")
        if pair_records[0]["scene_path"] != pair_records[1]["scene_path"]:
            raise RuntimeError(f"Pair {pair_index} crosses scenes")
        records.extend(pair_records)
        contact_counts.append(pair_records[0]["contact_count"])
        scene_keys.append(pair_records[0]["scene_path"])
    if contact_counts != [2, 7, 16]:
        raise RuntimeError(f"Frozen NC coverage changed: {contact_counts}")
    if len(set(scene_keys)) != 3:
        raise RuntimeError("Frozen gate must cover three distinct scenes")
    known_outputs = [item["known_scalar_output"] for item in records]
    if known_outputs != [False, True, True, True, True, True]:
        raise RuntimeError(
            f"Frozen success/no-output classification changed: {known_outputs}"
        )
    launcher = REPOSITORY / "tools/accel_lab/run_mujoco_transform_full_grasp_gate.sh"
    if not launcher.is_file():
        raise FileNotFoundError(launcher)
    return {
        "schema": "dexonomy.mujoco-transform-full-grasp-static.v1",
        "passed": True,
        "artifact_root": str(output),
        "inputs": records,
        "input_count": len(records),
        "pair_count": len(FROZEN_PAIRS),
        "distinct_scenes": len(set(scene_keys)),
        "contact_counts": contact_counts,
        "known_scalar_success_count": sum(known_outputs),
        "known_scalar_no_output_count": len(known_outputs) - sum(known_outputs),
        "admm_steps": 100,
        "substeps_per_admm": 10,
        "measured_repeats_per_aba_block": MEASURED_REPEATS,
        "candidate_contract": {
            "included": [
                "body-name to body-id cache scoped by live env and exact body tuple",
                "stacked numpy.matmul for independent 3x3 point transforms",
            ],
            "retained_exact_order": [
                "one np.linalg.norm call per contact row",
                "one ordered mj_applyFT accumulation per original contact row",
                "unchanged Python step_sim loop",
            ],
            "explicitly_excluded": [
                "mj_step(nstep=...) because the isolated gate found no gain",
                "axis-wise norm reduction because it changed low bits",
                "einsum because it changed low bits",
            ],
        },
        "execution_contract": {
            "production_path": "current private exact B=2 full Sharpa pipeline",
            "fixed_100_admm_steps": True,
            "performance_early_stop": False,
            "ordinary_QP_fallback_allowed": False,
            "expected_physical_pair_qp_calls_per_repeat": 300,
            "expected_logical_qp_lanes_per_repeat": 600,
            "existing final pregrasp collision stop": (
                "retained as scientific behavior, not a performance shortcut"
            ),
            "raw_scientific_tree_atol": 0,
            "raw_scientific_tree_rtol": 0,
            "timing": "warm + three measured repeats in baseline/candidate/baseline ABA",
            "measured_instrumentation": (
                "no per-step trace and no final CUDA tensor hashing; only scalar "
                "iteration/termination counters plus ordinary scientific output"
            ),
        },
        "sources": {
            "gate": _sha256(Path(__file__).resolve()),
            "launcher": _sha256(launcher),
            "profile": _sha256(PROFILE),
            **_production_snapshot(),
        },
        "original_templates": {
            "count": 33,
            "sha256": _template_snapshot(),
        },
    }


class _BodyIdCache:
    def __init__(self) -> None:
        self._values: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self.hits = 0
        self.misses = 0
        self.layouts: Counter[str] = Counter()

    def get(self, env: Any, hand_cbody: list[str]) -> np.ndarray:
        layout = tuple(str(name) for name in hand_cbody)
        per_env = self._values.setdefault(env, {})
        found = per_env.get(layout)
        if found is not None:
            self.hits += 1
            return found
        ids = np.asarray(
            [
                int(env._model.body(env._cfg.hand_prefix + name).id)
                for name in layout
            ],
            dtype=np.int32,
        )
        ids.flags.writeable = False
        per_env[layout] = ids
        self.misses += 1
        self.layouts[f"NC{len(layout)}"] += 1
        return ids


class _TransformPatch:
    """Install either the literal reference wrappers or cumulative candidate."""

    def __init__(self, candidate: bool):
        self.candidate = bool(candidate)
        self.cache = _BodyIdCache()
        self.apply_calls = 0
        self.transform_calls = 0
        self.apply_nc: Counter[int] = Counter()
        self.transform_nc: Counter[int] = Counter()
        self.fallback_apply_calls = 0
        self.pregrasp_early_stop_calls = 0
        self.pregrasp_early_stop_true = 0
        self._restorations = []

    def install(self) -> None:
        from dexonomy.op.gen_grasp_admm import GraspFilter
        from dexonomy.sim.mujoco_env import MuJoCo_OptEnv
        from dexonomy.util.np_util import np_array32

        original_apply = MuJoCo_OptEnv.apply_contact_forces_no_normal
        original_transform = MuJoCo_OptEnv.transform_cpn_b2w
        original_fallback = MuJoCo_OptEnv.apply_contact_forces
        original_early_stop = GraspFilter.early_stop
        owner = self

        if self.candidate:

            def apply_no_normal(env, hand_cbody, hand_cp_b, obj_cp_w):
                owner.apply_calls += 1
                owner.apply_nc[len(hand_cbody)] += 1
                body_ids = owner.cache.get(env, hand_cbody)
                if len(body_ids) != len(hand_cp_b) or len(body_ids) != len(obj_cp_w):
                    raise ValueError("Candidate contact arrays do not share NC")
                data = env._data
                data.qfrc_applied[:] = 0
                data.xfrc_applied[:] = 0
                rotations = data.xmat[body_ids].reshape(-1, 3, 3)
                translations = data.xpos[body_ids]
                hand_cp_w = (
                    np.matmul(rotations, hand_cp_b[:, :3, None])[..., 0]
                    + translations
                )
                delta_tangent = obj_cp_w[:, :3] - hand_cp_w
                # Deliberately unrolled: axis-wise norm changed low bits.
                contact_diffs = np_array32(
                    [
                        np.linalg.norm(delta_tangent[index])
                        for index in range(len(body_ids))
                    ]
                )
                spring_forces = delta_tangent * 5e2
                # Deliberately ordered: qfrc_applied is an accumulating target.
                for index, body_id in enumerate(body_ids):
                    spring_force = spring_forces[index]
                    mujoco.mj_applyFT(
                        env._model,
                        data,
                        spring_force,
                        0 * spring_force,
                        hand_cp_w[index],
                        int(body_id),
                        data.qfrc_applied,
                    )
                env.set_ctrl(env.get_hand_qpos(), skip_mocap=True)
                data.qvel[:] = 0
                return contact_diffs

            def transform_b2w(env, hand_cbody, hand_cpn_b):
                owner.transform_calls += 1
                owner.transform_nc[len(hand_cbody)] += 1
                body_ids = owner.cache.get(env, hand_cbody)
                if len(body_ids) != len(hand_cpn_b):
                    raise ValueError("Candidate transform arrays do not share NC")
                data = env._data
                rotations = data.xmat[body_ids].reshape(-1, 3, 3)
                translations = data.xpos[body_ids]
                positions = (
                    np.matmul(rotations, hand_cpn_b[:, :3, None])[..., 0]
                    + translations
                )
                normals = np.matmul(rotations, hand_cpn_b[:, 3:, None])[..., 0]
                return np_array32(np.concatenate([positions, normals], axis=-1))

        else:

            def apply_no_normal(env, hand_cbody, hand_cp_b, obj_cp_w):
                owner.apply_calls += 1
                owner.apply_nc[len(hand_cbody)] += 1
                return original_apply(env, hand_cbody, hand_cp_b, obj_cp_w)

            def transform_b2w(env, hand_cbody, hand_cpn_b):
                owner.transform_calls += 1
                owner.transform_nc[len(hand_cbody)] += 1
                return original_transform(env, hand_cbody, hand_cpn_b)

        def fallback_apply(env, *args, **kwargs):
            owner.fallback_apply_calls += 1
            return original_fallback(env, *args, **kwargs)

        def early_stop(filter_object):
            owner.pregrasp_early_stop_calls += 1
            value = original_early_stop(filter_object)
            owner.pregrasp_early_stop_true += int(bool(value))
            return value

        MuJoCo_OptEnv.apply_contact_forces_no_normal = apply_no_normal
        MuJoCo_OptEnv.transform_cpn_b2w = transform_b2w
        MuJoCo_OptEnv.apply_contact_forces = fallback_apply
        GraspFilter.early_stop = early_stop
        self._restorations = [
            (MuJoCo_OptEnv, "apply_contact_forces_no_normal", original_apply),
            (MuJoCo_OptEnv, "transform_cpn_b2w", original_transform),
            (MuJoCo_OptEnv, "apply_contact_forces", original_fallback),
            (GraspFilter, "early_stop", original_early_stop),
        ]

    def restore(self) -> None:
        for owner, name, original in reversed(self._restorations):
            setattr(owner, name, original)
        self._restorations.clear()

    def summary(self) -> dict:
        return {
            "candidate": self.candidate,
            "apply_no_normal_calls": self.apply_calls,
            "transform_b2w_calls": self.transform_calls,
            "apply_nc": {str(k): v for k, v in sorted(self.apply_nc.items())},
            "transform_nc": {
                str(k): v for k, v in sorted(self.transform_nc.items())
            },
            "body_id_cache_hits": self.cache.hits,
            "body_id_cache_misses": self.cache.misses,
            "body_id_cache_layouts": dict(sorted(self.cache.layouts.items())),
            "fallback_apply_contact_forces_calls": self.fallback_apply_calls,
            "scientific_pregrasp_early_stop_calls": self.pregrasp_early_stop_calls,
            "scientific_pregrasp_early_stop_true": self.pregrasp_early_stop_true,
        }


def _snapshot_state(state: Any) -> dict:
    return {
        "input_path": str(state.input_path),
        "iteration": int(state.iteration),
        "terminated": bool(state.terminated),
        "cp_o_sha256": _array_sha256(state.cp_o.detach().cpu().numpy()),
        "cp_h_sha256": _array_sha256(state.cp_h.detach().cpu().numpy()),
        "lam_sha256": _array_sha256(state.lam.detach().cpu().numpy()),
        "hand_qpos_sha256": _array_sha256(
            np.asarray(state.sim_env.get_hand_qpos())
        ),
    }


def _snapshot_state_light(state: Any) -> dict:
    """Timing-safe state contract without extra device synchronization."""

    return {
        "input_path": str(state.input_path),
        "iteration": int(state.iteration),
        "terminated": bool(state.terminated),
    }


def _mode_config(output_root: Path, gpu: int) -> dict:
    from tools.check_grasp_batch2_full_tree_exact import _config_dict

    cfg = _config_dict(PROFILE, INPUT_ROOT, output_root, gpu)
    grasp = cfg["op"]["grasp"]
    grasp["step"] = 100
    grasp["step_obj"] = 1
    grasp["step_hand"] = 1
    grasp["substep"] = 10
    grasp["mujoco_model_cache_size"] = 3
    grasp["runtime_metrics_dir"] = None
    cfg["skip_done"] = False
    return cfg


def _run_repeat(
    grasp_module: Any,
    repeat_root: Path,
    gpu: int,
    trace_enabled: bool,
    trace: dict,
    final_states: list,
    qp_counter: dict[str, int],
) -> dict:
    cfg = _mode_config(repeat_root, gpu)
    physical_before = qp_counter["physical"]
    logical_before = qp_counter["logical"]
    started = time.perf_counter()
    returned = []
    for pair in _frozen_paths():
        params = tuple((str(path), cfg, gpu) for path in pair)
        returned.append(grasp_module._batch2_grasp_impl(params))
    elapsed = time.perf_counter() - started
    states = final_states[-6:]
    if len(states) != 6:
        raise RuntimeError("Each repeat must finalize exactly six logical states")
    contract = {
        "all_100_iterations": all(item["iteration"] == 100 for item in states),
        "no_terminated_fallback": all(not item["terminated"] for item in states),
        "state_count": len(states),
        "physical_pair_qp_calls": qp_counter["physical"] - physical_before,
        "logical_qp_lanes": qp_counter["logical"] - logical_before,
    }
    if not all(
        (
            contract["all_100_iterations"],
            contract["no_terminated_fallback"],
            contract["state_count"] == 6,
            contract["physical_pair_qp_calls"] == 300,
            contract["logical_qp_lanes"] == 600,
        )
    ):
        raise RuntimeError(f"Repeat violated the fixed-100/no-fallback contract: {contract}")
    return {
        "seconds": elapsed,
        "returned": returned,
        "trace_enabled": trace_enabled,
        "final_states": states,
        "execution_contract": contract,
    }


def _child(
    label: str,
    candidate: bool,
    block_root: str,
    gpu: int,
    expected_uuid: str,
    queue: Any,
) -> None:
    try:
        from dexonomy.op import gen_grasp_admm as grasp_module

        grasp_module.init_worker(gpu, True)
        actual_uuid = _assert_torch_uuid(expected_uuid)
        patch = _TransformPatch(candidate)
        patch.install()
        trace: dict[str, dict] = {}
        final_states: list[dict] = []
        current = {"trace": False}
        original_advance = grasp_module._advance_batch2_hand_dual
        original_finalize = grasp_module._finalize_batch2_grasp_state
        original_qp_boundary = grasp_module._solve_batch2_object_contexts
        qp_counter = {"physical": 0, "logical": 0}

        def traced_advance(state):
            original_advance(state)
            if current["trace"] and int(state.iteration) in CHECKPOINTS:
                trace.setdefault(str(state.input_path), {})[
                    str(int(state.iteration))
                ] = _snapshot_state(state)

        def traced_finalize(state):
            final_states.append(
                _snapshot_state(state)
                if current["trace"]
                else _snapshot_state_light(state)
            )
            return original_finalize(state)

        def counted_qp_boundary(contexts):
            qp_counter["physical"] += 1
            qp_counter["logical"] += len(contexts)
            return original_qp_boundary(contexts)

        grasp_module._advance_batch2_hand_dual = traced_advance
        grasp_module._finalize_batch2_grasp_state = traced_finalize
        grasp_module._solve_batch2_object_contexts = counted_qp_boundary
        root = Path(block_root)
        results = {}
        try:
            current["trace"] = True
            results["warm"] = _run_repeat(
                grasp_module,
                root / "warm",
                gpu,
                True,
                trace,
                final_states,
                qp_counter,
            )
            current["trace"] = False
            for index in range(MEASURED_REPEATS):
                results[f"measure_{index}"] = _run_repeat(
                    grasp_module,
                    root / f"measure_{index}",
                    gpu,
                    False,
                    trace,
                    final_states,
                    qp_counter,
                )
        finally:
            grasp_module._advance_batch2_hand_dual = original_advance
            grasp_module._finalize_batch2_grasp_state = original_finalize
            grasp_module._solve_batch2_object_contexts = original_qp_boundary
            patch.restore()
        queue.put(
            {
                "ok": True,
                "label": label,
                "candidate": candidate,
                "gpu_uuid": actual_uuid,
                "results": results,
                "trace": trace,
                "telemetry": patch.summary(),
                "qp_counter": qp_counter,
            }
        )
    except BaseException:
        queue.put(
            {
                "ok": False,
                "label": label,
                "traceback": traceback.format_exc(),
            }
        )
        raise


def _spawn_block(
    label: str,
    candidate: bool,
    block_root: Path,
    gpu: int,
    expected_uuid: str,
) -> dict:
    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(
        target=_child,
        args=(label, candidate, str(block_root), gpu, expected_uuid, queue),
    )
    process.start()
    try:
        result = queue.get(timeout=1800)
    except queue_module.Empty as error:
        process.terminate()
        process.join(timeout=30)
        raise RuntimeError(f"{label} exceeded the 30-minute block bound") from error
    process.join()
    if process.exitcode != 0 or not result.get("ok"):
        raise RuntimeError(
            f"{label} failed with exit={process.exitcode}\n"
            f"{result.get('traceback', '')}"
        )
    return result


def _scientific_manifest(root: Path) -> dict[str, dict]:
    result = {}
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root)
        if "grasp_data" not in relative.parts and "debug" not in relative.parts:
            continue
        payload = path.read_bytes()
        result[relative.as_posix()] = {
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    return result


def _nested_equal(left: Any, right: Any) -> tuple[bool, list[dict]]:
    from tools.check_grasp_batch2_full_tree_exact import _compare_nested

    differences: list[dict] = []
    _compare_nested(left, right, "root", differences)
    return not differences, differences[:20]


def _relative_spread(values: list[float]) -> float:
    center = statistics.median(values)
    return (max(values) - min(values)) / center if center else float("inf")


def _timing_summary(before: dict, candidate: dict, after: dict) -> dict:
    def measured(block: dict) -> list[float]:
        return [
            float(block["results"][f"measure_{index}"]["seconds"])
            for index in range(MEASURED_REPEATS)
        ]

    before_values = measured(before)
    candidate_values = measured(candidate)
    after_values = measured(after)
    before_median = statistics.median(before_values)
    candidate_median = statistics.median(candidate_values)
    after_median = statistics.median(after_values)
    bracket_baseline = (before_median + after_median) / 2
    speedup = bracket_baseline / candidate_median
    baseline_spread = abs(before_median - after_median) / statistics.median(
        [before_median, after_median]
    )
    candidate_spread = _relative_spread(candidate_values)
    stable_positive = all(
        (
            candidate_median < min(before_median, after_median),
            speedup > 1.01,
            baseline_spread <= 0.05,
            candidate_spread <= 0.05,
            speedup - 1.0 > baseline_spread,
        )
    )
    return {
        "baseline_before_seconds": before_values,
        "candidate_seconds": candidate_values,
        "baseline_after_seconds": after_values,
        "baseline_before_median_seconds": before_median,
        "candidate_median_seconds": candidate_median,
        "baseline_after_median_seconds": after_median,
        "local_aba_speedup": speedup,
        "baseline_bracket_relative_spread": baseline_spread,
        "candidate_relative_spread": candidate_spread,
        "stable_positive": stable_positive,
        "promotion_thresholds": {
            "candidate_faster_than_both_baselines": True,
            "minimum_speedup": 1.01,
            "maximum_baseline_spread": 0.05,
            "maximum_candidate_spread": 0.05,
            "gain_must_exceed_baseline_drift": True,
        },
    }


def _cpu_kernel_smoke() -> dict:
    from dexonomy.sim import HandCfg, MuJoCo_OptCfg, MuJoCo_OptEnv
    from dexonomy.util.file_util import load_scene_cfg

    results = []
    for pair in _frozen_paths():
        path = pair[0]
        record = np.load(path, allow_pickle=True).item()

        def make_env():
            env = MuJoCo_OptEnv(
                HandCfg(
                    xml_path=str(REPOSITORY / "assets/hand/sharpa/right.xml"),
                    freejoint=True,
                ),
                load_scene_cfg(str(record["scene_path"])),
                MuJoCo_OptCfg(obj_margin=0.045),
            )
            env.reset_qpos(record["grasp_qpos"][0])
            env.set_obj_margin(0.001)
            return env

        reference, candidate = make_env(), make_env()
        reference_hand = reference.transform_cpn_w2b(
            record["hand_cbody"], record["hand_cpn_w"]
        )
        candidate_hand = candidate.transform_cpn_w2b(
            record["hand_cbody"], record["hand_cpn_w"]
        )
        patch = _TransformPatch(True)
        patch.install()
        try:
            for _ in range(3):
                left_diff = patch._restorations[0][2](
                    reference,
                    record["hand_cbody"],
                    reference_hand,
                    record["obj_cpn_w"],
                )
                right_diff = candidate.apply_contact_forces_no_normal(
                    record["hand_cbody"], candidate_hand, record["obj_cpn_w"]
                )
                if left_diff.tobytes() != right_diff.tobytes():
                    raise RuntimeError(f"Force differences diverged for {path}")
                for _ in range(10):
                    mujoco.mj_step(reference._model, reference._data)
                    mujoco.mj_step(candidate._model, candidate._data)
                original_transform = patch._restorations[1][2]
                left_transform = original_transform(
                    reference, record["hand_cbody"], reference_hand
                )
                right_transform = candidate.transform_cpn_b2w(
                    record["hand_cbody"], candidate_hand
                )
                fields = {
                    "contact_diff": (left_diff, right_diff),
                    "transform": (left_transform, right_transform),
                    "qpos": (reference._data.qpos, candidate._data.qpos),
                    "qvel": (reference._data.qvel, candidate._data.qvel),
                    "xpos": (reference._data.xpos, candidate._data.xpos),
                    "xmat": (reference._data.xmat, candidate._data.xmat),
                    "contact_pos": (
                        reference._data.contact.pos,
                        candidate._data.contact.pos,
                    ),
                    "contact_frame": (
                        reference._data.contact.frame,
                        candidate._data.contact.frame,
                    ),
                }
                differing = [
                    name
                    for name, (left, right) in fields.items()
                    if left.dtype != right.dtype
                    or left.shape != right.shape
                    or left.tobytes() != right.tobytes()
                ]
                if differing:
                    raise RuntimeError(f"CPU kernel mismatch {path}: {differing}")
        finally:
            patch.restore()
        results.append(
            {
                "input": str(path),
                "scene_path": str(record["scene_path"]),
                "contact_count": len(record["hand_cbody"]),
                "outer_iterations": 3,
                "substeps": 30,
                "bitwise": True,
                "candidate_telemetry": patch.summary(),
            }
        )
        del reference, candidate
        gc.collect()
    return {
        "schema": "dexonomy.mujoco-transform-cpu-kernel-smoke.v1",
        "passed": True,
        "mujoco_version": mujoco.__version__,
        "numpy_version": np.__version__,
        "scenes": results,
    }


def _runtime_environment(args: argparse.Namespace) -> dict:
    if not args.expected_gpu_uuid or not args.expected_job_id:
        raise ValueError("Runtime gate requires --expected-gpu-uuid and --expected-job-id")
    actual_job = os.environ.get("SLURM_JOB_ID")
    if actual_job != str(args.expected_job_id):
        raise RuntimeError(
            f"Slurm job mismatch: expected {args.expected_job_id}, observed {actual_job}"
        )
    return {
        "slurm_job_id": actual_job,
        "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "expected_gpu_uuid": args.expected_gpu_uuid,
    }


def main() -> None:
    args = _arguments()
    if args.static_only and args.cpu_kernel_smoke:
        raise SystemExit("--static-only and --cpu-kernel-smoke are mutually exclusive")
    output = _fresh_output(args.artifact_root)
    templates_before = _template_snapshot()
    production_before = _production_snapshot()
    inputs_before = {
        str(path): _sha256(path) for pair in _frozen_paths() for path in pair
    }
    static = _static_audit(output)
    _write_json(output / "static_gate.json", static)
    if args.static_only:
        print(json.dumps({"static_gate": str(output / "static_gate.json")}, indent=2))
        return
    if args.cpu_kernel_smoke:
        smoke = _cpu_kernel_smoke()
        _write_json(output / "cpu_kernel_smoke.json", smoke)
        print(json.dumps(smoke, indent=2, sort_keys=True))
        return

    environment = _runtime_environment(args)
    blocks = {}
    schedule = (
        ("baseline_before", False),
        ("candidate", True),
        ("baseline_after", False),
    )
    for label, candidate in schedule:
        blocks[label] = _spawn_block(
            label,
            candidate,
            output / label,
            args.gpu,
            args.expected_gpu_uuid,
        )

    before_manifest = _scientific_manifest(output / "baseline_before")
    candidate_manifest = _scientific_manifest(output / "candidate")
    after_manifest = _scientific_manifest(output / "baseline_after")
    traces_equal, trace_differences = _nested_equal(
        blocks["baseline_before"]["trace"], blocks["candidate"]["trace"]
    )
    final_equal, final_differences = _nested_equal(
        {
            name: value["final_states"]
            for name, value in blocks["baseline_before"]["results"].items()
        },
        {
            name: value["final_states"]
            for name, value in blocks["candidate"]["results"].items()
        },
    )
    returned_equal, returned_differences = _nested_equal(
        {
            name: value["returned"]
            for name, value in blocks["baseline_before"]["results"].items()
        },
        {
            name: value["returned"]
            for name, value in blocks["candidate"]["results"].items()
        },
    )
    exact = all(
        (
            before_manifest == candidate_manifest == after_manifest,
            traces_equal,
            final_equal,
            returned_equal,
            blocks["candidate"]["telemetry"][
                "fallback_apply_contact_forces_calls"
            ]
            == 0,
        )
    )
    timing = _timing_summary(
        blocks["baseline_before"],
        blocks["candidate"],
        blocks["baseline_after"],
    )
    immutability = {
        "inputs_unchanged": inputs_before
        == {str(path): _sha256(path) for pair in _frozen_paths() for path in pair},
        "templates_unchanged": templates_before == _template_snapshot(),
        "production_sources_unchanged": production_before == _production_snapshot(),
    }
    passed = exact and all(immutability.values())
    report = {
        "schema": "dexonomy.mujoco-transform-full-grasp-gate.v1",
        "passed": passed,
        "static_gate": static,
        "environment": environment,
        "exactness": {
            "raw_complete_scientific_trees_exact": (
                before_manifest == candidate_manifest == after_manifest
            ),
            "scientific_file_count": len(before_manifest),
            "checkpoint_traces_exact": traces_equal,
            "checkpoint_first_differences": trace_differences,
            "final_states_exact": final_equal,
            "final_state_first_differences": final_differences,
            "returned_paths_and_order_exact": returned_equal,
            "returned_first_differences": returned_differences,
            "no_candidate_fallback": blocks["candidate"]["telemetry"][
                "fallback_apply_contact_forces_calls"
            ]
            == 0,
        },
        "timing": timing,
        "telemetry": {
            label: block["telemetry"] for label, block in blocks.items()
        },
        "immutability": immutability,
        "decision": (
            "eligible_for_production_integration_gate"
            if passed and timing["stable_positive"]
            else "exact_but_not_performance_positive_do_not_integrate"
            if passed
            else "reject_and_debug_first_difference"
        ),
        "interpretation": (
            "Integration is recommended only when raw exactness passes and the "
            "warm local ABA gain is stable, positive, faster than both baseline "
            "brackets, and larger than measured baseline drift."
        ),
    }
    _write_json(output / "report.json", report)
    print(
        json.dumps(
            {
                "report": str(output / "report.json"),
                "passed": passed,
                "decision": report["decision"],
                "speedup": timing["local_aba_speedup"],
                "stable_positive": timing["stable_positive"],
            },
            indent=2,
        )
    )
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
