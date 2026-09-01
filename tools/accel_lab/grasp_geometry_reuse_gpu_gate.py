#!/usr/bin/env python3
"""Lab-only H100 A/B/A gate for exact grasp geometry/state reuse.

This driver deliberately leaves the production worker and the original 33
Sharpa templates untouched.  It runs two frozen B=2 pairs from one real scene
through the current 100-step exact production path.  The candidate is installed
only by process-local monkeypatches and combines four independently auditable
changes:

* one immutable exact-byte asset/object bundle extracted once to node-local RAM;
* one exact transformed-object geometry payload instead of repeated mesh parsing;
* two reusable MuJoCo environments with independent MjModel and MjData ownership;
* one read-only Sharpa projection plan per ordered contact layout.

The first wave records every ADMM boundary.  A second wave uses the same two
unique pairs without tracing so the timing is not polluted by 400 small CUDA
synchronizations.  Every child is a fresh spawned process and the outer order is
reference/candidate/reference.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import multiprocessing as mp
import os
import pickle
import queue as queue_module
import statistics
import sys
import tempfile
import time
import traceback
from pathlib import Path, PurePosixPath
from typing import Any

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
HAND_XML = REPOSITORY / "assets/hand/sharpa/right.xml"

ASSET_SOURCE_BUNDLE = (
    ALLOWED_OUTPUT_PARENT / "grasp_asset_stage_cpu_r3/exact-assets.dxnp"
)
GEOMETRY_SOURCE_BUNDLE = (
    ALLOWED_OUTPUT_PARENT
    / "grasp_geometry_reuse_cpu_r7/geometry-and-model.dxnp"
)
PREPARED_INPUT_ROOT = ALLOWED_OUTPUT_PARENT / "grasp_geometry_reuse_gpu_input_r1"
PREPARED_BUNDLE = PREPARED_INPUT_ROOT / "exact-assets-object.dxnp"
PREPARED_MANIFEST = PREPARED_INPUT_ROOT / "manifest.json"
OBJECT_RECORD = "objects/candle.npy"

EXPECTED_JOB_ID = "62495"
EXPECTED_GPU_UUID = "GPU-72c40760-0a8c-35d5-450a-de42413b0031"
EXPECTED_PREPARED_BUNDLE_ID = (
    "dc83886ed572f5dffd837e5f80e5f650d3b0763d89414d0c5a4d2cbd27b09192"
)
MAX_CPUS = 15
GPU_CHILD_INDEX = 0
ADMM_STEPS = 100

FROZEN_PAIRS = (
    (
        (
            "9_Palmar_Pinch/"
            "sem_Candle_89906b8bba22c83d80fa98b5eeb7036c/"
            "floating/scale017/0_40_grasp.npy",
            "f2eb432c94c1d2dd73796953286a106967e359de827cfa12489ce0c7e700b6a5",
        ),
        (
            "9_Palmar_Pinch/"
            "sem_Candle_89906b8bba22c83d80fa98b5eeb7036c/"
            "floating/scale017/0_41_grasp.npy",
            "814663802fbadbaccdc8b6c6aaf09952ea9f76e047249e014ae946c4e6ae18ae",
        ),
    ),
    (
        (
            "15_Fixed_Hook/"
            "sem_Candle_89906b8bba22c83d80fa98b5eeb7036c/"
            "floating/scale017/0_45_grasp.npy",
            "e97b1c2810ae756d21a654df9235b2beb193f4cfa30327985d3865f0ed1cca24",
        ),
        (
            "15_Fixed_Hook/"
            "sem_Candle_89906b8bba22c83d80fa98b5eeb7036c/"
            "floating/scale017/0_46_grasp.npy",
            "3a8d793f72347778d11c6d07c9587c8713aaf913f4b5660bafc54da2e10c2970",
        ),
    ),
)

PRODUCTION_SOURCES = (
    REPOSITORY / "dexonomy/op/gen_grasp_admm.py",
    REPOSITORY / "dexonomy/sim/mujoco_env.py",
    REPOSITORY / "dexonomy/util/admm_mesh_query.py",
    REPOSITORY / "dexonomy/util/sharpa_projection_exact.py",
    REPOSITORY / "dexonomy/qp/qp_single.py",
    REPOSITORY / "dexonomy/qp/qp_batch2_exact.py",
)


class GateError(RuntimeError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GateError(message)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_root", type=Path, nargs="?")
    parser.add_argument(
        "--prepare-bundle",
        action="store_true",
        help="CPU-only one-time publication from the two already-audited bundles",
    )
    parser.add_argument("--expected-job-id", default=EXPECTED_JOB_ID)
    parser.add_argument("--expected-gpu-uuid", default=EXPECTED_GPU_UUID)
    parser.add_argument("--gpu", type=int, default=GPU_CHILD_INDEX)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(repr(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _write_json_create(path: Path, payload: dict[str, Any]) -> None:
    _require(not path.exists() and not path.is_symlink(), f"refusing existing {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json_replace(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _fresh_output(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    allowed = ALLOWED_OUTPUT_PARENT.resolve()
    _require(allowed in resolved.parents, f"output escapes lab root: {resolved}")
    _require(
        resolved.name.startswith("grasp_geometry_reuse_gpu_job62495_"),
        "fresh GPU output basename must start grasp_geometry_reuse_gpu_job62495_",
    )
    _require(not resolved.exists() and not resolved.is_symlink(), "output exists")
    resolved.mkdir(parents=True)
    return resolved


def _template_snapshot() -> dict[str, Any]:
    paths = sorted(ORIGINAL_TEMPLATES.glob("*.npy"))
    _require(len(paths) == 33, f"expected 33 original templates, found {len(paths)}")
    digest = hashlib.sha256(b"DEXONOMY-SHARPA-ORIGINAL-33-V1\0")
    for path in paths:
        digest.update(path.name.encode())
        digest.update(bytes.fromhex(_sha256(path)))
    return {
        "count": len(paths),
        "sha256": digest.hexdigest(),
        "files": {path.name: _sha256(path) for path in paths},
    }


def _production_snapshot() -> dict[str, str]:
    return {
        str(path.relative_to(REPOSITORY)): _sha256(path)
        for path in PRODUCTION_SOURCES
    }


def _input_snapshot() -> dict[str, str]:
    return {
        relative: _sha256(INPUT_ROOT / relative)
        for pair in FROZEN_PAIRS
        for relative, _ in pair
    }


def _normal_uuid(value: str) -> str:
    return str(value).lower().removeprefix("gpu-").replace("-", "")


def _assert_torch_uuid(expected: str) -> str:
    import torch

    _require(torch.cuda.device_count() == 1, "gate requires one visible GPU")
    actual = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    _require(
        _normal_uuid(actual) == _normal_uuid(expected),
        f"CUDA UUID mismatch: expected {expected}, observed {actual}",
    )
    return actual


def _frozen_paths() -> tuple[tuple[Path, Path], ...]:
    return tuple(
        tuple((INPUT_ROOT / relative).resolve() for relative, _ in pair)
        for pair in FROZEN_PAIRS
    )


def _relative_input(path: str | Path) -> str:
    return Path(path).resolve().relative_to(INPUT_ROOT.resolve()).as_posix()


def _prepared_bundle_summary() -> dict[str, Any]:
    from tools.exact_npy_pack import PackReader

    _require(PREPARED_BUNDLE.is_file(), f"missing prepared bundle: {PREPARED_BUNDLE}")
    with PackReader(PREPARED_BUNDLE, use_mmap=False) as reader:
        summary = reader.summary()
        paths = reader.paths()
    _require(len(paths) == 140, f"prepared bundle must contain 140 records: {len(paths)}")
    _require(OBJECT_RECORD in paths, "prepared bundle lacks Candle object pack")
    if EXPECTED_PREPARED_BUNDLE_ID != "TO_BE_FILLED_AFTER_PREPARATION":
        _require(
            summary["bundle_id"] == EXPECTED_PREPARED_BUNDLE_ID,
            "prepared bundle identity changed",
        )
    return summary


def _prepare_bundle() -> int:
    """Merge audited large bundles without rereading the original small files."""

    from tools.exact_npy_pack import PackReader, create_bundle_from_raw_records

    _require(not PREPARED_INPUT_ROOT.exists(), f"refusing {PREPARED_INPUT_ROOT}")
    _require(ASSET_SOURCE_BUNDLE.is_file(), f"missing {ASSET_SOURCE_BUNDLE}")
    _require(GEOMETRY_SOURCE_BUNDLE.is_file(), f"missing {GEOMETRY_SOURCE_BUNDLE}")
    templates_before = _template_snapshot()
    sources_before = _production_snapshot()
    inputs_before = _input_snapshot()
    PREPARED_INPUT_ROOT.mkdir(parents=True)
    records: list[tuple[str, bytes]] = []
    with PackReader(ASSET_SOURCE_BUNDLE, use_mmap=True) as assets:
        _require(assets.summary()["record_count"] == 139, "asset source count changed")
        for logical in assets.paths():
            records.append((logical, assets.read_raw(logical)))
    with PackReader(GEOMETRY_SOURCE_BUNDLE, use_mmap=True) as geometry:
        records.append((OBJECT_RECORD, geometry.read_raw(OBJECT_RECORD)))
    summary = create_bundle_from_raw_records(records, PREPARED_BUNDLE)
    _require(summary["record_count"] == 140, "combined bundle count")
    _require(_template_snapshot() == templates_before, "templates changed")
    _require(_production_snapshot() == sources_before, "production sources changed")
    _require(_input_snapshot() == inputs_before, "frozen inputs changed")
    manifest = {
        "schema": "dexonomy.grasp-geometry-reuse-gpu-input.v1",
        "passed": True,
        "created_from_existing_audited_large_bundles": True,
        "did_not_reread_original_small_asset_files": True,
        "asset_source": {
            "path": str(ASSET_SOURCE_BUNDLE),
            "sha256": _sha256(ASSET_SOURCE_BUNDLE),
        },
        "geometry_source": {
            "path": str(GEOMETRY_SOURCE_BUNDLE),
            "sha256": _sha256(GEOMETRY_SOURCE_BUNDLE),
            "selected_record": OBJECT_RECORD,
        },
        "bundle": summary,
        "immutability": {
            "templates": templates_before,
            "production_sources": sources_before,
            "frozen_inputs": inputs_before,
        },
    }
    _write_json_create(PREPARED_MANIFEST, manifest)
    print(json.dumps(summary, sort_keys=True))
    return 0


def _static_audit() -> dict[str, Any]:
    _require(INPUT_ROOT.is_dir(), f"missing input root: {INPUT_ROOT}")
    _require(PROFILE.is_file(), f"missing profile: {PROFILE}")
    _require(CLASSIFICATION_ROOT.is_dir(), "missing frozen classification root")
    scene_paths = set()
    records = []
    contact_counts = []
    known = []
    for pair_index, pair in enumerate(FROZEN_PAIRS):
        pair_nc = []
        pair_scene = []
        for relative, expected_sha in pair:
            path = (INPUT_ROOT / relative).resolve()
            _require(path.is_file() and not path.is_symlink(), f"missing input {path}")
            actual_sha = _sha256(path)
            _require(actual_sha == expected_sha, f"input changed: {relative}")
            value = np.load(path, allow_pickle=True).item()
            nc = len(value["hand_cbody"])
            _require(value["hand_name"] == "sharpa", f"not Sharpa: {relative}")
            _require(np.shape(value["obj_cpn_w"]) == (nc, 6), f"bad NC: {relative}")
            scene = str(Path(value["scene_path"]).resolve())
            output_known = (CLASSIFICATION_ROOT / relative).is_file()
            records.append(
                {
                    "relative": relative,
                    "sha256": actual_sha,
                    "nc": nc,
                    "scene_path": scene,
                    "known_success_output": output_known,
                }
            )
            pair_nc.append(nc)
            pair_scene.append(scene)
            known.append(output_known)
            scene_paths.add(scene)
        _require(len(set(pair_nc)) == 1, f"pair {pair_index} mixed NC")
        _require(len(set(pair_scene)) == 1, f"pair {pair_index} mixed scene")
        contact_counts.append(pair_nc[0])
    _require(contact_counts == [2, 16], f"unexpected NC pairs: {contact_counts}")
    _require(len(scene_paths) == 1, "gate must use exactly one real scene")
    _require(known == [False, True, True, True], f"classification changed: {known}")
    return {
        "schema": "dexonomy.grasp-geometry-reuse-gpu-static.v1",
        "passed": True,
        "records": records,
        "pair_count": 2,
        "unique_input_count": 4,
        "distinct_scenes": 1,
        "contact_counts": contact_counts,
        "known_output_classification": known,
        "admm_steps": ADMM_STEPS,
        "bundle": _prepared_bundle_summary(),
        "profile_sha256": _sha256(PROFILE),
    }


def _assert_slurm_contract(expected_job_id: str, expected_uuid: str) -> dict[str, Any]:
    _require(os.environ.get("SLURM_JOB_ID") == expected_job_id, "wrong Slurm job")
    _require(os.environ.get("SLURM_STEP_ID") not in (None, "", "batch"), "not a child step")
    raw_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    _require(raw_cpus is not None and raw_cpus.isdigit(), "missing step CPU count")
    requested_cpus = int(raw_cpus)
    _require(1 <= requested_cpus <= MAX_CPUS, f"CPU cap exceeded: {requested_cpus}")
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    if affinity is not None:
        _require(affinity <= MAX_CPUS, f"CPU affinity cap exceeded: {affinity}")
    step_gpus = os.environ.get("SLURM_STEP_GPUS", "")
    _require(step_gpus and "," not in step_gpus, f"not exactly one step GPU: {step_gpus}")
    return {
        "job_id": expected_job_id,
        "step_id": os.environ.get("SLURM_STEP_ID"),
        "step_gpus": step_gpus,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cpus_per_task": requested_cpus,
        "affinity_cpus": affinity,
        "expected_gpu_uuid": expected_uuid,
    }


def _mode_config(output_root: Path, gpu: int) -> dict[str, Any]:
    from tools.check_grasp_batch2_full_tree_exact import _config_dict

    cfg = _config_dict(PROFILE, INPUT_ROOT, output_root, gpu)
    grasp = cfg["op"]["grasp"]
    grasp["step"] = ADMM_STEPS
    grasp["step_obj"] = 1
    grasp["step_hand"] = 1
    grasp["substep"] = 10
    grasp["mujoco_model_backend"] = "scene_cache"
    grasp["mujoco_model_cache_size"] = 1
    grasp["mesh_query_backend"] = "warp_raw"
    grasp["qp_backend"] = "clarabel_cpu"
    grasp["runtime_backend"] = "exact_cache"
    grasp["runtime_metrics_dir"] = None
    cfg["skip_done"] = False
    cfg["strict_worker_errors"] = True
    return cfg


def _scene_signature(scene_cfg: dict[str, Any], sim_cfg: Any) -> str:
    return hashlib.sha256(
        pickle.dumps((scene_cfg, sim_cfg), protocol=pickle.HIGHEST_PROTOCOL)
    ).hexdigest()


def _model_fingerprint(env: Any) -> tuple[Any, ...]:
    model = env._model
    digest = hashlib.sha256()
    for value in (
        model.geom_bodyid,
        model.geom_type,
        model.geom_size,
        model.geom_pos,
        model.geom_quat,
    ):
        array = np.ascontiguousarray(value)
        digest.update(str(array.dtype).encode())
        digest.update(repr(array.shape).encode())
        digest.update(array.tobytes())
    return int(model.nbody), int(model.ngeom), digest.hexdigest()


class _LabPatch:
    """Reference telemetry or cumulative candidate, installed process-locally."""

    def __init__(self, module: Any, candidate: bool, bundle: Path, scratch_parent: Path):
        self.module = module
        self.candidate = bool(candidate)
        self.bundle = bundle
        self.scratch_parent = scratch_parent
        self.restorations: list[tuple[Any, str, Any]] = []
        self.phase = "unset"
        self.pair_index = -1
        self.slot_cursor = 0
        self.slots: list[Any] = []
        self.prototype = None
        self.scene_signature: str | None = None
        self.model_fingerprint: tuple[Any, ...] | None = None
        self.plan_cache: dict[tuple[str, ...], Any] = {}
        self.object_geometry: dict[str, np.ndarray] | None = None
        self.temporary: tempfile.TemporaryDirectory | None = None
        self.mirror: Path | None = None
        self.stage_seconds = 0.0
        self.stage_bytes = 0
        self.events: dict[str, list[dict[str, Any]]] = {
            "prepare": [],
            "mujoco_acquire": [],
            "object_load": [],
            "projection_plan": [],
        }
        self.plan_hits = 0
        self.plan_misses = 0
        self.slot_reuse_hits = 0
        self.slot_build_count = 0
        self.acquire_count = 0

    def _replace(self, owner: Any, name: str, replacement: Any) -> Any:
        original = getattr(owner, name)
        setattr(owner, name, replacement)
        self.restorations.append((owner, name, original))
        return original

    def _event(self, category: str, seconds: float, **values: Any) -> None:
        self.events[category].append(
            {
                "phase": self.phase,
                "pair_index": self.pair_index,
                "seconds": seconds,
                **values,
            }
        )

    def _stage_candidate(self) -> None:
        from tools.exact_npy_pack import PackReader

        parent = Path("/dev/shm") if Path("/dev/shm").is_dir() else self.scratch_parent
        started = time.perf_counter()
        self.temporary = tempfile.TemporaryDirectory(
            prefix="dexonomy-grasp-gpu-assets-", dir=parent
        )
        self.mirror = Path(self.temporary.name)
        with PackReader(self.bundle, use_mmap=True) as reader:
            _require(reader.summary()["bundle_id"] == EXPECTED_PREPARED_BUNDLE_ID, "bundle id")
            for logical in reader.paths():
                if logical == OBJECT_RECORD:
                    self.object_geometry = reader.load_dict(logical)
                    continue
                relative = PurePosixPath(logical)
                _require(not relative.is_absolute() and ".." not in relative.parts, "unsafe bundle path")
                payload = reader.read_raw(logical)
                destination = self.mirror / Path(*relative.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("xb") as stream:
                    stream.write(payload)
                self.stage_bytes += len(payload)
        _require(self.object_geometry is not None, "object geometry not staged")
        for key in ("vertices", "vertex_normals", "faces"):
            _require(key in self.object_geometry, f"missing object field {key}")
        self.stage_seconds = time.perf_counter() - started

    def install(self) -> None:
        module = self.module
        if self.candidate and self.object_geometry is None:
            self._stage_candidate()

        original_acquire = getattr(module, "_acquire_mujoco_env")
        original_load = getattr(module, "load_obj_trimesh")
        original_plan = getattr(module, "create_sharpa_projection_plan")
        original_prepare = getattr(module, "_prepare_batch2_grasp_state")
        owner = self

        def acquire(
            backend,
            cache_size,
            hand_cfg,
            scene_cfg,
            sim_cfg,
            debug_render,
            debug_view,
        ):
            started = time.perf_counter()
            reused = False
            if not owner.candidate:
                result = original_acquire(
                    backend,
                    cache_size,
                    hand_cfg,
                    scene_cfg,
                    sim_cfg,
                    debug_render,
                    debug_view,
                )
            else:
                _require(backend == "scene_cache", "candidate requires scene_cache")
                _require(not debug_render and not debug_view, "candidate is headless")
                _require(Path(hand_cfg.xml_path).resolve() == HAND_XML.resolve(), "unexpected hand XML")
                signature = _scene_signature(scene_cfg, sim_cfg)
                if owner.prototype is None:
                    _require(owner.mirror is not None, "candidate mirror missing")
                    staged_hand = copy.deepcopy(hand_cfg)
                    staged_hand.xml_path = str(
                        owner.mirror / HAND_XML.relative_to(REPOSITORY)
                    )
                    from tools.accel_lab.grasp_asset_stage_cpu_gate import (
                        _rewrite_scene_paths,
                    )

                    staged_scene = _rewrite_scene_paths(scene_cfg, owner.mirror)
                    owner.prototype = module.MuJoCo_OptEnv(
                        hand_cfg=staged_hand,
                        scene_cfg=staged_scene,
                        sim_cfg=copy.deepcopy(sim_cfg),
                        debug_render=False,
                        debug_view=False,
                    )
                    owner.slots = [
                        owner.prototype.clone_compiled_model(),
                        owner.prototype.clone_compiled_model(),
                    ]
                    _require(owner.slots[0] is not owner.slots[1], "slot alias")
                    _require(owner.slots[0]._model is not owner.slots[1]._model, "model alias")
                    _require(owner.slots[0]._data is not owner.slots[1]._data, "MjData alias")
                    owner.scene_signature = signature
                    owner.model_fingerprint = _model_fingerprint(owner.slots[0])
                    _require(
                        _model_fingerprint(owner.slots[1]) == owner.model_fingerprint,
                        "slot model fingerprints differ",
                    )
                    owner.slot_build_count = 2
                else:
                    _require(signature == owner.scene_signature, "candidate crossed scene/config")
                _require(owner.slot_cursor < 2, "more than two simultaneous env owners")
                env = owner.slots[owner.slot_cursor]
                owner.slot_cursor += 1
                reused = owner.acquire_count >= 2
                owner.slot_reuse_hits += int(reused)
                # Exact baseline transaction: reset/forward under pregrasp
                # margin, then the untouched caller applies the grasp margin.
                env.set_obj_margin(sim_cfg.obj_margin)
                result = (env, None, reused)
            owner.acquire_count += 1
            owner._event(
                "mujoco_acquire",
                time.perf_counter() - started,
                candidate=owner.candidate,
                reused_slot=reused,
            )
            return result

        def load_object(data, legacy_api=False):
            started = time.perf_counter()
            if not owner.candidate:
                result = original_load(data, legacy_api)
            else:
                import torch
                import trimesh

                _require(not legacy_api, "frozen candidate is non-legacy")
                geometry = owner.object_geometry
                _require(geometry is not None, "packed object unavailable")
                vertices_raw = np.asarray(geometry["vertices"]).copy()
                normals_raw = np.asarray(geometry["vertex_normals"]).copy()
                faces_raw = np.asarray(geometry["faces"], dtype=np.int64).copy()
                mesh = trimesh.Trimesh(
                    vertices=vertices_raw,
                    faces=faces_raw,
                    process=False,
                )
                result = (
                    mesh,
                    torch.tensor(mesh.vertices),
                    torch.tensor(normals_raw),
                    torch.LongTensor(mesh.faces),
                )
            owner._event(
                "object_load",
                time.perf_counter() - started,
                candidate=owner.candidate,
            )
            return result

        def create_plan(env, hand_cbody, runtime=None):
            started = time.perf_counter()
            layout = tuple(str(name) for name in hand_cbody)
            hit = False
            if not owner.candidate:
                result = original_plan(env, hand_cbody, runtime=runtime)
            else:
                _require(
                    _model_fingerprint(env) == owner.model_fingerprint,
                    "projection plan model changed",
                )
                result = owner.plan_cache.get(layout)
                hit = result is not None
                if result is None:
                    result = original_plan(env, hand_cbody, runtime=runtime)
                    owner.plan_cache[layout] = result
                    owner.plan_misses += 1
                else:
                    owner.plan_hits += 1
            owner._event(
                "projection_plan",
                time.perf_counter() - started,
                candidate=owner.candidate,
                cache_hit=hit,
                nc=len(layout),
            )
            return result

        def prepare(param):
            started = time.perf_counter()
            state = original_prepare(param)
            owner._event(
                "prepare",
                time.perf_counter() - started,
                input=_relative_input(state.input_path),
                nc=int(state.nc),
            )
            return state

        self._replace(module, "_acquire_mujoco_env", acquire)
        self._replace(module, "load_obj_trimesh", load_object)
        self._replace(module, "create_sharpa_projection_plan", create_plan)
        self._replace(module, "_prepare_batch2_grasp_state", prepare)

    def begin_pair(self, phase: str, pair_index: int) -> None:
        self.phase = phase
        self.pair_index = int(pair_index)
        self.slot_cursor = 0

    def restore(self) -> None:
        for owner, name, original in reversed(self.restorations):
            setattr(owner, name, original)
        self.restorations.clear()
        if self.temporary is not None:
            self.temporary.cleanup()
            self.temporary = None

    def summary(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate,
            "node_local_stage_seconds": self.stage_seconds,
            "node_local_asset_bytes": self.stage_bytes,
            "independent_env_slot_count": len(self.slots),
            "slot_models_independent": (
                len(self.slots) == 2 and self.slots[0]._model is not self.slots[1]._model
            ),
            "slot_mjdata_independent": (
                len(self.slots) == 2 and self.slots[0]._data is not self.slots[1]._data
            ),
            "slot_build_count": self.slot_build_count,
            "slot_reuse_hits": self.slot_reuse_hits,
            "acquire_count": self.acquire_count,
            "projection_plan_cache_hits": self.plan_hits,
            "projection_plan_cache_misses": self.plan_misses,
            "projection_layouts": [list(layout) for layout in self.plan_cache],
            "events": self.events,
        }


def _snapshot_nested(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, np.generic):
        return np.asarray(value).copy()
    if isinstance(value, dict):
        return {key: _snapshot_nested(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_snapshot_nested(item) for item in value)
    return copy.deepcopy(value)


def _snapshot_contacts(data: Any) -> dict[str, np.ndarray]:
    ncon = int(data.ncon)
    result: dict[str, np.ndarray] = {"ncon": np.asarray(ncon, dtype=np.int64)}
    contact = data.contact
    for name in sorted(item for item in dir(contact) if not item.startswith("_")):
        try:
            value = getattr(contact, name)
        except Exception:
            continue
        if callable(value):
            continue
        try:
            array = np.asarray(value)
        except Exception:
            continue
        if array.dtype == object:
            continue
        if array.ndim > 0 and array.shape[0] >= ncon:
            array = array[:ncon]
        result[name] = np.array(array, copy=True)
    return result


def _snapshot_admm_state(state: Any) -> dict[str, Any]:
    return {
        "iteration": np.asarray(int(state.iteration), dtype=np.int64),
        "cp_o": state.cp_o.detach().cpu().numpy().copy(),
        "cp_h": state.cp_h.detach().cpu().numpy().copy(),
        "lam": state.lam.detach().cpu().numpy().copy(),
        "qpos": np.asarray(state.sim_env._data.qpos).copy(),
        "qvel": np.asarray(state.sim_env._data.qvel).copy(),
        "contact": _snapshot_contacts(state.sim_env._data),
    }


class _FullTrace:
    def __init__(self, module: Any):
        self.module = module
        self.enabled = False
        self.records: dict[str, list[dict[str, Any]]] = {}
        self.final: dict[str, dict[str, Any]] = {}
        self.restorations: list[tuple[Any, str, Any]] = []

    def install(self) -> None:
        module = self.module
        original_advance = module._advance_batch2_hand_dual
        original_finalize = module._finalize_batch2_grasp_state
        tracer = self

        def advance(state):
            original_advance(state)
            if tracer.enabled:
                relative = _relative_input(state.input_path)
                tracer.records.setdefault(relative, []).append(
                    _snapshot_admm_state(state)
                )

        def finalize(state):
            result = original_finalize(state)
            if tracer.enabled:
                relative = _relative_input(state.input_path)
                tracer.final[relative] = {
                    "iteration": np.asarray(int(state.iteration), dtype=np.int64),
                    "terminated": np.asarray(bool(state.terminated), dtype=np.bool_),
                    "serialized_success": np.asarray(
                        Path(state.grasp_path).is_file(), dtype=np.bool_
                    ),
                    "qpos": np.asarray(state.sim_env._data.qpos).copy(),
                    "qvel": np.asarray(state.sim_env._data.qvel).copy(),
                    "contact": _snapshot_contacts(state.sim_env._data),
                    "ho_c": _snapshot_nested(state.grasp_data.get("ho_c")),
                }
            return result

        module._advance_batch2_hand_dual = advance
        module._finalize_batch2_grasp_state = finalize
        self.restorations = [
            (module, "_advance_batch2_hand_dual", original_advance),
            (module, "_finalize_batch2_grasp_state", original_finalize),
        ]

    def restore(self) -> None:
        for owner, name, original in reversed(self.restorations):
            setattr(owner, name, original)
        self.restorations.clear()

    def validate(self) -> None:
        expected = {relative for pair in FROZEN_PAIRS for relative, _ in pair}
        _require(set(self.records) == expected, "trace path set changed")
        _require(set(self.final) == expected, "final trace path set changed")
        for relative, steps in self.records.items():
            _require(len(steps) == ADMM_STEPS, f"{relative}: trace length {len(steps)}")
            observed = [int(step["iteration"]) for step in steps]
            _require(observed == list(range(1, ADMM_STEPS + 1)), f"{relative}: iterations")
            _require(int(self.final[relative]["iteration"]) == ADMM_STEPS, "final step")
            _require(not bool(self.final[relative]["terminated"]), "QP fallback/termination")


def _run_wave(
    module: Any,
    patch: _LabPatch,
    tracer: _FullTrace,
    output_root: Path,
    gpu: int,
    phase: str,
    trace_enabled: bool,
) -> dict[str, Any]:
    cfg = _mode_config(output_root, gpu)
    tracer.enabled = trace_enabled
    pair_seconds = []
    returned = []
    started = time.perf_counter()
    for pair_index, pair in enumerate(_frozen_paths()):
        patch.begin_pair(phase, pair_index)
        params = tuple((str(path), cfg, gpu) for path in pair)
        pair_started = time.perf_counter()
        returned.append(module._batch2_grasp_impl(params))
        pair_seconds.append(time.perf_counter() - pair_started)
    elapsed = time.perf_counter() - started
    tracer.enabled = False
    classification = {
        relative: (output_root / "grasp_data" / relative).is_file()
        for pair in FROZEN_PAIRS
        for relative, _ in pair
    }
    return {
        "output_root": str(output_root),
        "seconds": elapsed,
        "pair_seconds": pair_seconds,
        "returned": returned,
        "trace_enabled": trace_enabled,
        "classification": classification,
    }


def _child(
    label: str,
    candidate: bool,
    block_root_raw: str,
    gpu: int,
    expected_uuid: str,
    bundle_raw: str,
    queue: Any,
) -> None:
    try:
        from dexonomy.op import gen_grasp_admm as module

        block_root = Path(block_root_raw)
        patch = _LabPatch(module, candidate, Path(bundle_raw), block_root)
        # The candidate's one large read/extract boundary precedes worker CUDA
        # initialization.  This mirrors a production node-stage transaction and
        # keeps it explicit rather than hiding it inside per-sample prepare.
        if candidate:
            patch._stage_candidate()
        module.init_worker(gpu, True)
        actual_uuid = _assert_torch_uuid(expected_uuid)
        tracer = _FullTrace(module)
        patch.install()
        tracer.install()
        qp_calls = 0
        original_qp_boundary = module._solve_batch2_object_contexts

        def counted_qp(contexts):
            nonlocal qp_calls
            qp_calls += 1
            return original_qp_boundary(contexts)

        module._solve_batch2_object_contexts = counted_qp
        try:
            exact = _run_wave(
                module,
                patch,
                tracer,
                block_root / "exact",
                gpu,
                "exact",
                True,
            )
            tracer.validate()
            trace_path = block_root / "full_trace.npy"
            np.save(
                trace_path,
                {"steps": tracer.records, "final": tracer.final},
                allow_pickle=True,
            )
            performance = _run_wave(
                module,
                patch,
                tracer,
                block_root / "performance",
                gpu,
                "performance",
                False,
            )
        finally:
            module._solve_batch2_object_contexts = original_qp_boundary
            tracer.restore()
            telemetry = patch.summary()
            patch.restore()
        _require(qp_calls == 400, f"expected 400 physical B=2 QP calls, got {qp_calls}")
        queue.put(
            {
                "ok": True,
                "label": label,
                "candidate": candidate,
                "gpu_uuid": actual_uuid,
                "trace_path": str(trace_path),
                "waves": {"exact": exact, "performance": performance},
                "telemetry": telemetry,
                "physical_pair_qp_calls": qp_calls,
            }
        )
    except BaseException:
        queue.put({"ok": False, "label": label, "traceback": traceback.format_exc()})
        raise


def _spawn_block(
    label: str,
    candidate: bool,
    block_root: Path,
    gpu: int,
    expected_uuid: str,
) -> dict[str, Any]:
    _require(not block_root.exists(), f"block exists: {block_root}")
    block_root.mkdir()
    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(
        target=_child,
        args=(
            label,
            candidate,
            str(block_root),
            gpu,
            expected_uuid,
            str(PREPARED_BUNDLE),
            queue,
        ),
    )
    process.start()
    try:
        result = queue.get(timeout=1800)
    except queue_module.Empty as error:
        process.terminate()
        process.join(timeout=30)
        raise GateError(f"{label} exceeded 30 minutes") from error
    process.join()
    _require(
        process.exitcode == 0 and result.get("ok"),
        f"{label} failed exit={process.exitcode}\n{result.get('traceback', '')}",
    )
    return result


def _load_trace(path: str) -> dict[str, Any]:
    return np.load(path, allow_pickle=True).item()


def _leaf_count(value: Any) -> int:
    if isinstance(value, dict):
        return sum(_leaf_count(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_leaf_count(item) for item in value)
    return 1


def _compare_nested(left: Any, right: Any, label: str) -> dict[str, Any]:
    from tools.check_grasp_batch2_full_tree_exact import _compare_nested as compare

    differences: list[dict[str, Any]] = []
    compare(left, right, label, differences)
    return {
        "passed": not differences,
        "leaf_count": _leaf_count(left),
        "difference_count": len(differences),
        "first_differences": differences[:20],
    }


def _scientific_manifest(root: Path) -> dict[str, dict[str, Any]]:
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


def _npy_tree(root: Path) -> dict[str, Any]:
    result = {}
    for path in sorted(root.rglob("*.npy")):
        relative = path.relative_to(root)
        if "grasp_data" not in relative.parts and "debug" not in relative.parts:
            continue
        loaded = np.load(path, allow_pickle=True)
        try:
            value = loaded.item() if loaded.shape == () else loaded.copy()
        finally:
            if hasattr(loaded, "close"):
                loaded.close()
        result[relative.as_posix()] = value
    return result


def _compare_outputs(reference_root: str, candidate_root: str, label: str) -> dict[str, Any]:
    reference = Path(reference_root)
    candidate = Path(candidate_root)
    manifest = _compare_nested(
        _scientific_manifest(reference), _scientific_manifest(candidate), label + ".bytes"
    )
    leaves = _compare_nested(_npy_tree(reference), _npy_tree(candidate), label + ".npy")
    return {
        "passed": manifest["passed"] and leaves["passed"],
        "raw_file_manifest": manifest,
        "loaded_npy_leaves": leaves,
    }


def _event_sum(block: dict[str, Any], category: str, phase: str, pair_index: int) -> float:
    return sum(
        float(event["seconds"])
        for event in block["telemetry"]["events"][category]
        if event["phase"] == phase and int(event["pair_index"]) == pair_index
    )


def _timing_summary(before: dict, candidate: dict, after: dict) -> dict[str, Any]:
    before_seconds = float(before["waves"]["performance"]["seconds"])
    candidate_seconds = float(candidate["waves"]["performance"]["seconds"])
    after_seconds = float(after["waves"]["performance"]["seconds"])
    bracket = (before_seconds + after_seconds) / 2.0
    speedup = bracket / candidate_seconds
    drift = abs(before_seconds - after_seconds) / statistics.median(
        [before_seconds, after_seconds]
    )
    whole_passed = all(
        (
            candidate_seconds < min(before_seconds, after_seconds),
            speedup >= 1.02,
            drift <= 0.05,
        )
    )

    before_cold = _event_sum(before, "prepare", "exact", 0)
    candidate_cold = _event_sum(candidate, "prepare", "exact", 0)
    after_cold = _event_sum(after, "prepare", "exact", 0)
    cold_bracket = (before_cold + after_cold) / 2.0
    stage = float(candidate["telemetry"]["node_local_stage_seconds"])
    cold_including_stage = candidate_cold + stage
    cold_speedup = cold_bracket / candidate_cold
    cold_including_stage_speedup = cold_bracket / cold_including_stage
    cold_passed = all(
        (
            candidate_cold < min(before_cold, after_cold),
            cold_speedup >= 5.0,
        )
    )

    before_reuse = _event_sum(before, "prepare", "exact", 1)
    candidate_reuse = _event_sum(candidate, "prepare", "exact", 1)
    after_reuse = _event_sum(after, "prepare", "exact", 1)
    reuse_bracket = (before_reuse + after_reuse) / 2.0
    return {
        "whole_four_input_wave": {
            "baseline_before_seconds": before_seconds,
            "candidate_seconds": candidate_seconds,
            "baseline_after_seconds": after_seconds,
            "bracket_baseline_seconds": bracket,
            "speedup": speedup,
            "baseline_drift_fraction": drift,
            "passed": whole_passed,
            "thresholds": {
                "candidate_faster_than_both": True,
                "minimum_speedup": 1.02,
                "maximum_baseline_drift": 0.05,
            },
        },
        "cold_first_pair_init": {
            "baseline_before_prepare_seconds": before_cold,
            "candidate_prepare_seconds": candidate_cold,
            "candidate_one_time_node_stage_seconds": stage,
            "candidate_including_stage_seconds": cold_including_stage,
            "baseline_after_prepare_seconds": after_cold,
            "bracket_baseline_seconds": cold_bracket,
            "speedup": cold_speedup,
            "speedup_including_one_time_stage_diagnostic": (
                cold_including_stage_speedup
            ),
            "passed": cold_passed,
            "threshold": 5.0,
            "interpretation": (
                "The promotion threshold is worker cold initialization after the "
                "documented pre-worker node-stage boundary.  The one-time bundle "
                "extraction is reported separately and also charged entirely to the "
                "first pair as a conservative diagnostic; it is not hidden or "
                "amortized into the threshold."
            ),
        },
        "same_scene_second_pair_init_diagnostic": {
            "baseline_before_prepare_seconds": before_reuse,
            "candidate_prepare_seconds": candidate_reuse,
            "baseline_after_prepare_seconds": after_reuse,
            "bracket_speedup": reuse_bracket / candidate_reuse,
            "not_used_as_cold_promotion_gate": True,
        },
        "passed": whole_passed and cold_passed,
    }


def _exactness_summary(before: dict, candidate: dict, after: dict) -> dict[str, Any]:
    traces = {
        "before_candidate": _compare_nested(
            _load_trace(before["trace_path"]),
            _load_trace(candidate["trace_path"]),
            "trace.before_candidate",
        ),
        "candidate_after": _compare_nested(
            _load_trace(candidate["trace_path"]),
            _load_trace(after["trace_path"]),
            "trace.candidate_after",
        ),
        "before_after": _compare_nested(
            _load_trace(before["trace_path"]),
            _load_trace(after["trace_path"]),
            "trace.before_after",
        ),
    }
    outputs = {}
    for wave in ("exact", "performance"):
        before_root = before["waves"][wave]["output_root"]
        candidate_root = candidate["waves"][wave]["output_root"]
        after_root = after["waves"][wave]["output_root"]
        outputs[wave] = {
            "before_candidate": _compare_outputs(
                before_root, candidate_root, f"{wave}.before_candidate"
            ),
            "candidate_after": _compare_outputs(
                candidate_root, after_root, f"{wave}.candidate_after"
            ),
            "before_after": _compare_outputs(
                before_root, after_root, f"{wave}.before_after"
            ),
        }
    classification = {
        wave: {
            label: block["waves"][wave]["classification"]
            for label, block in (
                ("baseline_before", before),
                ("candidate", candidate),
                ("baseline_after", after),
            )
        }
        for wave in ("exact", "performance")
    }
    expected_classification = {
        relative: (CLASSIFICATION_ROOT / relative).is_file()
        for pair in FROZEN_PAIRS
        for relative, _ in pair
    }
    classification_passed = all(
        values["baseline_before"]
        == values["candidate"]
        == values["baseline_after"]
        == expected_classification
        for values in classification.values()
    )
    passed = (
        all(item["passed"] for item in traces.values())
        and all(
            comparison["passed"]
            for wave in outputs.values()
            for comparison in wave.values()
        )
        and classification_passed
    )
    return {
        "passed": passed,
        "all_100_admm_steps": True,
        "trace_fields_per_step": ["cp_o", "cp_h", "lam", "qpos", "qvel", "contact"],
        "traces": traces,
        "outputs": outputs,
        "classification": classification,
        "expected_frozen_classification": expected_classification,
        "classification_passed": classification_passed,
        "npy_comparison": "all recursively loaded leaves, dtype/shape/raw bytes, atol=rtol=0",
    }


def main() -> int:
    args = _arguments()
    if args.prepare_bundle:
        _require(args.artifact_root is None, "--prepare-bundle takes no artifact root")
        return _prepare_bundle()
    _require(args.artifact_root is not None, "artifact_root is required")
    _require(args.expected_job_id == EXPECTED_JOB_ID, "launcher job id is immutable")
    _require(_normal_uuid(args.expected_gpu_uuid) == _normal_uuid(EXPECTED_GPU_UUID), "UUID is immutable")
    _require(args.gpu == GPU_CHILD_INDEX, "single visible GPU must be logical cuda:0")

    execution = _assert_slurm_contract(args.expected_job_id, args.expected_gpu_uuid)
    static = _static_audit()
    output = _fresh_output(args.artifact_root)
    templates_before = _template_snapshot()
    sources_before = _production_snapshot()
    inputs_before = _input_snapshot()

    before = _spawn_block(
        "baseline_before", False, output / "a_before", args.gpu, args.expected_gpu_uuid
    )
    candidate = _spawn_block(
        "candidate", True, output / "b_candidate", args.gpu, args.expected_gpu_uuid
    )
    after = _spawn_block(
        "baseline_after", False, output / "a_after", args.gpu, args.expected_gpu_uuid
    )

    exactness = _exactness_summary(before, candidate, after)
    timing = _timing_summary(before, candidate, after)
    templates_after = _template_snapshot()
    sources_after = _production_snapshot()
    inputs_after = _input_snapshot()
    immutability = {
        "passed": (
            templates_before == templates_after
            and sources_before == sources_after
            and inputs_before == inputs_after
        ),
        "original_templates_before": templates_before,
        "original_templates_after": templates_after,
        "production_sources_before": sources_before,
        "production_sources_after": sources_after,
        "frozen_inputs_before": inputs_before,
        "frozen_inputs_after": inputs_after,
    }
    candidate_contract = {
        "passed": all(
            (
                candidate["telemetry"]["independent_env_slot_count"] == 2,
                candidate["telemetry"]["slot_models_independent"],
                candidate["telemetry"]["slot_mjdata_independent"],
                candidate["telemetry"]["slot_reuse_hits"] == 6,
                candidate["telemetry"]["projection_plan_cache_misses"] == 2,
                candidate["telemetry"]["projection_plan_cache_hits"] == 6,
            )
        ),
        "telemetry": candidate["telemetry"],
    }
    passed = exactness["passed"] and timing["passed"] and immutability["passed"] and candidate_contract["passed"]
    report = {
        "schema": "dexonomy.grasp-geometry-reuse-gpu-aba.v1",
        "passed": passed,
        "decision": (
            "eligible_for_production_design_review"
            if passed
            else "do_not_promote; inspect exactness/performance gate that failed"
        ),
        "lab_only": True,
        "production_or_template_edits": False,
        "environment": execution,
        "static_gate": static,
        "exactness": exactness,
        "timing": timing,
        "candidate_contract": candidate_contract,
        "blocks": {
            "baseline_before": before,
            "candidate": candidate,
            "baseline_after": after,
        },
        "immutability": immutability,
        "resource_contract": {
            "one_h100": True,
            "maximum_cpu": MAX_CPUS,
            "unique_real_scenes": 1,
            "unique_b2_pairs": 2,
            "unique_inputs": 4,
            "admm_steps_per_input": ADMM_STEPS,
            "correctness_wave_plus_untraced_timing_wave": True,
        },
    }
    _write_json_replace(output / "report.json", report)
    print(
        json.dumps(
            {
                "passed": passed,
                "report": str(output / "report.json"),
                "whole_speedup": timing["whole_four_input_wave"]["speedup"],
                "cold_speedup": timing["cold_first_pair_init"]["speedup"],
            },
            sort_keys=True,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
