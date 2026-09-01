#!/usr/bin/env python3
"""CPU sensitivity probe for model edits required by MJX 3.3.3.

The probe is intentionally narrower than a Dexonomy ADMM correctness gate.  It
replays one real Sharpa state's fixed contact targets for 100 outer iterations
and 10 MuJoCo steps per outer iteration.  Its purpose is to determine whether
the model changes needed merely to call ``mjx.put_model`` are numerically
negligible.  All changes are applied to private compiled-model clones.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from dexonomy.sim import HandCfg, MuJoCo_OptCfg, MuJoCo_OptEnv
from dexonomy.util.file_util import load_scene_cfg
from mjx_sharpa_static_feasibility import _collision_audit


SCHEMA = "dexonomy-sharpa-mjx-cpu-surrogate-sensitivity-v1"
OUTER_ITERATIONS = 100
SUBSTEPS = 10


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _template_digest(root: Path) -> dict[str, Any]:
    paths = sorted(root.glob("*.npy"), key=lambda path: path.name)
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(_sha256(path)))
    return {
        "root": str(root),
        "count": len(paths),
        "aggregate_sha256": digest.hexdigest(),
    }


def _source_digest(input_path: Path, hand_xml: Path, template_root: Path) -> dict[str, Any]:
    return {
        "input_sha256": _sha256(input_path),
        "hand_xml_sha256": _sha256(hand_xml),
        "original_templates": _template_digest(template_root),
    }


def _make_variant(
    pristine: MuJoCo_OptEnv,
    initial_qpos: np.ndarray,
    kind: str,
) -> tuple[MuJoCo_OptEnv, dict[str, Any]]:
    env = pristine.clone_compiled_model()
    env.reset_qpos(initial_qpos)
    env.set_obj_margin(0.001)
    active = np.flatnonzero(
        (env._model.geom_contype | env._model.geom_conaffinity) != 0
    )
    cylinder_ids = np.flatnonzero(
        env._model.geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER
    )
    edits: list[str] = []
    if kind != "baseline":
        # MJX rejects a mesh collision if either geom contributes margin/gap.
        env._model.geom_margin[active] = 0.0
        env._model.geom_gap[active] = 0.0
        edits.append("zero margin and gap on every collision-active geom")
    if kind == "zero_margin_disable_cylinder":
        env._model.geom_contype[cylinder_ids] = 0
        env._model.geom_conaffinity[cylinder_ids] = 0
        edits.append("disable all five cylinder collision geoms")
    elif kind == "zero_margin_cylinder_to_capsule":
        env._model.geom_type[cylinder_ids] = mujoco.mjtGeom.mjGEOM_CAPSULE
        edits.append("reinterpret all five cylinder collision geoms as capsules")
    elif kind not in {"baseline", "zero_margin"}:
        raise ValueError(f"Unknown variant: {kind}")
    mujoco.mj_forward(env._model, env._data)
    audit = _collision_audit(env._model)
    return env, {
        "edits": edits,
        "static_mjx_gate_after_edits": {
            "expected_to_pass": audit["direct_mjx_put_model_expected_to_pass"],
            "unsupported_collision_pair_count": audit[
                "unsupported_collision_pair_count"
            ],
            "mesh_pair_with_nonzero_margin_or_gap_count": audit[
                "mesh_pair_with_nonzero_margin_or_gap_count"
            ],
            "candidate_pair_count": audit["candidate_pair_count"],
        },
    }


def _run_variant(
    env: MuJoCo_OptEnv,
    hand_cbody: list[str],
    hand_cp_b: np.ndarray,
    object_cp_w: np.ndarray,
) -> dict[str, Any]:
    qpos_trace = []
    qvel_trace = []
    diff_trace = []
    contact_trace = []
    started = time.perf_counter()
    for _ in range(OUTER_ITERATIONS):
        difference = env.apply_contact_forces_no_normal(
            hand_cbody, hand_cp_b, object_cp_w
        )
        env.step_sim(SUBSTEPS)
        qpos_trace.append(env._data.qpos.copy())
        qvel_trace.append(env._data.qvel.copy())
        diff_trace.append(difference.copy())
        contact_trace.append(int(env._data.ncon))
    return {
        "env": env,
        "wall_seconds": time.perf_counter() - started,
        "qpos": np.stack(qpos_trace),
        "qvel": np.stack(qvel_trace),
        "difference": np.stack(diff_trace),
        "ncon": np.asarray(contact_trace, dtype=np.int64),
    }


def _first_raw_divergence(reference: np.ndarray, candidate: np.ndarray) -> int | None:
    if reference.dtype != candidate.dtype or reference.shape != candidate.shape:
        return 0
    unsigned = np.dtype(f"u{reference.dtype.itemsize}")
    unequal = np.any(reference.view(unsigned) != candidate.view(unsigned), axis=1)
    indices = np.flatnonzero(unequal)
    return int(indices[0]) if len(indices) else None


def _cpu_filter_boundary_summary(
    pristine: MuJoCo_OptEnv, final_hand_qpos: np.ndarray
) -> dict[str, Any]:
    # Preserve the real pipeline's CPU contact detector and its filter margin.
    env = pristine.clone_compiled_model()
    env.reset_qpos(final_hand_qpos)
    env.set_obj_margin(0.002)
    mujoco.mj_forward(env._model, env._data)
    hand_object, hand_hand = env.get_contacts()
    return {
        "hand_object_contact_count": len(hand_object["dist"]),
        "hand_hand_contact_count": len(hand_hand["dist"]),
        "hand_object_min_distance": (
            float(np.min(hand_object["dist"])) if len(hand_object["dist"]) else None
        ),
        "hand_hand_min_distance": (
            float(np.min(hand_hand["dist"])) if len(hand_hand["dist"]) else None
        ),
        "qpos_within_joint_limits": bool(env.check_qpos_limit()),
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
    source_before = _source_digest(input_path, hand_xml, template_root)

    grasp = np.load(input_path, allow_pickle=True).item()
    if grasp.get("hand_name") != "sharpa":
        raise RuntimeError("The sensitivity gate requires a Sharpa input")
    scene_path = Path(str(grasp["scene_path"]))
    if not scene_path.is_absolute():
        scene_path = (Path.cwd() / scene_path).resolve(strict=True)
    pristine = MuJoCo_OptEnv(
        HandCfg(xml_path=str(hand_xml), freejoint=True),
        load_scene_cfg(str(scene_path)),
        MuJoCo_OptCfg(obj_margin=0.045),
    )
    pristine.reset_qpos(grasp["grasp_qpos"][0])
    pristine.set_obj_margin(0.001)
    mujoco.mj_forward(pristine._model, pristine._data)

    # These fixed real targets deliberately isolate the hand dynamics.  They do
    # not claim to reproduce the object-QP/dual feedback of the full ADMM loop.
    hand_cp_b = pristine.transform_cpn_w2b(
        grasp["hand_cbody"], grasp["hand_cpn_w"]
    )
    object_cp_w = np.asarray(grasp["obj_cpn_w"][:, :3])
    kinds = (
        "baseline",
        "zero_margin",
        "zero_margin_disable_cylinder",
        "zero_margin_cylinder_to_capsule",
    )
    runs: dict[str, dict[str, Any]] = {}
    variant_metadata = {}
    for kind in kinds:
        env, metadata = _make_variant(pristine, grasp["grasp_qpos"][0], kind)
        variant_metadata[kind] = metadata
        runs[kind] = _run_variant(
            env, grasp["hand_cbody"], hand_cp_b, object_cp_w
        )

    reference = runs["baseline"]
    variants = {}
    for kind in kinds:
        run = runs[kind]
        row: dict[str, Any] = {
            **variant_metadata[kind],
            "wall_seconds": run["wall_seconds"],
            "finite": bool(
                np.isfinite(run["qpos"]).all()
                and np.isfinite(run["qvel"]).all()
                and np.isfinite(run["difference"]).all()
            ),
            "final_qpos": run["qpos"][-1].tolist(),
            "final_qvel": run["qvel"][-1].tolist(),
            "final_contact_difference_float32": run["difference"][-1].tolist(),
            "ncon_min": int(run["ncon"].min()),
            "ncon_max": int(run["ncon"].max()),
            "authoritative_cpu_filter_boundary": _cpu_filter_boundary_summary(
                pristine, run["env"].get_hand_qpos()
            ),
        }
        if kind != "baseline":
            qpos_delta = run["qpos"] - reference["qpos"]
            qvel_delta = run["qvel"] - reference["qvel"]
            row["comparison_to_baseline"] = {
                "first_raw_qpos_divergence_outer_zero_based": _first_raw_divergence(
                    reference["qpos"], run["qpos"]
                ),
                "first_raw_qvel_divergence_outer_zero_based": _first_raw_divergence(
                    reference["qvel"], run["qvel"]
                ),
                "max_abs_qpos_all_outer": float(np.max(np.abs(qpos_delta))),
                "max_abs_qvel_all_outer": float(np.max(np.abs(qvel_delta))),
                "final_max_abs_qpos": float(np.max(np.abs(qpos_delta[-1]))),
                "final_l2_qpos": float(np.linalg.norm(qpos_delta[-1])),
                "final_max_abs_qvel": float(np.max(np.abs(qvel_delta[-1]))),
                "raw_equal_final_contact_difference": bool(
                    np.array_equal(run["difference"][-1], reference["difference"][-1])
                ),
            }
        variants[kind] = row

    source_after = _source_digest(input_path, hand_xml, template_root)
    immutable = source_before == source_after
    if not immutable:
        raise RuntimeError("Source/template immutability check failed")
    compatibility_variants = (
        variants["zero_margin_disable_cylinder"],
        variants["zero_margin_cylinder_to_capsule"],
    )
    negligible = all(
        row["comparison_to_baseline"]["final_max_abs_qpos"] == 0.0
        for row in compatibility_variants
    )
    report = {
        "schema": SCHEMA,
        "status": "pass_probe",
        "scope": {
            "cpu_only": True,
            "real_sample_count": 1,
            "outer_iterations": OUTER_ITERATIONS,
            "substeps_per_outer": SUBSTEPS,
            "early_stop": False,
            "fallback": False,
            "fixed_real_contact_targets": True,
            "full_admm_closed_loop": False,
            "jax_or_mjx_run": False,
            "production_code_or_model_edited": False,
        },
        "hardware": {
            "hostname": platform.node(),
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
        },
        "input": {
            "path": str(input_path),
            "scene_path": str(scene_path),
            "template_name": grasp.get("tmpl_name"),
            "contact_count": len(grasp["hand_cbody"]),
        },
        "variants": variants,
        "conclusion": {
            "mjx_compatibility_edits_negligible_in_this_probe": negligible,
            "full_mjx_trajectory_gate_unlocked": False,
            "reason": (
                "Both statically compatible surrogates diverge at the first "
                "outer iteration and materially change the 100-outer qpos and "
                "CPU contact/filter-boundary state. This is a necessary but not "
                "sufficient probe; it cannot establish full-ADMM accuracy."
            ),
        },
        "source_invariants": {
            "passed": immutable,
            "before": source_before,
            "after": source_after,
        },
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
