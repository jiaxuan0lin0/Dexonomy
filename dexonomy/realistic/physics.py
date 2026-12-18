"""Our training physics (the Newton FR3 + Sharpa hi-fi scene) as Dexonomy's realistic mode uses it.

Every value is read from ``assets/hand/sharpa_hifi/training_physics/``, exported from the training's own config
modules by ``export_training_physics.py`` (functional_grasping ``logs/analysis/dexonomy_realistic_20261218``); each
json records its source tree, branch and commit:

* ``config.json`` (training task tree): ``PairFrictionCfg`` class mu and pair table (hand class averaged with the
  object's 0.5: pad 0.65, skin 0.55, metal 0.30), coverage settings; ``ContactMaterialCfg`` pad ke / kd, rigid solref
  / solimp; ``mjwarp_solver_kwargs`` (elliptic cone, impratio 10, noslip 0) and the physics step.
* ``torsion.json`` (pad-torsion tree + its fit): pad-only torsion, ``r_t = clamp(g_f delta^e, r_min, r_max)`` with
  delta the finger's pad patch depth (patch force / pad ke); no torsion on skin, metal, palm.
* ``geometry.json`` / ``geometry.npz`` (judge tree, a Newton model of the hand): every collider's class (official MJCF
  friction: > 0.7 pad, > 0.35 skin, else metal), the DP shells' finger and coverage maps (a DP-shell contact point
  under the pad counts as pad, ``pair_friction._surface_class``), the hand PD gains (MIT kp / kd) and the actuators'
  effort clamp E_j (``hand_effort_bound``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "assets/hand/sharpa_hifi/training_physics"
CONFIG = json.loads((DATA / "config.json").read_text())
TORSION = json.loads((DATA / "torsion.json").read_text())
GEOMETRY = json.loads((DATA / "geometry.json").read_text())
_ARRAYS = np.load(DATA / "geometry.npz")

JOINT_NAMES = tuple(GEOMETRY["joint_names"])
EFFORT_BOUND_NM = np.asarray(GEOMETRY["effort_bound"], np.float64)
KP_NM_PER_RAD = np.asarray(GEOMETRY["kp"], np.float64)
KD_NMS_PER_RAD = np.asarray(GEOMETRY["kd"], np.float64)

CLASS_NAMES = tuple(CONFIG["class_names"])
PAD, SKIN, METAL = (CLASS_NAMES.index(n) for n in ("PAD", "SKIN", "METAL"))
OBJECT = CLASS_NAMES.index("OBJECT")
PAIR_MU = np.asarray(CONFIG["pair_mu"], np.float64)[:, OBJECT]  # hand class -> pair mu against the object
PAD_KE = float(CONFIG["pad_ke"])
PAD_KD = float(CONFIG["pad_kd"])
PHYSICS_DT = float(CONFIG["physics_dt"])
RIGID_SOLIMP = tuple(CONFIG["rigid_solimp"])
RIGID_SOLREF = tuple(CONFIG["rigid_solref"])
SOLVER = CONFIG["solver"]
RIGID_KE = 9.0e4
"""Linearised stiffness of a rigid (MuJoCo time-constant) contact for the load-sharing model only [N/m]: solimp B with
tau = 2 dt gives K = k d^2 / ((1 - d) A), 2e4-2.4e5 N/m for d 0.99-0.999 and the hand-object inverse weight; the
joint springs dominate the compliance either way."""

FINGERS = tuple(GEOMETRY["fingers"])
TORSION_GAIN = np.asarray(TORSION["gain"], np.float64)
TORSION_EXPONENT = float(TORSION["exponent"])
TORSION_MIN = float(TORSION["r_min"])
TORSION_MAX = float(TORSION["r_max"])

GRAVITY = 9.81
DIRECTIONS = np.array([[1.0, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])

_SHAPES = {s["label"].split("/")[-1]: s for s in GEOMETRY["shapes"]}
COVER_FRAME = _ARRAYS["cover_frame"].astype(np.float64)
COVER_ORIGIN = _ARRAYS["cover_origin"].astype(np.float64)
COVER_LOWER = _ARRAYS["cover_lower"].astype(np.float64)
COVER_CELL = _ARRAYS["cover_cell"].astype(np.float64)
COVER_FLOOR = _ARRAYS["cover_floor"].astype(np.float64)


def shape_of_geom(geom_name: str) -> dict:
    """The Newton collider of a MuJoCo hand geom (same official hull name)."""
    key = next((k for k in _SHAPES if geom_name.endswith(k)), None)
    if key is None:
        raise KeyError(f"no Newton collider for geom {geom_name}")
    return _SHAPES[key]


def shape_vertices(geom_name: str) -> np.ndarray:
    """Hull vertices of the Newton collider in its body frame [m]."""
    return _ARRAYS[f"shape_{shape_of_geom(geom_name)['shape']}"]


def surface_class(shape_class: int, cover_finger: int, point_body: np.ndarray) -> int:
    """``pair_friction._surface_class``: a DP-shell point under the pad (coverage map, DP body frame) is pad."""
    if cover_finger < 0:
        return shape_class
    frame = COVER_FRAME[cover_finger]
    w = point_body - COVER_ORIGIN[cover_finger]
    u, v, h = frame @ w
    lower, cell = COVER_LOWER[cover_finger], COVER_CELL[cover_finger]
    i, j = int(np.floor((u - lower[0]) / cell)), int(np.floor((v - lower[1]) / cell))
    res = COVER_FLOOR.shape[1]
    if 0 <= i < res and 0 <= j < res and h >= COVER_FLOOR[cover_finger, i, j]:
        return PAD
    return shape_class


def torsion_radius(finger: np.ndarray, patch_force: np.ndarray) -> np.ndarray:
    """Pad torsion lever [m] at the finger's pad patch normal force [N] (depth = force / pad ke)."""
    depth = np.maximum(np.asarray(patch_force, np.float64), 0.0) / PAD_KE
    return np.clip(TORSION_GAIN[finger] * depth**TORSION_EXPONENT, TORSION_MIN, TORSION_MAX)


def finger_of_link(link: str) -> int:
    """Finger index (FINGERS) of a hand link name, -1 for the palm."""
    return next((f for f, name in enumerate(FINGERS) if f"_{name}_" in link), -1)
