#!/usr/bin/env python3
"""Render fixed-registration Shadow/Sharpa comparisons for the grasp set.

The registration is deliberately pose independent.  At startup, one proper
3-D similarity is fitted for each *neutral* hand from wrist, index MCP, middle
MCP and ring MCP landmarks.  Pinky MCP is held out as a diagnostic.  Those two
transforms are then reused unchanged for every requested pose.

Both hands are rendered in the resulting canonical palm frame with exactly
the same look-at, distance, field of view and ten camera directions.  This is
important: independently using ``model.stat.center`` or ``model.stat.extent``
would make two different shapes look artificially aligned.  Current contact
points/normals are shown by default and can be disabled with ``--no-contacts``.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

# Rendering is the only job of this script; EGL also makes it usable over SSH.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ruamel.yaml import YAML


HERE = Path(__file__).resolve().parent
HAND_ROOT = HERE.parents[1]

LANDMARK_NAMES = {
    "shadow": (
        "rh_palm",
        "rh_ffknuckle",
        "rh_mfknuckle",
        "rh_rfknuckle",
        "rh_lfknuckle",
    ),
    "sharpa": (
        "right_hand_C_MC",
        "right_index_MCP_VL",
        "right_middle_MCP_VL",
        "right_ring_MCP_VL",
        "right_pinky_MCP_VL",
    ),
}
LANDMARK_LABELS = ("wrist", "index MCP", "middle MCP", "ring MCP", "pinky MCP")
LANDMARK_COLORS = (
    (1.00, 1.00, 1.00, 1.0),
    (1.00, 0.12, 0.06, 1.0),
    (1.00, 0.55, 0.00, 1.0),
    (0.00, 0.82, 1.00, 1.0),
    (0.72, 0.20, 1.00, 1.0),
)
CONTACT_COLORS = {
    "index": (1.00, 0.10, 0.04, 1.0),
    "middle": (1.00, 0.52, 0.00, 1.0),
    "ring": (0.00, 0.80, 0.96, 1.0),
    "pinky": (0.72, 0.18, 1.00, 1.0),
    "thumb": (1.00, 0.00, 0.66, 1.0),
    "palm": (1.00, 0.92, 0.05, 1.0),
    "other": (0.20, 1.00, 0.25, 1.0),
}

# Canonical coordinates: +X palmar, +Y radial, +Z distal.  All values below
# are shared by both models and every pose; none depends on model.stat.*.
VIEWS = (
    ("dorsal", 0.0, -14.0),
    ("dorso-radial", 315.0, -14.0),
    ("radial", 270.0, -14.0),
    ("palmo-radial", 225.0, -14.0),
    ("palmar", 180.0, -14.0),
    ("palmo-ulnar", 135.0, -14.0),
    ("ulnar", 90.0, -14.0),
    ("dorso-ulnar", 45.0, -14.0),
    ("distal", 90.0, -78.0),
    ("proximal", 90.0, 68.0),
)
CAMERA_LOOKAT = np.array([0.0, 0.0, 0.108], dtype=float)
CAMERA_DISTANCE = 0.370
CAMERA_FOVY = 42.0
# MuJoCo derives near/far clipping planes from stat.extent.  Pinning this too
# prevents a less obvious model-dependent camera difference.
CAMERA_SCENE_EXTENT = 0.300
TILE = 300


@dataclass(frozen=True)
class Similarity:
    """A proper similarity ``target = scale * R * source + translation``."""

    scale: float
    rotation: np.ndarray
    translation: np.ndarray

    def points(self, xyz: np.ndarray) -> np.ndarray:
        values = np.asarray(xyz, dtype=float)
        return self.scale * (values @ self.rotation.T) + self.translation

    def vectors(self, xyz: np.ndarray) -> np.ndarray:
        values = np.asarray(xyz, dtype=float)
        return values @ self.rotation.T


def pose_number(path: Path) -> int:
    return int(path.stem.split("_", 1)[0])


def load_yaml(path: Path) -> Any:
    yaml = YAML(typ="safe")
    with path.open("r", encoding="utf-8") as stream:
        return yaml.load(stream)


def extract_landmarks(
    model: mujoco.MjModel, data: mujoco.MjData, hand: str
) -> np.ndarray:
    points = []
    for name in LANDMARK_NAMES[hand]:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            raise KeyError(f"{hand}: landmark body {name!r} does not exist")
        points.append(data.xpos[body_id].copy())
    return np.asarray(points, dtype=float)


def anatomical_normalized(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Return landmarks in a unit, right-handed canonical palm frame."""
    wrist = points[0]
    # Pinky is excluded here as well as from the fit: its metacarpal is
    # articulated, so allowing it to steer the frame would hide real motion.
    fit_mcps = points[1:4]
    distal = fit_mcps.mean(axis=0) - wrist
    distal /= np.linalg.norm(distal)
    radial = points[1] - points[3]
    radial -= distal * float(radial @ distal)
    radial /= np.linalg.norm(radial)
    palmar = np.cross(radial, distal)
    palmar /= np.linalg.norm(palmar)
    source_basis = np.column_stack((radial, distal, palmar))
    local_rdp = (points - wrist) @ source_basis
    local_prd = local_rdp[:, [2, 0, 1]]
    palm_length = float(np.mean(np.linalg.norm(fit_mcps - wrist, axis=1)))
    return local_prd / palm_length, palm_length


def umeyama(source: np.ndarray, target: np.ndarray) -> Similarity:
    """Least-squares 3-D similarity with reflection explicitly forbidden."""
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    xs = source - source_mean
    yt = target - target_mean
    covariance = yt.T @ xs / source.shape[0]
    u, singular, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0.0:
        correction[-1, -1] = -1.0
    rotation = u @ correction @ vt
    variance = float(np.mean(np.sum(xs * xs, axis=1)))
    if variance <= 0.0:
        raise ValueError("degenerate registration landmarks")
    scale = float(np.sum(singular * np.diag(correction)) / variance)
    translation = target_mean - scale * (rotation @ source_mean)
    if np.linalg.det(rotation) < 0.999999:
        raise RuntimeError("registration produced a reflection")
    return Similarity(scale, rotation, translation)


def make_fixed_registration() -> tuple[
    np.ndarray, dict[str, Similarity], dict[str, Any]
]:
    """Fit exactly one neutral transform per hand, before processing poses."""
    neutral_points: dict[str, np.ndarray] = {}
    normalized = []
    palm_lengths = []
    for hand in ("shadow", "sharpa"):
        xml_path = HAND_ROOT / hand / "right.xml"
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        data = mujoco.MjData(model)
        data.qpos[:] = model.qpos0
        mujoco.mj_forward(model, data)
        points = extract_landmarks(model, data, hand)
        local, length = anatomical_normalized(points)
        neutral_points[hand] = points
        normalized.append(local)
        palm_lengths.append(length)

    target_length = float(np.mean(palm_lengths))
    target = np.mean(np.asarray(normalized), axis=0) * target_length
    target[0] = 0.0
    # Fit only wrist + index/middle/ring MCP.  Index 4 (pinky MCP) is held out.
    transforms = {
        hand: umeyama(neutral_points[hand][:4], target[:4])
        for hand in ("shadow", "sharpa")
    }
    registered = {
        hand: transforms[hand].points(neutral_points[hand])
        for hand in ("shadow", "sharpa")
    }
    fit_delta = registered["shadow"][:4] - registered["sharpa"][:4]
    fit_rms = float(np.sqrt(np.mean(np.sum(fit_delta * fit_delta, axis=1))))
    pinky_error = float(np.linalg.norm(registered["shadow"][4] - registered["sharpa"][4]))
    metadata = {
        "method": (
            "one fixed proper Umeyama similarity per neutral hand; fit on "
            "wrist + index/middle/ring MCP; pinky MCP held out"
        ),
        "per_pose_refit": False,
        "fit_landmarks": list(LANDMARK_LABELS[:4]),
        "held_out_landmark": LANDMARK_LABELS[4],
        "axis_definition": {
            "+X": "palmar",
            "+Y": "radial (ring toward index)",
            "+Z": "distal",
        },
        "canonical_landmarks_m": target.tolist(),
        "neutral_fit_anchor_pair_rms_mm": 1000.0 * fit_rms,
        "neutral_held_out_pinky_pair_error_mm": 1000.0 * pinky_error,
        "transforms": {
            hand: {
                "scale": transform.scale,
                "rotation": transform.rotation.tolist(),
                "rotation_determinant": float(np.linalg.det(transform.rotation)),
                "translation_m": transform.translation.tolist(),
            }
            for hand, transform in transforms.items()
        },
    }
    return target, transforms, metadata


def scale_model_lengths(model: mujoco.MjModel, scale: float) -> None:
    """Uniformly scale kinematic and visual length-valued model arrays."""
    for name in (
        "body_pos",
        "body_ipos",
        "geom_pos",
        "site_pos",
        "jnt_pos",
        "cam_pos",
    ):
        array = getattr(model, name, None)
        if array is not None and array.size:
            array[...] *= scale
    for name in ("geom_size", "site_size", "mesh_vert", "geom_rbound"):
        array = getattr(model, name, None)
        if array is not None and array.size:
            array[...] *= scale


def mat_to_quat(rotation: np.ndarray) -> np.ndarray:
    quat = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(quat, np.asarray(rotation, dtype=float).ravel())
    return quat


def root_body_id(model: mujoco.MjModel) -> int:
    roots = np.flatnonzero((model.body_parentid == 0) & (np.arange(model.nbody) != 0))
    if roots.size != 1:
        raise ValueError(f"expected one non-world root body, found {roots.tolist()}")
    return int(roots[0])


def canonical_pose(
    hand: str, pose_path: Path, transform: Similarity
) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, Any]]:
    """Load one pose and place its whole model in the fixed canonical frame."""
    xml_path = HAND_ROOT / hand / "right.xml"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    scale_model_lengths(model, transform.scale)

    root_id = root_body_id(model)
    model.body_pos[root_id] = (
        transform.rotation @ model.body_pos[root_id] + transform.translation
    )
    rotation_quat = mat_to_quat(transform.rotation)
    root_quat = model.body_quat[root_id].copy()
    composed = np.empty(4, dtype=float)
    mujoco.mju_mulQuat(composed, rotation_quat, root_quat)
    model.body_quat[root_id] = composed
    # stat.center is not used for look-at, and a shared extent gives both
    # renderers identical near/far clipping planes as well as identical poses.
    model.stat.center[:] = CAMERA_LOOKAT
    model.stat.extent = CAMERA_SCENE_EXTENT

    annotation = load_yaml(pose_path)
    if not isinstance(annotation, dict) or "qpos" not in annotation:
        raise ValueError(f"{pose_path} must contain a qpos list")
    qpos = np.asarray(annotation["qpos"], dtype=float)
    if qpos.shape != (model.nq,):
        raise ValueError(
            f"{pose_path}: qpos shape {qpos.shape}, expected {(model.nq,)}"
        )
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)

    # Uniform colors make geometry differences easier to read.  Removing the
    # material assignment ensures geom_rgba is actually used by MuJoCo.
    visual = model.geom_group == 2
    model.geom_matid[visual] = -1
    if hand == "shadow":
        model.geom_rgba[visual] = np.array([0.43, 0.46, 0.50, 1.0])
    else:
        model.geom_rgba[visual] = np.array([0.61, 0.63, 0.68, 1.0])
    model.vis.global_.fovy = CAMERA_FOVY
    return model, data, annotation


def expand_keypoints(raw: dict[str, Any]) -> dict[str, list[list[float]]]:
    resolved: dict[str, list[list[float]]] = {}

    def get(name: str, trail: tuple[str, ...] = ()) -> list[list[float]]:
        if name in resolved:
            return resolved[name]
        if name in trail:
            raise ValueError(f"cyclic keypoint alias: {' -> '.join(trail + (name,))}")
        if name not in raw:
            raise KeyError(f"keypoint body {name!r} is not defined")
        value = raw[name]
        if isinstance(value, str):
            value = get(value, trail + (name,))
        resolved[name] = value
        return value

    for key in raw:
        get(key)
    return resolved


def is_direct_contact(value: Any) -> bool:
    # A six-element list of keypoint indices is legal, so retain Dexonomy's
    # convention that a direct 6-D contact contains at least one float.
    return (
        isinstance(value, list)
        and len(value) == 6
        and all(isinstance(item, Real) and not isinstance(item, bool) for item in value)
        and any(isinstance(item, float) for item in value)
    )


def expand_contact_value(value: Any) -> list[tuple[str, Any]]:
    if is_direct_contact(value):
        return [("direct", value)]
    if isinstance(value, int) and not isinstance(value, bool):
        return [("keypoint", value)]
    if isinstance(value, list):
        expanded = []
        for item in value:
            if is_direct_contact(item):
                expanded.append(("direct", item))
            elif isinstance(item, int) and not isinstance(item, bool):
                expanded.append(("keypoint", item))
            else:
                raise TypeError(f"unsupported contact item: {item!r}")
        return expanded
    raise TypeError(f"unsupported contact value: {value!r}")


def contact_family(body: str) -> str:
    name = body.lower()
    if "thumb" in name or "_th" in name:
        return "thumb"
    if "index" in name or "_ff" in name:
        return "index"
    if "middle" in name or "_mf" in name:
        return "middle"
    if "ring" in name or "_rf" in name:
        return "ring"
    if "pinky" in name or "_lf" in name:
        return "pinky"
    if "palm" in name or "hand_c_mc" in name:
        return "palm"
    return "other"


def canonical_contacts(
    hand: str,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    annotation: dict[str, Any],
    transform: Similarity,
    keypoints: dict[str, list[list[float]]],
) -> list[dict[str, Any]]:
    """Evaluate current annotations in canonical coordinates.

    Indexed contacts are body-frame values, so their point is scaled with the
    hand and then transformed by the already-registered body.  Direct 6-D
    contacts are hand/world-frame annotations and receive the fixed similarity
    explicitly.
    """
    contacts = []
    for body, raw_value in (annotation.get("contact") or {}).items():
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
        if body_id < 0:
            raise KeyError(f"{hand}: annotation references unknown body {body!r}")
        rotation = data.xmat[body_id].reshape(3, 3)
        translation = data.xpos[body_id]
        for source, payload in expand_contact_value(raw_value):
            if source == "direct":
                original = np.asarray(payload, dtype=float)
                point = transform.points(original[None, :3])[0]
                normal = transform.vectors(original[None, 3:])[0]
            else:
                index = int(payload)
                try:
                    local = np.asarray(keypoints[body][index], dtype=float)
                except (KeyError, IndexError) as exc:
                    raise IndexError(
                        f"{hand}: no keypoint {body}[{index}]"
                    ) from exc
                point = rotation @ (transform.scale * local[:3]) + translation
                normal = rotation @ local[3:]
            norm = float(np.linalg.norm(normal))
            if norm < 1e-12:
                raise ValueError(f"{hand}: zero contact normal on {body}")
            normal /= norm
            contacts.append(
                {
                    "body": body,
                    "family": contact_family(body),
                    "world": np.concatenate((point, normal)),
                }
            )
    return contacts


def add_sphere(
    renderer: mujoco.Renderer,
    point: np.ndarray,
    radius: float,
    rgba: tuple[float, float, float, float],
) -> None:
    if renderer.scene.ngeom >= renderer.scene.maxgeom:
        raise RuntimeError("MuJoCo visualization scene is out of geom slots")
    geom = renderer.scene.geoms[renderer.scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, radius, radius], dtype=float),
        np.asarray(point, dtype=float),
        np.eye(3).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    geom.rgba[:] = rgba
    renderer.scene.ngeom += 1


def add_arrow(
    renderer: mujoco.Renderer,
    start: np.ndarray,
    end: np.ndarray,
    rgba: tuple[float, float, float, float],
) -> None:
    if renderer.scene.ngeom >= renderer.scene.maxgeom:
        raise RuntimeError("MuJoCo visualization scene is out of geom slots")
    geom = renderer.scene.geoms[renderer.scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_ARROW,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(
        geom,
        mujoco.mjtGeom.mjGEOM_ARROW,
        0.0018,
        np.asarray(start, dtype=float),
        np.asarray(end, dtype=float),
    )
    geom.rgba[:] = rgba
    renderer.scene.ngeom += 1


def render_tile(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    contacts: list[dict[str, Any]],
    landmarks: np.ndarray,
    azimuth: float,
    elevation: float,
    show_contacts: bool,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    renderer = mujoco.Renderer(model, height=TILE, width=TILE)
    option = mujoco.MjvOption()
    mujoco.mjv_defaultOption(option)
    option.geomgroup[:] = 0
    option.geomgroup[2] = 1

    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.lookat[:] = CAMERA_LOOKAT
    camera.distance = CAMERA_DISTANCE
    camera.azimuth = azimuth
    camera.elevation = elevation
    renderer.update_scene(data, camera=camera, scene_option=option)

    if show_contacts:
        for contact in contacts:
            point = np.asarray(contact["world"][:3], dtype=float)
            normal = np.asarray(contact["world"][3:], dtype=float)
            color = CONTACT_COLORS.get(contact["family"], CONTACT_COLORS["other"])
            add_sphere(renderer, point, 0.0025, color)
            add_arrow(renderer, point, point + 0.020 * normal, color)
    for point, color in zip(landmarks, LANDMARK_COLORS):
        add_sphere(renderer, point, 0.0031, color)

    left = renderer.scene.camera[0]
    right = renderer.scene.camera[1]
    camera_record = {
        "pos": 0.5 * (left.pos.copy() + right.pos.copy()),
        "forward": 0.5 * (left.forward.copy() + right.forward.copy()),
        "up": 0.5 * (left.up.copy() + right.up.copy()),
    }
    image = renderer.render().copy()
    renderer.close()
    return image, camera_record


def binary_edge(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    eroded = np.ones_like(mask, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            eroded &= padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    return mask & ~eroded


def make_overlay(shadow_rgb: np.ndarray, sharpa_rgb: np.ndarray) -> Image.Image:
    """Half-transparent cyan/magenta overlay with crisp silhouette edges."""
    shadow_mask = shadow_rgb.max(axis=2) > 5
    sharpa_mask = sharpa_rgb.max(axis=2) > 5
    shadow_color = np.array([0.0, 255.0, 255.0], dtype=np.float32)
    sharpa_color = np.array([255.0, 0.0, 255.0], dtype=np.float32)
    canvas = np.zeros_like(shadow_rgb, dtype=np.float32)
    alpha = 0.58
    canvas[shadow_mask] = alpha * shadow_color
    canvas[sharpa_mask] = (
        (1.0 - alpha) * canvas[sharpa_mask] + alpha * sharpa_color
    )
    canvas[binary_edge(shadow_mask)] = shadow_color
    canvas[binary_edge(sharpa_mask)] = sharpa_color
    return Image.fromarray(np.clip(canvas, 0.0, 255.0).astype(np.uint8))


def label_tile(image: Image.Image, text: str) -> Image.Image:
    result = image.copy()
    draw = ImageDraw.Draw(result)
    draw.rectangle((0, 0, TILE - 1, 25), fill=(8, 8, 8))
    draw.text((7, 7), text, fill=(250, 250, 250), font=ImageFont.load_default())
    return result


def render_comparison(
    pose_path: Path,
    transforms: dict[str, Similarity],
    keypoints_by_hand: dict[str, dict[str, list[list[float]]]],
    output_path: Path,
    show_contacts: bool,
) -> dict[str, Any]:
    models: dict[str, mujoco.MjModel] = {}
    data: dict[str, mujoco.MjData] = {}
    landmarks: dict[str, np.ndarray] = {}
    contacts: dict[str, list[dict[str, Any]]] = {}

    for hand in ("shadow", "sharpa"):
        annotation_path = HAND_ROOT / hand / "raw_anno" / pose_path.name
        if not annotation_path.is_file():
            raise FileNotFoundError(f"missing {hand} annotation: {annotation_path}")
        models[hand], data[hand], annotation = canonical_pose(
            hand, annotation_path, transforms[hand]
        )
        landmarks[hand] = extract_landmarks(models[hand], data[hand], hand)
        contacts[hand] = canonical_contacts(
            hand,
            models[hand],
            data[hand],
            annotation,
            transforms[hand],
            keypoints_by_hand[hand],
        )

    landmark_delta = landmarks["shadow"] - landmarks["sharpa"]
    fit_delta = landmark_delta[:4]
    fit_rms_mm = 1000.0 * float(
        np.sqrt(np.mean(np.sum(fit_delta * fit_delta, axis=1)))
    )
    pinky_error_mm = 1000.0 * float(np.linalg.norm(landmark_delta[4]))

    header = 92
    canvas = Image.new("RGB", (6 * TILE, header + 5 * TILE), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (10, 8),
        f"{pose_path.stem} | fixed neutral registration: wrist + index/middle/ring MCP; pinky held out",
        fill="black",
    )
    draw.text(
        (10, 27),
        f"identical camera: lookat={CAMERA_LOOKAT.tolist()}, distance={CAMERA_DISTANCE:.3f} m, fovy={CAMERA_FOVY:.1f} deg",
        fill="black",
    )
    draw.text(
        (10, 46),
        f"pose landmarks: fit-anchor RMS={fit_rms_mm:.3f} mm; held-out pinky={pinky_error_mm:.3f} mm",
        fill="black",
    )
    draw.text(
        (10, 65),
        "overlay: cyan=Shadow, magenta=Sharpa; dots=wrist/MCP; arrows=current contact outward normals",
        fill="black",
    )

    maximum_camera_delta = 0.0
    for view_index, (view_name, azimuth, elevation) in enumerate(VIEWS):
        images: dict[str, np.ndarray] = {}
        cameras: dict[str, dict[str, np.ndarray]] = {}
        for hand in ("shadow", "sharpa"):
            images[hand], cameras[hand] = render_tile(
                models[hand],
                data[hand],
                contacts[hand],
                landmarks[hand],
                azimuth,
                elevation,
                show_contacts,
            )
        view_camera_delta = max(
            float(np.linalg.norm(cameras["shadow"][key] - cameras["sharpa"][key]))
            for key in ("pos", "forward", "up")
        )
        maximum_camera_delta = max(maximum_camera_delta, view_camera_delta)
        if view_camera_delta > 1e-6:
            raise RuntimeError(
                f"{pose_path.stem} {view_name}: camera mismatch {view_camera_delta}"
            )

        shadow_tile = label_tile(
            Image.fromarray(images["shadow"]), f"Shadow | {view_name}"
        )
        sharpa_tile = label_tile(
            Image.fromarray(images["sharpa"]), f"Sharpa | {view_name}"
        )
        overlay_tile = label_tile(
            make_overlay(images["shadow"], images["sharpa"]),
            f"alpha overlay | {view_name}",
        )
        row = view_index // 2
        group = view_index % 2
        x0 = 3 * group * TILE
        y0 = header + row * TILE
        canvas.paste(shadow_tile, (x0, y0))
        canvas.paste(sharpa_tile, (x0 + TILE, y0))
        canvas.paste(overlay_tile, (x0 + 2 * TILE, y0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return {
        "pose": pose_number(pose_path),
        "template": pose_path.stem,
        "image": str(output_path.resolve()),
        "fit_anchor_pair_rms_mm": fit_rms_mm,
        "held_out_pinky_pair_error_mm": pinky_error_mm,
        "contacts": {hand: len(values) for hand, values in contacts.items()},
        "maximum_camera_identity_delta": maximum_camera_delta,
    }


def make_overview_pages(images: list[Path], directory: Path) -> None:
    """Write ordinary JPEG pages that are quick to open in IDEs."""
    directory.mkdir(parents=True, exist_ok=True)
    page_size = (1600, 1800)
    cell = (800, 900)
    for page_number, offset in enumerate(range(0, len(images), 4), 1):
        page = Image.new("RGB", page_size, "white")
        for index, path in enumerate(images[offset : offset + 4]):
            with Image.open(path) as source:
                image = source.convert("RGB")
                image.thumbnail((cell[0] - 8, cell[1] - 8), Image.Resampling.LANCZOS)
            x0 = (index % 2) * cell[0]
            y0 = (index // 2) * cell[1]
            x = x0 + (cell[0] - image.width) // 2
            y = y0 + (cell[1] - image.height) // 2
            page.paste(image, (x, y))
        page.save(directory / f"page_{page_number:02d}.jpg", quality=93)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render ten-view Shadow/Sharpa sheets with one fixed neutral-palm "
            "registration and identical cameras."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=HERE / "comparisons",
        help="output directory (default: %(default)s)",
    )
    parser.add_argument(
        "--poses",
        nargs="*",
        type=int,
        help="optional pose numbers, e.g. --poses 1 21 33 (default: all)",
    )
    parser.add_argument(
        "--no-contacts",
        action="store_true",
        help="hide current contact points and normal arrows",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    target_files = sorted(HERE.glob("[0-9]*.yaml"), key=pose_number)
    if not target_files:
        raise FileNotFoundError(f"no numbered Sharpa YAML files found in {HERE}")
    if args.poses:
        by_number = {pose_number(path): path for path in target_files}
        missing = sorted(set(args.poses) - set(by_number))
        if missing:
            raise ValueError(f"unknown pose numbers: {missing}")
        target_files = [by_number[number] for number in args.poses]

    _, transforms, registration = make_fixed_registration()
    keypoints_by_hand = {
        hand: expand_keypoints(load_yaml(HAND_ROOT / hand / "keypoint.yaml") or {})
        for hand in ("shadow", "sharpa")
    }
    records = []
    images = []
    for index, target_path in enumerate(target_files, 1):
        output_path = output_dir / f"{target_path.stem}.png"
        record = render_comparison(
            target_path,
            transforms,
            keypoints_by_hand,
            output_path,
            show_contacts=not args.no_contacts,
        )
        records.append(record)
        images.append(output_path)
        print(
            f"[{index:02d}/{len(target_files):02d}] {target_path.stem}: "
            f"fit RMS={record['fit_anchor_pair_rms_mm']:.3f} mm, "
            f"pinky held-out={record['held_out_pinky_pair_error_mm']:.3f} mm -> "
            f"{output_path}",
            flush=True,
        )

    make_overview_pages(images, output_dir / "overview_pages")
    metadata = {
        "registration": registration,
        "camera": {
            "lookat_m": CAMERA_LOOKAT.tolist(),
            "distance_m": CAMERA_DISTANCE,
            "fovy_degrees": CAMERA_FOVY,
            "same_for_both_hands_and_all_poses": True,
            "views": [
                {"name": name, "azimuth": azimuth, "elevation": elevation}
                for name, azimuth, elevation in VIEWS
            ],
        },
        "contacts_shown": not args.no_contacts,
        "pose_count": len(records),
        "poses": records,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "registration_metrics.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(output_dir),
                "poses": len(records),
                "fixed_registration": True,
                "contacts_shown": not args.no_contacts,
            }
        )
    )


if __name__ == "__main__":
    main()
