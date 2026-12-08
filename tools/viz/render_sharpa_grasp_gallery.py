#!/usr/bin/env python3
"""Render a deterministic headless gallery from successful Sharpa grasps."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Sequence

# This must be selected before importing mujoco through dexonomy.sim.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dexonomy.sim import HandCfg, MuJoCo_OptCfg, MuJoCo_VisEnv
from dexonomy.util.file_util import load_scene_cfg


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HAND_XML = REPO_ROOT / "assets/hand/sharpa/right.xml"
VIEW_WIDTH = 480
VIEW_HEIGHT = 360
CAPTION_HEIGHT = 64
INDIVIDUAL_WIDTH = 2 * VIEW_WIDTH
INDIVIDUAL_HEIGHT = VIEW_HEIGHT + CAPTION_HEIGHT
CONTACT_RGBA = (1.0, 0.22, 0.08, 1.0)
NORMAL_RGBA = (0.05, 0.95, 1.0, 1.0)
HAND_RGBA = (0.34, 0.63, 0.96, 1.0)
OBJECT_RGBA = (0.98, 0.62, 0.18, 1.0)
PLANE_RGBA = (0.32, 0.35, 0.40, 1.0)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select successful Sharpa grasp outputs deterministically and render "
            "two-view PNGs plus a labeled montage with MuJoCo EGL."
        )
    )
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--hand-xml", type=Path, default=DEFAULT_HAND_XML)
    args = parser.parse_args(argv)
    if args.count <= 0:
        parser.error("--count must be positive")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def template_sort_key(path: Path) -> tuple[int, str]:
    match = re.match(r"^(\d+)_", path.name)
    return (int(match.group(1)) if match else 10**9, path.name)


def evenly_spaced_indices(total: int, count: int) -> list[int]:
    if count > total:
        raise ValueError(f"requested {count} distinct templates but only {total} exist")
    if count == 1:
        return [0]
    indices = [round(i * (total - 1) / (count - 1)) for i in range(count)]
    if len(set(indices)) != count:
        raise RuntimeError("uniform template selection unexpectedly produced duplicates")
    return indices


def stable_candidate_key(path: Path, input_root: Path, seed: int) -> str:
    relative = path.relative_to(input_root).as_posix()
    return hashlib.sha256(f"{seed}:{relative}".encode("utf-8")).hexdigest()


def select_records(input_root: Path, count: int, seed: int) -> list[Path]:
    template_dirs = sorted(
        (path for path in input_root.iterdir() if path.is_dir()),
        key=template_sort_key,
    )
    selected_dirs = [
        template_dirs[index]
        for index in evenly_spaced_indices(len(template_dirs), count)
    ]
    selected: list[Path] = []
    used_scenes: set[str] = set()
    for template_dir in selected_dirs:
        candidates = sorted(
            template_dir.rglob("*_grasp.npy"),
            key=lambda path: stable_candidate_key(path, input_root, seed),
        )
        if not candidates:
            raise RuntimeError(f"no successful grasp outputs below {template_dir}")
        choice = None
        for candidate in candidates:
            relative_parts = candidate.relative_to(input_root).parts
            scene_key = "/".join(relative_parts[1:4])
            if scene_key not in used_scenes:
                choice = candidate
                used_scenes.add(scene_key)
                break
        if choice is None:
            choice = candidates[0]
        selected.append(choice)
    return selected


def add_sphere(
    renderer: mujoco.Renderer,
    point: np.ndarray,
    radius: float,
    rgba: tuple[float, float, float, float],
) -> None:
    if renderer.scene.ngeom >= renderer.scene.maxgeom:
        raise RuntimeError("MuJoCo render scene has no free geometry slots")
    geom = renderer.scene.geoms[renderer.scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.full(3, radius, dtype=float),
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
    width: float,
    rgba: tuple[float, float, float, float],
) -> None:
    if renderer.scene.ngeom >= renderer.scene.maxgeom:
        raise RuntimeError("MuJoCo render scene has no free geometry slots")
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
        width,
        np.asarray(start, dtype=float),
        np.asarray(end, dtype=float),
    )
    geom.rgba[:] = rgba
    renderer.scene.ngeom += 1


def visual_bounds(
    env: MuJoCo_VisEnv, qpos: np.ndarray
) -> tuple[np.ndarray, float]:
    xmat, xpos = env.forward_kinematics(qpos)
    minima: list[np.ndarray] = []
    maxima: list[np.ndarray] = []
    prefixes = (env._cfg.hand_prefix, env._cfg.obj_prefix)
    for body_name, mesh in env._body_mesh_dict.items():
        if not body_name.startswith(prefixes):
            continue
        body_id = env._body_id_dict[body_name]
        vertices = mesh.vertices @ xmat[body_id].T + xpos[body_id]
        if len(vertices):
            minima.append(vertices.min(axis=0))
            maxima.append(vertices.max(axis=0))
    if not minima:
        raise RuntimeError("no hand/object visual mesh was available for framing")
    lower = np.min(np.stack(minima), axis=0)
    upper = np.max(np.stack(maxima), axis=0)
    center = 0.5 * (lower + upper)
    extent = float(np.max(upper - lower))
    if not np.all(np.isfinite(center)) or not np.isfinite(extent) or extent <= 0:
        raise RuntimeError("non-finite visual bounds")
    return center, extent


def render_view(
    renderer: mujoco.Renderer,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    center: np.ndarray,
    extent: float,
    contacts: np.ndarray,
    *,
    azimuth: float,
    elevation: float,
) -> np.ndarray:
    option = mujoco.MjvOption()
    mujoco.mjv_defaultOption(option)
    option.geomgroup[:] = 0
    option.geomgroup[0] = 1  # object visual meshes
    option.geomgroup[2] = 1  # Sharpa visual meshes

    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.lookat[:] = center
    camera.distance = max(0.28, 2.25 * extent)
    camera.azimuth = azimuth
    camera.elevation = elevation
    renderer.update_scene(data, camera=camera, scene_option=option)

    # Use explicit gallery colors so the hand and the grasped object remain
    # distinguishable even when their source XML materials are both pale.
    for index in range(renderer.scene.ngeom):
        geom = renderer.scene.geoms[index]
        if geom.objtype != mujoco.mjtObj.mjOBJ_GEOM or geom.objid < 0:
            continue
        body_name = model.body(model.geom_bodyid[geom.objid]).name
        if body_name.startswith("hand-"):
            geom.rgba[:] = HAND_RGBA
        elif body_name.startswith("obj-"):
            geom.rgba[:] = OBJECT_RGBA
        elif body_name.startswith("plane-"):
            geom.rgba[:] = PLANE_RGBA

    radius = min(0.0032, max(0.0014, 0.011 * extent))
    arrow_width = 0.65 * radius
    arrow_length = min(0.025, max(0.012, 0.10 * extent))
    for contact in contacts:
        point = np.asarray(contact[:3], dtype=float)
        normal = np.asarray(contact[3:], dtype=float)
        normal_norm = float(np.linalg.norm(normal))
        add_sphere(renderer, point, radius, CONTACT_RGBA)
        if normal_norm > 1e-12:
            normal /= normal_norm
            add_arrow(
                renderer,
                point,
                point + arrow_length * normal,
                arrow_width,
                NORMAL_RGBA,
            )
    image = renderer.render().copy()
    background = np.max(image, axis=2) < 5
    image[background] = np.array((20, 25, 34), dtype=np.uint8)
    return image


def load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
    ):
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def render_record(path: Path, hand_xml: Path, ordinal: int) -> tuple[Image.Image, dict]:
    payload = np.load(path, allow_pickle=True).item()
    qpos = np.asarray(payload["grasp_qpos"][0], dtype=np.float64)
    contacts = np.asarray(payload["obj_cpn_w"], dtype=np.float64)
    scene_path = Path(payload["scene_path"])
    if not scene_path.is_absolute():
        scene_path = REPO_ROOT / scene_path

    env = MuJoCo_VisEnv(
        hand_cfg=HandCfg(xml_path=str(hand_xml), freejoint=True),
        scene_cfg=load_scene_cfg(str(scene_path)),
        sim_cfg=MuJoCo_OptCfg(),
        vis_mode="visual",
    )
    env.reset_qpos(qpos, set_ctrl=False)
    model, data = env._model, env._data
    # Object collision geoms use group 0, unlike hand collision geoms.  Move all
    # collision geometry out of the two visual-only groups before rendering.
    model.geom_group[np.asarray(model.geom_contype) != 0] = 3
    model.vis.headlight.ambient[:] = (0.45, 0.45, 0.45)
    model.vis.headlight.diffuse[:] = (0.72, 0.72, 0.72)

    center, extent = visual_bounds(env, qpos)
    renderer = mujoco.Renderer(model, height=VIEW_HEIGHT, width=VIEW_WIDTH)
    try:
        first = render_view(
            renderer,
            model,
            data,
            center,
            extent,
            contacts,
            azimuth=135.0,
            elevation=-24.0,
        )
        second = render_view(
            renderer,
            model,
            data,
            center,
            extent,
            contacts,
            azimuth=-45.0,
            elevation=-24.0,
        )
    finally:
        renderer.close()

    canvas = Image.new("RGB", (INDIVIDUAL_WIDTH, INDIVIDUAL_HEIGHT), (18, 21, 27))
    canvas.paste(Image.fromarray(first), (0, 0))
    canvas.paste(Image.fromarray(second), (VIEW_WIDTH, 0))
    draw = ImageDraw.Draw(canvas)
    template = path.relative_to(path.parents[4]).parts[0]
    object_name = path.relative_to(path.parents[4]).parts[1]
    title_font = load_font(23)
    detail_font = load_font(17)
    draw.text((14, VIEW_HEIGHT + 6), f"{ordinal:02d}  {template.replace('_', ' ')}", fill=(242, 246, 255), font=title_font)
    draw.text(
        (14, VIEW_HEIGHT + 36),
        f"object: {shorten(object_name, 70)}   contacts: {len(contacts)}",
        fill=(169, 184, 205),
        font=detail_font,
    )
    record = {
        "ordinal": ordinal,
        "source": str(path),
        "source_sha256": sha256_file(path),
        "template": template,
        "object": object_name,
        "scene_path": str(payload["scene_path"]),
        "contact_count": int(len(contacts)),
        "views": [
            {"azimuth": 135.0, "elevation": -24.0},
            {"azimuth": -45.0, "elevation": -24.0},
        ],
    }
    return canvas, record


def build_montage(images: list[Image.Image], records: list[dict]) -> Image.Image:
    columns = 5
    rows = (len(images) + columns - 1) // columns
    tile_width, tile_height = 400, 177
    title_height = 64
    montage = Image.new(
        "RGB",
        (columns * tile_width, title_height + rows * tile_height),
        (12, 15, 21),
    )
    draw = ImageDraw.Draw(montage)
    draw.text(
        (20, 14),
        f"Sharpa exact grasp gallery · {len(images)} successful outputs · two views each",
        fill=(242, 246, 255),
        font=load_font(28),
    )
    for index, (image, record) in enumerate(zip(images, records)):
        row, column = divmod(index, columns)
        thumbnail = image.resize((tile_width, tile_height), Image.Resampling.LANCZOS)
        x = column * tile_width
        y = title_height + row * tile_height
        montage.paste(thumbnail, (x, y))
        draw.rectangle((x, y, x + tile_width - 1, y + tile_height - 1), outline=(55, 68, 88), width=1)
    return montage


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    input_root = args.input_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    hand_xml = args.hand_xml.expanduser().resolve()
    if not input_root.is_dir():
        raise SystemExit(f"input root is not a directory: {input_root}")
    if not hand_xml.is_file():
        raise SystemExit(f"Sharpa XML is missing: {hand_xml}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"output directory must be new or empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(REPO_ROOT)

    selected = select_records(input_root, args.count, args.seed)
    images: list[Image.Image] = []
    records: list[dict] = []
    for ordinal, path in enumerate(selected, start=1):
        image, record = render_record(path, hand_xml, ordinal)
        output_name = f"{ordinal:02d}_{record['template']}.png"
        output_path = output_dir / output_name
        image.save(output_path, optimize=True)
        record["image"] = output_name
        record["image_sha256"] = sha256_file(output_path)
        images.append(image)
        records.append(record)
        print(f"rendered {ordinal:02d}/{len(selected)}: {output_path}", flush=True)

    montage = build_montage(images, records)
    montage_path = output_dir / "montage_30.png"
    montage.save(montage_path, optimize=True)
    manifest = {
        "version": 1,
        "kind": "sharpa_exact_grasp_gallery",
        "input_root": str(input_root),
        "selection": "uniform distinct template families; stable hash-ranked unique scenes",
        "seed": args.seed,
        "count": len(records),
        "contact_markers": {"point": CONTACT_RGBA, "normal": NORMAL_RGBA},
        "montage": montage_path.name,
        "montage_sha256": sha256_file(montage_path),
        "records": records,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"gallery complete: {montage_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
