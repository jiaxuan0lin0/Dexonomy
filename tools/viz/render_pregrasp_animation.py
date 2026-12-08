#!/usr/bin/env python3
"""Animate pregrasp -> grasp -> squeeze for successful grasps on several objects.

    python tools/viz/render_pregrasp_animation.py --out output/visualization/pregrasp_animation

For each listed family, one successful grasp is taken from the family's last
completed epoch, each on a different object category.  Keyframes are the
stored pregrasp waypoints (most open first), the grasp and the squeeze pose;
frames in between are interpolated for display only.  Renders a tiled MP4
(H.264 via the system ffmpeg) with MuJoCo EGL, so run it on a GPU node.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
# Direct execution (python tools/viz/render_pregrasp_animation.py) puts only
# tools/viz on sys.path; the imports below need the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from dexonomy.sim import HandCfg, MuJoCo_OptCfg, MuJoCo_VisEnv
from dexonomy.util.eval_result_bundle import EvalCommitReader, _bit
from dexonomy.util.file_util import load_scene_cfg
from dexonomy.util.grasp_result_bundle import GraspResultBundleReader
from tools.viz.render_sharpa_grasp_gallery import HAND_RGBA, OBJECT_RGBA, load_font, visual_bounds

REPO = Path(__file__).resolve().parents[2]
TILE_W, TILE_H, CAPTION_H = 480, 360, 50
FPS = 30
STEPS = 12  # displayed frames per keyframe interval
HOLD_START, HOLD_END = 30, 45  # frames held before and after the motion
REPEATS = 2
PHASE_COLORS = {"pregrasp": (250, 204, 21), "grasp": (74, 222, 128), "squeeze": (248, 113, 113)}


def last_epoch(family: Path) -> Path:
    last = None
    for epoch in range(10):
        path = family / "epochs" / f"epoch_{epoch:02d}" / "checkpoint.json"
        if not path.is_file() or json.loads(path.read_text()).get("status") != "completed":
            break
        last = path.parent
    return last


def object_name(scene_path: str) -> str:
    return Path(scene_path).parts[4]  # assets/object/DGN_5k/scene_cfg/<object>/floating/scaleX.npy


def pick_grasp(family: Path, used_categories: set[str], offset: int) -> tuple[dict, str, Path]:
    """First successful grasp on a not-yet-used object category."""
    epoch_root = last_epoch(family)
    checkpoint = json.loads((epoch_root / "checkpoint.json").read_text())
    summary = json.loads((family / checkpoint["epoch_storage_summary"]).read_text())
    evals = {item["ordinal"]: item["path"] for item in summary["eval_commits"]}
    results = sorted(summary["grasp_results"], key=lambda item: item["ordinal"])
    for item in results[offset % len(results):] + results[: offset % len(results)]:
        success = EvalCommitReader(epoch_root / evals[item["ordinal"]]).success_bitmap
        with GraspResultBundleReader(epoch_root / item["path"]) as reader:
            last_name = None
            for index, ref in enumerate(reader.refs()):
                name = ref.logical_path.split("/")[1]
                if name == last_name or not _bit(success, index):
                    continue
                last_name = name
                if name.rsplit("_", 1)[0] in used_categories:
                    continue
                grasp = reader.load_dict(ref)
                used_categories.add(name.rsplit("_", 1)[0])
                return grasp, ref.logical_path, epoch_root
    raise RuntimeError(f"no unused object category in {family.name}")


def keyframes(grasp: dict) -> list[tuple[np.ndarray, str]]:
    pregrasp = np.asarray(grasp["pregrasp_qpos"], dtype=np.float64)
    frames = [(q, f"pregrasp {i + 1}/{len(pregrasp)}") for i, q in enumerate(pregrasp)]
    frames.append((np.asarray(grasp["grasp_qpos"][0], dtype=np.float64), "grasp"))
    frames.append((np.asarray(grasp["squeeze_qpos"][0], dtype=np.float64), "squeeze"))
    return frames


def interpolate(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    b = b.copy()
    if np.dot(a[3:7], b[3:7]) < 0:  # same rotation, shortest path
        b[3:7] = -b[3:7]
    q = (1 - t) * a + t * b
    q[3:7] /= np.linalg.norm(q[3:7])
    return q


def render_grasp(grasp: dict, title: str, hand_xml: Path) -> list[Image.Image]:
    env = MuJoCo_VisEnv(
        hand_cfg=HandCfg(xml_path=str(hand_xml), freejoint=True),
        scene_cfg=load_scene_cfg(str(REPO / grasp["scene_path"])),
        sim_cfg=MuJoCo_OptCfg(),
        vis_mode="visual",
    )
    model, data = env._model, env._data
    model.geom_group[np.asarray(model.geom_contype) != 0] = 3  # hide collision geoms
    model.vis.headlight.ambient[:] = (0.45, 0.45, 0.45)
    model.vis.headlight.diffuse[:] = (0.72, 0.72, 0.72)

    keys = keyframes(grasp)
    # Fixed camera framing both the most open pose and the grasp, looking
    # from the side of the approach direction so the motion is visible.
    c0, e0 = visual_bounds(env, keys[0][0])
    c1, e1 = visual_bounds(env, keys[-2][0])
    center, extent = 0.5 * (c0 + c1), max(e0, e1) + float(np.linalg.norm(c0 - c1))
    approach = keys[0][0][:3] - keys[-2][0][:3]
    azimuth = math.degrees(math.atan2(approach[1], approach[0])) + 90.0
    if np.linalg.norm(approach[:2]) < 1e-6:
        azimuth = 135.0
    option = mujoco.MjvOption()
    mujoco.mjv_defaultOption(option)
    option.geomgroup[:] = 0
    option.geomgroup[0] = option.geomgroup[2] = 1
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.lookat[:] = center
    camera.distance = max(0.2, 1.55 * extent)
    camera.azimuth, camera.elevation = azimuth, -25.0

    sequence = []
    for i in range(len(keys) - 1):
        for step in range(STEPS):
            sequence.append((interpolate(keys[i][0], keys[i + 1][0], step / STEPS), keys[i][1]))
    sequence.append(keys[-1])
    sequence = [sequence[0]] * HOLD_START + sequence + [sequence[-1]] * HOLD_END

    title_font, label_font = load_font(18), load_font(16)
    renderer = mujoco.Renderer(model, height=TILE_H, width=TILE_W)
    tiles = []
    try:
        for qpos, label in sequence:
            env.reset_qpos(qpos, set_ctrl=False)
            renderer.update_scene(data, camera=camera, scene_option=option)
            for index in range(renderer.scene.ngeom):
                geom = renderer.scene.geoms[index]
                if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid >= 0:
                    body = model.body(model.geom_bodyid[geom.objid]).name
                    if body.startswith("hand-"):
                        geom.rgba[:] = HAND_RGBA
                    elif body.startswith("obj-"):
                        geom.rgba[:] = OBJECT_RGBA
            image = renderer.render().copy()
            image[np.max(image, axis=2) < 5] = (20, 25, 34)
            tile = Image.new("RGB", (TILE_W, TILE_H + CAPTION_H), (18, 21, 27))
            tile.paste(Image.fromarray(image), (0, 0))
            draw = ImageDraw.Draw(tile)
            draw.text((10, TILE_H + 4), title, fill=(232, 236, 245), font=title_font)
            phase = label.split()[0]
            draw.text((10, TILE_H + 26), label, fill=PHASE_COLORS[phase], font=label_font)
            tiles.append(tile)
    finally:
        renderer.close()
    return tiles


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--campaign", type=Path,
                        default=REPO / "output/production/sharpa_dgn_full_e10_catalog_v3_onegpu")
    parser.add_argument("--families", type=int, nargs="+", default=[0, 4, 8, 10, 13, 19, 23, 32])
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hand-xml", type=Path, default=REPO / "assets/hand/sharpa/right.xml")
    args = parser.parse_args(argv)

    families = sorted(path for path in (args.campaign / "families").iterdir() if path.is_dir())
    used: set[str] = set()
    clips, selection = [], []
    for k, family_id in enumerate(args.families):
        family = families[family_id]
        grasp, logical_path, epoch_root = pick_grasp(family, used, offset=7 * k)
        obj = object_name(grasp["scene_path"])
        title = f"{grasp['tmpl_name'].split('_', 1)[1].replace('_', ' ')} | {obj[:24]}"
        clips.append(render_grasp(grasp, title, args.hand_xml))
        selection.append({
            "family": family.name,
            "epoch": epoch_root.name,
            "grasp": logical_path,
            "object": obj,
            "pregrasp_frames": int(len(grasp["pregrasp_qpos"])),
        })
        print(json.dumps(selection[-1]), flush=True)

    frames_total = max(len(clip) for clip in clips)
    rows = math.ceil(len(clips) / args.columns)
    tile_w, tile_h = clips[0][0].size
    width, height = args.columns * tile_w, rows * tile_h
    args.out.mkdir(parents=True, exist_ok=True)
    video = args.out / "pregrasp_animation.mp4"
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", str(video)],
        stdin=subprocess.PIPE,
    )
    for _ in range(REPEATS):
        for t in range(frames_total):
            canvas = Image.new("RGB", (width, height), (18, 21, 27))
            for i, clip in enumerate(clips):
                canvas.paste(clip[min(t, len(clip) - 1)], ((i % args.columns) * tile_w, (i // args.columns) * tile_h))
            encoder.stdin.write(canvas.tobytes())
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    (args.out / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    seconds = REPEATS * frames_total / FPS
    print(f"wrote {video} ({width}x{height}, {seconds:.1f} s, {video.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
