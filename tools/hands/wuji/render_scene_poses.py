#!/usr/bin/env python3
"""Render hand poses in a Dexonomy scene (object, optional table), side by side.

Rows are poses (``title=qpos.json`` pairs or grasp record ``.npy`` files),
columns are fixed world-frame views (z up), so a demo pose and its optimised
grasp can be compared directly.

    MUJOCO_GL=egl python tools/hands/wuji/render_scene_poses.py --scene <scene.npy> \
        --out cmp.png --pose "demo=demo.npy" --pose "optimised=grasp.npy"
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from dexonomy.sim import HandCfg, MuJoCo_OptCfg, MuJoCo_VisEnv  # noqa: E402
from dexonomy.util.file_util import load_scene_cfg  # noqa: E402

VIEWS = [("front", -90.0, -25.0), ("side", 0.0, -25.0), ("top", -90.0, -80.0)]
HAND_RGBA = (0.34, 0.63, 0.96, 1.0)
OBJECT_RGBA = (0.98, 0.62, 0.18, 0.9)


def load_qpos(spec: str) -> np.ndarray:
    data = np.load(spec, allow_pickle=True)
    if data.dtype == object:
        data = data.item()["grasp_qpos"]
    return np.asarray(data, dtype=np.float64).reshape(-1)


def render(scene: str, hand_xml: str, poses: list[tuple[str, np.ndarray]], out: Path, size=(320, 260)):
    scene_cfg = load_scene_cfg(scene)
    env = MuJoCo_VisEnv(hand_cfg=HandCfg(xml_path=hand_xml, freejoint=True), scene_cfg=scene_cfg,
                        sim_cfg=MuJoCo_OptCfg(), vis_mode="visual")
    m, d = env._model, env._data
    m.vis.headlight.ambient[:] = 0.45
    m.vis.headlight.diffuse[:] = 0.7
    hand_geom = np.asarray(m.geom_bodyid) <= env.n_hand_body
    obj_vis = ~hand_geom & (np.asarray(m.geom_contype) == 0) & (np.asarray(m.geom_type) != mujoco.mjtGeom.mjGEOM_PLANE)
    m.geom_group[obj_vis] = 1
    plane = np.asarray(m.geom_type) == mujoco.mjtGeom.mjGEOM_PLANE
    m.geom_group[plane & (np.asarray(m.geom_contype) == 0)] = 4
    m.geom_rgba[plane] = [0.45, 0.47, 0.5, 1.0]
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[1] = opt.geomgroup[2] = opt.geomgroup[4] = 1
    renderer = mujoco.Renderer(m, height=size[1], width=size[0])
    obj_body = env._obj_active_bodyid
    rows = []
    for title, qpos in poses:
        env.reset_qpos(qpos, set_ctrl=False)
        center = 0.5 * (d.xpos[obj_body] + qpos[:3])
        tiles = []
        for label, az, el in VIEWS:
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(m, cam)
            cam.lookat[:] = center
            cam.distance, cam.azimuth, cam.elevation = 0.38, az, el
            renderer.update_scene(d, camera=cam, scene_option=opt)
            for i in range(renderer.scene.ngeom):
                g = renderer.scene.geoms[i]
                if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid >= 0 and not plane[g.objid]:
                    g.rgba[:] = HAND_RGBA if hand_geom[g.objid] else OBJECT_RGBA
            img = Image.fromarray(renderer.render().copy())
            ImageDraw.Draw(img).text((6, 6), f"{title} | {label}", fill=(255, 255, 0))
            tiles.append(img)
        row = Image.new("RGB", (size[0] * len(tiles), size[1]))
        for i, t in enumerate(tiles):
            row.paste(t, (i * size[0], 0))
        rows.append(row)
    renderer.close()
    canvas = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)))
    for i, r in enumerate(rows):
        canvas.paste(r, (0, i * r.height))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scene", required=True)
    parser.add_argument("--hand-xml", default="assets/hand/wuji/right.xml")
    parser.add_argument("--pose", action="append", required=True, help="title=path (.npy record or qpos array)")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    poses = [(p.split("=", 1)[0], load_qpos(p.split("=", 1)[1])) for p in args.pose]
    render(args.scene, args.hand_xml, poses, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
