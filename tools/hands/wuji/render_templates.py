#!/usr/bin/env python3
"""Render Dexonomy grasp templates (or grasp records) with their contacts.

Each input ``.npy`` holds ``grasp_qpos`` (root pose + joints) and
``hand_cpn_w`` (contact points and outward normals).  Records that also carry
``scene_path`` are drawn with their object.  One row per record, one column per
view; contacts are red spheres with cyan normal arrows.

    MUJOCO_GL=egl python tools/hands/wuji/render_templates.py \
        --hand-xml assets/hand/wuji/right.xml --out out.png assets/hand/wuji/init_tmpl/*.npy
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

HAND_RGBA = (0.34, 0.63, 0.96, 1.0)
OBJECT_RGBA = (0.98, 0.62, 0.18, 0.85)
CONTACT_RGBA = (1.0, 0.22, 0.08, 1.0)
NORMAL_RGBA = (0.05, 0.95, 1.0, 1.0)
# (label, azimuth, elevation) in the hand frame; the renderer rotates the
# camera, not the hand, so labels assume the hand root is at identity.
VIEWS = {
    "wuji": [("palmar", -90.0, -10.0), ("thumb side", 180.0, -10.0), ("oblique", -135.0, -35.0), ("dorsal", 90.0, -10.0)],
    "wuji_left": [("palmar", 90.0, -10.0), ("thumb side", 180.0, -10.0), ("oblique", 135.0, -35.0), ("dorsal", -90.0, -10.0)],
    "sharpa": [("palmar", 180.0, -10.0), ("thumb side", -90.0, -10.0), ("oblique", -135.0, -35.0), ("dorsal", 0.0, -10.0)],
}


def add_marker(scene, kind, size, pos, rgba, start=None, end=None):
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, kind, np.asarray(size, float), np.asarray(pos, float), np.eye(3).ravel(),
                        np.asarray(rgba, np.float32))
    if start is not None:
        mujoco.mjv_connector(geom, kind, size[0], np.asarray(start, float), np.asarray(end, float))
    scene.ngeom += 1


def render_record(path: Path, hand_xml: str, views, width: int, height: int, show_collision: bool,
                  hand_frame: bool = True):
    data = np.load(path, allow_pickle=True).item()
    qpos = np.asarray(data["grasp_qpos"]).reshape(-1).astype(np.float64)
    scene_cfg = None
    if "scene_path" in data:
        scene_cfg = load_scene_cfg(str(data["scene_path"]))
    env = MuJoCo_VisEnv(hand_cfg=HandCfg(xml_path=hand_xml, freejoint=True), scene_cfg=scene_cfg,
                        sim_cfg=MuJoCo_OptCfg(), vis_mode="visual")
    m, d = env._model, env._data
    cpn = data.get("hand_cpn_w")
    cpn = np.zeros((0, 6)) if cpn is None else np.asarray(cpn, dtype=np.float64)
    if hand_frame and scene_cfg is not None:
        # Express the scene in the hand root frame so the views keep their
        # palmar / thumb-side meaning whatever the grasp's wrist pose is.
        rot_h = np.zeros(9)
        mujoco.mju_quat2Mat(rot_h, qpos[3:7])
        rot_h = rot_h.reshape(3, 3)
        bid = env._obj_active_bodyid
        rot_o = np.zeros(9)
        mujoco.mju_quat2Mat(rot_o, m.body_quat[bid])
        new_rot = rot_h.T @ rot_o.reshape(3, 3)
        m.body_pos[bid] = rot_h.T @ (m.body_pos[bid] - qpos[:3])
        mujoco.mju_mat2Quat(m.body_quat[bid], new_rot.ravel())
        cpn = np.concatenate([(cpn[:, :3] - qpos[:3]) @ rot_h, cpn[:, 3:] @ rot_h], axis=1)
        qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
    env.reset_qpos(qpos, set_ctrl=False)
    m.vis.headlight.ambient[:] = 0.45
    m.vis.headlight.diffuse[:] = 0.7
    opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(opt)
    opt.geomgroup[:] = 0
    opt.geomgroup[2] = 1
    hand_geoms = np.asarray(m.geom_bodyid) <= env.n_hand_body
    if show_collision:
        opt.geomgroup[3] = 1
    if scene_cfg is not None:
        m.geom_group[~hand_geoms & (np.asarray(m.geom_contype) == 0)] = 1
        opt.geomgroup[1] = 1
    xmat, xpos = env.forward_kinematics(qpos)
    verts = np.concatenate([env.get_posed_mesh(xmat, xpos, "all").vertices, cpn[:, :3]]) if len(cpn) else \
        env.get_posed_mesh(xmat, xpos, "all").vertices
    center = 0.5 * (verts.min(0) + verts.max(0))
    extent = float(np.max(verts.max(0) - verts.min(0)))
    renderer = mujoco.Renderer(m, height=height, width=width)
    imgs = []
    root_rot = np.eye(3)
    for label, az, el in views:
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(m, cam)
        cam.lookat[:] = center
        cam.distance = 1.9 * extent
        cam.azimuth, cam.elevation = az, el
        renderer.update_scene(d, camera=cam, scene_option=opt)
        for i in range(renderer.scene.ngeom):
            g = renderer.scene.geoms[i]
            if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid >= 0:
                if hand_geoms[g.objid]:
                    if m.geom_group[g.objid] == 2:
                        g.rgba[:] = HAND_RGBA
                else:
                    g.rgba[:] = OBJECT_RGBA
        for c in cpn:
            p, n = c[:3], c[3:] / (np.linalg.norm(c[3:]) + 1e-12)
            add_marker(renderer.scene, mujoco.mjtGeom.mjGEOM_SPHERE, [0.0022, 0, 0], p, CONTACT_RGBA)
            add_marker(renderer.scene, mujoco.mjtGeom.mjGEOM_ARROW, [0.0012, 0, 0], p, NORMAL_RGBA,
                       start=p, end=p + 0.018 * (root_rot @ n))
        img = Image.fromarray(renderer.render().copy())
        ImageDraw.Draw(img).text((6, 6), label, fill=(255, 255, 0))
        imgs.append(img)
    renderer.close()
    row = Image.new("RGB", (width * len(imgs), height + 22), (20, 22, 28))
    for i, img in enumerate(imgs):
        row.paste(img, (i * width, 22))
    title = f"{data.get('tmpl_name', '')} {path.stem}   template contacts={len(cpn)}"
    if "ho_c" in data:
        title += f"   MuJoCo contacts={len(data['ho_c']['dist'])} on {sorted(set(data['ho_c']['bn1']))}"
    else:
        title += f"   bodies={data.get('hand_cbody')}"
    ImageDraw.Draw(row).text((6, 4), title[:230], fill=(230, 230, 230))
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("records", nargs="+", type=Path)
    parser.add_argument("--hand-xml", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--views", choices=sorted(VIEWS), default="wuji")
    parser.add_argument("--width", type=int, default=360)
    parser.add_argument("--height", type=int, default=300)
    parser.add_argument("--collision", action="store_true", help="also draw collision geoms")
    args = parser.parse_args()
    rows = [render_record(p, args.hand_xml, VIEWS[args.views], args.width, args.height, args.collision)
            for p in args.records]
    canvas = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), (20, 22, 28))
    y = 0
    for r in rows:
        canvas.paste(r, (0, y))
        y += r.height
    args.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
