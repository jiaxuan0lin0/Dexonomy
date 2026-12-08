#!/usr/bin/env python3
"""Fit Wuji grasp templates (raw_anno/*.yaml) on primitive objects.

Each template starts from a Sharpa template whose four fingers are mapped
joint by joint (MCP_FE -> mcp_flex, MCP_AA -> mcp_abd with the sign chosen so
that "towards the thumb" is preserved, PIP -> pip, DIP -> dip; Sharpa's
pinky_CMC has no Wuji counterpart).  The Wuji thumb (4 joints, different
kinematics from Sharpa's 5) starts from a hand-picked opposition pose.

The 20 joints and the pose of a primitive (cylinder, sphere or slab) are then
optimised jointly with ``scipy.optimize.least_squares`` so that

* every annotated keypoint lies on the primitive surface,
* its outward hand normal points into the primitive (opposes the surface
  normal),
* no hand collision geom penetrates the primitive and no two hand bodies
  penetrate each other (MuJoCo distances, same exclusions as Dexonomy),
* joints stay near the mapped start pose and inside their effective range
  (Dexonomy gives every hand joint a 0.1 rad limit margin),
* for slabs, the two sides squeeze the slab face to face.

Every template lists several starts (thumb poses, optionally a finger wrap
estimate instead of the Sharpa mapping, cylinder axes); all are fitted and the
lowest cost wins.  The primitive only shapes the template; Dexonomy's init
stage re-fits the contacts to real objects.  Residuals and the winning start
of every template are written to ``<hand-dir>/raw_anno_fit_report.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from dexonomy.util.file_util import load_yaml

FINGERS = ["index_finger", "middle_finger", "ring_finger", "pinky"]
SHARPA_FINGERS = ["index", "middle", "ring", "pinky"]

# Sharpa raw_anno qpos layout: thumb CMC_FE, CMC_AA, MCP_FE, MCP_AA, IP, then
# index/middle/ring (MCP_FE, MCP_AA, PIP, DIP), pinky (CMC, MCP_FE, MCP_AA, PIP, DIP).
SHARPA_FINGER_SLICES = {"index": slice(5, 9), "middle": slice(9, 13), "ring": slice(13, 17), "pinky": slice(18, 22)}

def axis_rotvec(axis) -> list:
    """Rotation vector taking the primitive's local z axis onto ``axis``."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    rot, _ = R.align_vectors([axis], [[0, 0, 1.0]])
    return rot.as_rotvec().tolist()


# Hand-picked Wuji thumb starts (cmc_flex, cmc_abd, mcp, ip): cmc_flex > 0 swings
# the thumb in front of the palm, cmc_abd > 0 towards the fingers.
THUMB_OPPOSE = [[1.0, 0.1, 0.3, 0.4], [0.6, -0.4, 0.2, 0.3], [0.9, -0.2, 0.5, 0.5], [1.2, 0.3, 0.2, 0.2],
                [0.3, -0.8, 0.3, 0.3]]
# Finger start (mcp_flex, mcp_abd, pip, dip) for wrapping a ~70 mm cylinder.
WRAP_70MM = [0.6, 0.0, 0.9, 0.6]

# ``starts``: every start is fitted and the lowest cost wins.  A start may
# override the thumb, replace the mapped finger joints ("fingers") and give the
# primitive axis; otherwise the primitive is placed where the start-pose
# contacts would touch it (see Problem.initial_pose).
TEMPLATES = {
    "1_Large_Diameter": dict(
        sharpa="1_Large_Diameter",
        primitive=dict(kind="cylinder", radius=0.035, rotvec=axis_rotvec([1, 0, 0])),
        anchor="r_wrist",
        starts=[dict(thumb=t, fingers=f, rotvec=axis_rotvec(a)) for t in THUMB_OPPOSE for f in [None, WRAP_70MM]
                for a in [[1, 0, 0], [1, 0, 0.4], [1, 0, -0.4]]],
        contact={
            **{f"r_{f}_{link}": 0 for f in FINGERS for link in ["proximal_abd", "middle", "distal"]},
            "r_thumb_middle": 0, "r_thumb_distal": 0, "r_wrist": 0,
        },
    ),
    "14_Tripod": dict(
        sharpa="14_Tripod",
        primitive=dict(kind="sphere", radius=0.027, rotvec=[0, 0, 0]),
        starts=[dict(thumb=[1.0, 0.2, 0.3, 0.3])],
        contact={"r_index_finger_distal": 0, "r_middle_finger_distal": 0, "r_thumb_distal": 0},
    ),
    "16_Lateral": dict(
        sharpa="16_Lateral",
        # Slab normal = local z of the primitive; the +z face touches the thumb pad.
        primitive=dict(kind="slab", thickness=0.015),
        starts=[dict(thumb=t) for t in [[0.3, 0.5, 0.3, 0.3], [0.6, 0.6, 0.2, 0.2], [0.2, 0.3, 0.5, 0.5],
                                        [0.8, 0.4, 0.0, 0.3], [0.5, 0.2, 0.3, 0.6]]],
        contact={"r_index_finger_middle": 5, "r_thumb_distal": 0},
        faces={"r_index_finger_middle": -1, "r_thumb_distal": +1},
    ),
    "24_Tip_Pinch": dict(
        sharpa="24_Tip_Pinch",
        primitive=dict(kind="slab", thickness=0.040),
        starts=[dict(thumb=t) for t in THUMB_OPPOSE + [[1.2, 0.0, 0.4, 0.4], [0.8, 0.3, 0.6, 0.3], [1.1, 0.5, 0.3, 0.6]]],
        contact={"r_index_finger_distal": 0, "r_thumb_distal": 0},
        faces={"r_index_finger_distal": -1, "r_thumb_distal": +1},
    ),
}

W_DIST = 1 / 0.0005     # contact on the surface, 0.5 mm scale
W_NORMAL = 1 / 0.10     # normal opposition
W_PEN = 1 / 0.0002      # hand-object penetration
W_HH = 1 / 0.0002       # hand-hand penetration
W_PRIOR = 1 / 0.6       # stay near the mapped start pose
W_ALIGN = 1 / 0.001     # slab contacts face to face, slab patch centred between them
HH_CLEARANCE = 0.0003   # keep hand bodies 0.3 mm apart
DETECT_MARGIN = 0.004   # MuJoCo reports distances below this


def build_model(hand_xml: Path, prim: dict) -> tuple[mujoco.MjModel, mujoco.MjData]:
    spec = mujoco.MjSpec.from_file(str(hand_xml))
    body = spec.worldbody.add_body(name="object", mocap=True)
    if prim["kind"] == "cylinder":
        body.add_geom(name="object_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[prim["radius"], 0.12, 0])
    elif prim["kind"] == "sphere":
        body.add_geom(name="object_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[prim["radius"], 0, 0])
    else:
        # A local patch, not an endless plate: only the two pads should touch it.
        body.add_geom(name="object_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, prim["thickness"] / 2])
    for g in spec.geoms:
        g.margin = DETECT_MARGIN
    model = spec.compile()
    return model, mujoco.MjData(model)


class Problem:
    def __init__(self, hand_xml: Path, keypoints: dict, spec: dict, q0: np.ndarray):
        self.prim = spec["primitive"]
        self.model, self.data = build_model(hand_xml, self.prim)
        m = self.model
        self.nq = m.nq
        self.q0 = q0
        self.contacts = [(body, idx, spec.get("faces", {}).get(body, 0)) for body, idx in spec["contact"].items()]
        self.anchor = spec.get("anchor")
        self.kp = [np.asarray(keypoints[b][i], float) for b, i, _ in self.contacts]
        self.kp_body = [m.body(b).id for b, _, _ in self.contacts]
        self.obj_geom = m.geom("object_geom").id
        self.obj_body = m.body("object").id
        self.hand_geoms = [g for g in range(m.ngeom) if g != self.obj_geom and m.geom_contype[g] != 0]
        bodies = sorted({int(m.geom_bodyid[g]) for g in self.hand_geoms})
        self.pairs = [(a, b) for i, a in enumerate(bodies) for b in bodies[i + 1:]]
        self.pair_index = {p: k for k, p in enumerate(self.pairs)}
        lo = np.maximum(m.actuator_ctrlrange[:, 0], m.jnt_range[:, 0] + 0.1)
        hi = np.minimum(m.actuator_ctrlrange[:, 1], m.jnt_range[:, 1] - 0.1)
        self.bounds_q = (lo, hi)

    def split(self, x):
        return x[: self.nq], x[self.nq: self.nq + 3], x[self.nq + 3: self.nq + 6]

    def set_state(self, x):
        q, pos, rv = self.split(x)
        self.data.qpos[:] = q
        self.data.mocap_pos[0] = pos
        quat = R.from_rotvec(rv).as_quat(scalar_first=True)
        self.data.mocap_quat[0] = quat
        mujoco.mj_fwdPosition(self.model, self.data)

    def surface(self, p, face):
        """Signed distance of p to the primitive and its outward normal there."""
        c = self.data.xpos[self.obj_body]
        rot = self.data.xmat[self.obj_body].reshape(3, 3)
        kind = self.prim["kind"]
        if kind == "sphere":
            v = p - c
            n = v / (np.linalg.norm(v) + 1e-12)
            return np.linalg.norm(v) - self.prim["radius"], n
        if kind == "cylinder":
            u = rot[:, 2]
            v = p - c
            radial = v - (v @ u) * u
            n = radial / (np.linalg.norm(radial) + 1e-12)
            return np.linalg.norm(radial) - self.prim["radius"], n
        nz = rot[:, 2] * face
        return (p - c) @ nz - self.prim["thickness"] / 2, nz

    def residuals(self, x):
        self.set_state(x)
        d = self.data
        res = []
        pts, faces = [], []
        for kp, bid, (_, _, face) in zip(self.kp, self.kp_body, self.contacts):
            rot = d.xmat[bid].reshape(3, 3)
            p = rot @ kp[:3] + d.xpos[bid]
            n = rot @ kp[3:]
            dist, n_surf = self.surface(p, face)
            res.append([W_DIST * dist])
            res.append(W_NORMAL * (n + n_surf))
            pts.append(p)
            faces.append(face)
        if self.prim["kind"] == "slab":
            # The two sides must squeeze the slab face to face (not merely touch
            # the two infinite planes), and the slab patch sits between them.
            pts, faces = np.array(pts), np.array(faces)
            normal = d.xmat[self.obj_body].reshape(3, 3)[:, 2]
            top, bottom = pts[faces > 0].mean(0), pts[faces < 0].mean(0)
            gap = top - bottom
            res.append(W_ALIGN * (gap - (gap @ normal) * normal))
            off = d.xpos[self.obj_body] - 0.5 * (top + bottom)
            res.append(W_ALIGN * (off - (off @ normal) * normal))
        pen = np.zeros(len(self.hand_geoms))
        hh = np.zeros(len(self.pairs))
        geom_slot = {g: k for k, g in enumerate(self.hand_geoms)}
        for c in d.contact[: d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if self.obj_geom in (g1, g2):
                g = g2 if g1 == self.obj_geom else g1
                if g in geom_slot:
                    pen[geom_slot[g]] = max(pen[geom_slot[g]], -c.dist)
            else:
                b1, b2 = sorted((int(self.model.geom_bodyid[g1]), int(self.model.geom_bodyid[g2])))
                k = self.pair_index.get((b1, b2))
                if k is not None:
                    hh[k] = max(hh[k], HH_CLEARANCE - c.dist)
        res.append(W_PEN * np.maximum(pen, 0))
        res.append(W_HH * np.maximum(hh, 0))
        res.append(W_PRIOR * (x[: self.nq] - self.q0))
        return np.concatenate([np.atleast_1d(r) for r in res])

    def initial_pose(self, q: np.ndarray) -> np.ndarray:
        """Primitive pose that the start-pose contacts would touch."""
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        pts, nrm = [], []
        for kp, bid in zip(self.kp, self.kp_body):
            rot = self.data.xmat[bid].reshape(3, 3)
            pts.append(rot @ kp[:3] + self.data.xpos[bid])
            nrm.append(rot @ kp[3:])
        pts, nrm = np.array(pts), np.array(nrm)
        prim = self.prim
        if prim["kind"] in ("sphere", "cylinder"):
            if self.anchor is not None:
                k = [b for b, _, _ in self.contacts].index(self.anchor)
                centre = pts[k] + prim["radius"] * nrm[k]
            else:
                centre = np.mean(pts + prim["radius"] * nrm, axis=0)
            return np.concatenate([centre, prim["rotvec"]])
        faces = np.array([face for _, _, face in self.contacts])
        top, bottom = pts[faces > 0].mean(0), pts[faces < 0].mean(0)
        normal = (top - bottom) / (np.linalg.norm(top - bottom) + 1e-12)
        rot, _ = R.align_vectors([normal], [[0, 0, 1.0]])
        return np.concatenate([0.5 * (top + bottom), rot.as_rotvec()])

    def report(self, x):
        self.set_state(x)
        d = self.data
        out = {"contact_dist_mm": [], "normal_angle_deg": []}
        for kp, bid, (_, _, face) in zip(self.kp, self.kp_body, self.contacts):
            rot = d.xmat[bid].reshape(3, 3)
            p = rot @ kp[:3] + d.xpos[bid]
            n = rot @ kp[3:]
            dist, n_surf = self.surface(p, face)
            out["contact_dist_mm"].append(round(float(1000 * dist), 2))
            out["normal_angle_deg"].append(round(float(np.degrees(np.arccos(np.clip(-n @ n_surf, -1, 1)))), 1))
        worst_obj, worst_hh = 0.0, 0.0
        hh_pairs = []
        for c in d.contact[: d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if self.obj_geom in (g1, g2):
                worst_obj = min(worst_obj, c.dist)
            elif c.dist < 0:
                worst_hh = min(worst_hh, c.dist)
                hh_pairs.append((self.model.body(self.model.geom_bodyid[g1]).name,
                                 self.model.body(self.model.geom_bodyid[g2]).name, round(1000 * c.dist, 2)))
        out["hand_object_min_dist_mm"] = round(1000 * worst_obj, 2)
        out["hand_hand_min_dist_mm"] = round(1000 * worst_hh, 2)
        out["hand_hand_penetrations"] = hh_pairs
        out["object_pos"] = np.round(d.xpos[self.obj_body], 4).tolist()
        out["object_axis"] = np.round(d.xmat[self.obj_body].reshape(3, 3)[:, 2], 3).tolist()
        return out


def render_fit(prob: Problem, x: np.ndarray, path: Path, title: str) -> None:
    """Hand (visual meshes), primitive and keypoints from four views."""
    import os

    os.environ.setdefault("MUJOCO_GL", "egl")
    from PIL import Image, ImageDraw

    prob.set_state(x)
    m, d = prob.model, prob.data
    m.geom_rgba[prob.obj_geom] = [0.98, 0.62, 0.18, 0.55]
    m.geom_group[prob.obj_geom] = 1
    m.vis.headlight.ambient[:] = 0.45
    m.vis.headlight.diffuse[:] = 0.7
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[1] = opt.geomgroup[2] = 1
    w, h = 340, 300
    renderer = mujoco.Renderer(m, height=h, width=w)
    tiles = []
    for label, az, el in [("palmar", -90, -10), ("thumb side", 180, -10), ("oblique", -135, -35), ("from fingertips", -90, -80)]:
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(m, cam)
        cam.lookat[:] = [0.0, 0.01, -0.07]
        cam.distance, cam.azimuth, cam.elevation = 0.30, az, el
        renderer.update_scene(d, camera=cam, scene_option=opt)
        for kp, bid in zip(prob.kp, prob.kp_body):
            rot = d.xmat[bid].reshape(3, 3)
            p = rot @ kp[:3] + d.xpos[bid]
            n = rot @ kp[3:]
            for kind, size, rgba, args in [
                (mujoco.mjtGeom.mjGEOM_SPHERE, [0.0022, 0, 0], [1, 0.2, 0.1, 1], None),
                (mujoco.mjtGeom.mjGEOM_ARROW, [0.0012, 0, 0], [0.05, 0.95, 1, 1], (p, p + 0.015 * n)),
            ]:
                g = renderer.scene.geoms[renderer.scene.ngeom]
                mujoco.mjv_initGeom(g, kind, np.asarray(size, float), p, np.eye(3).ravel(), np.asarray(rgba, np.float32))
                if args is not None:
                    mujoco.mjv_connector(g, kind, size[0], args[0], args[1])
                renderer.scene.ngeom += 1
        img = Image.fromarray(renderer.render().copy())
        ImageDraw.Draw(img).text((6, 6), label, fill=(255, 255, 0))
        tiles.append(img)
    renderer.close()
    canvas = Image.new("RGB", (w * len(tiles), h + 20), (20, 22, 28))
    for i, t in enumerate(tiles):
        canvas.paste(t, (i * w, 20))
    ImageDraw.Draw(canvas).text((6, 4), title, fill=(230, 230, 230))
    canvas.save(path)


def finger_abd_signs(sharpa_xml: Path, wuji_xml: Path) -> dict:
    """+1 if positive abduction moves the fingertip the same way (towards/away
    from the thumb) on both hands, else -1."""
    signs = {}
    sm = mujoco.MjModel.from_xml_path(str(sharpa_xml))
    wm = mujoco.MjModel.from_xml_path(str(wuji_xml))
    for sf, wf in zip(SHARPA_FINGERS, FINGERS):
        def tip_shift(m, joint, tip_body, thumb_axis):
            d = mujoco.MjData(m)
            mujoco.mj_kinematics(m, d)
            before = d.xpos[m.body(tip_body).id].copy()
            d.qpos[m.joint(joint).qposadr[0]] = 0.2
            mujoco.mj_kinematics(m, d)
            return (d.xpos[m.body(tip_body).id] - before) @ thumb_axis
        s = tip_shift(sm, f"right_{sf}_MCP_AA", f"right_{sf}_DP", np.array([0, 1.0, 0]))
        w = tip_shift(wm, f"r_{wf}_mcp_abd", f"r_{wf}_distal", np.array([1.0, 0, 0]))
        signs[wf] = int(np.sign(s) * np.sign(w))
    return signs


def mapped_start(sharpa_qpos: list, signs: dict, thumb: list) -> np.ndarray:
    q = np.zeros(20)
    q[:4] = thumb
    sq = np.asarray(sharpa_qpos, float)
    for k, (sf, wf) in enumerate(zip(SHARPA_FINGERS, FINGERS)):
        fe, aa, pip, dip = sq[SHARPA_FINGER_SLICES[sf]]
        q[4 + 4 * k: 8 + 4 * k] = [fe, signs[wf] * aa, pip, dip]
    return q


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--hand-dir", type=Path, default=Path("assets/hand/wuji"))
    parser.add_argument("--sharpa-dir", type=Path, default=Path("assets/hand/sharpa"))
    parser.add_argument("--only", default=None, help="comma-separated template names")
    parser.add_argument("--render-dir", type=Path, default=None, help="write a PNG per fitted template")
    args = parser.parse_args()

    hand_xml = args.hand_dir / "right.xml"
    keypoints = load_yaml(str(args.hand_dir / "keypoint.yaml"))
    signs = finger_abd_signs(args.sharpa_dir / "right.xml", hand_xml)
    print("abduction sign map sharpa->wuji:", signs)
    out_dir = args.hand_dir / "raw_anno"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"abduction_sign": signs}
    names = list(TEMPLATES) if args.only is None else args.only.split(",")
    for name in names:
        spec = TEMPLATES[name]
        sharpa = load_yaml(str(args.sharpa_dir / "raw_anno" / f"{spec['sharpa']}.yaml"))
        best = None
        for k, start in enumerate(spec["starts"]):
            q0 = mapped_start(sharpa["qpos"], signs, start["thumb"])
            if start.get("fingers") is not None:
                for f in range(4):
                    q0[4 + 4 * f: 8 + 4 * f] = start["fingers"]
            prob = Problem(hand_xml, keypoints, spec, q0)
            lo_q, hi_q = prob.bounds_q
            q0c = np.clip(q0, lo_q, hi_q)
            prob.q0 = q0c
            if start.get("rotvec") is not None:
                prob.prim = dict(prob.prim, rotvec=start["rotvec"])
            x0 = np.concatenate([q0c, prob.initial_pose(q0c)])
            lo = np.concatenate([lo_q, -np.full(6, np.inf)])
            hi = np.concatenate([hi_q, np.full(6, np.inf)])
            sol = least_squares(prob.residuals, x0, bounds=(lo, hi), x_scale="jac", diff_step=1e-4,
                                max_nfev=4000, verbose=0)
            print(f"   {name} start {k}: cost={sol.cost:.4g}")
            if best is None or sol.cost < best[0].cost:
                best = (sol, prob, q0c, k)
        sol, prob, q0c, k_best = best
        rep = prob.report(sol.x)
        rep.update(cost=float(sol.cost), status=int(sol.status), nfev=int(sol.nfev), best_start=k_best,
                   start=spec["starts"][k_best], q_start=np.round(q0c, 3).tolist(),
                   q=np.round(sol.x[:20], 4).tolist(), primitive=spec["primitive"])
        report[name] = rep
        if args.render_dir is not None:
            args.render_dir.mkdir(parents=True, exist_ok=True)
            render_fit(prob, sol.x, args.render_dir / f"fit_{name}.png",
                       f"{name}: max |dist| {np.max(np.abs(rep['contact_dist_mm'])):.2f} mm, "
                       f"max normal error {np.max(rep['normal_angle_deg']):.0f} deg")
        print(f"== {name}: cost={sol.cost:.3g} dist_mm={rep['contact_dist_mm']} angle_deg={rep['normal_angle_deg']} "
              f"obj_min={rep['hand_object_min_dist_mm']} hh_min={rep['hand_hand_min_dist_mm']} {rep['hand_hand_penetrations']}")
        prim = spec["primitive"]
        size = f"radius {prim['radius']} m" if "radius" in prim else f"thickness {prim['thickness']} m"
        finger_src = ("a 70 mm wrap estimate" if spec["starts"][k_best].get("fingers") is not None
                      else f"Sharpa {spec['sharpa']} mapped joint by joint")
        lines = [
            f"# Wuji {name}: fitted by tools/hands/wuji/fit_wuji_templates.py on a {prim['kind']} ({size}).",
            f"# Fingers started from {finger_src}, the thumb from a hand-picked",
            "# opposition pose; joint order follows right.xml.",
            "qpos: [" + ", ".join(f"{v:.4f}" for v in sol.x[:20]) + "]",
            "contact:",
        ]
        lines += [f"  {body}: {idx}" for body, idx in spec["contact"].items()]
        (out_dir / f"{name}.yaml").write_text("\n".join(lines) + "\n")
    (out_dir.parent / "raw_anno_fit_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
