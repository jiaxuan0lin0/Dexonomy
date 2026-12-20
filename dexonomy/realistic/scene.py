"""MuJoCo scene pieces of the realistic mode: the Newton objects as MJCF, the hi-fi hand, contact extraction with
surface classes and hand-point Jacobians."""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np

from dexonomy.realistic import physics as phy
from dexonomy.realistic.robust_qp import ContactSet
from dexonomy.sim import HandCfg, MuJoCo_OptCfg, MuJoCo_OptEnv

REPO = Path(__file__).resolve().parents[2]
# the hi-fi hand as mounted on the FR3: right.xml plus the flange-to-palm tool (adapter, link7) as collision-only geoms
# (assets/hand/sharpa_hifi/add_fr3_tool.py)
HIFI_HAND_XML = REPO / "assets" / "hand" / "sharpa_hifi" / "right_tool.xml"
HAND_PREFIX, OBJ_PREFIX = "hand-", "obj-"
TOOL_PREFIX = HAND_PREFIX + "tool_"  # the tool geoms (contype 2: they collide with the object only)
OBJ_NAME = "target"


def write_object_mjcf(npz_path: Path, out_dir: Path) -> Path:
    """Object MJCF of one Newton object entry (its convex pieces at the entry's scale, object frame)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(npz_path, allow_pickle=False) as d:
        pieces = [(np.asarray(d[f"piece{i}_vertices"]), np.asarray(d[f"piece{i}_faces"])) for i in range(int(d["piece_count"]))]
    lines = ['<mujoco model="object">', '  <compiler meshdir="."/>', "  <asset>"]
    for i, (v, f) in enumerate(pieces):
        with open(out_dir / f"piece{i}.obj", "w") as fh:
            fh.write("".join(f"v {a:.9f} {b:.9f} {c:.9f}\n" for a, b, c in v))
            fh.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f))
        lines.append(f'    <mesh name="piece{i}" file="piece{i}.obj" inertia="convex"/>')
    lines += ["  </asset>", "  <worldbody>"]
    lines += [f'    <geom name="piece{i}" type="mesh" mesh="piece{i}" contype="1" conaffinity="1"/>' for i in range(len(pieces))]
    lines += ["  </worldbody>", "</mujoco>"]
    xml = out_dir / "object.xml"
    xml.write_text("\n".join(lines) + "\n")
    return xml


def scene_cfg(obj_xml: str) -> dict:
    return {"scene": {OBJ_NAME: {"type": "rigid_object", "xml_path": str(obj_xml), "pose": [0, 0, 0, 1, 0, 0, 0],
                                 "scale": np.ones(3)}},
            "task": {"type": "force_closure", "obj_name": OBJ_NAME}}


def opt_env(obj_xml: str, obj_margin: float, hand_margin: float) -> MuJoCo_OptEnv:
    """Dexonomy's optimisation env (hand on a free joint welded loosely to a mocap, object fixed at the origin). The
    object's colliders also take the tool's collision bit (2), so the tool pushes the hand off the object while the
    springs close it; the tool never collides with the hand (its conaffinity is 0, the hand's contype 1)."""
    env = MuJoCo_OptEnv(hand_cfg=HandCfg(xml_path=str(HIFI_HAND_XML), freejoint=True), scene_cfg=scene_cfg(obj_xml),
                        sim_cfg=MuJoCo_OptCfg(obj_margin=obj_margin, hand_margin=hand_margin))
    m = env._model
    body_name = [m.body(i).name for i in range(m.nbody)]
    obj = np.array([body_name[b].startswith(OBJ_PREFIX) for b in m.geom_bodyid]) & (m.geom_contype != 0)
    m.geom_conaffinity[obj] |= 2
    return env


def tool_clearance(env: MuJoCo_OptEnv, info: "HandInfo", distmax: float = 0.05) -> float:
    """The tool's signed distance to the object [m] at the current pose (negative: penetration depth; ``distmax`` when
    farther). Overlap: the deepest tool-object contact of MuJoCo's collision pass (mj_geomDistance does not report
    the depth of overlapping meshes in MuJoCo 3.3); apart: the minimum over (tool geom, object collider) of
    mj_geomDistance (the convex hulls; equal to the derive check's GJK distance within a few micrometres)."""
    m, d = env._model, env._data
    mujoco.mj_forward(m, d)
    depth = [c.dist for c in d.contact[:d.ncon] if (info.geom_is_tool[c.geom1] and info.geom_is_obj[c.geom2]) or
             (info.geom_is_tool[c.geom2] and info.geom_is_obj[c.geom1])]
    if depth and min(depth) < 0:
        return float(min(depth))
    best = distmax
    fromto = np.zeros(6)
    for a in info.tool_geoms:  # the tool's few pieces x the object's colliders
        for b in info.obj_geoms:
            best = min(best, mujoco.mj_geomDistance(m, d, int(a), int(b), distmax, fromto))
    return float(best)


class HandInfo:
    """Static per-model tables: hand / object geoms, surface class, finger DOF columns."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        body_name = [model.body(i).name for i in range(model.nbody)]
        self.geom_body = model.geom_bodyid.copy()
        self.geom_name = [model.geom(i).name for i in range(model.ngeom)]
        # the tool (adapter, link7) is not a contact body: not a hand geom here (raw_contacts skips it)
        self.geom_is_tool = np.array([n.startswith(TOOL_PREFIX) for n in self.geom_name])
        self.geom_is_hand = np.array([body_name[b].startswith(HAND_PREFIX) for b in self.geom_body]) & ~self.geom_is_tool
        self.geom_is_obj = np.array([body_name[b].startswith(OBJ_PREFIX) for b in self.geom_body])
        self.geom_link = [body_name[b].removeprefix(HAND_PREFIX) for b in self.geom_body]
        self.tool_geoms = np.flatnonzero(self.geom_is_tool)
        self.obj_geoms = np.flatnonzero(self.geom_is_obj & (model.geom_contype != 0))
        # the training's collider classes and DP-shell fingers (physics.shape_of_geom: same official hull names)
        shapes = [phy.shape_of_geom(self.geom_name[g]) if self.geom_is_hand[g] else None for g in range(model.ngeom)]
        self.geom_class = np.array([-1 if s is None else s["class"] for s in shapes])
        self.geom_cover_finger = np.array([-1 if s is None else s["cover_finger"] for s in shapes])
        self.geom_is_pad = self.geom_class == phy.PAD  # the five elastomer pad hulls
        self.geom_finger = np.array([phy.finger_of_link(link) if hand else -1
                                     for link, hand in zip(self.geom_link, self.geom_is_hand)])
        dof = []
        for name in phy.JOINT_NAMES:
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, HAND_PREFIX + name)
            if j < 0:
                raise KeyError(name)
            dof.append(model.jnt_dofadr[j])
        self.finger_dof = np.asarray(dof)
        self.qpos_adr = np.asarray([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, HAND_PREFIX + n)]
                                    for n in phy.JOINT_NAMES])
        self.joint_range = np.asarray([model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, HAND_PREFIX + n)]
                                       for n in phy.JOINT_NAMES])


def raw_contacts(env: MuJoCo_OptEnv, info: HandInfo, margin: float) -> list[dict]:
    """Hand-object contacts within ``margin`` (object geoms' margin set temporarily; hand margins stay): per contact
    the hand geom, link, signed distance, points on the object and hand surfaces and the hand->object normal."""
    m, d = env._model, env._data
    env.set_obj_margin(margin, temporal=True)
    mujoco.mj_forward(m, d)
    out = []
    for k in range(d.ncon):  # MuJoCo's contact rows of this pose
        c = d.contact[k]
        g1, g2 = int(c.geom1), int(c.geom2)
        if info.geom_is_hand[g1] and info.geom_is_obj[g2]:
            hg, n = g1, np.array(c.frame[:3])
        elif info.geom_is_hand[g2] and info.geom_is_obj[g1]:
            hg, n = g2, -np.array(c.frame[:3])
        else:
            continue
        dist = float(c.dist)
        pos = np.array(c.pos)
        hand_point = pos - 0.5 * dist * n
        body = int(info.geom_body[hg])
        point_body = d.xmat[body].reshape(3, 3).T @ (hand_point - d.xpos[body])
        surface = phy.surface_class(int(info.geom_class[hg]), int(info.geom_cover_finger[hg]), point_body)
        out.append({"geom": hg, "link": info.geom_link[hg], "dist": dist, "normal": n,
                    "obj_point": pos + 0.5 * dist * n, "hand_point": hand_point, "surface": surface,
                    "pad": bool(info.geom_is_pad[hg]), "finger": int(info.geom_finger[hg])})
    env.set_obj_margin(env._cfg.obj_margin, temporal=True)
    mujoco.mj_forward(m, d)
    return out


def contact_set(env: MuJoCo_OptEnv, info: HandInfo, contacts: list[dict]) -> ContactSet:
    """Realistic-mode contact set: pair friction by surface class, pad torsion fingers, compliance, Jacobians."""
    m, d = env._model, env._data
    n = len(contacts)
    jac_p = np.zeros((n, 3, 22))
    jac_r = np.zeros((n, 3, 22))
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for i, c in enumerate(contacts):  # contacts of the grasp
        mujoco.mj_jac(m, d, jp, jr, c["hand_point"], int(info.geom_body[c["geom"]]))
        jac_p[i], jac_r[i] = jp[:, info.finger_dof], jr[:, info.finger_dof]
    surface = np.array([c["surface"] for c in contacts], np.int64).reshape(n)
    finger = np.array([c["finger"] for c in contacts], np.int64).reshape(n)
    pad_hull = np.array([c["pad"] for c in contacts], bool).reshape(n)
    # pad contacts (pad hull or covered DP shell) carry the finger's depth-dependent torsion; others none
    torsion_finger = np.where(surface == phy.PAD, finger, -1)
    # one pad patch = one spring ke on its deepest point (pad_compliance): its points share ke
    per_finger = np.bincount(finger[pad_hull], minlength=len(phy.FINGERS))
    k_lin = np.where(pad_hull, phy.PAD_KE / np.maximum(per_finger[np.maximum(finger, 0)], 1), phy.RIGID_KE)
    return ContactSet(point=np.array([c["obj_point"] for c in contacts]).reshape(n, 3),
                      normal=np.array([c["normal"] for c in contacts]).reshape(n, 3),
                      mu=phy.PAIR_MU[surface], torsion_finger=torsion_finger, pad_hull=pad_hull, jac_p=jac_p,
                      jac_r=jac_r, k_lin=k_lin.astype(np.float64), link=[c["link"] for c in contacts],
                      surface=surface, dist=np.array([c["dist"] for c in contacts]))


def quat_xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    return np.concatenate([q[..., 3:], q[..., :3]], -1)


def quat_wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    q = np.concatenate([q[..., 1:], q[..., :1]], -1)
    return q * np.where(q[..., 3:] < 0, -1.0, 1.0)


def env_path_ok() -> None:
    if not HIFI_HAND_XML.exists():
        raise FileNotFoundError(f"{HIFI_HAND_XML}: run assets/hand/sharpa_hifi/port_official_mjcf.py first")
    os.environ.setdefault("MUJOCO_GL", "egl")
