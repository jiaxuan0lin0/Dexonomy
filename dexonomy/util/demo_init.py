"""Turn a demonstrated hand pose into GraspADMM init records.

GraspADMM only reads init records; ``op=init`` normally creates them from the
template library.  This module creates them from a given hand pose instead
(e.g. a retargeted video frame): wrist pose + joints placed relative to an
object.  Everything is expressed in one "world" frame in which the object has
pose ``T_world_object`` and an optional table is the plane ``z = table_z``.

Contact set (the hand/object points GraspADMM pulls together): for every hand
body with keypoints, the keypoint whose outward normal faces the object and
lies nearest to the object surface.  A demonstrated hand often hovers 1-4 cm
above the object with the thumb further away, so contacts within ``near`` alone
give no opposition and GraspADMM's force-closure QP fails.  The default rule
(``per_digit``) therefore takes every body within ``near`` plus, for each finger
and the thumb, its nearest body within ``far``: GraspADMM then closes the whole
hand onto the object.  The object side of each contact is the nearest surface
point with its outward normal; ``required_cbody`` follows the hand's body
groups as in ``op=tmpl``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R

from dexonomy.util.file_util import load_yaml

# Dexonomy gives every hand joint this limit margin (sim/mujoco_env.py), so a
# joint limit acts this far inside the joint range.
JOINT_LIMIT_MARGIN = 0.1

def pieces_xml(n: int) -> str:
    """MuJoCo object with ``n`` convex pieces, in the DGN_5k coacd.xml style."""
    assets = "\n".join(f'    <mesh name="convex_piece_{i:03d}.obj" file="meshes/convex_piece_{i:03d}.obj"/>'
                       for i in range(n))
    geoms = "\n".join(
        f'      <geom name="object_visual_{i}" type="mesh" contype="0" conaffinity="0" density="0" '
        f'mesh="convex_piece_{i:03d}.obj"/>\n      <geom name="object_collision_{i}" type="mesh" '
        f'mesh="convex_piece_{i:03d}.obj"/>' for i in range(n))
    return (f'<mujoco model="MuJoCo Model">\n  <compiler angle="radian" meshdir="."/>\n  <asset>\n{assets}\n'
            f'  </asset>\n  <worldbody>\n    <body name="object">\n{geoms}\n    </body>\n  </worldbody>\n</mujoco>\n')


def pose7_from_matrix(T: np.ndarray) -> np.ndarray:
    """4x4 -> [x, y, z, qw, qx, qy, qz] (MuJoCo order)."""
    T = np.asarray(T, dtype=np.float64)
    quat = R.from_matrix(T[:3, :3]).as_quat(scalar_first=True)
    if quat[0] < 0:
        quat = -quat
    return np.concatenate([T[:3, 3], quat])


def matrix_from_pose7(pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64)
    T = np.eye(4)
    T[:3, :3] = R.from_quat(pose[3:7], scalar_first=True).as_matrix()
    T[:3, 3] = pose[:3]
    return T


@dataclass
class ContactSet:
    hand_cbody: list[str]
    hand_cpn_w: np.ndarray  # (N, 6) hand points + outward hand normals
    obj_cpn_w: np.ndarray  # (N, 6) object points + outward object normals
    required_cbody: list[list[str]]
    distance: np.ndarray  # (N,) keypoint-to-surface distance [m]


class HandKit:
    """Hand model, keypoints and body groups of one Dexonomy hand directory."""

    def __init__(self, hand_dir: str | Path, side: str = "right"):
        hand_dir = Path(hand_dir)
        self.xml = hand_dir / f"{side}.xml"
        self.model = mujoco.MjModel.from_xml_path(str(self.xml))
        self.data = mujoco.MjData(self.model)
        self.prefix = side[0] + "_"
        m = self.model
        self.joint_names = [m.joint(j).name for j in range(m.njnt)]
        ctrl = {m.joint(int(m.actuator_trnid[a, 0])).name: m.actuator_ctrlrange[a] for a in range(m.nu)}
        lo = m.jnt_range[:, 0] + JOINT_LIMIT_MARGIN
        hi = m.jnt_range[:, 1] - JOINT_LIMIT_MARGIN
        self.lo = np.array([max(lo[j], ctrl[n][0]) for j, n in enumerate(self.joint_names)])
        self.hi = np.array([min(hi[j], ctrl[n][1]) for j, n in enumerate(self.joint_names)])
        self.keypoints = {b: np.asarray(v, dtype=np.float64) for b, v in load_yaml(str(hand_dir / "keypoint.yaml")).items()}
        self.body_group = load_yaml(str(hand_dir / "body_group.yaml"))["body_group"]
        self.tip_sites = [m.site(f"{self.prefix}{d}_tip").id for d in ("thumb", "index_finger", "middle_finger")]

    # ------------------------------------------------------------------ joints
    def joints_from_named(self, named: dict) -> np.ndarray:
        """Joint vector in model order from names with or without side prefix."""
        q = np.zeros(len(self.joint_names))
        for i, name in enumerate(self.joint_names):
            short = name.removeprefix(self.prefix)
            if name in named:
                q[i] = named[name]
            elif short in named:
                q[i] = named[short]
            else:
                raise KeyError(f"joint {short} missing")
        return q

    def named_joints(self, q: np.ndarray) -> dict:
        return {n.removeprefix(self.prefix): float(v) for n, v in zip(self.joint_names, q)}

    def clamp(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Clamp into the effective joint range; return (clamped, change)."""
        qc = np.clip(q, self.lo, self.hi)
        return qc, qc - q

    # -------------------------------------------------------------- kinematics
    def _fk(self, q: np.ndarray):
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)

    def keypoints_world(self, T_world_wrist: np.ndarray, q: np.ndarray):
        """[(body, index, point, normal)] of every keypoint in the world."""
        self._fk(q)
        rot_w, t_w = T_world_wrist[:3, :3], T_world_wrist[:3, 3]
        out = []
        for body, kps in self.keypoints.items():
            bid = self.model.body(body).id
            rot_b, t_b = self.data.xmat[bid].reshape(3, 3), self.data.xpos[bid]
            for k, kp in enumerate(kps):
                p = rot_w @ (rot_b @ kp[:3] + t_b) + t_w
                n = rot_w @ (rot_b @ kp[3:])
                out.append((body, k, p, n))
        return out

    def pinch_point(self, T_world_wrist: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Mean of the thumb, index and middle fingertip sites in the world."""
        self._fk(q)
        p = np.mean([self.data.site_xpos[s] for s in self.tip_sites], axis=0)
        return T_world_wrist[:3, :3] @ p + T_world_wrist[:3, 3]

    # ---------------------------------------------------------------- contacts
    def contact_set(self, obj_world: trimesh.Trimesh, T_world_wrist: np.ndarray, q: np.ndarray,
                    near: float = 0.02, far: float = 0.10, facing: float = 0.3,
                    rule: str = "per_digit") -> ContactSet:
        """Contacts GraspADMM should close.

        ``per_digit``: every body within ``near`` plus, for each finger and the
        thumb, its nearest body within ``far`` (closing the whole hand onto the
        object).  ``ray``: as ``per_digit``, but a keypoint's object point is
        where the ray along its outward normal enters the object (if within
        ``far``), i.e. where the pad lands when pressed along its own normal;
        this keeps a side-facing thumb on the far side instead of sending all
        digits to the nearest (top) surface.  ``near``: bodies within ``near``
        only, plus the nearest thumb and other finger within ``far``.
        """
        kps = self.keypoints_world(T_world_wrist, q)
        pts = np.array([k[2] for k in kps])
        closest, dist, tri = trimesh.proximity.closest_point(obj_world, pts)
        n_obj = obj_world.face_normals[tri]
        if rule == "ray":
            # Where each pad would land pressing along its own normal: the ray
            # from the keypoint along its outward normal into the object.
            dirs = np.array([k[3] for k in kps])
            hit_pts, hit_ray, hit_tri = obj_world.ray.intersects_location(pts, dirs, multiple_hits=False)
            for h, i, t in zip(hit_pts, hit_ray, hit_tri):
                if np.linalg.norm(h - pts[i]) <= far:
                    closest[i], dist[i], n_obj[i] = h, np.linalg.norm(h - pts[i]), obj_world.face_normals[t]
        best = {}
        for (body, idx, p, n), c, d, no in zip(kps, closest, dist, n_obj):
            if n @ no > -facing:  # the hand normal must point into the object
                continue
            if body not in best or d < best[body][1]:
                best[body] = (idx, d, p, n, c, no)
        chosen = [b for b, v in best.items() if v[1] <= near]
        palm_group = len(self.body_group) - 1
        thumb_group = next(g for g, members in enumerate(self.body_group) if any("thumb" in b for b in members))
        if rule in ("per_digit", "ray"):
            for g, members in enumerate(self.body_group[:palm_group]):
                cands = [(best[b][1], b) for b in members if b in best and best[b][1] <= far]
                if cands and not any(b in chosen for b in members):
                    chosen.append(min(cands)[1])
        elif rule == "near":
            def group_of(body):
                return next((g for g, members in enumerate(self.body_group) if body in members), None)

            for want in ("thumb", "finger"):
                def wanted(b):
                    g = group_of(b)
                    return g == thumb_group if want == "thumb" else g not in (thumb_group, palm_group)
                if not any(wanted(b) for b in chosen):
                    cands = [(v[1], b) for b, v in best.items() if wanted(b) and v[1] <= far]
                    if cands:
                        chosen.append(min(cands)[1])
        else:
            raise ValueError(f"unknown contact rule {rule!r}")
        hand_cpn, obj_cpn, dists = [], [], []
        for b in chosen:
            idx, d, p, n, c, no = best[b]
            hand_cpn.append(np.concatenate([p, n]))
            obj_cpn.append(np.concatenate([c, no]))
            dists.append(d)
        required = []
        for members in self.body_group:
            sel = [b for b in members if b in chosen]
            if sel:
                required.append(sel)
        return ContactSet(chosen, np.array(hand_cpn).reshape(-1, 6), np.array(obj_cpn).reshape(-1, 6),
                          required, np.array(dists))


# ------------------------------------------------------------------- objects
def build_object(mesh: trimesh.Trimesh | str | Path, name: str, out_root: str | Path,
                 T_world_object: np.ndarray | None = None, table_z: float | None = None,
                 tag: str | None = None, pieces: str = "parts", ceiling_z: float | None = None) -> dict:
    """Write a Dexonomy object (object frame kept) and its scene config; return
    paths and the collision geometry posed in the world (``hull_world``).

    ``pieces="hull"``: one convex hull of the whole mesh.  ``"parts"``: one
    convex hull per connected part of the mesh (e.g. a mouse body, the cable
    loops around it and its dangling plug), so a far-away part does not
    inflate the object.  The query mesh (``file_path``: init contacts, ADMM
    projections) is the union of the collision pieces, which is what MuJoCo
    collides with.  Layout follows DGN_5k (processed_data/<name>/...,
    scene_cfg/<name>/<scene>/<tag>.npy).  With ``table_z`` the scene also holds
    a horizontal plane at that height.
    """
    out_root = Path(out_root)
    if not isinstance(mesh, trimesh.Trimesh):
        mesh = trimesh.load(str(mesh), force="mesh", process=False)
    if pieces == "hull":
        hulls = [trimesh.convex.convex_hull(mesh.vertices)]
    elif pieces == "parts":
        hulls = [trimesh.convex.convex_hull(p.vertices) for p in mesh.split(only_watertight=False)
                 if len(p.vertices) >= 4]
        hulls.sort(key=lambda h: -h.volume)
    else:
        raise ValueError(f"unknown pieces mode {pieces!r}")
    for h in hulls:
        h.fix_normals()
    union = trimesh.util.concatenate(hulls)
    # Mass properties from the largest piece only would ignore the rest; the
    # pieces of a "parts" object overlap little, so their sum is used.
    volume = float(sum(h.volume for h in hulls))
    com = np.sum([h.center_mass * h.volume for h in hulls], axis=0) / volume
    T = np.eye(4) if T_world_object is None else np.asarray(T_world_object, dtype=np.float64)
    pdir = out_root / "processed_data" / name
    for sub in ["mesh", "info", "urdf/meshes"]:
        (pdir / sub).mkdir(parents=True, exist_ok=True)
    union.export(pdir / "mesh" / "simplified.obj")
    for i, h in enumerate(hulls):
        h.export(pdir / "urdf" / "meshes" / f"convex_piece_{i:03d}.obj")
    (pdir / "urdf" / "coacd.xml").write_text(pieces_xml(len(hulls)))
    info = {"gravity_center": com.tolist(), "scale": 1.0, "density": 1.0, "mass": volume,
            "note": f"{pieces}: {len(hulls)} convex piece(s) of the source mesh in its own frame"}
    (pdir / "info" / "simplified.json").write_text(json.dumps(info, indent=1))
    if table_z is not None and ceiling_z is not None:
        raise ValueError("a table and a ceiling: the scene holds one plane")
    scene = "table" if table_z is not None else "ceiling" if ceiling_z is not None else "floating"
    tag = tag or "scale100"
    sdir = out_root / "scene_cfg" / name / scene
    sdir.mkdir(parents=True, exist_ok=True)
    rel = Path("../../../processed_data") / name
    cfg = {
        "scene": {
            name: {
                "file_path": str(rel / "mesh" / "simplified.obj"),
                "info_path": str(rel / "info" / "simplified.json"),
                "pose": pose7_from_matrix(T),
                "scale": np.ones(3),
                "type": "rigid_object",
                "xml_path": str(rel / "urdf" / "coacd.xml"),
            }
        },
        "scene_id": f"{name}/{scene}/{tag}",
        "task": {"obj_name": name, "type": "force_closure"},
    }
    if table_z is not None:
        cfg["scene"]["table"] = {"type": "plane", "pose": np.array([0, 0, float(table_z), 1, 0, 0, 0]),
                                 "size": np.array([0.0, 0.0, 1.0])}
    if ceiling_z is not None:  # a horizontal plane facing down (half a turn about x): solid above ceiling_z
        cfg["scene"]["table"] = {"type": "plane", "pose": np.array([0, 0, float(ceiling_z), 0, 1, 0, 0]),
                                 "size": np.array([0.0, 0.0, 1.0])}
    scene_path = sdir / f"{tag}.npy"
    np.save(scene_path, cfg)
    hull_world = union.copy()
    hull_world.apply_transform(T)
    return {"scene_path": scene_path, "scene_id": cfg["scene_id"], "hull_world": hull_world,
            "com_world": T[:3, :3] @ com + T[:3, 3], "pose": cfg["scene"][name]["pose"], "pieces": len(hulls)}


# ------------------------------------------------------------------ records
def init_record(hand: HandKit, obj: dict, T_world_wrist: np.ndarray, q: np.ndarray, tmpl_name: str,
                prior_qpos: np.ndarray | None = None, near: float = 0.02, far: float = 0.10,
                scene_path_str: str | None = None, rule: str = "per_digit") -> tuple[dict, ContactSet]:
    """One GraspADMM init record for a hand pose (joints already clamped)."""
    cs = hand.contact_set(obj["hull_world"], T_world_wrist, q, near=near, far=far, rule=rule)
    qpos = np.concatenate([pose7_from_matrix(T_world_wrist), q]).astype(np.float32)
    record = {
        "hand_name": "wuji" if hand.prefix == "r_" else "wuji_left",
        "tmpl_name": tmpl_name,
        "hand_cbody": list(cs.hand_cbody),
        "required_cbody": cs.required_cbody,
        "grasp_qpos": qpos[None],
        "obj_cpn_w": cs.obj_cpn_w.astype(np.float32),
        "hand_cpn_w": cs.hand_cpn_w.astype(np.float32),
        "ext_center": np.asarray(obj["com_world"], dtype=np.float32),
        "ext_wrench": np.zeros(6, dtype=np.float32),
        "scene_path": scene_path_str if scene_path_str is not None else str(obj["scene_path"]),
        "n_evo": np.zeros(1, dtype=np.float32),
        "obj_pose": np.asarray(obj["pose"], dtype=np.float32),
        "obj_scale": np.ones(3, dtype=np.float32),
    }
    if prior_qpos is not None:
        record["prior_qpos"] = np.asarray(prior_qpos, dtype=np.float32)
    return record, cs


def jitter(T: np.ndarray, q: np.ndarray, rng: np.random.Generator, trans_sigma: float = 0.005,
           rot_sigma_deg: float = 5.0, joint_sigma: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Random wrist translation/rotation (about the wrist origin) and joint noise."""
    Tj = np.array(T, dtype=np.float64)
    Tj[:3, 3] += rng.normal(0.0, trans_sigma, 3)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = np.radians(rng.normal(0.0, rot_sigma_deg))
    Tj[:3, :3] = R.from_rotvec(axis * angle).as_matrix() @ Tj[:3, :3]
    return Tj, q + rng.normal(0.0, joint_sigma, len(q))


def place_pinch_over_top(hand: HandKit, obj: dict, T_world_wrist: np.ndarray, q: np.ndarray,
                         above: float = 0.005) -> np.ndarray:
    """Keep the wrist orientation and joints; translate the wrist so the pinch
    point (mean of thumb/index/middle tips) is ``above`` over the object's top
    at the horizontal position of its centre of mass (``obj`` from build_object)."""
    hull_world, com = obj["hull_world"], obj["com_world"]
    origin = np.array([[com[0], com[1], hull_world.bounds[1][2] + 0.1]])
    hits, _, _ = hull_world.ray.intersects_location(origin, np.array([[0.0, 0.0, -1.0]]), multiple_hits=False)
    top = hits[0] if len(hits) else np.array([com[0], com[1], hull_world.bounds[1][2]])
    target = top + np.array([0.0, 0.0, above])
    T = np.array(T_world_wrist, dtype=np.float64)
    T[:3, 3] += target - hand.pinch_point(T, q)
    return T


def pose_change(T_ref: np.ndarray, T: np.ndarray) -> tuple[float, float]:
    """Wrist translation [m] and rotation [deg] between two 4x4 poses."""
    dt = float(np.linalg.norm(T[:3, 3] - T_ref[:3, 3]))
    dr = float(np.degrees(np.linalg.norm(R.from_matrix(T[:3, :3] @ T_ref[:3, :3].T).as_rotvec())))
    return dt, dr
