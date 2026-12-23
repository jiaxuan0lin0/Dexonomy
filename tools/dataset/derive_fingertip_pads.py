#!/usr/bin/env python3
"""Fingertip pad centres for pack_training_dataset.py, from the RL repo's pad annotation.

    python tools/dataset/derive_fingertip_pads.py --annotation <palmar_contact_surfaces.json> \
        --hand-usd <hand USD with the elastomer bodies> [out.json]

Checks that the Dexonomy MJCF hand carries the same pad geometry as the RL
repo's USD hand, then expresses each pad centre in the MJCF distal-phalanx
(right_*_DP) frame:

1. The RL repo's palmar annotation (cooked collider vertices of the elastomer meshes)
   versus the STL files themselves: same frame?
2. At zero joint angles, the RL USD's right_*_elastomer bodies versus the elastomer
   mesh frames in the MJCF, both relative to the palm (right_hand_C_MC).
3. Pad centre per finger: area-weighted centroid of the palmar-labelled faces,
   projected onto that surface (STL frame).
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from pxr import Usd, UsdGeom

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--annotation", type=Path, required=True, help="palmar_contact_surfaces.json of the RL repo")
parser.add_argument("--hand-usd", type=Path, required=True, help="the RL repo's hand USD (right_*_elastomer bodies)")
parser.add_argument("--hand-xml", type=Path, default=Path(__file__).resolve().parents[2] / "assets/hand/sharpa/right.xml")
parser.add_argument("out", type=Path, nargs="?", help="write the pad centres to this JSON file")
args = parser.parse_args()

ANNOTATION = args.annotation
USD = args.hand_usd
HAND = args.hand_xml
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def quat_to_mat(q):  # w x y z
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def pad_centre(vertices, faces, labels):
    tri = vertices[faces[np.asarray(labels) == "palmar"]]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    centroid = (tri.mean(1) * area[:, None]).sum(0) / area.sum()
    surface = trimesh.Trimesh(vertices=tri.reshape(-1, 3), faces=np.arange(len(tri) * 3).reshape(-1, 3), process=False)
    point, distance, _ = trimesh.proximity.closest_point(surface, centroid[None])
    return point[0], float(distance[0])


annotation = json.loads(ANNOTATION.read_text())
mesh_of = {b["body_name"]: b["mesh"] for b in annotation["bodies"]}

# MJCF: elastomer mesh frame (as authored) relative to the palm at zero joints
spec = mujoco.MjSpec.from_file(str(HAND))
model = spec.compile()
data = mujoco.MjData(model)
mujoco.mj_kinematics(model, data)
mjcf = {}
for geom in spec.geoms:
    if geom.meshname.startswith("elastomer"):
        body = geom.parent.name
        finger = next(f for f in FINGERS if f"_{f}_" in body)
        b = model.body(body)
        r_body, t_body = data.xmat[b.id].reshape(3, 3), data.xpos[b.id]
        mjcf[finger] = {"body": body, "mesh": geom.meshname, "R": r_body @ quat_to_mat(geom.quat),
                        "t": t_body + r_body @ np.asarray(geom.pos), "stl_dir": HAND.parent / "../../../third_party/mujoco_menagerie/sharpa_wave/assets/right"}

# RL USD: elastomer body pose relative to the palm, rest pose
stage = Usd.Stage.Open(str(USD))
cache = UsdGeom.XformCache()
prims = {p.GetName(): p for p in stage.Traverse()}
palm = np.array(cache.GetLocalToWorldTransform(prims["right_hand_C_MC"])).T
results = {}
for finger in FINGERS:
    elastomer = np.array(cache.GetLocalToWorldTransform(prims[f"right_{finger}_elastomer"])).T
    rel = np.linalg.inv(palm) @ elastomer
    R_usd, t_usd = rel[:3, :3], rel[:3, 3]
    m = mjcf[finger]
    rot_err = np.degrees(np.arccos(np.clip((np.trace(m["R"].T @ R_usd) - 1) / 2, -1, 1)))
    stl_name = mesh_of[f"right_{finger}_elastomer"]
    cooked = annotation["meshes"][stl_name]
    vertices = np.asarray(cooked["vertices_local"], dtype=np.float64)
    stl = trimesh.load(m["stl_dir"] / stl_name, force="mesh")
    # both geometries in the palm frame at rest: annotation via the USD, STL via the MJCF
    annotated_palm = vertices @ R_usd.T + t_usd
    stl_palm = trimesh.Trimesh(stl.vertices @ m["R"].T + m["t"], stl.faces)
    off = trimesh.proximity.closest_point(stl_palm.convex_hull, annotated_palm)[1]
    centre, lift = pad_centre(vertices, np.asarray(cooked["faces"]), cooked["face_labels"])
    centre_palm = R_usd @ centre + t_usd
    b = model.body(m["body"])
    r_dp, t_dp = data.xmat[b.id].reshape(3, 3), data.xpos[b.id]
    centre_dp = r_dp.T @ (centre_palm - t_dp)
    results[finger] = {
        "mjcf_body": m["body"], "usd_vs_mjcf_frame_translation_mm": round(float(np.linalg.norm(t_usd - m["t"])) * 1000, 4),
        "usd_vs_mjcf_frame_rotation_deg": round(float(rot_err), 2),
        "annotation_vs_stl_in_palm_frame_mm": {"median": round(float(np.median(off)) * 1000, 3), "max": round(float(off.max()) * 1000, 3)},
        "pad_centre_in_dp_frame_m": centre_dp.tolist(), "centroid_projection_mm": round(lift * 1000, 3),
    }
print(json.dumps(results, indent=1))
if args.out:
    args.out.write_text(json.dumps({f: r["pad_centre_in_dp_frame_m"] for f, r in results.items()}, indent=1))
