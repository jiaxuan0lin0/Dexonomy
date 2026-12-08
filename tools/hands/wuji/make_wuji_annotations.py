#!/usr/bin/env python3
"""Write body_group.yaml, skeleton.yaml and keypoint.yaml for the Wuji hand.

Everything is derived from the hand model built by ``build_wuji_hand.py``:

* Keypoints (contact candidates, ``[x, y, z, nx, ny, nz]`` in the body frame,
  outward normal) are ray hits on the body's first collision mesh, i.e. on
  exactly the surface MuJoCo collides with and Dexonomy projects onto.  In
  every finger/thumb body frame the link extends along -z from its joint, +y
  is the palmar (pad) side and +x the radial (thumb) side; in the palm frame
  +y is the palm normal.  The official left hand is the right one mirrored in
  y, so there the palmar side is -y and the same rays are mirrored.  Per
  finger/thumb link the order is

    0 palmar centre, 1 palmar proximal, 2 palmar distal,
    3 palmar radial offset, 4 palmar ulnar offset,
    5 radial side, 6 ulnar side, (distal only) 7 fingertip end,

  and the palm keypoints lie on the palm's first collision piece:
    0 palm centre, then +x / -x offsets of 4 mm and +z (towards the wrist)
    / -z (towards the fingers) offsets of 8 mm.

* Skeleton segments join consecutive joint centres (child body offsets) inside
  each link; distal links are omitted as in the Sharpa/Shadow skeletons.  Palm
  segments run from each finger's MCP joint towards the wrist through the
  middle of the palm thickness and stop 3 mm inside the palm collision pieces.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
import trimesh

FINGERS = ["index_finger", "middle_finger", "ring_finger", "pinky"]
DIGITS = FINGERS + ["thumb"]
# Palm contact centre (palm frame, metres): middle of the first palm collision
# piece, under the middle-finger ray halfway between the knuckles and the palm centre.
PALM_CENTRE_XZ = (-0.0055, -0.055)


def body_meshes(model: mujoco.MjModel, xml_dir: Path, body: str) -> list[trimesh.Trimesh]:
    """Collision meshes of a body in its body frame, in geom order."""
    bid = model.body(body).id
    out = []
    for g in np.flatnonzero(model.geom_bodyid == bid):
        if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
            continue
        mid = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[mid]: model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        f = model.mesh_face[model.mesh_faceadr[mid]: model.mesh_faceadr[mid] + model.mesh_facenum[mid]]
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[g])
        out.append(trimesh.Trimesh(v @ rot.reshape(3, 3).T + model.geom_pos[g], f))
    return out


def ray_hit(mesh: trimesh.Trimesh, origin, direction):
    origin = np.asarray(origin, float)[None]
    direction = np.asarray(direction, float)[None]
    locs, _, tri = mesh.ray.intersects_location(origin, direction, multiple_hits=False)
    if len(locs) == 0:
        raise RuntimeError(f"ray {origin} {direction} missed")
    return np.concatenate([locs[0], mesh.face_normals[tri[0]]])


def link_keypoints(mesh: trimesh.Trimesh, length: float, distal: bool, s: float) -> list[np.ndarray]:
    """``s`` is the palmar direction along y: +1 for the right hand, -1 for the
    left hand (the official left model is the right one mirrored in y)."""
    far = 0.06
    zc = -0.5 * length
    pts = [
        ray_hit(mesh, [0, s * far, zc], [0, -s, 0]),
        ray_hit(mesh, [0, s * far, -0.25 * length], [0, -s, 0]),
        ray_hit(mesh, [0, s * far, -0.75 * length], [0, -s, 0]),
        ray_hit(mesh, [0.004, s * far, zc], [0, -s, 0]),
        ray_hit(mesh, [-0.004, s * far, zc], [0, -s, 0]),
        ray_hit(mesh, [far, s * 0.002, zc], [-1, 0, 0]),
        ray_hit(mesh, [-far, s * 0.002, zc], [1, 0, 0]),
    ]
    if distal:
        pts.append(ray_hit(mesh, [0, s * 0.003, -far], [0, 0, 1]))
    return pts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--hand-dir", type=Path, default=Path("assets/hand/wuji"))
    parser.add_argument("--side", choices=["right", "left"], default="right")
    args = parser.parse_args()

    xml = args.hand_dir / f"{args.side}.xml"
    model = mujoco.MjModel.from_xml_path(str(xml))
    p = args.side[0]
    s = 1.0 if args.side == "right" else -1.0

    def child_offset(body: str) -> np.ndarray:
        bid = model.body(body).id
        kids = [b for b in range(model.nbody) if model.body_parentid[b] == bid
                and not model.body(b).name.endswith("tip_sensor_frame")]
        assert len(kids) == 1, body
        return model.body_pos[kids[0]].copy()

    # ---------------------------------------------------------------- keypoints
    keypoints: dict[str, list[np.ndarray]] = {}
    for digit in DIGITS:
        for link in ["proximal_abd", "middle", "distal"]:
            body = f"{p}_{digit}_{link}"
            mesh = body_meshes(model, xml.parent, body)[0]
            if link == "distal":
                length = -mesh.bounds[0][2]  # fingertip end along -z
            else:
                length = -child_offset(body)[2]
            keypoints[body] = link_keypoints(mesh, length, distal=(link == "distal"), s=s)
    palm = f"{p}_wrist"
    pieces = body_meshes(model, xml.parent, palm)
    union = trimesh.util.concatenate(pieces)
    palm_kp = []
    for dx, dz in [(0, 0), (0.004, 0), (-0.004, 0), (0, 0.008), (0, -0.008)]:
        x, z = PALM_CENTRE_XZ[0] + dx, PALM_CENTRE_XZ[1] + dz
        hit = ray_hit(union, [x, s * 0.08, z], [0, -s, 0])
        on_first = abs(trimesh.proximity.signed_distance(pieces[0], hit[None, :3])[0]) < 1e-5
        if on_first:
            palm_kp.append(ray_hit(pieces[0], [x, s * 0.08, z], [0, -s, 0]))
        else:
            print(f"palm keypoint at x={x:.3f} z={z:.3f} is not on the first palm piece; skipped")
    keypoints[palm] = palm_kp

    def fmt_rows(rows):
        return "\n".join("  - [" + ", ".join(f"{v:.6f}" for v in r) + "]" for r in rows)

    header = [
        "# Contact keypoints [x, y, z, nx, ny, nz] in each body frame (outward normals),",
        "# generated by tools/hands/wuji/make_wuji_annotations.py on the collision meshes.",
        "# Finger/thumb links: 0 palmar centre, 1 palmar proximal, 2 palmar distal,",
        "# 3 palmar radial offset, 4 palmar ulnar offset, 5 radial side, 6 ulnar side,",
        "# 7 fingertip end (distal links only).  Palmar = +y (right hand) or -y (left hand).",
        "# Palm (first collision piece): 0 centre, 1 +x (radial, 4 mm), 2 -x (ulnar, 4 mm),",
        "# 3 +z (towards the wrist, 8 mm), 4 -z (towards the fingers, 8 mm).",
    ]
    text = header[:]
    for body, rows in keypoints.items():
        text.append(f"{body}:")
        text.append(fmt_rows(rows))
    (args.hand_dir / "keypoint.yaml").write_text("\n".join(text) + "\n")

    # ----------------------------------------------------------------- skeleton
    skt = [
        "# Collision skeleton: each row is [start_x, start_y, start_z, end_x, end_y, end_z]",
        "# in the body frame, generated by tools/hands/wuji/make_wuji_annotations.py.",
        "# Links run from their joint centre to the next joint centre; distal links are",
        "# omitted as in the Sharpa/Shadow skeletons.",
        "",
        "# Palm: one segment per finger ray, from the MCP joint towards the wrist.",
        f"{palm}:",
    ]
    margin = 0.003
    for finger in FINGERS:
        start = model.body_pos[model.body(f"{p}_{finger}_proximal").id].copy()
        x = start[0]

        def palm_span(xq, zq):
            """Palmar and dorsal surface heights of the palm at (xq, zq), or None."""
            try:
                return (ray_hit(union, [xq, 0.08, zq], [0, -1, 0])[1],
                        ray_hit(union, [xq, -0.08, zq], [0, 1, 0])[1])
            except RuntimeError:
                return None

        # Walk towards the wrist (+z) through the middle of the palm thickness and
        # keep the last point that is >= margin away from every palm surface.
        end = None
        for z in np.arange(start[2], 0.01, 0.001):
            span = palm_span(x, z)
            inside = (span is not None and span[0] - span[1] >= 2 * margin
                      and all(palm_span(x + dx, z + dz) is not None
                              for dx, dz in [(margin, 0), (-margin, 0), (0, margin), (0, -margin)]))
            if not inside:
                if end is not None:
                    break
                continue
            end = np.array([x, 0.5 * (span[0] + span[1]), z])
        if end is None:
            raise RuntimeError(f"no palm segment for {finger}")
        seg_start = np.array([start[0], start[1], start[2]])
        skt.append("  - [" + ", ".join(f"{v:.5f}" for v in np.concatenate([seg_start, end])) + "]")
    for digit in DIGITS:
        skt.append("")
        for link in ["proximal", "proximal_abd", "middle"]:
            body = f"{p}_{digit}_{link}"
            end = child_offset(body)
            skt.append(f"{body}:")
            skt.append("  - [" + ", ".join(f"{v:.5f}" for v in np.concatenate([np.zeros(3), end])) + "]")
    (args.hand_dir / "skeleton.yaml").write_text("\n".join(skt) + "\n")

    # --------------------------------------------------------------- body group
    names = {"index_finger": "Index finger", "middle_finger": "Middle finger", "ring_finger": "Ring finger",
             "pinky": "Pinky finger", "thumb": "Thumb"}
    grp = ["body_group:"]
    for digit in DIGITS:
        grp.append(f"  # {names[digit]}")
        grp.append(f"  - [{p}_{digit}_proximal_abd, {p}_{digit}_middle, {p}_{digit}_distal]")
        grp.append("")
    grp.append("  # Palm -- must remain the last group")
    grp.append(f"  - [{palm}]")
    (args.hand_dir / "body_group.yaml").write_text("\n".join(grp) + "\n")
    print("keypoints per body:", {k: len(v) for k, v in keypoints.items()})


if __name__ == "__main__":
    main()
