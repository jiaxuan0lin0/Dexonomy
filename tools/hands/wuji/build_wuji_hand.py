#!/usr/bin/env python3
"""Build the Dexonomy model of the Wuji Hand 2 Beta 2 from its official MJCF.

The official description is treated as data; run this script with
``python -I`` so nothing next to the download can shadow an import::

    python -I tools/hands/wuji/build_wuji_hand.py \
        --official-root <download>/hand2/hand2_beta2/body --side right \
        --out-dir assets/hand/wuji --coacd-path <dir containing coacd>

Outputs below ``--out-dir``:

* ``meshes/<side>/<mesh>.STL``: official visual meshes, copied unchanged.
* ``meshes/<side>/collision/*.obj``: convex collision meshes.
* ``<side>.xml``: the hand model used by Dexonomy.

Changes with respect to the official model:

* Geoms are split into Dexonomy's ``visual`` (group 2, no contact) and
  ``collision`` (group 3) classes, as in ``assets/hand/sharpa/right.xml``.
* MuJoCo collides a mesh through its convex hull, while Dexonomy's ADMM
  projects hand contacts onto the raw mesh of a body's first collision geom.
  Every collision mesh is therefore already convex, so both agree:

  - finger and thumb links use the convex hull of their own mesh;
  - each distal link uses the hull of the distal shell together with its
    fingertip sensor cover, so the whole fingertip is one contact body (the
    ``*_tip_sensor_frame`` bodies keep their visual mesh only);
  - the palm is decomposed with CoACD, because its single hull would fill
    the ~6 mm deep palm hollow.  The piece under the palm centre is written
    first so that palm contacts project onto it.

* Position actuators follow the Dexonomy tutorial (kp=5, force range +-3 N m,
  damping ratio 0.9) and are written as ``general`` actuators like Sharpa's.
  The official per-joint ``actuatorfrcrange`` (0.2-2 N m) is dropped because
  it would override that force range.
* Flexion joints (finger mcp_flex/pip/dip, thumb mcp/ip; official range down
  to -1.047 rad) are limited to bending back at most 0.1 rad: their control
  range starts at -0.1 rad and their joint range at -0.2 rad.  Dexonomy gives
  every hand joint a 0.1 rad limit margin (``_add_hand``), so the joint limit
  acts at -0.1 rad, the same place as the control bound; restricting only the
  control range let contact forces in GraspADMM push joints below it.
* Extra contact exclusions remove link pairs whose convex hulls touch next to
  a joint (see ``EXTRA_EXCLUDES``).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

KP = 5.0
FORCE_LIMIT = 3.0
DAMP_RATIO = 0.9
FLEX_CTRL_LOWER = -0.1
# Limit margin Dexonomy assigns to every hand joint (dexonomy/sim/mujoco_env.py).
DEXONOMY_JOINT_MARGIN = 0.1
PALM_COACD_THRESHOLD = 0.05
PALM_COACD_MAX_HULLS = 16
# Palm-centre point (palm frame, metres) whose CoACD piece is written first.
PALM_ANCHOR_XZ = (-0.0055, -0.055)
# The official left hand is the right hand mirrored in y: its palm faces -y.
PALMAR_SIGN = {"right": 1.0, "left": -1.0}

# Pairs (without side prefix) whose collision hulls touch at rest or next to
# a joint, found by tools/hands/wuji/check_self_collision.py.
EXTRA_EXCLUDES: list[tuple[str, str]] = []


def is_flexion(joint: str) -> bool:
    return joint.endswith(("_mcp_flex", "_pip", "_dip", "thumb_mcp", "thumb_ip"))


def fmt(values) -> str:
    return " ".join(f"{float(v):.10g}" for v in np.atleast_1d(values))


def convex_hull(*meshes: trimesh.Trimesh) -> trimesh.Trimesh:
    points = np.concatenate([m.vertices for m in meshes], axis=0)
    hull = trimesh.convex.convex_hull(points)
    hull.fix_normals()
    return hull


def palm_pieces(palm: trimesh.Trimesh, coacd_path: str | None, palmar: float) -> list[trimesh.Trimesh]:
    if coacd_path:
        sys.path.insert(0, coacd_path)
    import coacd  # noqa: E402  (optional dependency, only needed here)

    coacd.set_log_level("error")
    parts = coacd.run_coacd(
        coacd.Mesh(palm.vertices, palm.faces),
        threshold=PALM_COACD_THRESHOLD,
        max_convex_hull=PALM_COACD_MAX_HULLS,
        preprocess_mode="auto",
        preprocess_resolution=100,
        resolution=2000,
        seed=0,
    )
    pieces = [convex_hull(trimesh.Trimesh(v, f)) for v, f in parts]

    # Put the piece under the palm centre first (Dexonomy projects palm
    # contacts onto a body's first collision geom); order the rest by volume.
    x, z = PALM_ANCHOR_XZ
    origin = np.array([[x, 0.1 * palmar, z]])
    hits, _, _ = palm.ray.intersects_location(origin, np.array([[0.0, -palmar, 0.0]]), multiple_hits=False)
    if len(hits) == 0:
        raise RuntimeError("palm anchor ray missed the palm")
    anchor = hits[0]
    dist = [abs(trimesh.proximity.signed_distance(p, anchor[None])[0]) for p in pieces]
    first = int(np.argmin(dist))
    rest = sorted((i for i in range(len(pieces)) if i != first), key=lambda i: -pieces[i].volume)
    return [pieces[first]] + [pieces[i] for i in rest]


def build_collision_meshes(official_root: Path, side: str, out_mesh_dir: Path, coacd_path: str | None) -> dict:
    """Write convex collision meshes; return {body: [collision mesh stems]}."""
    src = official_root / "meshes" / side
    col_dir = out_mesh_dir / "collision"
    col_dir.mkdir(parents=True, exist_ok=True)
    p = side[0]

    def load(name):
        return trimesh.load(src / f"{name}.STL", force="mesh")

    result: dict[str, list[str]] = {}
    pieces = palm_pieces(load(f"{p}_wrist"), coacd_path, PALMAR_SIGN[side])
    names = []
    for i, piece in enumerate(pieces):
        stem = f"{p}_wrist_col_{i:02d}"
        piece.export(col_dir / f"{stem}.obj")
        names.append(stem)
    result[f"{p}_wrist"] = names

    digits = ["thumb", "index_finger", "middle_finger", "ring_finger", "pinky"]
    for digit in digits:
        for link in ["proximal", "proximal_abd", "middle"]:
            body = f"{p}_{digit}_{link}"
            stem = f"{body}_col"
            convex_hull(load(body)).export(col_dir / f"{stem}.obj")
            result[body] = [stem]
        body = f"{p}_{digit}_distal"
        stem = f"{body}_col"
        convex_hull(load(body), load(f"{p}_{digit}_tip_sensor_frame")).export(col_dir / f"{stem}.obj")
        result[body] = [stem]
        result[f"{p}_{digit}_tip_sensor_frame"] = []
    return result


def write_xml(official_xml: Path, side: str, collision: dict, out_xml: Path) -> None:
    root = ET.parse(official_xml).getroot()
    worldbody = root.find("worldbody")
    p = side[0]
    mesh_files = {m.get("name"): m.get("file") for m in root.find("asset").findall("mesh")}

    lines: list[str] = []
    add = lines.append
    add(f'<mujoco model="wuji_hand2_beta2_{side}">')
    add("  <!-- Generated by tools/hands/wuji/build_wuji_hand.py from the official Wuji MJCF")
    add("       (wuji-hand2-description, hand2_beta2, rev 4c1073d). See the script docstring")
    add("       for every change with respect to the official model. -->")
    add(f'  <compiler angle="radian" meshdir="meshes/{side}/"/>')
    add("")
    add('  <option impratio="10" integrator="implicitfast" cone="elliptic"/>')
    add("")
    add("  <default>")
    add('    <default class="wuji">')
    add('      <joint armature="0.0002" damping="0"/>')
    add('      <site size="0.002" group="5" rgba="1 0 0 1"/>')
    add('      <general biastype="affine" biasprm="0 -1"/>')
    add('      <default class="visual">')
    add('        <geom type="mesh" contype="0" conaffinity="0" group="2" density="0" material="wuji_grey"/>')
    add('        <default class="visual_tip">')
    add('          <geom material="wuji_tip"/>')
    add("        </default>")
    add("      </default>")
    add('      <default class="collision">')
    add('        <geom type="mesh" group="3" density="0" rgba="0.2 0.6 0.2 0.25"/>')
    add("      </default>")
    add("    </default>")
    add("  </default>")
    add("")
    add("  <asset>")
    add('    <material name="wuji_grey" rgba="0.75 0.75 0.75 1"/>')
    add('    <material name="wuji_tip" rgba="0.55 0.78 0.95 1"/>')
    for name, file in mesh_files.items():
        add(f'    <mesh name="{name}" content_type="model/stl" file="{file}"/>')
    for body, stems in collision.items():
        for stem in stems:
            add(f'    <mesh name="{stem}" content_type="model/obj" file="collision/{stem}.obj"/>')
    add("  </asset>")
    add("")
    add("  <worldbody>")

    joints: list[tuple[str, float, float]] = []

    def emit_body(elem, depth):
        ind = "  " * depth
        name = elem.get("name")
        attrs = [f'name="{name}"']
        for key in ("pos", "quat"):
            if elem.get(key) is not None:
                attrs.append(f'{key}="{elem.get(key)}"')
        if depth == 2:
            attrs.append('childclass="wuji"')
        add(f"{ind}<body {' '.join(attrs)}>")
        inertial = elem.find("inertial")
        if inertial is not None:
            add(f"{ind}  <inertial " + " ".join(f'{k}="{v}"' for k, v in inertial.attrib.items()) + "/>")
        for joint in elem.findall("joint"):
            jname = joint.get("name")
            lo, hi = (float(v) for v in joint.get("range").split())
            jrange = joint.get("range")
            if is_flexion(jname):
                jrange = f"{max(lo, FLEX_CTRL_LOWER - DEXONOMY_JOINT_MARGIN):.6g} {hi:.6g}"
            jattrs = [f'name="{jname}"', f'pos="{joint.get("pos", "0 0 0")}"', f'axis="{joint.get("axis")}"',
                      f'range="{jrange}"']
            if joint.get("armature") is not None:
                jattrs.append(f'armature="{joint.get("armature")}"')
            add(f"{ind}  <joint {' '.join(jattrs)}/>")
            joints.append((jname, lo, hi))
        for geom in elem.findall("geom"):
            if geom.get("contype") == "0":  # official visual geom
                cls = "visual_tip" if name.endswith("tip_sensor_frame") else "visual"
                add(f'{ind}  <geom class="{cls}" mesh="{geom.get("mesh")}"/>')
        for stem in collision[name]:
            add(f'{ind}  <geom class="collision" mesh="{stem}"/>')
        for site in elem.findall("site"):
            add(f'{ind}  <site name="{site.get("name")}" pos="{site.get("pos")}"/>')
        for child in elem.findall("body"):
            emit_body(child, depth + 1)
        add(f"{ind}</body>")

    for body in worldbody.findall("body"):
        emit_body(body, 2)
    add("  </worldbody>")
    add("")
    add("  <contact>")
    excludes = [(e.get("body1"), e.get("body2")) for e in root.find("contact").findall("exclude")]
    excludes += [(f"{p}_{a}", f"{p}_{b}") for a, b in EXTRA_EXCLUDES]
    for b1, b2 in excludes:
        add(f'    <exclude body1="{b1}" body2="{b2}"/>')
    add("  </contact>")
    add("")
    add("  <!-- kp=5 and force range +-3 N m follow getting_started/1_annotation_tutorial.md;")
    add(f"       flexion joints are controlled from {FLEX_CTRL_LOWER} rad and their joint range starts at")
    add(f"       {FLEX_CTRL_LOWER - DEXONOMY_JOINT_MARGIN:g} rad, so with Dexonomy's {DEXONOMY_JOINT_MARGIN} rad limit margin they never bend back")
    add(f"       more than {-FLEX_CTRL_LOWER} rad. -->")
    add("  <actuator>")
    for jname, lo, hi in joints:
        if is_flexion(jname):
            lo = max(lo, FLEX_CTRL_LOWER)
        add(
            f'    <general name="{jname}" class="wuji" joint="{jname}" ctrlrange="{lo:.6g} {hi:.6g}" '
            f'gainprm="{KP:g}" biasprm="0 -{KP:g} {DAMP_RATIO:g}" forcerange="-{FORCE_LIMIT:g} {FORCE_LIMIT:g}"/>'
        )
    add("  </actuator>")
    add("</mujoco>")
    out_xml.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--side", choices=["right", "left"], default="right")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--coacd-path", default=None, help="extra sys.path entry providing coacd")
    parser.add_argument("--skip-meshes", action="store_true", help="only rewrite the XML")
    args = parser.parse_args()

    official_xml = args.official_root / "mjcf" / f"{args.side}.xml"
    out_mesh_dir = args.out_dir / "meshes" / args.side
    out_mesh_dir.mkdir(parents=True, exist_ok=True)
    root = ET.parse(official_xml).getroot()
    for mesh in root.find("asset").findall("mesh"):
        src = args.official_root / "meshes" / args.side / mesh.get("file")
        if not args.skip_meshes or not (out_mesh_dir / mesh.get("file")).exists():
            shutil.copyfile(src, out_mesh_dir / mesh.get("file"))

    if args.skip_meshes:
        p = args.side[0]
        col_dir = out_mesh_dir / "collision"
        collision = {}
        for body in root.iter("body"):
            name = body.get("name")
            if name.endswith("tip_sensor_frame"):
                collision[name] = []
            elif name == f"{p}_wrist":
                collision[name] = sorted(f.stem for f in col_dir.glob(f"{p}_wrist_col_*.obj"))
            else:
                collision[name] = [f"{name}_col"]
    else:
        collision = build_collision_meshes(args.official_root, args.side, out_mesh_dir, args.coacd_path)
    write_xml(official_xml, args.side, collision, args.out_dir / f"{args.side}.xml")
    print(f"wrote {args.out_dir / (args.side + '.xml')} with {sum(len(v) for v in collision.values())} collision meshes")


if __name__ == "__main__":
    main()
