"""Port the official Sharpa Wave high-fidelity right-hand MJCF into a collision-only Dexonomy hand asset.

Source: sharpa-urdf-usd-xml (wave_01/sharpa_wave_high_fidelity/right_sharpa_wave_high_fidelity/right_sharpa_wave.xml),
the V6 model with 56 convex collision hulls (5 elastomer pads on the distal phalanges). The port keeps the body tree,
inertials, joints, actuators, collision exclusions and every collision geom (group 3) with its official friction and
solref; it drops the visual geoms, their meshes, materials and textures, and copies the 56 hull meshes next to the
written ``right.xml``.

    python assets/hand/sharpa_hifi/port_official_mjcf.py --source .../right_sharpa_wave.xml
"""

from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / "right.xml")
    args = parser.parse_args()
    tree = ET.parse(args.source)
    root = tree.getroot()
    collision_meshes = set()
    for parent in root.iter():
        for geom in list(parent.findall("geom")):
            if geom.get("group") == "3":
                collision_meshes.add(geom.get("mesh"))
            elif parent.tag == "body":
                parent.remove(geom)
    asset = root.find("asset")
    for child in list(asset):
        if child.tag in ("texture", "material") or (child.tag == "mesh" and child.get("name") not in collision_meshes):
            asset.remove(child)
    for tag in ("visual",):
        for node in root.findall(tag):
            root.remove(node)
    compiler = root.find("compiler")
    compiler.set("meshdir", "meshes")
    compiler.attrib.pop("texturedir", None)
    mesh_dir = args.output.parent / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    src_dir = args.source.parent / "Mujoco" / "meshes"
    for mesh in asset.findall("mesh"):
        shutil.copy2(src_dir / mesh.get("file"), mesh_dir / mesh.get("file"))
    if len(collision_meshes) != 56:
        raise RuntimeError(f"expected 56 collision hulls, found {len(collision_meshes)}")
    ET.indent(tree, space="  ")
    tree.write(args.output, encoding="unicode")
    print(f"wrote {args.output}: {len(collision_meshes)} collision hulls")


if __name__ == "__main__":
    main()
