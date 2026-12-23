#!/usr/bin/env python3
"""Build the ``sharpa_rl`` hand: the Sharpa MJCF with the RL project's joint limits and drive gains.

    python tools/hands/build_sharpa_rl_hand.py \
        --rl-repo <dexecute> \
        --mit-usd <dexecute>/assets/sharpa_wave/.../right_sharpa_wave_with_float_base_MITmode.usda

Sources, all read from the RL repository (https://github.com/jiaxuan0lin0/dexecute, a commit with the
``assets/sharpa_wave`` submodule, for example its ``physx`` branch):

* joint ranges: the project's *soft* (command) profile,
  ``manipulation.sharpa_joint_limits.sharpa_joint_limits_rad(kind="soft")`` (firmware v3.0.11 soft table, pinky CMC
  max 15 deg).  A generated grasp must be a pose the policy can command, so the soft range is both the MuJoCo joint
  range and the actuator ctrlrange;
* kp, kd and armature: the official MIT-mode USD that the RL hand actuator reads (``IdealPDActuatorCfg`` with
  ``stiffness=None``): angular drive stiffness and damping are authored per degree and converted to per radian;
* coupled side (AA) soft limits: the firmware tables ``assets/sharpa_joint_limits/wave_v3.0.11_coupled_side_tables.json``
  (rule in ``manipulation/sharpa_coupled_limits.py``), written to the sidecar ``right_dexonomy.json`` that
  :mod:`dexonomy.sim.mujoco_env` applies.

Everything else (geometry, masses, frictionloss, passive damping, effort limits) is the existing
``assets/hand/sharpa/right.xml``; templates and annotations are copied unchanged.  The original ``sharpa`` hand is not
modified, so earlier runs stay reproducible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
COPIED = ("body_group.yaml", "keypoint.yaml", "skeleton.yaml", "init_tmpl", "raw_anno")
SIDECAR_SCHEMA = "dexonomy_hand_sidecar_v1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def fmt(value: float) -> str:
    return repr(float(value))


def read_usd_drives(usd_path: Path, names: tuple[str, ...]) -> dict[str, tuple[float, float, float]]:
    """(kp [N m/rad], kd [N m s/rad], armature [kg m^2]) of each hand joint from the composed MIT USD."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    drives = {}
    for prim in stage.Traverse():
        if not (prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName() in names):
            continue
        drive = UsdPhysics.DriveAPI(prim, "angular")
        armature = prim.GetAttribute("physxJoint:armature")
        values = (drive.GetStiffnessAttr().Get(), drive.GetDampingAttr().Get(), armature.Get() if armature else None)
        if any(value is None or not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError(f"{prim.GetPath()}: incomplete MIT drive {values}")
        per_rad = 180.0 / math.pi
        drives[prim.GetName()] = (values[0] * per_rad, values[1] * per_rad, float(values[2]))
    if set(drives) != set(names):
        raise ValueError(f"MIT USD lacks drives for {sorted(set(names) - set(drives))}")
    return drives


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rl-repo", type=Path, required=True)
    parser.add_argument("--mit-usd", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=REPO / "assets/hand/sharpa")
    parser.add_argument("--out", type=Path, default=REPO / "assets/hand/sharpa_rl")
    args = parser.parse_args(argv)

    rl_repo = args.rl_repo.resolve()
    sys.path.insert(0, str(rl_repo))
    from manipulation.sharpa_hand import SHARPA_JOINT_NAMES
    from manipulation import sharpa_joint_limits as limits_mod
    from manipulation import sharpa_coupled_limits as coupled_mod

    names = tuple(SHARPA_JOINT_NAMES)
    soft = dict(zip(names, limits_mod.sharpa_joint_limits_rad(names, kind="soft")))
    hard = dict(zip(names, limits_mod.sharpa_joint_limits_rad(names, kind="hard")))
    drives = read_usd_drives(args.mit_usd, names)
    tables = coupled_mod.sharpa_coupled_side_tables()

    base_xml = args.base / "right.xml"
    tree = ET.parse(base_xml, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    root = tree.getroot()
    joints = {j.get("name"): j for j in root.iter("joint") if j.get("name") in names}
    actuators = {a.get("joint"): a for a in root.iter("general") if a.get("joint") in names}
    if set(joints) != set(names) or set(actuators) != set(names):
        raise ValueError("base MJCF must have one joint and one position actuator per Sharpa joint")
    for name in names:
        lo, hi = soft[name]
        kp, kd, armature = drives[name]
        joints[name].set("range", f"{fmt(lo)} {fmt(hi)}")
        joints[name].set("armature", fmt(armature))
        actuator = actuators[name]
        actuator.set("ctrlrange", f"{fmt(lo)} {fmt(hi)}")
        actuator.set("gainprm", fmt(kp))
        # biasprm[2] < 0 is an absolute kv; a positive value would be read as a damping ratio.
        actuator.set("biasprm", f"0 {fmt(-kp)} {fmt(-kd)}")
    root.insert(0, ET.Comment(
        " Generated by tools/hands/build_sharpa_rl_hand.py from assets/hand/sharpa/right.xml: joint range and ctrlrange ="
        f" RL soft profile {limits_mod.SHARPA_JOINT_LIMIT_PROFILE}; kp, kd, armature = official MIT USD."
        " Coupled side limits and the joint-limit margin: right_dexonomy.json. Do not edit by hand. "))

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for item in COPIED:
        src, dst = args.base / item, out / item
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
    ET.indent(tree, space="  ")
    tree.write(out / "right.xml", encoding="unicode", xml_declaration=False)

    usd_repo = args.mit_usd.resolve().parents[3]  # .../assets/sharpa_wave
    sidecar = {
        "schema": SIDECAR_SCHEMA,
        # MuJoCo limit constraints are soft: with margin 0 a joint pressed to its limit overshoots by
        # ~0.015 deg and fails the exact limit filter (pilot 2026-11-09: 4/400 pass).  0.01 rad (0.57 deg)
        # keeps joints inside while using almost the whole range (191/400 pass; 0.1 rad: 134/400).
        "joint_limit_margin": 0.01,
        # No hand_geom_margin: the contact gap stays Dexonomy's 1 mm (as for DGN).  A zero gap added
        # ~90/400 pregrasp collision failures in the same pilot.
        "coupled_side_limits": {
            "rule": tables["rule"],
            "index_offset_deg": tables["index_offset_deg"],
            "entries_per_table": tables["entries_per_table"],
            # Side joints are held by the clamped PD target, so joint friction (frictionloss / kp, up to
            # ~0.8 deg) can leave them slightly outside; the firmware warns only beyond 3 deg.
            "check_tolerance_deg": 1.0,
            "pairs": [{k: pair[k] for k in ("key", "partner_joint", "side_joint", "entries")}
                      for pair in tables["pairs"]],
        },
        "values": {name: {"soft_range_rad": list(soft[name]), "hard_range_rad": list(hard[name]),
                          "kp": drives[name][0], "kd": drives[name][1], "armature": drives[name][2]}
                   for name in names},
        "source": {
            "rl_repo": "https://github.com/jiaxuan0lin0/dexecute",
            "rl_repo_commit": git(rl_repo, "rev-parse", "HEAD"),
            "joint_limit_profile": limits_mod.SHARPA_JOINT_LIMIT_PROFILE,
            "joint_limits_file_sha256": sha256(limits_mod.SHARPA_FIRMWARE_LIMITS_PATH),
            "coupled_profile": coupled_mod.SHARPA_COUPLED_JOINT_LIMIT_PROFILE,
            "coupled_tables_file_sha256": sha256(coupled_mod.SHARPA_COUPLED_LIMITS_PATH),
            "coupled_source_plugin_sha256": tables["source_plugin_sha256"],
            "mit_usd": str(args.mit_usd.resolve().relative_to(usd_repo)),
            "mit_usd_submodule_commit": git(usd_repo, "rev-parse", "HEAD"),
            "rl_repo_submodule_commit": git(rl_repo, "ls-tree", "HEAD", "assets/sharpa_wave").split()[2],
            "gain_conversion": "USD angular drive stiffness/damping are per degree; x 180/pi to per radian",
            "base_xml_sha256": sha256(base_xml),
        },
    }
    if sidecar["source"]["mit_usd_submodule_commit"] != sidecar["source"]["rl_repo_submodule_commit"]:
        raise ValueError("the MIT USD checkout is not the sharpa_wave commit the RL repository pins")
    (out / "right_dexonomy.json").write_text(json.dumps(sidecar, indent=1) + "\n")
    print(f"wrote {out}/right.xml and right_dexonomy.json (RL {sidecar['source']['rl_repo_commit'][:8]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
