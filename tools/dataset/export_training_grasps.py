#!/usr/bin/env python3
"""Export successful grasps as object-sharded npz files for RL training.

    python tools/dataset/export_training_grasps.py \
        --campaign output/production/sharpa_dgn_full_e10_catalog_v3_onegpu \
        --out output/datasets/sharpa_functional_grasp [--shards 0] [--workers 6]

Takes each family's last completed epoch and keeps only eval-successful
grasps.  Objects are dealt to --num-shards shards: all grasps of an object land
in one shard and every shard mixes object categories.  Writes shard_XXX.npz for
the requested shards (default: all) and index.json:

    palm_position_object_m       [N, 3]  float32  palm (right_hand_C_MC) position in the object frame, m
    palm_quaternion_object_xyzw  [N, 4]  float32  palm orientation in the object frame, x y z w, w >= 0
    hand_qpos_rad                [N, 22] float32  joint angles in index.json "joint_names" order
    object_name                  [N]     str
    obj_scale                    [N]     float32  geometry in objects.npz and usd/ is at scale 1
    contact_offset               [N+1]   int32    grasp i owns contact rows contact_offset[i]:contact_offset[i+1]
    contact_link                 [C]     uint8    hand link touching, index into index.json "contact_links"
    contact_point_object_m       [C, 3]  float32  contact point on the object surface, object frame, m
    contact_normal_object        [C, 3]  float32  contact normal, pointing out of the object towards the hand
    squeeze_joint_torque_nm      [N, 22] float32  joint torques the squeeze step asks for, N m, "joint_names" order

The contacts are the ones Dexonomy's grasp filter found at the stored pose
(MuJoCo: hand collision geoms vs the object's CoACD pieces, closer than 2 mm).
The record keeps one point per contact, 0.5 x dist inside the hand side of the
gap (MuJoCo's midpoint moved back by dist along the hand-to-object normal);
the exported point is the object end of the gap, 1.5 x dist further along it.

Dexonomy's squeeze target is grasp angle + torque / stiffness, with the torque
J^T f of the QP contact forces (x 10) at the stored pose and the stiffness of
the MuJoCo hand's actuators; the export undoes the division, so the torque
does not depend on any stiffness (it is unclipped: the evaluation clipped the
target to the joint limits).

Dexonomy places every object at the origin with identity rotation (checked
for every grasp), so the stored wrist pose is the palm pose in the object frame.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dexonomy.util.eval_result_bundle import EvalCommitReader, _bit  # noqa: E402
from dexonomy.util.grasp_result_bundle import GraspResultBundleReader  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SCENES = REPO / "assets/object/DGN_5k/scene_cfg"
# Joint order of assets/hand/sharpa/right.xml, identical to SHARPA_JOINT_NAMES of the RL repo.
JOINT_NAMES = (
    "right_thumb_CMC_FE", "right_thumb_CMC_AA", "right_thumb_MCP_FE", "right_thumb_MCP_AA", "right_thumb_IP",
    "right_index_MCP_FE", "right_index_MCP_AA", "right_index_PIP", "right_index_DIP",
    "right_middle_MCP_FE", "right_middle_MCP_AA", "right_middle_PIP", "right_middle_DIP",
    "right_ring_MCP_FE", "right_ring_MCP_AA", "right_ring_PIP", "right_ring_DIP",
    "right_pinky_CMC", "right_pinky_MCP_FE", "right_pinky_MCP_AA", "right_pinky_PIP", "right_pinky_DIP",
)
# Hand bodies with collision geoms in assets/hand/sharpa/right.xml, in body order.
CONTACT_LINKS = (
    "right_hand_C_MC", "right_thumb_CMC_VL", "right_thumb_MC", "right_thumb_PP", "right_thumb_DP",
    "right_index_MCP_VL", "right_index_PP", "right_index_MP", "right_index_DP",
    "right_middle_MCP_VL", "right_middle_PP", "right_middle_MP", "right_middle_DP",
    "right_ring_MCP_VL", "right_ring_PP", "right_ring_MP", "right_ring_DP",
    "right_pinky_MC", "right_pinky_MCP_VL", "right_pinky_PP", "right_pinky_MP", "right_pinky_DP",
)
LINK_INDEX = {name: index for index, name in enumerate(CONTACT_LINKS)}


def actuator_stiffness() -> np.ndarray:
    """Position gain of each joint's actuator in the MuJoCo hand, in JOINT_NAMES order (N m / rad)."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(REPO / "assets/hand/sharpa/right.xml"))
    gain = {}
    for a in range(model.nu):
        if model.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT or model.actuator_gear[a, 0] != 1:
            raise RuntimeError(f"actuator {model.actuator(a).name} is not a plain joint actuator")
        gain[model.joint(model.actuator_trnid[a, 0]).name] = float(model.actuator_gainprm[a, 0])
    return np.array([gain[name] for name in JOINT_NAMES])


IDENTITY_POSE = np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32)  # xyz + quaternion w x y z


def category(name: str) -> str:
    """Object category, only used to spread categories evenly over shards."""
    for prefix in ("ddg_kit", "ddg_bigbird", "mujoco"):
        if name.startswith(prefix + "_"):
            return prefix
    match = re.fullmatch(r"(ddg_gd_.+)_poisson_\d+", name) or re.match(r"((?:core|sem)_[^_]+)_", name)
    return match.group(1) if match else name


def assign_shards(names: list[str], count: int) -> dict[str, int]:
    """Deal objects round-robin, category after category, each category in a fixed hash order."""
    by_category = defaultdict(list)
    for name in names:
        by_category[category(name)].append(name)
    order = [name for key in sorted(by_category)
             for name in sorted(by_category[key], key=lambda n: hashlib.sha1(n.encode()).hexdigest())]
    return {name: index % count for index, name in enumerate(order)}


def last_completed_epoch(family: Path) -> tuple[int, dict]:
    last = None
    for epoch in range(100):
        path = family / "epochs" / f"epoch_{epoch:02d}" / "checkpoint.json"
        if not path.is_file():
            break
        checkpoint = json.loads(path.read_text())
        if checkpoint.get("status") != "completed":
            break
        last = (epoch, checkpoint)
    if last is None:
        raise RuntimeError(f"{family.name}: no completed epoch")
    return last


def export_family(job: tuple[Path, frozenset | None, dict[str, int]]) -> dict:
    """Successful grasps of one family's last completed epoch (only objects in `wanted`, if given)."""
    family, wanted, object_ids = job
    started = time.time()
    stiffness = actuator_stiffness()
    epoch, checkpoint = last_completed_epoch(family)
    root = family / "epochs" / f"epoch_{epoch:02d}"
    summary = json.loads((family / checkpoint["epoch_storage_summary"]).read_text())
    evals = {item["ordinal"]: item["path"] for item in summary["eval_commits"]}
    qpos, scale, objects = [], [], []
    counts, links, points, normals, torques = [], [], [], [], []
    templates, successes = set(), 0
    for item in sorted(summary["grasp_results"], key=lambda entry: entry["ordinal"]):
        success = EvalCommitReader(root / evals[item["ordinal"]]).success_bitmap
        with GraspResultBundleReader(root / item["path"]) as reader:
            for index, ref in enumerate(reader.refs()):
                if not _bit(success, index):
                    continue
                successes += 1
                template, name = ref.logical_path.split("/")[:2]
                templates.add(template)
                if wanted is not None and name not in wanted:
                    continue
                grasp = reader.load_dict(ref)
                if grasp["tmpl_name"] != template or Path(grasp["scene_path"]).parts[4] != name:
                    raise RuntimeError(f"{ref.logical_path}: record does not match its path")
                if not np.allclose(grasp["obj_pose"], IDENTITY_POSE, atol=1e-6):
                    raise RuntimeError(f"{ref.logical_path}: object is not at the identity pose")
                obj_scale = np.asarray(grasp["obj_scale"], dtype=np.float32)
                if not np.allclose(obj_scale, obj_scale[0]):
                    raise RuntimeError(f"{ref.logical_path}: anisotropic object scale")
                grasp_qpos = np.asarray(grasp["grasp_qpos"][0], dtype=np.float64)
                squeeze_qpos = np.asarray(grasp["squeeze_qpos"][0], dtype=np.float64)
                if not np.array_equal(grasp_qpos[:7], squeeze_qpos[:7]):
                    raise RuntimeError(f"{ref.logical_path}: squeeze moves the wrist")
                torques.append((squeeze_qpos[7:] - grasp_qpos[7:]) * stiffness)
                qpos.append(grasp["grasp_qpos"][0])
                scale.append(obj_scale[0])
                objects.append(object_ids[name])
                contacts = grasp["ho_c"]
                to_object = np.asarray(contacts["normal"], dtype=np.float64).reshape(-1, 3)
                to_object /= np.linalg.norm(to_object, axis=1, keepdims=True)
                dist = np.asarray(contacts["dist"], dtype=np.float64).reshape(-1, 1)
                counts.append(len(dist))
                links.extend(LINK_INDEX[link] for link in contacts["bn1"])
                points.append(np.asarray(contacts["pos"], dtype=np.float64).reshape(-1, 3) + 1.5 * dist * to_object)
                normals.append(-to_object)
    if successes != checkpoint["counts"]["success"]:
        raise RuntimeError(f"{family.name}: {successes} successes, checkpoint says {checkpoint['counts']['success']}")
    if len(templates) != 1:
        raise RuntimeError(f"{family.name}: templates {sorted(templates)}")
    return {
        "family": family.name, "template": templates.pop(), "epoch": epoch, "successes": successes,
        "qpos": np.asarray(qpos, dtype=np.float32).reshape(-1, 29),
        "scale": np.asarray(scale, dtype=np.float32), "object": np.asarray(objects, dtype=np.int32),
        "contact_count": np.asarray(counts, dtype=np.int64), "contact_link": np.asarray(links, dtype=np.uint8),
        "contact_point": np.concatenate(points or [np.zeros((0, 3))]).astype(np.float32),
        "contact_normal": np.concatenate(normals or [np.zeros((0, 3))]).astype(np.float32),
        "torque": np.asarray(torques, dtype=np.float32).reshape(-1, 22),
        "seconds": round(time.time() - started, 1),
    }


def save_npz(path: Path, **arrays) -> None:
    partial = path.with_name(f".{path.stem}.{os.getpid()}.partial.npz")
    np.savez_compressed(partial, **arrays)
    os.replace(partial, path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=64)
    parser.add_argument("--shards", type=int, nargs="*", help="shards to write (default: all)")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    names = sorted(path.name for path in SCENES.iterdir())
    object_ids = {name: index for index, name in enumerate(names)}
    shard_of = assign_shards(names, args.num_shards)
    shards = sorted(set(args.shards)) if args.shards else list(range(args.num_shards))
    wanted = None if len(shards) == args.num_shards else frozenset(n for n in names if shard_of[n] in shards)
    families = sorted(path for path in (args.campaign / "families").iterdir() if path.is_dir())

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(export_family, [(family, wanted, object_ids) for family in families]):
            print(json.dumps({k: result[k] for k in ("family", "epoch", "successes", "seconds")}
                             | {"kept": len(result["object"])}), flush=True)
            results.append(result)

    qpos = np.concatenate([r["qpos"] for r in results])
    scale = np.concatenate([r["scale"] for r in results])
    objects = np.concatenate([r["object"] for r in results])
    template_names = [r["template"] for r in results]
    template_ids = np.concatenate([np.full(len(r["object"]), i, dtype=np.int32) for i, r in enumerate(results)])
    quat = qpos[:, [4, 5, 6, 3]]  # w x y z -> x y z w
    quat *= np.where(quat[:, 3:] < 0, -1.0, 1.0).astype(np.float32)
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    torque = np.concatenate([r["torque"] for r in results])
    contact_count = np.concatenate([r["contact_count"] for r in results])
    contact_start = np.cumsum(contact_count) - contact_count
    contact_link = np.concatenate([r["contact_link"] for r in results])
    contact_point = np.concatenate([r["contact_point"] for r in results])
    contact_normal = np.concatenate([r["contact_normal"] for r in results])
    shard_ids = np.array([shard_of[names[i]] for i in range(len(names))], dtype=np.int32)[objects]
    order = np.lexsort((template_ids, objects))  # by object, then grasp type; stable within

    args.out.mkdir(parents=True, exist_ok=True)
    shard_info = {}
    for shard in shards:
        rows = order[shard_ids[order] == shard]
        shard_objects = sorted(n for n in names if shard_of[n] == shard)
        lengths = contact_count[rows]
        offset = np.concatenate([[0], np.cumsum(lengths)])
        contact_rows = np.repeat(contact_start[rows] - offset[:-1], lengths) + np.arange(offset[-1])
        save_npz(args.out / f"shard_{shard:03d}.npz",
                 palm_position_object_m=qpos[rows, :3],
                 palm_quaternion_object_xyzw=quat[rows],
                 hand_qpos_rad=qpos[rows, 7:],
                 object_name=np.array([names[i] for i in objects[rows]]),
                 obj_scale=scale[rows],
                 contact_offset=offset.astype(np.int32),
                 contact_link=contact_link[contact_rows],
                 contact_point_object_m=contact_point[contact_rows],
                 contact_normal_object=contact_normal[contact_rows],
                 squeeze_joint_torque_nm=torque[rows])
        per_template = Counter(template_names[i] for i in template_ids[rows])
        shard_info[f"{shard:03d}"] = {
            "file": f"shard_{shard:03d}.npz", "grasps": int(len(rows)), "objects": shard_objects,
            "objects_without_grasps": sorted(set(shard_objects) - {names[i] for i in objects[rows]}),
            "grasps_per_template": dict(sorted(per_template.items())),
        }
        print(f"shard {shard:03d}: {len(rows)} grasps, {len(shard_objects)} objects", flush=True)

    index_path = args.out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.is_file() else {}
    index.update({
        "campaign": str(args.campaign.resolve()),
        "selection": "eval-successful grasps of each family's last completed epoch",
        "families": [{k: r[k] for k in ("family", "template", "epoch", "successes")} for r in results],
        "num_shards": args.num_shards,
        "object_shard": {name: shard_of[name] for name in names},
        "joint_names": list(JOINT_NAMES),
        "contact_links": list(CONTACT_LINKS),
        "conventions": {
            "frame": "object frame: the object sits at the origin with identity rotation; positions in metres "
                     "for the scaled object (obj_scale times the scale-1 geometry of objects.npz / usd)",
            "palm": "right_hand_C_MC body (the hand root)",
            "quaternion": "x y z w, w >= 0",
        },
    })
    index.setdefault("shards", {}).update(shard_info)
    index["shards"] = dict(sorted(index["shards"].items()))
    partial = index_path.with_name(f".index.{os.getpid()}.partial.json")
    partial.write_text(json.dumps(index, indent=1) + "\n")
    os.replace(partial, index_path)
    print(f"total grasps written: {sum(info['grasps'] for info in shard_info.values())}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
