#!/usr/bin/env python3
"""Per-object point clouds, table poses and USD assets for the RL training dataset.

    python -B tools/dataset/export_training_assets.py --out output/datasets/sharpa_functional_grasp \
        [--shards 0 | --objects NAME ...] [--workers 6]

Needs numpy, scipy, trimesh and pxr (OpenUSD); run it after
export_training_grasps.py, whose index.json maps objects to shards.  For every
object, at scale 1 in the object frame (the frame the grasps use):

  objects.npz  object_name [M]; points [M, 2048, 3] float32 (farthest point
               sampling of the mesh surface); stable_poses [M, 13, 7] float32
               (table resting poses: xyz + quaternion x y z w, NaN padded; the
               position scales with obj_scale; heights recomputed from the
               colliders); num_convex_pieces [M] int32
  usd/<object>.usd
               one rigid body: the visual mesh plus one convex collider per
               piece.  The pieces are the object's existing CoACD pieces, the
               shape Dexonomy evaluated the grasps on, with Dexonomy's
               evaluation mass (0.1 kg) and friction (0.6).  PhysX simulates
               convex hulls on the GPU only within 64 vertices, 64 faces and 32
               vertices per face; a piece whose 64-vertex version (an OBB cut by
               the piece's planes, as PhysX cooks it) would stick out by more
               than --tolerance-mm at scale 0.20 is first cut exactly in half,
               repeatedly, and every collider is written already within the
               limits.  Spawn with scale = obj_scale.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError

REPO = Path(__file__).resolve().parents[2]
OBJECTS = REPO / "assets/object/DGN_5k/processed_data"
POINTS, DENSE = 2048, 30_000
MAX_STABLE_POSES = 13
MASS_KG, FRICTION = 0.1, 0.6  # dexonomy/config/base.yaml obj_mass, config/op/eval.yaml miu_coef[0]
LARGEST_SCALE = 0.20
MAX_SPLIT_DEPTH = 8


# ---------- convex pieces within the PhysX GPU limits ----------

def load_vertices(path: Path) -> np.ndarray:
    with open(path) as fh:
        return np.array([line.split()[1:4] for line in fh if line.startswith("v ")], dtype=np.float64)


def hull_of(points: np.ndarray) -> ConvexHull:
    try:
        return ConvexHull(points)
    except QhullError:  # flat piece: joggle it into a thin solid
        return ConvexHull(points, qhull_options="QJ")


def as_stored(points: np.ndarray) -> np.ndarray:
    """Coordinates as they come back from the USD file (float32)."""
    return points.astype(np.float32).astype(np.float64)


def cut_planes(hull: ConvexHull) -> np.ndarray:
    """Distinct face planes of a (possibly large) hull, used as cutting planes."""
    planes = np.unique(np.round(hull.equations, 6), axis=0)
    return planes / np.linalg.norm(planes[:, :3], axis=1, keepdims=True)


def gpu_ok(hull: ConvexHull) -> bool:
    """Within the PhysX GPU limits: <= 64 vertices, <= 64 faces, <= 32 vertices per face.

    Triangles count as one face when their planes agree to 1e-6 (relative), far
    tighter than PhysX's own coplanar merging and loose enough for float32 noise.
    """
    if len(hull.vertices) > 64:
        return False
    eq = hull.equations
    size = float(np.ptp(hull.points[hull.vertices], axis=0).max())
    same = (eq[:, :3] @ eq[:, :3].T > 1 - 1e-6) & (np.abs(eq[:, 3:] - eq[:, 3]) < 1e-6 * size)
    count, labels = connected_components(csr_matrix(same), directed=False)
    if count > 64:
        return False
    return all(len(np.unique(hull.simplices[labels == k])) <= 32 for k in range(count))


def pca_box(points: np.ndarray) -> np.ndarray:
    """Halfspaces (n.x + d <= 0) of the principal-axis bounding box."""
    center = points.mean(0)
    axes = np.linalg.svd(points - center, full_matrices=False)[2]
    proj = (points - center) @ axes.T
    lo, hi = proj.min(0), proj.max(0)
    return np.array([row for i in range(3) for row in (np.r_[axes[i], -axes[i] @ center - hi[i]],
                                                        np.r_[-axes[i], axes[i] @ center + lo[i]])])


def limit_to_gpu(points: np.ndarray) -> tuple[np.ndarray, bool]:
    """Vertices of a GPU-compatible polytope containing the piece (its bounding box cut by
    the piece's own planes, deepest cut first, while the limits still hold) and whether
    that differs from the piece itself."""
    hull = hull_of(points)
    if gpu_ok(hull_of(as_stored(points[hull.vertices]))):
        return points[hull.vertices], False
    planes = cut_planes(hull)
    chosen = pca_box(points[hull.vertices])
    interior = points[hull.vertices].mean(0)
    current = np.unique(np.round(HalfspaceIntersection(chosen, interior).intersections, 10), axis=0)
    remaining = planes
    while len(remaining):
        depth = (current @ remaining[:, :3].T + remaining[:, 3]).max(0)
        j = int(depth.argmax())
        if depth[j] <= 1e-9:
            break
        trial = np.vstack([chosen, remaining[j]])
        candidate = np.unique(np.round(HalfspaceIntersection(trial, interior).intersections, 10), axis=0)
        candidate_hull = hull_of(candidate)
        if not gpu_ok(hull_of(as_stored(candidate[candidate_hull.vertices]))):
            break
        chosen, current = trial, candidate[candidate_hull.vertices]
        remaining = np.delete(remaining, j, axis=0)
    return current, True


def bulge(points: np.ndarray, limited: np.ndarray) -> float:
    """How far the limited polytope sticks out of the piece (it contains the piece)."""
    return float(trimesh.proximity.closest_point(trimesh.convex.convex_hull(points), limited)[1].max())


def halves(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cut a convex piece exactly in two through its centroid, across its longest axis."""
    hull = hull_of(points)
    pts, hv = hull.points, hull.points[hull.vertices]
    center = hv.mean(0)
    normal = np.linalg.svd(hv - center, full_matrices=False)[2][0]
    side = (pts - center) @ normal
    tri = hull.simplices
    edges = np.unique(np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]]), axis=1), axis=0)
    a, b = edges[:, 0], edges[:, 1]
    crossing = side[a] * side[b] < 0
    a, b = a[crossing], b[crossing]
    cut = pts[a] + (side[a] / (side[a] - side[b]))[:, None] * (pts[b] - pts[a])
    hs = side[hull.vertices]
    return np.vstack([hv[hs <= 0], cut]), np.vstack([hv[hs >= 0], cut])


def gpu_pieces(points: np.ndarray, tolerance: float, depth: int = 0) -> list[tuple[np.ndarray, float]]:
    """GPU-compatible colliders for one piece and how far each sticks out of it."""
    limited, changed = limit_to_gpu(points)
    error = bulge(points, limited) if changed else 0.0
    if error <= tolerance or depth >= MAX_SPLIT_DEPTH:
        return [(limited, error)]
    first, second = halves(points)
    return gpu_pieces(first, tolerance, depth + 1) + gpu_pieces(second, tolerance, depth + 1)


# ---------- per object ----------

def farthest_points(points: np.ndarray, count: int) -> np.ndarray:
    chosen = np.empty(count, dtype=np.int64)
    chosen[0] = 0
    distance = np.sum((points - points[0]) ** 2, axis=1)
    for i in range(1, count):
        chosen[i] = int(distance.argmax())
        distance = np.minimum(distance, np.sum((points - points[chosen[i]]) ** 2, axis=1))
    return points[chosen]


def rotate(vectors: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
    w, u = quat_wxyz[0], quat_wxyz[1:]
    return vectors + 2 * np.cross(u, np.cross(u, vectors) + w * vectors)


def stable_poses(folder: Path, colliders: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """Table resting poses: the dataset's rotations, with the height recomputed so the
    lowest collider point touches the table (some stored heights are off).  Also
    returns the largest height correction (scale-1 units)."""
    poses = np.asarray(json.loads((folder / "info/tabletop_pose.json").read_text()), dtype=np.float64)
    if len(poses) > MAX_STABLE_POSES:
        raise RuntimeError(f"{folder.name}: {len(poses)} stable poses")
    vertices = np.concatenate([as_stored(c) for c in colliders])
    out = np.full((MAX_STABLE_POSES, 7), np.nan, dtype=np.float32)
    correction = 0.0
    for k, pose in enumerate(poses):
        quat = pose[3:] / np.linalg.norm(pose[3:])
        height = -rotate(vertices, quat)[:, 2].min()
        correction = max(correction, abs(height - pose[2]))
        out[k, :3] = (0.0, 0.0, height)
        out[k, 3:] = quat[[1, 2, 3, 0]]  # w x y z -> x y z w
    return out, correction


def mesh_prim(stage: Usd.Stage, path: str, vertices: np.ndarray, faces: np.ndarray) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(vertices, dtype=np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(faces, dtype=np.int32).ravel()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    return mesh


def outward_triangles(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hull = hull_of(as_stored(vertices))
    used, faces = np.unique(hull.simplices, return_inverse=True)
    faces = faces.reshape(-1, 3)
    points = hull.points[used]
    normals = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    flip = np.einsum("ij,ij->i", normals, hull.equations[:, :3]) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    return points, faces


def write_usd(path: Path, mesh: trimesh.Trimesh, colliders: list[np.ndarray]) -> None:
    partial = path.with_name(f".{path.stem}.{os.getpid()}.partial.usd")
    stage = Usd.Stage.CreateNew(str(partial))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Object")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(MASS_KG)

    material = UsdShade.Material.Define(stage, "/Object/PhysicsMaterial")
    physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics_material.CreateStaticFrictionAttr(FRICTION)
    physics_material.CreateDynamicFrictionAttr(FRICTION)
    physics_material.CreateRestitutionAttr(0.0)

    visual = mesh_prim(stage, "/Object/visual", mesh.vertices, mesh.faces)
    visual.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.55, 0.25)])

    UsdGeom.Scope.Define(stage, "/Object/collisions")
    for index, vertices in enumerate(colliders):
        points, faces = outward_triangles(vertices)
        collider = mesh_prim(stage, f"/Object/collisions/piece_{index:03d}", points, faces)
        collider.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
        UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(
            material, UsdShade.Tokens.weakerThanDescendants, "physics")
    stage.GetRootLayer().Save()
    os.replace(partial, path)


def export_object(job: tuple[str, Path, Path, float]) -> dict:
    name, objects_root, usd_dir, tolerance = job
    started = time.time()
    folder = objects_root / name
    mesh = trimesh.load(folder / "mesh/simplified.obj", force="mesh")
    seed = int(hashlib.sha1(name.encode()).hexdigest()[:8], 16)
    dense, _ = trimesh.sample.sample_surface(mesh, DENSE, seed=seed)
    pieces = [load_vertices(folder / "urdf/meshes" / f) for f in sorted(os.listdir(folder / "urdf/meshes"))]
    colliders = [item for piece in pieces for item in gpu_pieces(piece, tolerance)]
    write_usd(usd_dir / f"{name}.usd", mesh, [vertices for vertices, _ in colliders])
    poses, correction = stable_poses(folder, [vertices for vertices, _ in colliders])
    return {
        "object": name,
        "points": farthest_points(dense, POINTS).astype(np.float32),
        "stable_poses": poses,
        "pose_height_correction_mm_at_largest_scale": round(correction * LARGEST_SCALE * 1000, 2),
        "pieces_before": len(pieces),
        "pieces": len(colliders),
        "max_bulge_mm_at_largest_scale": round(max(e for _, e in colliders) * LARGEST_SCALE * 1000, 3),
        "seconds": round(time.time() - started, 1),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shards", type=int, nargs="*", help="objects of these shards (default: all objects)")
    parser.add_argument("--objects", nargs="*", help="explicit object names instead of shards")
    parser.add_argument("--tolerance-mm", type=float, default=1.0, help="allowed bulge at scale 0.20")
    parser.add_argument("--objects-root", type=Path, default=OBJECTS, help="processed_data (e.g. a node-local copy)")
    parser.add_argument("--usd-dir", type=Path, help="where to write the USD files (default: <out>/usd)")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    index_path = args.out / "index.json"
    index = json.loads(index_path.read_text())
    if args.objects:
        names = sorted(args.objects)
    elif args.shards:
        names = sorted(n for n, s in index["object_shard"].items() if s in set(args.shards))
    else:
        names = sorted(index["object_shard"])
    usd_dir = args.usd_dir or args.out / "usd"
    usd_dir.mkdir(parents=True, exist_ok=True)
    tolerance = args.tolerance_mm / 1000 / LARGEST_SCALE

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(export_object, [(n, args.objects_root, usd_dir, tolerance) for n in names], chunksize=2):
            rows.append(row)
            if len(rows) % 100 == 0 or len(rows) == len(names):
                print(f"{len(rows)}/{len(names)} objects", flush=True)

    partial = args.out / f".objects.{os.getpid()}.partial.npz"
    np.savez_compressed(partial,
                        object_name=np.array([r["object"] for r in rows]),
                        points=np.stack([r["points"] for r in rows]),
                        stable_poses=np.stack([r["stable_poses"] for r in rows]),
                        num_convex_pieces=np.array([r["pieces"] for r in rows], dtype=np.int32))
    os.replace(partial, args.out / "objects.npz")

    index = json.loads(index_path.read_text())
    index["assets"] = {
        "objects": len(rows),
        "points_per_object": POINTS,
        "mass_kg": MASS_KG,
        "friction": FRICTION,
        "split_tolerance_mm_at_scale_0.20": args.tolerance_mm,
        "convex_pieces_before_split": int(sum(r["pieces_before"] for r in rows)),
        "convex_pieces": int(sum(r["pieces"] for r in rows)),
        "max_bulge_mm_at_scale_0.20": max(r["max_bulge_mm_at_largest_scale"] for r in rows),
        "stable_pose_convention": "xyz + quaternion x y z w at scale 1; multiply the position by obj_scale; "
                                  "rotations from the dataset, heights recomputed so the lowest collider "
                                  "point touches the table",
        "objects_with_pose_height_corrected_over_1mm_at_scale_0.20": int(
            sum(r["pose_height_correction_mm_at_largest_scale"] > 1.0 for r in rows)),
    }
    partial = index_path.with_name(f".index.{os.getpid()}.partial.json")
    partial.write_text(json.dumps(index, indent=1) + "\n")
    os.replace(partial, index_path)
    print(json.dumps(index["assets"], indent=1))
    print("seconds per object: median", np.median([r["seconds"] for r in rows]), "max", max(r["seconds"] for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
