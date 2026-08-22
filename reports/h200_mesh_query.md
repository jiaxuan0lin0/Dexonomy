# H200 Warp object mesh query

Status: **superseded by FP64 outlier forensics**.

> **Correction:** the brute-force check used for this initial report called
> `trimesh.triangles.closest_point` internally and therefore was not an
> independent reference. The independent implementation subsequently found
> that the 0.102 mm maximum discrepancy comes from the Trimesh CPU reference,
> while raw Warp and `warp_face_torch_refine` remain below the original gates.
> See [h200_mesh_query_outlier_analysis.md](h200_mesh_query_outlier_analysis.md).

## Scope

This phase isolates only the object closest-triangle query. The experimental
Warp path takes FP32 contact points already on GPU, queries a cached `wp.Mesh`,
and gathers the selected triangle's original FP64 vertices and normals on GPU.
It does not alter ADMM steps, QP, hand projection, or MuJoCo. It has not been
wired into production `grasp_admm` because the micro-level numerical gate did
not pass.

The reduced-volume test used eight real DGN meshes and 2,136 points covering
actual contact points, sampled surface points, small inward/outward offsets,
vertices, and edge midpoints. Separate convex-box and non-watertight open-sphere
fixtures were also checked.

## Performance

Over 100 query repetitions per DGN mesh:

| Backend | Time (s) |
|---|---:|
| CPU Trimesh | 3.7370 |
| GPU Warp FP32 | 0.1699 |

The isolated query is 21.99x faster. This is only a microbenchmark result and
is not an end-to-end speedup.

## Numerical result

| Metric | Required p99 / max | Observed p99 / max |
|---|---:|---:|
| closest point | 2e-6 / 2e-5 m | 1.58e-5 / 1.02e-4 m |
| distance | 2e-6 / 2e-5 m | 1.17e-5 / 1.02e-4 m |
| normal angle | 0.1 / 0.5 degree | 3.69e-5 / 0.967 degree |

There were 372 face mismatches among 2,136 points (17.4%). Exact edge and
vertex queries, plus both coverage fixtures, had closest-point max errors below
1.3e-8 m. The failures are concentrated on a small number of complex DGN
surface/contact and near-surface points, where Warp selects a nearby layer or
face about 0.1 mm away.

Following the required reference procedure, all 388 points with a face mismatch
or closest-point error above 2e-6 m were checked by FP64 brute-force traversal
over every triangle. Trimesh matched the brute-force closest point exactly for
all 388. Warp's error against brute force had p99 1.02e-4 m and max 1.02e-4 m.
The discrepancy therefore cannot be accepted as only a shared-edge face-id tie.

Normalized closest-point error relative to mesh bounding-box diagonal had p99
1.56e-4 and max 1.01e-3.

## FP64 availability and decision

Warp 1.8.1 exposes `mesh_query_point` for `vec3f`/`float32`. A direct H200 test
constructing `wp.Mesh` with `wp.vec3d` failed with:

> Mesh points should be a contiguous array of type wp.vec3

There is therefore no real Warp FP64 mesh path to test in this installed API.
Implementing a custom FP64 BVH or changing the algorithm is outside this phase.

The implementation and benchmark remain on `perf/h200-mesh-query` as a failed
experiment. No end-to-end run was performed because the numerical gate failed;
Trimesh remains unchanged and default.
