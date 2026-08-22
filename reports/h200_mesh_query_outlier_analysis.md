# H200 Warp mesh-query outlier analysis

Status: **CPU_REFERENCE_ISSUE**

The observed `1.02e-4 m` maximum discrepancy is not a Warp accuracy failure.
An independent CPU float64 traversal over every triangle shows that Trimesh
returns the wrong bounded closest point for the 28 material outliers, while raw
Warp is closer to the independent result. On the 100 largest discrepancies,
raw Warp has a maximum closest-point error of `5.28e-8 m`; the requested
`warp_face_torch_refine` FP64 path reduces that maximum to `1.25e-9 m`. Both
are safely below the unchanged `2e-5 m` maximum gate.

This is stage-1 diagnosis only. Nothing was connected to ADMM, hand
projection, QP, or MuJoCo; filters and acceptance thresholds were unchanged;
Warp was not made the default backend. The 625 isolated partial 10k outputs
were not touched.

## Test scope and method

- Slurm Job: `62186`, node `crane7`, NVIDIA H200 NVL
- Warp: 1.8.1; Trimesh: 4.5.3
- Data: 8 real DGN meshes and 2,136 deterministic queries
- Query classes: actual contacts, sampled surfaces, small inward/outward
  offsets, vertices, and edge midpoints
- Candidate search: Warp FP32 BVH
- Independent reference: CPU NumPy float64 bounded point-to-triangle distance,
  traversing every triangle in chunks of 4,096
- Refinement: Warp face id followed by the same bounded point-to-triangle
  calculation in Torch FP32 or FP64, named `warp_face_torch_refine`

The initial report's purported brute-force check was not independent: it
called `trimesh.triangles.closest_point`, the same routine implicated in the
discrepancy. Its conclusion is therefore superseded.

## Full error distribution against Trimesh

These full-set tables describe the original Warp-versus-Trimesh discrepancy;
they do not assume either result is ground truth.

### Closest point and unsigned distance

| Metric | count | mean (m) | p50 (m) | p95 (m) | p99 (m) | p99.9 (m) | max (m) | >2e-6 | >2e-5 | >1e-4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| closest point | 2,136 | 6.973e-7 | 1.540e-9 | 8.011e-9 | 1.578e-5 | 1.024e-4 | 1.025e-4 | 28 | 19 | 6 |
| unsigned distance | 2,136 | 6.201e-7 | 6.217e-10 | 6.431e-9 | 1.170e-5 | 9.885e-5 | 1.025e-4 | 28 | 19 | 2 |

Face id differed for 372 of 2,136 queries (17.42%). Most are harmless ties or
near-ties: none of the top-100 forensic cases contained a Warp wrong-face
selection against the independent reference.

### Normal-angle discrepancy

| count | mean | p50 | p95 | p99 | p99.9 | max | >2e-6 deg | >2e-5 deg | >1e-4 deg | >0.1 deg | >0.5 deg |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,136 | 9.713e-3 deg | 0 | 8.748e-6 deg | 1.865e-1 deg | 1.975 deg | 2.244 deg | 218 | 58 | 28 | 28 | 13 |

The large normal discrepancies coincide with the incorrect Trimesh closest
points. Against independent FP64 ground truth, Warp's top-100 normal error has
mean `2.84e-7 deg`, p99 `1.29e-6 deg`, and max `9.55e-6 deg`.

## Top-100 independent float64 result

The 100 rows were selected by largest raw closest-point discrepancy, then each
query was checked against every triangle of its mesh. Errors below are
closest-point errors against that independent result.

| Backend | count | mean (m) | p50 (m) | p95 (m) | p99 (m) | p99.9 (m) | max (m) | >2e-6 | >2e-5 | >1e-4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Trimesh CPU | 100 | 1.484e-5 | 4.069e-17 | 1.017e-4 | 1.025e-4 | 1.025e-4 | 1.025e-4 | 28 | 19 | 6 |
| raw Warp FP32 | 100 | 9.591e-9 | 9.226e-9 | 2.595e-8 | 3.783e-8 | 5.134e-8 | 5.284e-8 | 0 | 0 | 0 |
| Warp face + Torch FP32 refine | 100 | 2.602e-8 | 6.841e-9 | 8.826e-8 | 3.222e-7 | 4.755e-7 | 4.925e-7 | 0 | 0 | 0 |
| Warp face + Torch FP64 refine | 100 | 1.247e-11 | 0 | 0 | 1.247e-11 | 1.123e-9 | 1.247e-9 | 0 | 0 | 0 |

All three Warp variants satisfy the original `2e-6 m` p99 and `2e-5 m`
maximum requirements on the targeted outliers. FP64 refinement gives the best
accuracy. The Torch FP32 result is slightly less accurate than raw Warp here,
but still has a 40x margin to the maximum threshold.

The unsigned-distance errors against the same reference show the same result:

| Backend | count | mean (m) | p50 (m) | p95 (m) | p99 (m) | p99.9 (m) | max (m) | >2e-6 | >2e-5 | >1e-4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Trimesh CPU | 100 | 1.322e-5 | 7.827e-19 | 9.205e-5 | 1.017e-4 | 1.024e-4 | 1.025e-4 | 28 | 19 | 2 |
| raw Warp FP32 | 100 | 5.580e-9 | 1.814e-9 | 1.611e-8 | 2.603e-8 | 3.488e-8 | 3.586e-8 | 0 | 0 | 0 |
| Warp face + Torch FP32 refine | 100 | 1.559e-8 | 1.134e-9 | 6.105e-8 | 3.203e-7 | 4.743e-7 | 4.915e-7 | 0 | 0 | 0 |
| Warp face + Torch FP64 refine | 100 | 1.492e-12 | 0 | 6.776e-21 | 1.492e-12 | 1.344e-10 | 1.492e-10 | 0 | 0 | 0 |

The full-set refine-versus-Trimesh distributions retain the same 28/19/6
threshold counts as raw Warp because refinement cannot agree with an incorrect
reference. This is why the independent comparison is decisive.

## Root cause

The maximum case is a surface query on a 3,996-triangle mesh with bounding-box
diagonal `0.101611 m`. Trimesh and Warp both return face 3973. Independent FP64
calculation places the query only `7.29e-10 m` from that face, and Warp's
barycentric reconstruction differs by `7.43e-10 m`; Trimesh instead moves the
point to an edge `1.02464e-4 m` away.

Inspection of Trimesh 4.5.3 shows that its RTCD region tests compare several
barycentric numerators with the global absolute `tol.zero = 1e-13`. For these
small, skinny triangles, that absolute tolerance can classify a valid interior
projection as an edge region. The matching face id, the valid FP64 interior
barycentrics, and the independent all-triangle minimum support this diagnosis.
No coordinate transform or scale conversion is required to reproduce it.

## Outlier classification

| Class | Meaning | Count |
|---|---|---:|
| A | Trimesh error is larger; Warp is closer to FP64 ground truth | 28 |
| B | Adjacent/equidistant face selection; closest point is equivalent | 2 |
| C | Warp face is correct; residual FP32 closest-point/barycentric error | 70 |
| D | Warp selected the wrong face | 0 |
| E | Degenerate triangle | 0 |
| F | Non-watertight mesh | 0 |
| G | Coordinate-transform or FP32 scale error | 0 |
| H | Unexplained | 0 |

Class C contains small, sub-threshold numerical differences for which FP64
face refinement is closer to the reference; it is not a gate failure.

## Ambiguity and CPU fallback

There is no evidence that these outliers require CPU fallback. Among the
top-100 cases, zero Warp results exceed `2e-5 m` against ground truth and zero
are class D. A conservative detector based on near-edge barycentrics,
degeneracy, or raw-versus-refined disagreement would flag 544/2,136 queries
(`25.47%`) but detects none of the 19 large Warp-versus-Trimesh disagreements,
because those are Trimesh errors rather than Warp ambiguity.

The measured isolated-query speedup was 21.99x. Under a simple serial cost
model, falling back on 25.47% of queries would reduce the theoretical speedup
to 3.33x. More importantly, falling back to this Trimesh implementation can
replace a correct Warp result with an incorrect result. Therefore the proposed
hybrid fallback is not justified by this evidence and is not implemented.

## Artifacts and decision

- Detailed top-100 evidence: `reports/h200_mesh_query_outliers.csv`
- Reproducible diagnostic: `benchmarks/analyze_mesh_query_outliers.py`
- Warp candidate and barycentric query support: `dexonomy/util/warp_util.py`

The CSV records the mesh path and triangle count, bounding-box diagonal, query
and all closest points/distances/face ids, both selected triangles, all
barycentrics, edge/vertex/degenerate/watertight flags, absolute and relative
errors, refinement results, equivalent-face count, and classification.

**Decision: CPU_REFERENCE_ISSUE.** The original Trimesh result is not closer to
independent ground truth. Warp 1.8.1 can be retained as the stage-1 candidate,
and `warp_face_torch_refine` FP64 provides an equivalent numerical refinement
with substantial margin to the unchanged gate. This diagnosis does not make
Warp the default and does not authorize stage 2 or ADMM integration.
