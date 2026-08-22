# H200 Warp mesh-query ADMM integration

Stage-1 query status: **QUERY_CORRECTNESS_PASS**  
Stage-1B status: **CORRECTNESS_GATE_NOT_PASSED**

The stage began with `END_TO_END_PENDING`. Both Warp backends completed the
100-input smoke and one 3,300-input end-to-end correctness run without crashes,
NaN/Inf, CUDA errors, QP failures, or MuJoCo unstable messages. They satisfy
the success-agreement and success-rate gates, but both slightly increase the
final QP-residual p99. `warp_refine_fp64` also slightly increases the contact
distance p50. Under the specified strict “must not worsen” rule, neither Warp
backend passes Stage 1B, so the three performance repetitions and 10k run were
not started.

The default remains `mesh_query_backend=trimesh`. No hand projection, QP,
MuJoCo, filtering, termination, input, template, output-field, random-seed, or
ADMM hyperparameter was changed. The earlier outlier report and CSV, including
the 625 isolated partial results, were not modified.

## Backend implementation

The selectable configurations are:

```text
mesh_query_backend=trimesh
mesh_query_backend=warp_raw
mesh_query_backend=warp_refine_fp64
mesh_cache_size=32
```

- `trimesh` preserves the existing CPU query and remains the default.
- `warp_raw` performs the BVH query and triangle/normal gather on GPU without
  `cpu().numpy()` or CPU fallback.
- `warp_refine_fp64` uses the Warp FP32 BVH face id, then applies bounded
  point-to-triangle closest-point math in Torch FP64. It writes the refined
  point back using the original `cp` FP32 dtype; the rest of ADMM is not
  promoted to FP64.

Each persistent worker owns a process-local LRU keyed by absolute mesh path,
scale, object pose, and CUDA device. It caches the transformed geometry,
FP32 Warp mesh/BVH, GPU face data, FP64 vertices/normals, and reusable output
buffers. The limit is 32 entries per worker.

## Gate summary

The reported 3,300 time is the single correctness run, not a formal repeated
performance result.

| Backend | Query correctness | ADMM agreement | grasp count | eval success | 3,300 time | speedup | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trimesh | CPU baseline issue known | 100% baseline | 1,239 | 983 / 3,300 (29.79%) | 993 s | 1.00x | Baseline |
| warp_raw | PASS | 99.333% | 1,243 | 976 / 3,300 (29.58%) | 680 s | 1.46x | **No** |
| warp_refine_fp64 | PASS | 99.242% | 1,242 | 974 / 3,300 (29.52%) | 895 s | 1.11x | **No** |

The fresh Trimesh run reproduced the existing baseline: 3,300 processed,
1,239 outputs, and 993 seconds versus the saved 997/999/1,000 seconds. This
confirms that the manifest, p16 environment, and unchanged default path remain
comparable.

## 100-input smoke

The 100 inputs were selected deterministically and evenly from the existing
3,300 manifest without changing it.

| Backend | processed | grasp outputs | eval successes | time | peak GPU MiB |
|---|---:|---:|---:|---:|---:|
| Trimesh | 100 | 47 | 46 | 39 s | 13,034 |
| warp_raw | 100 | 46 | 45 | 29 s | 13,578 |
| warp_refine_fp64 | 100 | 46 | 45 | 35 s | 13,578 |

All output schemas matched. All runs had zero non-finite values, tracebacks,
CUDA/device errors, and MuJoCo unstable messages. GPU memory plateaued rather
than growing with processed input count. Each grasp made exactly 200 object
mesh queries, preserving the original execution workload.

## Correctness details

| Gate | Requirement | warp_raw | warp_refine_fp64 |
|---|---:|---:|---:|
| Success-flag agreement | >=99% | 99.333% | 99.242% |
| Grasp success-rate difference | <=0.5pp | +0.121pp | +0.091pp |
| Eval success-rate difference | <=0.5pp | -0.212pp | -0.273pp |
| QP failure increase | <=0.1pp | 0 | 0 |
| NaN/Inf increase | 0 | 0 | 0 |
| MuJoCo unstable increase | 0 | 0 | 0 |
| Penetration worse | no | no; all zero | no; all zero |
| Contact-distance p50/p95/p99 worse | no | no | **p50 +0.04%** |
| QP-residual p50/p95/p99 worse | no | **p99 +0.87%** | **p99 +0.88%** |

Final-filter distribution details over common successful outputs:

| Metric | Trimesh | warp_raw | warp_refine_fp64 |
|---|---:|---:|---:|
| Contact distance p50 | 9.6234e-4 m | 9.6228e-4 m | 9.6273e-4 m |
| Contact distance p95 | 1.7883e-3 m | 1.7839e-3 m | 1.7873e-3 m |
| Contact distance p99 | 1.9606e-3 m | 1.9587e-3 m | 1.9564e-3 m |
| QP residual p50 | 3.54e-8 | 3.54e-8 | 3.40e-8 |
| QP residual p95 | 2.61e-4 / 2.91e-4 | 2.56e-4 | 2.57e-4 |
| QP residual p99 | 8.284e-4 | 8.356e-4 | 8.357e-4 |

The two Trimesh p95 values differ because the raw and refine comparisons have
different common-success sets. All residuals remain below the unchanged
`1e-3` filter threshold, but the prompt did not provide a tolerance for
distribution regression. The p99 increases are therefore treated as gate
failures rather than rounded away.

Full per-template and per-object counts are stored in
`reports/h200_mesh_query_timing.json`. For raw, 10/33 templates changed and
the largest template change was +2pp; 16 objects changed, with a maximum
absolute object-level change of 7.14pp. For refine, 13/33 templates changed
with a maximum of +3pp; 19 objects changed with a maximum absolute change of
7.41pp. These object percentages have only 25–41 inputs per object and are not
used as independent pass/fail gates.

## Mismatch classification and geometry evidence

The combined committed mismatch CSV contains 2,298 backend/sample rows. Common
successes are included when their pose differs, even if their success flag is
unchanged.

| Backend | A | B | C | D | E | F | H/other |
|---|---:|---:|---:|---:|---:|---:|---:|
| warp_raw | 371 | 9 | 13 | 0 | 7 | 852 | 0 |
| warp_refine_fp64 | 171 | 11 | 14 | 0 | 4 | 846 | 0 |

Here A means both succeed with a changed pose, B is Trimesh-only success, C is
Warp-only success, E indicates changed final QP result, and F indicates a
changed MuJoCo contact path. There were no QP terminations in any run, so no
class-D termination mismatch was observed.

Every B/C sample was marked `REVIEW_REQUIRED` and checked at its initial object
contacts plus available final baseline/candidate contacts using independent
CPU FP64 traversal over every triangle:

| Backend | B/C samples | Geometry G | Geometry H | Trimesh wrong points | Warp wrong points |
|---|---:|---:|---:|---:|---:|
| warp_raw | 22 | 8 | 14 | 9 | 0 |
| warp_refine_fp64 | 25 | 6 | 19 | 9 | 0 |

Thus confirmed Trimesh geometry errors affect at least 8 raw and 6 refine
success-flag mismatches. The remaining 14/19 cannot be explained from the
initial and final contact snapshots alone and remain class H for geometry
causality. No checked disagreement showed a Warp face/closest-point error over
the original `2e-6 m` diagnostic threshold.

## Cache, transfers, and precision

| Metric | Trimesh | warp_raw | warp_refine_fp64 |
|---|---:|---:|---:|
| Queries | 660,000 | 660,000 | 660,000 |
| Queries/grasp input | 200 | 200 | 200 |
| Cache hit rate | n/a | 27.61% | 26.94% |
| Warp mesh/BVH builds | 0 | 2,389 | 2,411 |
| Cache evictions | 0 | 1,877 | 1,899 |
| Final cache entries, 16 workers | 0 | 512 | 512 |
| Cached tensor bytes | 0 | 98.49 MB | 98.49 MB |
| D2H count | 1,650,000 | 990,000 | 990,000 |
| H2D count | 1,986,600 | 1,668,545 | 1,668,655 |
| CUDA synchronization count | 1,650,000 | 992,389 | 992,411 |
| Peak GPU framebuffer | 13,034 MiB | 13,674 MiB | 13,674 MiB |

The cache is exactly bounded at 32 entries per worker. Its hit rate is modest
because unordered multiprocessing distributes 99 meshes across 16 independent
workers; increasing the cache was not tested because the required first-round
setting is 32.

Recorded dtype boundaries are:

| Tensor | dtype/device |
|---|---|
| `cp`, initial `cp_o`, `cp_h` | FP32 / CUDA |
| projected `cp_o` | FP64 / CUDA, unchanged from baseline |
| vertices, normals | FP64 / CUDA |
| faces | int64 CPU source and int64 CUDA cached gather copy |
| raw Warp closest | FP32 / CUDA |
| refined closest before writeback | FP64 / CUDA |
| refined closest written to `cp` | FP32 / CUDA |
| `tri_vert`, `tri_norm` | FP64 / CUDA |
| QP position and normal inputs | FP64 / CUDA; QP matrix CPU interface remains FP32 |

FP64 refinement therefore performs real FP64 geometry before rounding the
selected closest point to the existing FP32 state. It does not promote ADMM.
However, its extra FP64 work does not improve the end-to-end gates here.

## Timing interpretation and backend choice

The isolated mesh-query microbenchmark speedup of 21.99x converts to only
1.46x for raw Warp and 1.11x for FP64 refine in their single correctness runs.
Raw is in the “small effective” 1.2–1.5x band; refine is below the 1.2x value
threshold. FP64 refine is 31.6% slower than raw and still produces different
success/contact paths rather than resolving the end-to-end residual gate.

The prior single-process profile attributes 18.3% of profiled time to the
Trimesh object-query path. In this p16 instrumentation, raw Warp host dispatch
occupies about 1.13% of aggregate worker capacity; raw query plus FP64 refine
occupies about 15.29% for the refine backend. Those percentages are qualified
host-capacity measurements because CUDA work is asynchronous; the end-to-end
680/895-second measurements are authoritative.

The correctness runs recorded mean GPU utilization of 98.0%/97.5%/97.8% and
aggregate job CPU use of 1,586%/1,579%/1,583% for Trimesh/raw/refine. I/O wait
was at most 0.002%. Summed worker host times for object query were
5,049.8/122.9/123.5 seconds; refine added 2,065.9 seconds. BVH construction
added 8.9/9.5 seconds for raw/refine, while summed QP and MuJoCo timings are in
the timing JSON. GPU kernel count was not collected because formal performance
repeats were gated off and Nsight traces were explicitly excluded.

**Recommendation:** keep Trimesh as the production default. Between the two
experimental candidates, `warp_raw` is preferable: it is faster, passes the
same query-accuracy gate, and FP64 refinement provides no demonstrated
downstream benefit. Nevertheless, raw Warp does not pass the current strict
Stage-1B correctness gate, so it should remain opt-in.

Do not start 10k and do not begin hand projection, GPU QP, or MJWarp. A next
round would require an explicit decision on whether the approximately 0.9%
QP-residual p99 change is acceptable or a targeted investigation of the 14/19
unexplained success-flag mismatches. One H200 with p16 remains the recommended
resource configuration for that work.

## Committed artifacts

- `reports/h200_mesh_query_admm_mismatches.csv`: all changed output rows, with
  B/C geometry evidence and REVIEW_REQUIRED status
- `reports/h200_mesh_query_timing.json`: complete timings, cache/transfer/dtype
  counters, correctness distributions, and per-template/per-object success
- `benchmarks/compare_admm_mesh_backends.py`: correctness comparison
- `benchmarks/analyze_admm_mismatch_geometry.py`: independent FP64 B/C audit

Raw output trees, logs, input hard links, telemetry streams, and mismatch input
manifests remain under ignored benchmark directories and are not committed.
