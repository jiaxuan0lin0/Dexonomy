# H200 Warp mesh-query ADMM integration

Stage-1 query status: **QUERY_CORRECTNESS_PASS**

Original zero-tolerance review: **CORRECTNESS_GATE_NOT_PASSED**

Practical-equivalence review (`warp_raw`): **PRACTICAL_EQUIVALENCE_PASS**

Formal performance (`warp_raw`): **PASS**

Stage-1B status: **PASS_3300**

Stage-1 status: **TEN_K_PENDING**

The stage began with `END_TO_END_PENDING`. Both Warp backends completed the
100-input smoke and one 3,300-input end-to-end correctness run without crashes,
NaN/Inf, CUDA errors, QP failures, or MuJoCo unstable messages. They satisfy
the success-agreement and success-rate gates, but both slightly increase the
final QP-residual p99. `warp_refine_fp64` also slightly increases the contact
distance p50. Under the original strict “must not worsen at all” rule, neither
Warp backend passed. That original decision is retained here and in the timing
JSON; it has not been deleted or rewritten.

A later practical-equivalence review supplied explicit backend tolerances while
leaving every algorithm/filter threshold unchanged. Under those tolerances,
`warp_raw` passes correctness and its three formal runs pass the performance
gate. `warp_refine_fp64` is rejected for performance. The 10k run was not
started.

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

| Backend | Query correctness | ADMM agreement | grasp count | eval success | 3,300 time | speedup | Original zero-tolerance pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trimesh | CPU baseline issue known | 100% baseline | 1,239 | 983 / 3,300 (29.79%) | 993 s | 1.00x | Baseline |
| warp_raw | PASS | 99.333% | 1,243 | 976 / 3,300 (29.58%) | 680 s | 1.46x | **No** |
| warp_refine_fp64 | PASS | 99.242% | 1,242 | 974 / 3,300 (29.52%) | 895 s | 1.11x | **No** |

The fresh Trimesh run reproduced the existing baseline: 3,300 processed,
1,239 outputs, and 993 seconds versus the saved 997/999/1,000 seconds. This
confirms that the manifest, p16 environment, and unchanged default path remain
comparable.

## Practical Equivalence Review

This review is additive: the original zero-tolerance failure above remains part
of the record. The new tolerances judge numerical backend equivalence only and
are not written into the ADMM filters:

- contact-distance p50/p95/p99: candidate minus baseline `<= 2e-6 m`
- QP-residual p50/p95/p99: candidate minus baseline `<= 1e-5`

All original filter thresholds, including the QP residual threshold `1e-3`,
remain unchanged.

| Practical gate | Requirement | warp_raw result | Status |
|---|---:|---:|---:|
| Query correctness | prior diagnostic pass | no checked Warp closest-point error >2e-6 m | PASS |
| Success-flag agreement | >=99% | 99.333% | PASS |
| Grasp-rate difference | <=0.5pp | +0.121pp | PASS |
| Eval-rate difference | <=0.5pp | -0.212pp | PASS |
| Contact distance p50 delta | <=2e-6 m | -5.66e-8 m | PASS |
| Contact distance p95 delta | <=2e-6 m | -4.44e-6 m | PASS |
| Contact distance p99 delta | <=2e-6 m | -1.90e-6 m | PASS |
| QP residual p50 delta | <=1e-5 | -7.16e-12 | PASS |
| QP residual p95 delta | <=1e-5 | -4.93e-6 | PASS |
| QP residual p99 delta | <=1e-5 | +7.18e-6 | PASS |
| QP/NaN/unstable increase | specified limits | all zero | PASS |
| Penetration | must not worsen | all zero | PASS |

The QP-residual p99 increase is 0.718% of the unchanged `1e-3` filter
threshold, and the candidate p99 remains 1.644e-4 below that threshold.
Independent CPU FP64 checks found no Warp closest-point error among the audited
flag mismatches and confirmed that some disagreements came from Trimesh.

Therefore `warp_raw` is **PRACTICAL_EQUIVALENCE_PASS** and proceeded to formal
performance with status **FORMAL_PERFORMANCE_PENDING**, which became
**FORMAL_PERFORMANCE_PASS** after the three repeats. `warp_refine_fp64` is
**PERFORMANCE_REJECTED**: its single
correctness run was below 1.2x and showed no downstream numerical benefit, so
it was not repeated.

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

## Formal warp_raw performance

Only `warp_raw` was repeated. All three runs used commit `568e853`, the same
3,300 manifest, p16, cache size 32, 100 ADMM steps, GPU0, CPU affinity
`0-31,64-95`, and one thread for OMP/MKL/OpenBLAS/NumExpr. Each used a fresh
output directory. The prior correctness run warmed the retained Warp code
cache, so no cold first-JIT run is mixed into these repeats.

| Run | Time | initialization/s | grasp outputs | eval successes | GPU mean | Peak FB | Job CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 686 s | 4.810 | 1,243 | 976 | 96.426% | 13,674 MiB | 1,555% |
| 2 | 688 s | 4.797 | 1,243 | 976 | 96.611% | 13,674 MiB | 1,555% |
| 3 | 688 s | 4.797 | 1,243 | 976 | 96.233% | 13,674 MiB | 1,555% |

The 2-second `nvidia-smi dmon` activation proxy was 14 seconds in every run.
This is normal process/worker startup, not cold JIT. The late third- and fourth-
quarter framebuffer medians were both 13,674 MiB in every run, giving zero
late plateau growth.

| Run | Cache hit/miss | Hit rate | BVH builds / seconds | Query host seconds | QP seconds | MuJoCo seconds | H2D / D2H / sync |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 914 / 2,386 | 27.70% | 2,386 / 9.04 | 124.19 | 7,628.72 | 322.24 | 1,668,530 / 990,000 / 992,386 |
| 2 | 915 / 2,385 | 27.73% | 2,385 / 8.90 | 124.25 | 7,645.77 | 322.75 | 1,668,525 / 990,000 / 992,385 |
| 3 | 851 / 2,449 | 25.79% | 2,449 / 10.83 | 124.78 | 7,650.51 | 322.50 | 1,668,845 / 990,000 / 992,449 |

The time statistics are min 686 s, median 688 s, max 688 s, mean 687.33 s,
population standard deviation 0.943 s, coefficient of variation 0.137%, and
range/median 0.291%. Against the stable Trimesh median of 999 s from
997/999/1,000 s, median speedup is **1.452x**. The fresh 993-second Trimesh run
remains a separate reproducibility confirmation. This is the “small effective”
1.2–1.5x band and passes the >=1.2x performance gate.

All output/eval counts exactly match the verified correctness run. Across all
three repeats there were zero matched traceback, CUDA/device, NaN/Inf, or
MuJoCo unstable messages, and no late GPU-memory growth.

| Backend | Correctness | Three times | Median speedup | Run variation | Final status |
|---|---|---|---:|---:|---|
| Trimesh | Reference | 997 / 999 / 1,000 s; fresh 993 s | 1.000x | stable triple CV 0.125% | BASELINE |
| warp_raw | QUERY_CORRECTNESS_PASS; PRACTICAL_EQUIVALENCE_PASS | 686 / 688 / 688 s | **1.452x** | CV 0.137% | **PASS_3300** |
| warp_refine_fp64 | QUERY_CORRECTNESS_PASS | not run | n/a | n/a | **PERFORMANCE_REJECTED** |

Stage 1B is therefore **PASS_3300** and Stage 1 is **TEN_K_PENDING**.

## Paired bootstrap stability analysis

The analysis used 10,000 paired resamples with seed `20260822`, with one fixed-
manifest input as the resampling unit. For contact and QP metrics, each sampled
common-success input contributes its associated contacts/result. Candidate
minus baseline estimates and 95% intervals are:

| Metric | Observed difference | 95% bootstrap interval |
|---|---:|---:|
| Grasp success rate | +0.1212 pp | [-0.1515, +0.3939] pp |
| Eval success rate | -0.2121 pp | [-0.5152, +0.0909] pp |
| Contact distance p50 | -5.66e-8 m | [-6.85e-7, +6.75e-7] m |
| Contact distance p95 | -4.44e-6 m | [-1.58e-5, +3.40e-6] m |
| Contact distance p99 | -1.90e-6 m | [-8.64e-6, +6.27e-6] m |
| QP residual p50 | -7.16e-12 | [-2.22e-9, +2.99e-9] |
| QP residual p95 | -4.93e-6 | [-9.49e-5, +1.24e-4] |
| QP residual p99 | +7.18e-6 | [-3.38e-5, +8.58e-5] |

These intervals describe representative uncertainty for this fixed manifest,
not run-to-run randomness. They do not override deterministic per-input
comparisons, are not new hard gates, and are not used to relax any threshold.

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
the timing JSON. GPU kernel count was not collected because Nsight/profile
traces were excluded from this benchmark scope.

**Recommendation:** keep Trimesh as the production default. Between the two
experimental candidates, `warp_raw` is preferable: it is faster, passes the
same query-accuracy gate, and FP64 refinement provides no demonstrated
downstream benefit. Raw Warp passes the newly specified practical-equivalence
and formal-performance gates, but it remains opt-in as requested; the default
is not changed.

Do not start 10k and do not begin hand projection, GPU QP, or MJWarp until the
user confirms the next step. One H200 with p16 remains the recommended resource
configuration.

## Committed artifacts

- `reports/h200_mesh_query_admm_mismatches.csv`: all changed output rows, with
  B/C geometry evidence and REVIEW_REQUIRED status
- `reports/h200_mesh_query_timing.json`: complete timings, cache/transfer/dtype
  counters, correctness distributions, formal repeats, bootstrap results, and
  per-template/per-object success
- `reports/h200_mesh_query_formal_performance.json`: standalone formal repeat,
  practical-equivalence, and bootstrap record
- `benchmarks/compare_admm_mesh_backends.py`: correctness comparison
- `benchmarks/analyze_admm_mismatch_geometry.py`: independent FP64 B/C audit
- `benchmarks/bootstrap_admm_backend_equivalence.py`: paired bootstrap
- `benchmarks/build_admm_formal_performance.py`: committed report builder

Raw output trees, logs, input hard links, telemetry streams, and mismatch input
manifests remain under ignored benchmark directories and are not committed.
