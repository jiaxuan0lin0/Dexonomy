# H200 mesh-query Stage-1 final 10k validation

**STAGE_1 = PASS_10K**

**RECOMMENDED_BACKEND = warp_raw**

**PRODUCTION_DEFAULT_CHANGE = PENDING_USER_DECISION**

| Backend | Inputs | Grasps | Eval success | Time | Throughput | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Trimesh | 10000 | 3812 | 2988 | 2984s | 3.351 inputs/s | 1.000x |
| warp_raw | 10000 | 3800 | 2973 | 2045s | 4.890 inputs/s | 1.459x |

## Acceptance gates

| Gate | Requirement | Result | Pass |
|---|---:|---:|:---:|
| Success-flag agreement | >= 0.99 | 0.991200 | PASS |
| Grasp success-rate abs diff | <= 0.5 | 0.120000 | PASS |
| Eval success-rate abs diff | <= 0.5 | 0.150000 | PASS |
| QP failure-rate increase | <= 0.1 | 0 | PASS |
| NaN/Inf increase | = 0 | 0 | PASS |
| MuJoCo unstable increase | = 0 | 0 | PASS |
| Penetration delta | candidate <= baseline | 0 | PASS |
| Contact-distance candidate-baseline | p50/p95/p99 <= 2e-6 m | p50=-1.603039e-07, p95=-8.458621e-07, p99=1.072264e-06 | PASS |
| QP-residual candidate-baseline | p50/p95/p99 <= 1e-5 | p50=-3.123680e-10, p95=-3.319574e-06, p99=9.513877e-06 | PASS |
| Warp vs CPU FP64 geometry | p99 <= 2e-6 m and max <= 2e-5 m | p99_m=1.103006e-08, max_m=1.971675e-06 | PASS |
| End-to-end scale speedup | >= 1.2x | 1.459169 | PASS |
| Object mesh queries/input | = 200 | 200.000000 | PASS |

All fixed gates pass without changing any algorithm, filter threshold, or iteration parameter. The production default remains `trimesh`; changing it is explicitly deferred to the user.

## Scope, isolation, and controls

- Slurm Job `62186` on `crane7`, GPU `NVIDIA H200 NVL`, commit `39358976d7f12124462418058db6c7b8a6ba9552`.
- Fixed manifest `benchmarks/manifests/h200_final_10000.json` contains 10,000 entries and 10,000 unique paths. Both backends used the same order.
- Runs used new independent output roots with `skip_done=false`; neither root contained prior results.
- The isolated partial result set remains untouched at 625 outputs. Those outputs correspond to 625 inputs in the fixed manifest, but no old output was present in either clean root or reused (`reused=0`): all 10,000 inputs were recomputed with `skip_done=false`.
- Run order: trimesh then warp_raw. Both runs checksum-read all 10,000 source NPY files during staging before the timed command; measured I/O wait remained negligible.
- Configuration: hand `sharpa`, op `grasp_admm`, step/substep `100/10`, step_obj/step_hand `1/1`, rho `1000`, lr_obj `0.0002`, p `16`, cache `32`, 1 GPU.
- `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `NUMEXPR_NUM_THREADS` were all 1.
- `numactl was unavailable; lscpu and nvidia-smi topology were recorded`.

## Runtime counters and telemetry

| Metric | Trimesh | warp_raw |
|---|---:|---:|
| Processed inputs | 10000 | 10000 |
| Grasp outputs | 3812 | 3800 |
| Eval successes | 2988 | 2973 |
| Terminations | 0 | 0 |
| QP failures | 0 | 0 |
| NaN/Inf output values | 0 | 0 |
| MuJoCo unstable/error log matches | 0 | 0 |
| Grasp filter failures | 6187 | 6199 |
| Pregrasp filter failures | 1 | 1 |
| Elapsed (s) | 2984.000000 | 2045.000000 |
| Eval elapsed (s) | 43.000000 | 43.000000 |
| Initialization/s | 3.351206 | 4.889976 |
| Grasp output/s | 1.277480 | 1.858191 |
| Eval success / end-to-end s | 1.001340 | 1.453790 |
| Mesh queries | 2000000 | 2000000 |
| Queries/input | 200.000000 | 200.000000 |
| Cache hits | 0 | 2327 |
| Cache misses | 0 | 7673 |
| Cache hit rate | 0.00% | 23.27% |
| BVH builds | 0 | 7673 |
| Cache evictions | 0 | 7161 |
| H2D transfers | 6020000 | 5058365 |
| D2H transfers | 5000000 | 3000000 |
| CUDA synchronizations | 5000000 | 3007673 |
| GPU SM mean (%) | 98.438000 | 98.014000 |
| GPU SM max (%) | 99.000000 | 99.000000 |
| GPU FB max (MiB) | 13034.000000 | 13674.000000 |
| CPU usage (% of one core) | 1588 | 1583 |
| Mean CPU busy (%) | 12.468 | 12.419 |
| Mean I/O wait (%) | 0.001 | 0.002 |
| Peak command RSS (KiB) | 2658124 | 2761488 |

Warp reduced summed host mesh-query dispatch time from 15204.341s to 374.657s. Its 7,673 cache misses caused 7,673 BVH builds and 7,161 evictions; despite that, end-to-end speedup was 1.459x. Late-run GPU-memory plateau growth was 0 MiB.
Maximum rss is the /usr/bin/time command-process peak, not node-wide aggregate rss.

## Paired correctness

- Success flags agree on 99.12% of inputs. Trimesh-only B: 50; Warp-only C: 38; both successful: 3762.
- Grasp counts differ by -0.120 pp; eval counts differ by -0.150 pp.
- All 3,850 paired output differences are recorded with `REVIEW_REQUIRED`; 266 are near an unchanged filter threshold, including 7 B/C cases.

### Contact-distance and QP-residual distributions

| Metric | Backend | Count | p50 | p95 | p99 | Max |
|---|---|---:|---:|---:|---:|---:|
| Contact distance (m) | Trimesh | 42669 | 9.639614e-04 | 1.795667e-03 | 1.959554e-03 | 1.999746e-03 |
| Contact distance (m) | warp_raw | 42631 | 9.638011e-04 | 1.794821e-03 | 1.960626e-03 | 1.999920e-03 |
| QP residual | Trimesh | 3762 | 3.609504e-08 | 2.595417e-04 | 8.223164e-04 | 9.979036e-04 |
| QP residual | warp_raw | 3762 | 3.578267e-08 | 2.562221e-04 | 8.318303e-04 | 9.996615e-04 |
| Penetration (m) | Trimesh | 42669 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 |
| Penetration (m) | warp_raw | 42631 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 |

### B/C CPU FP64 geometry audit

All 88 B/C inputs were audited. The audit covered 1,238 initial/final query points by brute-force CPU float64 point-to-triangle comparison; Trimesh was not assumed to be ground truth.

| Backend | Count | Mean (m) | p50 (m) | p95 (m) | p99 (m) | Max (m) |
|---|---:|---:|---:|---:|---:|---:|
| Trimesh | 1238 | 9.471439e-07 | 4.336809e-19 | 1.228488e-09 | 2.041360e-05 | 1.894006e-04 |
| warp_raw | 1238 | 3.413994e-09 | 1.219872e-09 | 5.555020e-09 | 1.103006e-08 | 1.971675e-06 |

- Trimesh wrong points: 22; Warp wrong points: 0.
- Geometry explanations: G (independent FP64 check identifies Trimesh error) = 20; H (no discrete Trimesh error found; ADMM divergence remains unexplained) = 68.
- Warp p99 `1.103006e-08 m` and max `1.971675e-06 m` both satisfy the original geometry gate. No Warp geometry regression was found.

### Mismatch classification

| Class | Operational meaning | Count |
|---|---|---:|
| A | Both succeed; pose differs without the E/F trigger | 1109 |
| B | Trimesh succeeds, Warp fails | 50 |
| C | Trimesh fails, Warp succeeds | 38 |
| D | Termination reason differs | 0 |
| E | Both succeed; final QP result changes without contact-path change | 25 |
| F | Both succeed; MuJoCo/contact path changes | 2628 |
| G | B/C explained by independent FP64 evidence as Trimesh error | 20 |
| H | B/C not explained by a discrete geometry error | 68 |

G/H annotate the 88 B/C rows and are therefore not additive to A-F. The full per-input evidence and unchanged-filter margins are in `reports/h200_mesh_query_10k_mismatches.csv`.

## Cache hit-rate progression

Actual final cumulative Warp hit rate was 23.27%. Worker metric files contain cumulative counters and are overwritten after each input; no periodic snapshots were retained.

The series below is a non-gating 16-worker round-robin manifest-order LRU32 locality replay, not the actual dynamic imap_unordered schedule.

| Processed inputs | Round-robin LRU32 proxy cumulative hit rate |
|---:|---:|
| 1000 | 15.80% |
| 2000 | 14.90% |
| 3000 | 16.07% |
| 4000 | 16.78% |
| 5000 | 18.90% |
| 6000 | 18.95% |
| 7000 | 19.39% |
| 8000 | 18.96% |
| 9000 | 20.00% |
| 10000 | 20.63% |

The proxy is reported only because periodic actual counters were not retained; it is not used for acceptance or performance claims.

## Existing 3300-run repeatability check

No 3300 workload was rerun. The three existing formal Warp outputs were compared directly.

| Check | Result |
|---|---:|
| Processed sets identical | True ([3300, 3300, 3300]) |
| Grasp sets identical | True ([1243, 1243, 1243]) |
| Eval sets identical | True ([976, 976, 976]) |
| Success-flag changes | 0 |
| Output field mismatches | 0 |
| Non-bitwise-identical outputs | 0 |
| Max qpos abs difference | 0.000000e+00 |
| Max contact-position difference (m) | 0.000000e+00 |
| Max QP-residual difference | 0.000000e+00 |

## Stratified statistics

Absolute differences below are between Warp and Trimesh success rates. Groups with fewer than 30 inputs are marked but are not standalone hard gates.

### By template

| Group | N | Trimesh grasp | Warp grasp | Abs diff (pp) | Trimesh eval | Warp eval | Abs diff (pp) | Small sample |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| 10_Power_Disk | 304 | 55 (18.09%) | 55 (18.09%) | 0.000 | 51 (16.78%) | 51 (16.78%) | 0.000 | no |
| 11_Power_Sphere | 303 | 211 (69.64%) | 212 (69.97%) | 0.330 | 177 (58.42%) | 178 (58.75%) | 0.330 | no |
| 12_Precision_Disk | 303 | 149 (49.17%) | 151 (49.83%) | 0.660 | 119 (39.27%) | 117 (38.61%) | 0.660 | no |
| 13_Precision_Sphere | 303 | 201 (66.34%) | 200 (66.01%) | 0.330 | 154 (50.83%) | 155 (51.16%) | 0.330 | no |
| 14_Tripod | 303 | 174 (57.43%) | 174 (57.43%) | 0.000 | 113 (37.29%) | 114 (37.62%) | 0.330 | no |
| 15_Fixed_Hook | 303 | 21 (6.93%) | 21 (6.93%) | 0.000 | 17 (5.61%) | 17 (5.61%) | 0.000 | no |
| 16_Lateral | 303 | 103 (33.99%) | 97 (32.01%) | 1.980 | 71 (23.43%) | 67 (22.11%) | 1.320 | no |
| 17_Index_Finger_Extension | 303 | 115 (37.95%) | 117 (38.61%) | 0.660 | 106 (34.98%) | 107 (35.31%) | 0.330 | no |
| 18_Extensior_Type | 303 | 133 (43.89%) | 134 (44.22%) | 0.330 | 127 (41.91%) | 127 (41.91%) | 0.000 | no |
| 19_Distal | 303 | 37 (12.21%) | 37 (12.21%) | 0.000 | 31 (10.23%) | 33 (10.89%) | 0.660 | no |
| 1_Large_Diameter | 303 | 190 (62.71%) | 190 (62.71%) | 0.000 | 164 (54.13%) | 164 (54.13%) | 0.000 | no |
| 20_Writing_Tripod | 303 | 180 (59.41%) | 180 (59.41%) | 0.000 | 166 (54.79%) | 165 (54.46%) | 0.330 | no |
| 21_Tripod_Variation | 303 | 119 (39.27%) | 117 (38.61%) | 0.660 | 100 (33.00%) | 99 (32.67%) | 0.330 | no |
| 22_Parallel_Extension | 303 | 95 (31.35%) | 95 (31.35%) | 0.000 | 91 (30.03%) | 91 (30.03%) | 0.000 | no |
| 23_Adduction_Grip | 303 | 145 (47.85%) | 143 (47.19%) | 0.660 | 105 (34.65%) | 100 (33.00%) | 1.650 | no |
| 24_Tip_Pinch | 303 | 106 (34.98%) | 107 (35.31%) | 0.330 | 65 (21.45%) | 68 (22.44%) | 0.990 | no |
| 25_Lateral_Tripod | 303 | 43 (14.19%) | 44 (14.52%) | 0.330 | 32 (10.56%) | 31 (10.23%) | 0.330 | no |
| 26_Sphere_4_Finger | 303 | 132 (43.56%) | 133 (43.89%) | 0.330 | 120 (39.60%) | 120 (39.60%) | 0.000 | no |
| 27_Quadpod | 303 | 209 (68.98%) | 211 (69.64%) | 0.660 | 165 (54.46%) | 166 (54.79%) | 0.330 | no |
| 28_Sphere_3_Finger | 303 | 134 (44.22%) | 133 (43.89%) | 0.330 | 119 (39.27%) | 120 (39.60%) | 0.330 | no |
| 29_Stick | 303 | 38 (12.54%) | 37 (12.21%) | 0.330 | 37 (12.21%) | 35 (11.55%) | 0.660 | no |
| 2_Small_Diameter | 303 | 35 (11.55%) | 34 (11.22%) | 0.330 | 27 (8.91%) | 27 (8.91%) | 0.000 | no |
| 30_Palmar | 303 | 89 (29.37%) | 86 (28.38%) | 0.990 | 54 (17.82%) | 53 (17.49%) | 0.330 | no |
| 31_Ring | 303 | 114 (37.62%) | 114 (37.62%) | 0.000 | 85 (28.05%) | 87 (28.71%) | 0.660 | no |
| 32_Ventral | 303 | 33 (10.89%) | 33 (10.89%) | 0.000 | 29 (9.57%) | 29 (9.57%) | 0.000 | no |
| 33_Inferior_Pincer | 303 | 116 (38.28%) | 118 (38.94%) | 0.660 | 85 (28.05%) | 85 (28.05%) | 0.000 | no |
| 3_Medium_Wrap | 303 | 85 (28.05%) | 84 (27.72%) | 0.330 | 77 (25.41%) | 77 (25.41%) | 0.000 | no |
| 4_Adducted_Thumb | 303 | 163 (53.80%) | 162 (53.47%) | 0.330 | 118 (38.94%) | 115 (37.95%) | 0.990 | no |
| 5_Light_Tool | 303 | 95 (31.35%) | 94 (31.02%) | 0.330 | 65 (21.45%) | 64 (21.12%) | 0.330 | no |
| 6_Prismatic_4_Finger | 303 | 144 (47.52%) | 144 (47.52%) | 0.000 | 98 (32.34%) | 96 (31.68%) | 0.660 | no |
| 7_Prismatic_3_Finger | 303 | 130 (42.90%) | 127 (41.91%) | 0.990 | 83 (27.39%) | 79 (26.07%) | 1.320 | no |
| 8_Prismatic_2_Finger | 303 | 145 (47.85%) | 145 (47.85%) | 0.000 | 93 (30.69%) | 95 (31.35%) | 0.660 | no |
| 9_Palmar_Pinch | 303 | 73 (24.09%) | 71 (23.43%) | 0.660 | 44 (14.52%) | 41 (13.53%) | 0.990 | no |

### By object

| Group | N | Trimesh grasp | Warp grasp | Abs diff (pp) | Trimesh eval | Warp eval | Abs diff (pp) | Small sample | Triangles | Convexity | Watertight |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|:---:|:---:|
| core_bottle_5cbf1e8f31bae4cd67d1cb27b1ca00d7 | 97 | 20 (20.62%) | 20 (20.62%) | 0.000 | 18 (18.56%) | 18 (18.56%) | 0.000 | no | 3996 | concave | true |
| core_bottle_6da7fa9722b2a12d195232a03d04563a | 110 | 63 (57.27%) | 62 (56.36%) | 0.909 | 61 (55.45%) | 61 (55.45%) | 0.000 | no | 3996 | concave | true |
| core_bottle_b742bd7f675191c24ad6a0c67b7f7a5b | 97 | 67 (69.07%) | 66 (68.04%) | 1.031 | 59 (60.82%) | 57 (58.76%) | 2.062 | no | 3996 | concave | true |
| core_camera_4f2a9bf0d8eb00e0a570c6c691c987a8 | 107 | 29 (27.10%) | 29 (27.10%) | 0.000 | 20 (18.69%) | 20 (18.69%) | 0.000 | no | 3996 | concave | true |
| core_camera_9d79c246317bbbe87f72d6c7f2024896 | 84 | 36 (42.86%) | 31 (36.90%) | 5.952 | 28 (33.33%) | 22 (26.19%) | 7.143 | no | 4004 | concave | true |
| core_camera_a8961c59576972cb57682b709eb0ab19 | 112 | 37 (33.04%) | 36 (32.14%) | 0.893 | 28 (25.00%) | 28 (25.00%) | 0.000 | no | 3996 | concave | true |
| core_cellphone_180f36e0bdb9b33f53de6f45c4ae68a9 | 107 | 30 (28.04%) | 30 (28.04%) | 0.000 | 13 (12.15%) | 13 (12.15%) | 0.000 | no | 3996 | concave | true |
| core_cellphone_34e36249166b8c6bc3f912172873d52f | 104 | 38 (36.54%) | 38 (36.54%) | 0.000 | 29 (27.88%) | 29 (27.88%) | 0.000 | no | 3996 | concave | true |
| core_cellphone_388798a892636235d2a526c0a7ff71e | 99 | 31 (31.31%) | 31 (31.31%) | 0.000 | 23 (23.23%) | 23 (23.23%) | 0.000 | no | 3996 | concave | true |
| core_cellphone_3d1d0255e2163917f4ad1770263e7f39 | 99 | 41 (41.41%) | 42 (42.42%) | 1.010 | 30 (30.30%) | 31 (31.31%) | 1.010 | no | 3996 | concave | true |
| core_cellphone_401d5604ebfb4b43a7d4c094203303b1 | 105 | 43 (40.95%) | 43 (40.95%) | 0.000 | 34 (32.38%) | 33 (31.43%) | 0.952 | no | 3996 | concave | true |
| core_cellphone_427d255534038d47e5eda863cef11226 | 102 | 28 (27.45%) | 28 (27.45%) | 0.000 | 18 (17.65%) | 18 (17.65%) | 0.000 | no | 3996 | concave | true |
| core_cellphone_49081a0c0cd4ad32166f3c6af52a7c59 | 101 | 36 (35.64%) | 36 (35.64%) | 0.000 | 27 (26.73%) | 24 (23.76%) | 2.970 | no | 3996 | concave | true |
| core_cellphone_4dfc1e4efd7fbf083cdba96133f0c38f | 109 | 47 (43.12%) | 46 (42.20%) | 0.917 | 37 (33.94%) | 37 (33.94%) | 0.000 | no | 3996 | concave | true |
| core_cellphone_693fba444859fb7d54c65e829609f393 | 96 | 33 (34.38%) | 32 (33.33%) | 1.042 | 23 (23.96%) | 22 (22.92%) | 1.042 | no | 3996 | concave | true |
| core_cellphone_758b9da6bf573838d214322c26aa0cfd | 113 | 40 (35.40%) | 40 (35.40%) | 0.000 | 26 (23.01%) | 26 (23.01%) | 0.000 | no | 3996 | concave | true |
| core_cellphone_9e5b9dd860689c5c217f93816a639386 | 97 | 46 (47.42%) | 47 (48.45%) | 1.031 | 34 (35.05%) | 34 (35.05%) | 0.000 | no | 4006 | concave | true |
| core_cellphone_ac1e771d6392e912f594ca916b37180c | 108 | 39 (36.11%) | 39 (36.11%) | 0.000 | 34 (31.48%) | 34 (31.48%) | 0.000 | no | 3996 | concave | true |
| core_cellphone_b9f67617cf320c20de4349e5bfa4fedb | 100 | 63 (63.00%) | 61 (61.00%) | 2.000 | 54 (54.00%) | 53 (53.00%) | 1.000 | no | 3996 | concave | true |
| core_cellphone_d7c350e5d29074c9b4c216fa1de7d5a1 | 95 | 43 (45.26%) | 44 (46.32%) | 1.053 | 23 (24.21%) | 23 (24.21%) | 0.000 | no | 3996 | concave | true |
| core_cellphone_db4c6fcc45cdee08d8dc338f42ea38e9 | 91 | 35 (38.46%) | 35 (38.46%) | 0.000 | 19 (20.88%) | 19 (20.88%) | 0.000 | no | 3996 | concave | true |
| core_cellphone_e9352850a60bbee4975308da62ab2e39 | 110 | 39 (35.45%) | 39 (35.45%) | 0.000 | 30 (27.27%) | 30 (27.27%) | 0.000 | no | 3996 | concave | true |
| core_cellphone_ff9e8c139527c8b85f16c469ffeb982e | 95 | 32 (33.68%) | 32 (33.68%) | 0.000 | 23 (24.21%) | 23 (24.21%) | 0.000 | no | 3996 | concave | true |
| core_jar_39a8179c80a38ee130612f5c0ef21eb8 | 84 | 1 (1.19%) | 1 (1.19%) | 0.000 | 1 (1.19%) | 1 (1.19%) | 0.000 | no | 3996 | concave | true |
| core_jar_3e2dd918360309554b3c42e318f3affc | 102 | 47 (46.08%) | 46 (45.10%) | 0.980 | 41 (40.20%) | 40 (39.22%) | 0.980 | no | 3998 | concave | true |
| core_jar_6c7bcc925e7c6fdfb33495457ee36a49 | 100 | 28 (28.00%) | 28 (28.00%) | 0.000 | 15 (15.00%) | 15 (15.00%) | 0.000 | no | 4002 | concave | true |
| core_jar_85ad6844a52ec08cdf7d84aa9195db06 | 95 | 31 (32.63%) | 31 (32.63%) | 0.000 | 19 (20.00%) | 19 (20.00%) | 0.000 | no | 3996 | concave | true |
| core_jar_a258544f4f27cb7fbbdc99ec57ef9c40 | 111 | 63 (56.76%) | 64 (57.66%) | 0.901 | 56 (50.45%) | 60 (54.05%) | 3.604 | no | 3996 | concave | true |
| core_mug_127944b6dabee1c9e20e92c5b8147e4a | 94 | 52 (55.32%) | 49 (52.13%) | 3.191 | 49 (52.13%) | 46 (48.94%) | 3.191 | no | 3996 | concave | true |
| core_mug_8b780e521c906eaf95a4f7ae0be930ac | 122 | 69 (56.56%) | 68 (55.74%) | 0.820 | 65 (53.28%) | 63 (51.64%) | 1.639 | no | 4000 | concave | true |
| core_mug_bf2b5e941b43d030138af902bc222a59 | 99 | 37 (37.37%) | 35 (35.35%) | 2.020 | 35 (35.35%) | 33 (33.33%) | 2.020 | no | 3996 | concave | true |
| core_pillow_2fe82cff107cbeaeb357233991a61d01 | 104 | 46 (44.23%) | 46 (44.23%) | 0.000 | 38 (36.54%) | 38 (36.54%) | 0.000 | no | 3996 | concave | true |
| core_pistol_10640377f4eb9ecdadceecd3bc8bde14 | 102 | 52 (50.98%) | 52 (50.98%) | 0.000 | 38 (37.25%) | 38 (37.25%) | 0.000 | no | 4000 | concave | true |
| core_pistol_34d72e4e5e487d9c93550d252b5c25ef | 94 | 46 (48.94%) | 45 (47.87%) | 1.064 | 41 (43.62%) | 42 (44.68%) | 1.064 | no | 4008 | concave | true |
| core_pistol_506a25c906db09ca1bd872e105bb611f | 101 | 51 (50.50%) | 51 (50.50%) | 0.000 | 43 (42.57%) | 43 (42.57%) | 0.000 | no | 4000 | concave | true |
| core_pistol_9accc818df62042146be58202cd6477e | 100 | 47 (47.00%) | 47 (47.00%) | 0.000 | 35 (35.00%) | 35 (35.00%) | 0.000 | no | 4004 | concave | true |
| core_pistol_c693ffa50f62a2825fca1d021553f9e4 | 107 | 38 (35.51%) | 40 (37.38%) | 1.869 | 22 (20.56%) | 25 (23.36%) | 2.804 | no | 4000 | concave | true |
| core_pistol_d747c1f677349e78803b54e9738b20a6 | 83 | 32 (38.55%) | 32 (38.55%) | 0.000 | 23 (27.71%) | 22 (26.51%) | 1.205 | no | 4004 | concave | true |
| core_remote_5938818cc2f2cfbe9cb9203a133c0554 | 94 | 56 (59.57%) | 58 (61.70%) | 2.128 | 49 (52.13%) | 51 (54.26%) | 2.128 | no | 3996 | concave | true |
| core_remote_7af8b6f6f78d0eddea30b1080420ecf9 | 95 | 34 (35.79%) | 35 (36.84%) | 1.053 | 24 (25.26%) | 23 (24.21%) | 1.053 | no | 3996 | concave | true |
| core_remote_b2c79f7add7cb56ac03df0bb156692e3 | 107 | 49 (45.79%) | 49 (45.79%) | 0.000 | 28 (26.17%) | 28 (26.17%) | 0.000 | no | 3996 | concave | true |
| ddg_bigbird_quaker_chewy_peanut_butter | 97 | 51 (52.58%) | 52 (53.61%) | 1.031 | 50 (51.55%) | 50 (51.55%) | 0.000 | no | 3996 | concave | true |
| ddg_gd_donut_poisson_000 | 103 | 41 (39.81%) | 41 (39.81%) | 0.000 | 35 (33.98%) | 35 (33.98%) | 0.000 | no | 4000 | concave | true |
| ddg_gd_donut_poisson_001 | 106 | 76 (71.70%) | 76 (71.70%) | 0.000 | 75 (70.75%) | 74 (69.81%) | 0.943 | no | 4000 | concave | true |
| ddg_gd_egg_poisson_006 | 93 | 61 (65.59%) | 62 (66.67%) | 1.075 | 60 (64.52%) | 60 (64.52%) | 0.000 | no | 3996 | concave | true |
| ddg_gd_egg_poisson_009 | 107 | 35 (32.71%) | 35 (32.71%) | 0.000 | 30 (28.04%) | 30 (28.04%) | 0.000 | no | 3996 | concave | true |
| ddg_gd_mushroom_poisson_006 | 87 | 1 (1.15%) | 1 (1.15%) | 0.000 | 0 (0.00%) | 0 (0.00%) | 0.000 | no | 3996 | concave | true |
| ddg_gd_shampoo_new_poisson_001 | 101 | 35 (34.65%) | 33 (32.67%) | 1.980 | 31 (30.69%) | 31 (30.69%) | 0.000 | no | 3996 | concave | true |
| ddg_gd_tape_poisson_004 | 183 | 62 (33.88%) | 63 (34.43%) | 0.546 | 56 (30.60%) | 56 (30.60%) | 0.000 | no | 4000 | concave | true |
| ddg_gd_tetra_pak_poisson_016 | 103 | 62 (60.19%) | 62 (60.19%) | 0.000 | 53 (51.46%) | 53 (51.46%) | 0.000 | no | 3996 | concave | true |
| ddg_gd_tetra_pak_poisson_021 | 97 | 3 (3.09%) | 3 (3.09%) | 0.000 | 3 (3.09%) | 3 (3.09%) | 0.000 | no | 3996 | concave | true |
| ddg_gd_toilet_paper_poisson_005 | 97 | 1 (1.03%) | 1 (1.03%) | 0.000 | 1 (1.03%) | 1 (1.03%) | 0.000 | no | 4000 | concave | true |
| ddg_gd_zucchini_poisson_001 | 97 | 53 (54.64%) | 52 (53.61%) | 1.031 | 44 (45.36%) | 45 (46.39%) | 1.031 | no | 3996 | concave | true |
| ddg_kit_BakingSoda | 96 | 0 (0.00%) | 0 (0.00%) | 0.000 | 0 (0.00%) | 0 (0.00%) | 0.000 | no | 3996 | concave | true |
| ddg_kit_Rusk | 92 | 57 (61.96%) | 58 (63.04%) | 1.087 | 55 (59.78%) | 54 (58.70%) | 1.087 | no | 3996 | concave | true |
| ddg_kit_RuskWholemeal | 97 | 36 (37.11%) | 35 (36.08%) | 1.031 | 31 (31.96%) | 31 (31.96%) | 0.000 | no | 3996 | concave | true |
| mujoco_BUNNY_RATTLE | 91 | 51 (56.04%) | 51 (56.04%) | 0.000 | 38 (41.76%) | 39 (42.86%) | 1.099 | no | 4000 | concave | true |
| mujoco_Chelsea_lo_fl_rdheel_zAQrnhlEfw8 | 107 | 59 (55.14%) | 58 (54.21%) | 0.935 | 42 (39.25%) | 41 (38.32%) | 0.935 | no | 3996 | concave | true |
| mujoco_Cole_Hardware_Dishtowel_Blue | 110 | 36 (32.73%) | 36 (32.73%) | 0.000 | 18 (16.36%) | 18 (16.36%) | 0.000 | no | 3996 | concave | true |
| mujoco_Ecoforms_Plant_Container_QP_Turquoise | 88 | 17 (19.32%) | 17 (19.32%) | 0.000 | 13 (14.77%) | 13 (14.77%) | 0.000 | no | 4028 | concave | true |
| mujoco_Krill_Oil | 103 | 2 (1.94%) | 2 (1.94%) | 0.000 | 2 (1.94%) | 2 (1.94%) | 0.000 | no | 3996 | concave | true |
| mujoco_Office_Depot_Dell_Series_1_Remanufactured_Ink_Cartridge_TriColor | 108 | 3 (2.78%) | 3 (2.78%) | 0.000 | 1 (0.93%) | 1 (0.93%) | 0.000 | no | 3996 | concave | true |
| mujoco_Polar_Herring_Fillets_Smoked_Peppered_705_oz_total | 104 | 11 (10.58%) | 11 (10.58%) | 0.000 | 7 (6.73%) | 7 (6.73%) | 0.000 | no | 3996 | concave | true |
| mujoco_Reebok_ALLYLYNN | 115 | 50 (43.48%) | 50 (43.48%) | 0.000 | 41 (35.65%) | 40 (34.78%) | 0.870 | no | 3996 | concave | true |
| mujoco_Santa_Cruz_Mens_G7kQXK7cIky | 112 | 67 (59.82%) | 68 (60.71%) | 0.893 | 64 (57.14%) | 64 (57.14%) | 0.000 | no | 3996 | concave | true |
| mujoco_US_Army_Stash_Lunch_Bag | 89 | 45 (50.56%) | 44 (49.44%) | 1.124 | 36 (40.45%) | 34 (38.20%) | 2.247 | no | 3996 | concave | true |
| sem_Bear_1a0312faac503f7dc2c1a442b53fa053 | 97 | 26 (26.80%) | 26 (26.80%) | 0.000 | 19 (19.59%) | 19 (19.59%) | 0.000 | no | 3996 | concave | true |
| sem_Book_2c3fff6bb2f03eeddec62a61accd35e7 | 101 | 38 (37.62%) | 38 (37.62%) | 0.000 | 21 (20.79%) | 21 (20.79%) | 0.000 | no | 3996 | concave | true |
| sem_Book_fe3ccb1376a4b6b34e309f47b24dd64 | 87 | 30 (34.48%) | 30 (34.48%) | 0.000 | 19 (21.84%) | 19 (21.84%) | 0.000 | no | 3996 | concave | true |
| sem_Calculator_28cae57a8d9f858b92eb9b3d545b01bd | 109 | 37 (33.94%) | 36 (33.03%) | 0.917 | 22 (20.18%) | 21 (19.27%) | 0.917 | no | 3996 | concave | true |
| sem_Camera_2fc6168fba3ef6953ada8db96f6d95a3 | 100 | 29 (29.00%) | 30 (30.00%) | 1.000 | 22 (22.00%) | 20 (20.00%) | 2.000 | no | 4050 | concave | true |
| sem_CanOpener_ef6762a35438931aec2282dd8bc87a | 102 | 52 (50.98%) | 53 (51.96%) | 0.980 | 44 (43.14%) | 45 (44.12%) | 0.980 | no | 3996 | concave | true |
| sem_Candle_89906b8bba22c83d80fa98b5eeb7036c | 104 | 62 (59.62%) | 62 (59.62%) | 0.000 | 54 (51.92%) | 54 (51.92%) | 0.000 | no | 3998 | concave | true |
| sem_CellPhone_2682cb34e7db8735bdc7fd7cf135ade2 | 97 | 53 (54.64%) | 53 (54.64%) | 0.000 | 40 (41.24%) | 40 (41.24%) | 0.000 | no | 3996 | concave | true |
| sem_CellPhone_b1feb3020d9380ba4fb324159a14f34e | 96 | 33 (34.38%) | 32 (33.33%) | 1.042 | 15 (15.62%) | 15 (15.62%) | 0.000 | no | 3996 | concave | true |
| sem_CellPhone_e8c4ef4c74c631e83628c1e9941a8ab9 | 106 | 51 (48.11%) | 51 (48.11%) | 0.000 | 41 (38.68%) | 40 (37.74%) | 0.943 | no | 3996 | concave | true |
| sem_CerealBox_5062771877ee2a229eeafe87febc2d14 | 106 | 11 (10.38%) | 12 (11.32%) | 0.943 | 11 (10.38%) | 11 (10.38%) | 0.000 | no | 3996 | concave | true |
| sem_ComputerMouse_c3814bd41e0273f621001e6372ea21bf | 92 | 41 (44.57%) | 41 (44.57%) | 0.000 | 32 (34.78%) | 32 (34.78%) | 0.000 | no | 3996 | concave | true |
| sem_DrinkingUtensil_5d034d08b3afb0054212ff51b27f0221 | 93 | 25 (26.88%) | 24 (25.81%) | 1.075 | 15 (16.13%) | 14 (15.05%) | 1.075 | no | 3996 | concave | true |
| sem_Eraser_e6e029826b929f481cf644619c59e0de | 102 | 40 (39.22%) | 40 (39.22%) | 0.000 | 31 (30.39%) | 32 (31.37%) | 0.980 | no | 3996 | concave | true |
| sem_Flashlight_d3afd0ef3bf3b87a2c4a81f1d7e1fb38 | 104 | 41 (39.42%) | 40 (38.46%) | 0.962 | 35 (33.65%) | 35 (33.65%) | 0.000 | no | 3996 | concave | true |
| sem_FoodItem_aa4fd8001f20bd4be990a52d354ad8ae | 101 | 41 (40.59%) | 41 (40.59%) | 0.000 | 34 (33.66%) | 34 (33.66%) | 0.000 | no | 3996 | concave | true |
| sem_FoodItem_df4d8989b038c20a21840212625df50e | 101 | 43 (42.57%) | 46 (45.54%) | 2.970 | 32 (31.68%) | 32 (31.68%) | 0.000 | no | 4000 | concave | true |
| sem_FoodItem_edd30a99a5e0cc77dc65f24011042f1 | 93 | 29 (31.18%) | 29 (31.18%) | 0.000 | 14 (15.05%) | 13 (13.98%) | 1.075 | no | 3996 | concave | true |
| sem_Horse_df98cb748235d867f220c4e9a8cb807d | 99 | 57 (57.58%) | 57 (57.58%) | 0.000 | 39 (39.39%) | 39 (39.39%) | 0.000 | no | 3996 | concave | true |
| sem_Ipod_5fd95475524fc520c1dbab1d1ee81853 | 101 | 41 (40.59%) | 41 (40.59%) | 0.000 | 31 (30.69%) | 32 (31.68%) | 0.990 | no | 3996 | concave | true |
| sem_Piano_518952ec821e3e60781551ea381688bd | 98 | 50 (51.02%) | 50 (51.02%) | 0.000 | 41 (41.84%) | 43 (43.88%) | 2.041 | no | 4132 | concave | true |
| sem_Pillow_f3815806340d0fededa761b10992452d | 107 | 11 (10.28%) | 11 (10.28%) | 0.000 | 5 (4.67%) | 5 (4.67%) | 0.000 | no | 3996 | concave | true |
| sem_Planet_a15b44e411d52b847a21c004f8eb277 | 87 | 0 (0.00%) | 0 (0.00%) | 0.000 | 0 (0.00%) | 0 (0.00%) | 0.000 | no | 3996 | concave | true |
| sem_TapeDispenser_66b281a91f4da81d749d52b3e269018 | 106 | 32 (30.19%) | 32 (30.19%) | 0.000 | 23 (21.70%) | 22 (20.75%) | 0.943 | no | 4078 | concave | true |
| sem_Toaster_3ffbb0ab0f8da32f86271197b958e3d5 | 104 | 13 (12.50%) | 13 (12.50%) | 0.000 | 7 (6.73%) | 7 (6.73%) | 0.000 | no | 3996 | concave | true |
| sem_ToyFigure_36b13c92d0d23f1433eddc4ad251356e | 100 | 49 (49.00%) | 48 (48.00%) | 1.000 | 33 (33.00%) | 34 (34.00%) | 1.000 | no | 4004 | concave | true |
| sem_ToyFigure_7a5e575b58534284be4274edc10c1c8e | 88 | 0 (0.00%) | 0 (0.00%) | 0.000 | 0 (0.00%) | 0 (0.00%) | 0.000 | no | 4000 | concave | true |
| sem_Truck_d24588a6a6b27f4f914c738e92faad58 | 95 | 42 (44.21%) | 42 (44.21%) | 0.000 | 30 (31.58%) | 30 (31.58%) | 0.000 | no | 4020 | concave | true |
| sem_Vase_884b167e2c44a19930eaaf40a8a562c1 | 101 | 26 (25.74%) | 26 (25.74%) | 0.000 | 18 (17.82%) | 17 (16.83%) | 0.990 | no | 3996 | concave | true |
| sem_Vase_ce62f6b7f908d9ef6961599e2ff7c5d4 | 104 | 77 (74.04%) | 76 (73.08%) | 0.962 | 70 (67.31%) | 70 (67.31%) | 0.000 | no | 3996 | concave | true |
| sem_VideoGameConsole_47267d5efe13508c566636e42679cc7f | 95 | 51 (53.68%) | 51 (53.68%) | 0.000 | 43 (45.26%) | 46 (48.42%) | 3.158 | no | 3996 | concave | true |
| sem_WallClock_67a508f171d450b735836c728d324152 | 108 | 31 (28.70%) | 31 (28.70%) | 0.000 | 24 (22.22%) | 24 (22.22%) | 0.000 | no | 3996 | concave | true |
| sem_Wallet_52431cf438b7a1c5606b049766a67fa3 | 101 | 40 (39.60%) | 40 (39.60%) | 0.000 | 24 (23.76%) | 25 (24.75%) | 0.990 | no | 3996 | concave | true |

### Mesh triangle-count bucket

| Group | N | Trimesh grasp | Warp grasp | Abs diff (pp) | Trimesh eval | Warp eval | Abs diff (pp) | Small sample |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| 2000_3999 | 7654 | 2874 (37.55%) | 2862 (37.39%) | 0.157 | 2245 (29.33%) | 2235 (29.20%) | 0.131 | no |
| 4000_7999 | 2346 | 938 (39.98%) | 938 (39.98%) | 0.000 | 743 (31.67%) | 738 (31.46%) | 0.213 | no |

### Convexity

| Group | N | Trimesh grasp | Warp grasp | Abs diff (pp) | Trimesh eval | Warp eval | Abs diff (pp) | Small sample |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| concave | 10000 | 3812 (38.12%) | 3800 (38.00%) | 0.120 | 2988 (29.88%) | 2973 (29.73%) | 0.150 | no |

### Watertightness

| Group | N | Trimesh grasp | Warp grasp | Abs diff (pp) | Trimesh eval | Warp eval | Abs diff (pp) | Small sample |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| true | 10000 | 3812 (38.12%) | 3800 (38.00%) | 0.120 | 2988 (29.88%) | 2973 (29.73%) | 0.150 | no |

## Decision

`STAGE_1 = PASS_10K`. `warp_raw` passes the unchanged correctness and performance gates at 1.459x end-to-end speedup. It is the recommended backend candidate, but the repository default remains `trimesh` pending an explicit user decision.

This run did not enter Stage 2, hand projection, GPU QP, MJWarp, multi-GPU testing, cache search, object-group scheduling, or default-backend modification.

Machine-readable summary: `reports/h200_mesh_query_10k_timing.json`. Per-input paired review: `reports/h200_mesh_query_10k_mismatches.csv`.
