# H200 mesh locality screening

**STAGE_1C = NO_MATERIAL_GAIN**

All candidates are bitwise correct and fall within the 2% equal-performance band. Grouped scheduling raises cache locality substantially, but it does not improve end-to-end time; unordered/cache32 is retained as the simpler production schedule.

| Candidate | Schedule | Cache | Time (s) | Inputs/s | Hit rate | BVH builds | Evictions | Peak MiB | Tail (s) | Correct |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| A | unordered | 32 | 193 | 17.098 | 56.39% | 1439 | 0 | 13640 | 2 | yes |
| B | unordered | 128 | 193 | 17.098 | 56.76% | 1427 | 0 | 13636 | 3 | yes |
| C | grouped | 8 | 194 | 17.010 | 96.97% | 100 | 0 | 13578 | 12 | yes |
| D | grouped | 32 | 192 | 17.188 | 96.97% | 100 | 0 | 13578 | 12 | yes |

## LPT shard validation

| Manifest | Inputs | Cache groups | Shard counts | Estimated spread | Overlap | Missing |
|---|---:|---:|---|---:|---:|---:|
| 3300 | 3300 | 100 | [827, 827, 821, 825] | 0.727% | 0 | 0 |
| 10000 | 10000 | 100 | [2499, 2500, 2499, 2502] | 0.120% | 0 | 0 |

No per-input historical timing was retained, so LPT used the specified fallback: group input count multiplied by the validated global average. Cache keys include absolute mesh path, scale, and object pose. No cache key crosses GPU shards.

Grouped/cache8 reduces 3300 BVH builds from 1,439 to 100 and raises hit rate from 56.39% to 96.97%, but its 194-second time is not better than the simpler 193-second A run. Therefore mesh-locality scheduling is not adopted as a production requirement.
