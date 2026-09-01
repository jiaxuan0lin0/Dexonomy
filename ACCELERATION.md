# GPU acceleration design

The production configuration reduces the same 10k workload from 2984 s to 423 s through three complementary engineering changes: GPU object-mesh queries, multi-GPU task parallelism, and caching of static QP data. The measured 4×H200 configuration delivers roughly seven times the throughput of the upstream-style baseline without replacing GraspADMM, Clarabel, or MuJoCo.

## Design boundary

These changes are execution optimizations, not a new grasp algorithm. `warp_raw` is a selectable geometry-query backend, `exact_cache` is a runtime cache, and multi-GPU execution is sample-level data parallelism. The production path preserves:

- the ADMM objective, iteration count, update rules, and contact target;
- the QP P/q/G/h matrices, fresh Clarabel solve, and detached solution boundary;
- hand projection, filter thresholds, and input/output schemas;
- the MuJoCo model, contact calculations, and physics stepping.

Performance therefore cannot come from changing solvers, shortening optimization, or relaxing filters. The geometry backend has a separately defined numerical-equivalence boundary, while `exact_cache` must remain bitwise identical to the uncached Warp production path.

## Why the original path was slow

The critical path is not one large kernel that can simply be moved to a GPU. Every ADMM iteration interleaves object-surface queries, a contact QP, hand-contact projection, and MuJoCo stepping. Trimesh requires contact points to leave CUDA for a CPU surface query, while the QP crosses Torch, NumPy, SciPy, and Clarabel. Each call is small, but synchronization and boundary costs accumulate over dozens of iterations per input.

The upstream-style workflow also assigns the complete input set to one GPU. Faster geometry alone cannot remove the remaining Clarabel, MuJoCo, file-system, and process-scheduling costs. The production design therefore addresses three different levels: geometry latency within one input, parallelism across independent inputs, and repeated static work around each QP solve.

## Execution architecture

```mermaid
flowchart LR
    M[Manifest] --> S[Deterministic shards]
    S --> G[N isolated one-GPU tasks]
    G --> W[12 workers per task]
    W --> A[GraspADMM]
    A --> O[Warp object query]
    A --> Q[Clarabel CPU + exact cache]
    A --> U[MuJoCo CPU]
    A --> R[Verified shard merge]
```

Each input completes its own ADMM and evaluation pipeline, so a single optimization problem is never split across devices. After a compute allocation has been granted, one continuous runner creates and verifies the mesh-local shards, runs grasp generation and evaluation, verifies the outputs, and merges them. Manifest preparation therefore never loads large input sets on a login node, while resource requests remain independent of Dexonomy's execution logic.

Every Slurm task sees one physical GPU as logical `cuda:0`. There is no NCCL, all-reduce, or cross-GPU tensor sharing. The merge step operates on relative sample paths and checks manifest coverage, duplicates, empty files, and checksum conflicts.

## 1. GPU object-mesh queries

The upstream-style path calls Trimesh closest-point queries repeatedly inside ADMM. Contact points are converted from CUDA tensors to NumPy, queried on the CPU, and returned to the optimization path. The resulting sequence of small transfers and synchronizations makes geometry a single-GPU bottleneck.

`warp_raw` builds a Warp BVH for each object triangle mesh. It queries the closest face and point on the GPU, then uses the returned face ID to gather triangle vertices and vertex normals. Those triangles continue through the existing point-to-triangle and ADMM formulas, so the query target does not change.

Each worker maintains a bounded LRU mesh cache keyed by mesh path, scale, pose, and device. Identical transformed meshes can reuse a BVH, while a different scale or pose cannot incorrectly hit the same entry. `mesh_query_backend=trimesh` remains available as the complete CPU fallback.

Warp FP32 queries are not guaranteed to be bitwise identical to Trimesh. The geometry audit therefore used an independent CPU FP64 traversal of every triangle rather than treating Trimesh as unquestionable ground truth. Some discrepancies came from incorrect Trimesh closest points on skinny triangles. After the independent audit and end-to-end validation, `warp_raw` reduced the single-GPU 10k time from 2984 s to 2045 s, a 1.459× speedup.

## 2. Multi-GPU task parallelism

Grasp inputs do not share optimization state, so the natural scaling unit is a complete input rather than an ADMM iteration. Each GPU receives an independent manifest shard and runs its own process pool. The deterministic sharder groups by mesh key for cache locality, then uses longest-processing-time assignment to balance group sizes. Stable sample IDs derived from relative paths and optional checksums make duplicates, missing inputs, and unexpected extras detectable regardless of completion order.

Twelve workers per GPU keep Warp busy while reserving CPU capacity for the task parent, MuJoCo, Clarabel, I/O, and monitoring. Increasing the count to 16 causes more context switching and was slightly slower. Four-way sharding reduces the Warp runtime from 2045 s to 537 s, a 3.808× node-level speedup and 95.2% four-GPU efficiency.

## 3. Exact runtime cache

GraspADMM solves a large number of very small contact QPs. The original execution path repeatedly constructs or transfers static G/h/E data and recreates device tensors for E, gravity, and gravity-center values. These operations are small compared with a conventional accelerator workload, but repeated H2D transfers and Python/tensor allocation are expensive at this call frequency.

`exact_cache` reuses static G/h/E data by contact count and friction coefficients. Static CUDA tensors are keyed by their exact device, dtype, and value. The cache is process-local: CUDA objects are never shared between workers, and dynamic state from one input cannot leak into another.

The cache does not store P/q, a Clarabel numeric solver, a previous solution, poses, contacts, or MuJoCo state. Every call still builds its dynamic grasp matrix and P/q from the current contacts, performs a fresh Clarabel solve, and returns the solution through the original detached FP32 boundary.

This narrow scope removes only redundant work. P/q/G/h bytes, Clarabel status and solution, contact wrench, gradient, and saved output remain unchanged. Static QP H2D traffic falls by 99%, and the four-GPU 10k critical wall decreases from 536 s to 423 s, a further 1.267× improvement.

## Overall performance

The three optimizations act at different levels. Warp shortens high-frequency geometry work within each input, sharding increases parallelism across inputs, and `exact_cache` removes static overhead around every QP call. Their gains share CPU, GPU, and I/O resources and should not be added arithmetically.

| Version | GPUs | Workers/GPU | 10k time | Throughput | Relative to baseline |
|---|---:|---:|---:|---:|---:|
| Upstream-style Trimesh | 1 | 16 | 2984 s | 3.351/s | 1.00× |
| Warp object query | 1 | 16 | 2045 s | 4.890/s | 1.459× |
| Warp + four-GPU sharding | 4 | 12 | 537 s | 18.622/s | 5.557× |
| Warp + sharding + exact cache | 4 | 12 | 423 s | 23.641/s | ≈7.05× |

All rows use the same 10k manifest. The final configuration was measured on one 4×H200 node and excludes queueing and shared-storage saturation.

## Correctness guarantees

The geometry backend provides practical equivalence. Warp and Trimesh can differ because of floating-point rounding, equidistant adjacent triangles, or errors in the Trimesh result itself, so bitwise identity is not claimed. The independent FP64 audit traversed all triangles of the relevant mesh and compared closest points, distances, and candidate faces. End-to-end validation then covered grasp filtering and saved results. Together, these checks bound `warp_raw` without assuming that the CPU implementation is always correct.

The runtime cache provides a stronger guarantee: bitwise identity with the uncached four-GPU Warp production reference. `exact_cache` does not change Clarabel status, QP solutions, contact wrenches, detached gradients, ADMM outputs, or saved files. This requirement also rules out numeric-solver reuse, warm starts, and approximate caches. These two guarantees use different references and must not be summarized as complete identity with the original Trimesh pipeline.

For CUDA FP64 contact tensors, the two validated Torch islands around the CPU Clarabel solve use process-local CUDA Graphs automatically. There is no configuration, CLI, or environment switch for this path. Unsupported devices/dtypes retain the historical eager implementation, and a graph construction, replay, or deferred synchronization error recomputes the affected work through that same eager single-sample order before continuing to Clarabel.

## What remains on the CPU

Clarabel still solves every QP on the CPU. MuJoCo still owns hand state, contacts, and physics, while hand projection continues to use NumPy. The GPU primarily handles object-mesh queries, contact-geometry tensors, and the automatically graphed Torch work around each CPU QP solve.

Keeping these components on the CPU is a numerical and workload-granularity choice. Tiny hand-contact batches do not necessarily repay their transfer cost, and a rank-deficient QP solver cannot be replaced merely because its objective value is close. Production throughput therefore still depends on CPU/GPU boundaries and process scheduling, not only on framebuffer capacity or peak FLOPS.

## Alternatives not used in production

| Approach | Why it was not adopted |
|---|---|
| GPU hand projection | Each call has few contact points, so transfer and synchronization cost exceeds the compute benefit. |
| GPU QP | Rank-deficient problems have non-unique solutions; choosing another minimizer changes the detached gradient. |
| Cross-sample masked CUDA Graph batching | Masking or padding can change per-sample reduction order and detached gradients; only exact fixed-shape implementations may be considered. |
| MJWarp | It would replace the simulation backend and violate the requirement to preserve MuJoCo. |

## Scalability and limitations

Formal production validation currently covers one 4×H200 node. Multiple nodes can process additional independent manifest shards because no inter-node communication is required, but a homogeneous multi-node H200 environment was not available for formal validation. H100 and A5000 systems likewise do not have full production correctness and throughput results, so the H200 figures should not be reused for them.

MuJoCo and Clarabel remain constrained by CPU capacity. Before introducing a new mesh source, validate finite vertices, face indices, units, scale, pose, and scene-config loading. At larger scales, shared-storage bandwidth, metadata performance, and inode capacity may become bottlenecks before compute does.

## Scale estimates

At 23.641 inputs/s, linear projection gives approximately 11.75 hours for one million inputs and 4.90 days for ten million. This excludes queueing, retries, and storage saturation. Production datasets should be split into chunks of roughly 500,000 to one million inputs, each with its own manifest, run name, and merged output.
