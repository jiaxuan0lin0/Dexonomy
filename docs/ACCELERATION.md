# GPU acceleration

This page is for readers who compare the speed or change performance-critical code. To use the fast path, see
[refine on the GPU](../getting_started/2_running_tutorial.md#refine-on-the-gpu), [manifest production](MANIFEST_PRODUCTION.md) or
[family production](FAMILY_PRODUCTION.md).

## Measurements

Refinement of the same 10,000 initializations on H200 GPUs, without queueing:

| Version | GPUs | Processes per GPU | Time | Inputs per second | Speedup |
|---|---:|---:|---:|---:|---:|
| Trimesh queries, like the original | 1 | 16 | 2984 s | 3.351 | 1.00 |
| Warp queries | 1 | 16 | 2045 s | 4.890 | 1.459 |
| Warp queries, split across GPUs | 4 | 12 | 537 s | 18.622 | 5.557 |
| The same with `exact_cache` | 4 | 12 | 423 s | 23.641 | 7.05 |

At the last rate, one million inputs take about 12 hours and ten million about 5 days.

One epoch of one family, on a node with four H200 GPUs and 128 CPUs, against one H100 GPU with 32 CPUs. Both had the same number
of initializations; the node evaluated 10% more grasps:

| Stage | One GPU | Family production |
|---|---:|---:|
| Initialization | 2 h 27 min | 17.4 min |
| Refinement | 2 h 52 min | 33.1 min (177 inputs per second) |
| Evaluation | 66 min | 15.4 min |
| Whole epoch | > 6 h | 67.8 min |

Only single nodes were measured. Do not transfer the numbers to other GPUs.

## What makes it faster

- **Object queries on the GPU** (`mesh_query_backend=warp_raw`). Each process keeps a Warp BVH for every object mesh, scale and
  pose it needs, and finds the closest surface points on the GPU instead of with Trimesh on the CPU.
- **Many processes per GPU.** Inputs are independent, so each GPU works on its own part of them. Manifest production uses 12
  processes per GPU; 16 were slightly slower. Family production shares the GPU through CUDA MPS and uses `(CPUs − 8) / GPUs`.
- **Cached constants of the contact QP** (`runtime_backend=exact_cache`). Matrices that depend only on the number of contacts and
  the friction are built and transferred once per process.
- **Local copies.** Family production reads the environment, the assets and the code from the node's own disk, because
  importing Python packages and opening small files over the network is slow.

## What stays the same

The ADMM objective, its iterations and update rules, the contact target, the QP, the filters, the MuJoCo physics and the file
formats are those of the original. Clarabel still solves every QP, and MuJoCo simulates every step, both on the CPU. So the CPUs
of a node limit the speed as much as the GPUs.

- **Object queries:** practically equal, not bitwise. Warp works in single precision, and two adjacent triangles can be equally
  close. An independent check in double precision over all triangles showed that some differences were errors of Trimesh on thin
  triangles. `mesh_query_backend=trimesh` remains available.
- **`exact_cache`:** bitwise equal to the same run without it. Therefore it never reuses a solver, a solution or a contact.
- **Splitting the initialization:** the parts together are byte-identical to one process (checked on 800 records).

CUDA contact tensors in double precision use CUDA graphs around the QP automatically. If a graph fails, the same work runs again
without it.

Before you use a new source of meshes, check that vertices are finite and that face indices, units, scales and poses are right.

## Tried or considered, and not used

| Approach | Reason |
|---|---|
| Hand projection on the GPU | Few contact points per call; the transfer costs more than it saves |
| QP on the GPU | The QP can have several solutions, and another one changes the gradient |
| Batches of several inputs in one CUDA graph | Padding can change the order of summation and with it the gradient |
| MuJoCo Warp | It replaces the simulator, which has to stay the same |
