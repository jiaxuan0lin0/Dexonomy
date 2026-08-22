# Crane7 H200 environment

## Allocation and repository

- Slurm job: `62186`, node `crane7`, one node, 128 logical CPUs, 755 GiB RAM,
  four H200 GPUs allocated. Baseline experiments deliberately expose only GPU 0.
- Benchmark branch: `perf/h200-baseline`.
- User remote: `origin = https://github.com/jiaxuan0lin0/Dexonomy-GPU`.
- Original project remote: `upstream = https://github.com/JYChen18/Dexonomy.git`.
- Source revision used to generate the fixed 33,000-input pool: `05b6fac`.
- The `mujoco_menagerie` submodule is checked out at its locked revision,
  `da76818`, using a local HTTPS URL so that the compute node does not require
  GitHub SSH credentials.

Every benchmark launcher rejects execution outside Slurm or on a host other
than `crane7`. Generated inputs, outputs, raw telemetry, profiles, and the DGN
archive are ignored by Git.

## Hardware

| Component | Observed configuration |
|---|---|
| GPU | NVIDIA H200 NVL, 143,771 MiB each |
| GPU count on node | 4 |
| Driver / advertised CUDA | 580.173.02 / 13.0 |
| GPU interconnect | NVLink (`NV6` between every pair) |
| CPU | 2 × AMD EPYC 9355, 32 cores/socket, SMT2 |
| Logical CPUs | 128 |
| NUMA | node 0: `0-31,64-95`; node 1: `32-63,96-127` |
| GPU 0 NUMA affinity | node 0 |
| Memory | 755 GiB visible in the allocation |

## Software and precision boundaries

The isolated Conda environment is `dexonomy-h200`:

| Package | Version |
|---|---|
| Python | 3.10 |
| PyTorch | 2.7.1+cu128 |
| Warp | 1.8.1 (CUDA toolkit 12.8, driver 13.0) |
| MuJoCo | 3.3.3 |
| trimesh | 4.5.3 |
| SciPy | 1.15.3 |
| qpsolvers | 4.8.0 |
| Clarabel | installed CPU QP backend |
| NumPy | 2.2.6 |

PyTorch's default floating dtype is FP32 and NumPy's is FP64. An instrumented
real input established the baseline boundaries:

- input object contact points and ADMM state are FP32;
- trimesh vertices, vertex normals, closest points, and distances are FP64;
- triangle indices are CPU int64;
- triangle projection is GPU FP64 because it consumes the FP64 mesh tensors;
- the grasp matrix crossing into the CPU QP interface is FP32, while the
  constraint matrices are FP64;
- the Clarabel result is copied back to GPU FP32.

This mixed-precision behavior is part of the baseline and must be preserved or
explicitly validated by any optimized backend. Native GPU FP64 execution was
also verified on the H200.

## Dataset and fixed manifests

The DGN processed archive was obtained from the project's public Hugging Face
dataset and extracted only on the compute node. Archive SHA-256:
`dda297aee2d2779142da98d4037edd89616286129c85eb7395b96c46e03a6231`.
The extracted set contains 5,751 processed objects and 34,182 scene configs.

The full fixed pool contains exactly 33,000 initializations: all 33 Sharpa hand
templates, 100 objects per template, and 10 initializations per object. Checked
SHA-256 manifests select balanced subsets:

- `h200_smoke_264.json`: 8 inputs per template;
- `h200_correctness_3300.json`: 100 inputs per template;
- `h200_coverage_660.json`: 20 deterministic convex/non-watertight fixture
  inputs per template;
- `h200_correctness_3960.json`: the 3,300 DGN inputs plus all 660 topology
  fixtures, 120 inputs per template;
- `h200_final_10000.json`: 303 or 304 inputs per template.

Staging uses hard links and verifies every input hash before a run.

## Profiling availability

Nsight Systems, Linux `perf`, and `numactl` are not installed on the node.
Non-invasive monitoring therefore uses `nvidia-smi dmon`, `pidstat`, `mpstat`,
`iostat`, Slurm affinity controls, `/usr/bin/time -v`, and an optional cProfile
capture in the benchmark launcher. This limitation is recorded rather than
silently substituting measurements from a login node.
