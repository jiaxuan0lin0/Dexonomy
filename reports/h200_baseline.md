# H200 baseline and CPU scheduling

Status: phase-0 measurements in progress. All results below use one H200 (GPU
0), the fixed input manifests, 100 ADMM steps, and the unmodified numerical
algorithm. Raw logs are under the ignored `benchmark_artifacts/62186` tree.

## Process search

The smoke search uses 264 inputs balanced across all 33 Sharpa templates. Each
configuration produced exactly the same 100 successful grasps.

| processes/GPU | elapsed (s) | initialization/s | success/s | mean GPU SM | peak GPU MiB |
|---:|---:|---:|---:|---:|---:|
| 1 | 256 | 1.031 | 0.391 | 6.5% | 819 |
| 4 | 107 | 2.467 | 0.935 | 75.3% | 3,261 |
| 8 | **96** | **2.750** | **1.042** | 84.3% | 6,519 |
| 16 | 99 | 2.667 | 1.010 | 81.9% | 13,034 |
| 24 | 109 | 2.422 | 0.917 | 77.4% | 19,548 |
| 32 | 117 | 2.256 | 0.855 | 76.5% | 26,063 |
| 48 | 142 | 1.859 | 0.704 | 67.9% | 39,092 |

The `p8` smoke result is 2.67x the `p1` throughput. Throughput peaks at eight
processes and then falls while context switches and GPU memory rise. Peak
context memory is nearly linear at about 815 MiB/process. The 32-to-48 change
is a 17.5% regression, so the prompt's early-stop rule applies and `p64` was not
run.

For `p8`, `/usr/bin/time` reports 716% CPU, equivalent to 7.16 logical CPUs.
`mpstat` reports 5.68% busy over 128 logical CPUs, a busiest-core time average
of 82.2%, and effectively zero I/O wait. This is not CPU oversubscription or a
shared-filesystem throughput limit. Context-switch counts rise strongly after
`p16` while throughput declines.

## Correctness-scale scheduling check

The 3,300-input manifest has 100 inputs from every Sharpa template.

| processes/GPU | elapsed (s) | initialization/s | successes | success/s | mean GPU SM | peak GPU MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1,038 | 3.179 | 1,239 | 1.194 | 97.5% | 6,519 |
| 16 | 997 | 3.310 | 1,239 | 1.243 | 97.3% | 13,034 |

`p16` is 4.1% faster in this first long run, but it uses twice the GPU memory
and the result conflicts with the short search. Further repeats are required
before selecting the formal 10,000-input baseline setting.

Output comparison over all 3,300 inputs found:

- success-flag agreement: 100%;
- success-rate difference: 0 percentage points;
- qpos L2 p50/p95/p99/max: all 0;
- qpos maximum-absolute-error p50/p95/p99/max: all 0;
- no NaN/Inf, key mismatches, or shape mismatches.

## NUMA binding

GPU 0 is attached to NUMA node 0. Restricting `p8` to CPUs
`0-31,64-95` and requesting Slurm `--mem-bind=map_mem:0` changed elapsed time
from 96 to 95 seconds (1.1%). GPU utilization and output values were unchanged.
This is below the 1.2x effectiveness threshold and is therefore recorded as no
meaningful benefit, not enabled by default.

## Function profile

A cProfile run at `p1` took 280 seconds versus 256 seconds uninstrumented, so
the profile has 9.4% overhead and is used only for attribution. Important
cumulative times over 264 inputs were:

| Function/stage | calls | cumulative seconds | share of profiled wall time |
|---|---:|---:|---:|
| QP forward (`ContactQPTorch.solve`) | 26,400 | 63.9 | 22.9% |
| Object closest-triangle path | 52,800 | 51.1 | 18.3% |
| Torch backward | 26,400 | 50.9 | 18.2% |
| Clarabel CPU solve path | 26,549 | 40.0 | 14.3% |
| MuJoCo `mj_step` | 275,000 | 24.2 | 8.7% |
| Hand projection | 26,400 | 19.3 | 6.9% |
| Per-input hand mesh construction | 264 | 10.9 | 3.9% |
| Per-input MuJoCo environment construction | 264 | 9.6 | 3.4% |

Cumulative entries can overlap; their shares must not be summed. The object
closest-triangle path is nevertheless a confirmed major hotspot and crosses
GPU → CPU NumPy → GPU twice per ADMM iteration. It is therefore a justified,
isolated phase-1 target. QP and backward are also large, but the required stage
order keeps them unchanged until their later gates.

## Current conclusions

- GPU utilization is low only at `p1`; `p8` and `p16` saturate the H200 on the
  correctness-scale run.
- More processes hide CPU/transfer latency up to the 8–16 range. Beyond that,
  CUDA contexts and scheduling overhead dominate.
- I/O wait is negligible; local scratch is not expected to create an end-to-end
  1.2x gain, though an explicit shared-vs-local check remains part of phase 0.
- No memory growth was observed during the 3,300-input runs. The node retained
  more than 700 GiB available RAM, and GPU memory plateaued at the expected
  context count.
- The next gate is repeat-based selection of `p8` or `p16`, followed by the
  warmup and three 10,000-input baseline repeats.
