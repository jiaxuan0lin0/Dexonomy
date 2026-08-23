# Four-H200 mesh-query production scaling

**STAGE_1D_4GPU = STRONG_SCALING_PASS**

The run used Slurm Job 62186 on crane7 with four Slurm-visible H200 GPUs and 64 physical CPU cores. This cluster leaves `SLURM_JOB_GPUS` empty, while `CUDA_VISIBLE_DEVICES=0,1,2,3` and `nvidia-smi -L` expose four distinct H200 UUIDs in the allocation. Each grasp task sees only its Slurm-assigned logical `cuda:0`.

| GPUs | Workers/GPU | Schedule | Cache | Time | Inputs/s | Speedup vs 1GPU Warp | Efficiency | Speedup vs Trimesh | Correct |
|---:|---:|---|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 16 | unordered | 32 | 2045s | 4.890 | 1.000x | 100.0% | 1.459x | yes |
| 4 | 12 | unordered | 32 | 537s | 18.622 | 3.808x | 95.2% | 5.557x | yes |

## Formal repeats

| Workload | Times (s) | Min | Median | Max | Mean | CV |
|---|---|---:|---:|---:|---:|---:|
| 3300 | [190, 189, 189] | 189 | 189 | 190 | 189.333 | 0.249% |
| 10000 | [537, 537, 536] | 536 | 537 | 537 | 536.667 | 0.088% |

## Worker screening

| Workers/GPU | Total workers | Time (s) | Summed CPU | Active GPU | Peak MiB/GPU | Involuntary context switches | Correct |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 12 | 48 | 190 | 4431% | 94.33% | 10231 | 135515 | yes |
| 16 | 64 | 193 | 5719% | 92.41% | 13640 | 1067697 | yes |

The 64-worker configuration uses the available physical cores but is 3 seconds slower, has about 7.9× more involuntary context switches, and consumes about 3.4 GiB more GPU memory per card. The node is not oversubscribed in core count, but 64 workers leave no headroom for parent processes and monitors; 12 workers/GPU is therefore the production choice.

All three 10k runs have identical processed, grasp, and eval sets relative to the validated single-GPU Warp reference. Every saved output is bitwise identical: success changes, termination changes, QP failures, qpos/contact/QP residual deltas, NaN/Inf increases, and MuJoCo instability increases are all zero. Every shard reports exactly 200 object-mesh queries per input.

## Recommended production configuration

- GPUs: `4 × H200`.
- Workers: `12/GPU`, `48` total.
- Backend/schedule/cache: `warp_raw` / `unordered` / `32`.
- Sharding: `cache_key_grouped_four_way_LPT` with no cache-key overlap.
- 10k median: `537s`; throughput `18.622 inputs/s`.
- Per-GPU peak memory: `10231 MiB`.
- Algorithmic inter-GPU communication: `0 bytes`; each process and CUDA context is GPU-local.
- The default backend was not changed.

## Resource and bottleneck findings

- GPU: active mean SM utilization is `97.69%`; all cards peak at 99%.
- CPU: `4666.7%` summed command CPU, consistent with 48 workers on 64 physical cores; no physical-core oversubscription.
- Filesystem: mean I/O wait `0.013%`; not a bottleneck.
- Shard tail: median spread `7s` (`1.31%`).
- Cache: hit rate rises from 23.27% to `88.00%`; median BVH builds fall from 7,673 to `1200`.
- Inter-GPU: no PID appears on multiple GPUs and no NCCL/distributed collective appears in logs. The installed `nvidia-smi` lacks the requested NVLink byte-counter form, so the 0-byte value is architectural rather than a hardware-counter measurement.
- Scaling loss: The remaining 4.8% loss from ideal scaling is consistent with per-shard runtime variation, repeated per-worker BVH construction, process startup, and fixed host work; I/O wait is negligible and GPUs are saturated.
- 12 workers/GPU is preferred over 16: it is marginally faster and reduces peak memory by about 3.4 GiB/GPU.

No 2-GPU job, script, configuration, test, stage gate, or conclusion was created.
