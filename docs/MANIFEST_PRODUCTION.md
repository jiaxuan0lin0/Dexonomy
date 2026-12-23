# Manifest production

This workflow refines one fixed list of initializations, the *manifest*, on all GPUs of one node. Every GPU gets its own part
of the list. It uses the `sharpa` hand. For runs that grow their templates over several epochs, use
[family production](FAMILY_PRODUCTION.md).

```text
initialize → build the manifest → split it → refine → evaluate → verify → merge → verify
```

## Run it

As a batch job, submitted from the repository root with the environment activated:

```bash
mkdir -p output/slurm_logs
sbatch --job-name=my_run --partition=<partition> --time=<limit> --nodes=1 --ntasks=1 \
  --gres=gpu:4 --cpus-per-task=128 --mem=0 --exclusive --output=output/slurm_logs/%x-%j.out \
  --wrap='tools/manifest/run_multi_gpu_from_scratch.sh my_run 4'
```

The arguments are the name of the run and the number of GPUs, which must be the number the job got. Use a new name for every
independent run. In an interactive allocation, call the script directly.

Do not call it from a login node after `salloc`: the script reads and hashes all initializations in the shell that calls it.
Every other step runs on the compute node through `srun`.

If the manifest exists already, the script skips the initialization. If you made the initializations and the manifest yourself,
call `tools/manifest/run_multi_gpu_production.sh my_run 4`.

## Settings

All settings are environment variables. Relative paths start at the repository root.

| Variable | Default | Meaning |
|---|---|---|
| `SOURCE_SAVE_DIR` | `output/production_source` | Where the initialization step writes |
| `SOURCE_INIT_ROOT` | `$SOURCE_SAVE_DIR/init_data` | Root of the paths in the manifest |
| `INIT_N_CFG` | `100` | Scene configurations per epoch and template, or `all` |
| `INIT_WORKERS_PER_GPU` | `4` | Data-loading processes of the initialization |
| `MANIFEST` | `manifests/all.json` | The input list |
| `MANIFEST_SHARD_DIR` | `manifests/<run>` | The parts, `gpu_0.json` and so on |
| `WORKERS_PER_GPU` | `12` | Refinement and evaluation processes per GPU |
| `MESH_CACHE_SIZE` | `32` | Object meshes each process keeps on the GPU |
| `CPUS_PER_GPU` | physical cores of the job / GPUs | `--cpus-per-task` of each GPU task |
| `DEXONOMY_UTILITY_CPUS` | `4` | CPUs of the splitting, verifying and merging steps |
| `DEXONOMY_SAVE_ROOT` | `output/production_runs` | Where the runs are written |
| `DEXONOMY_PYTHON`, `DEXONOMY_DEXRUN` | `python`, `dexrun` | Programs, if the environment is not activated |
| `DEXONOMY_REPO_ROOT` | the scripts' own repository | The repository |

The number of initializations is at most templates × epochs × configurations × 10. With the 33 templates, the ten epochs of
`op.epoch` and `INIT_N_CFG=100` that is 330,000 files. `INIT_N_CFG=all` creates tens of millions; use it only on purpose.

Split a large job into several manifests of 50,000 to 100,000 inputs, each with its own run name. An interrupted refinement
starts its part again from the beginning, so small manifests lose less.

`SOURCE_INIT_ROOT` and the output must be on the same file system, because the files are hard-linked, not copied.

## The steps one by one

Initialize with all GPUs of an allocation, then list the results:

```bash
tools/manifest/run_multi_gpu_initialization.sh output/production_source 4 100
python tools/manifest/build_init_manifest.py --source-root output/production_source/init_data --output manifests/all.json
```

The manifest holds one path per initialization, relative to `SOURCE_INIT_ROOT`, with its checksum. An existing manifest is
never overwritten.

```json
{"schema_version": 1, "entries": [{"path": "1_Large_Diameter/<object>/floating/<scene>/0_0_grasp.npy", "sha256": "..."}]}
```

It is not `assets/object/DGN_5k/valid_split/all.json`, which lists objects.

`shard_manifest.py` then splits the manifest. It keeps inputs with the same object mesh, scale and pose together, so that they
share the mesh cache, and balances the parts. The split is deterministic. `verify_manifest_shards.py` checks that the parts
together are exactly the manifest, also when they exist from an earlier run.

Each GPU task sees one GPU as `cuda:0` and works on its own part; the tasks do not communicate. The refinement settings are
fixed in `run_multi_gpu_production_shard.sh`:

```text
worker_pool_mode=isolated_per_gpu   mesh_query_backend=warp_raw   mesh_task_schedule=unordered
qp_backend=clarabel_cpu   runtime_backend=exact_cache
step=100   substep=10   step_obj=1   step_hand=1   rho_admm=1e3   lr_obj=2e-4
```

The last step merges the parts and verifies the result. See [outputs and resume](OUTPUTS.md).
