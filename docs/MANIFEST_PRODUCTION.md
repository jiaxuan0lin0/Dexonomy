# Manifest production

This guide is for refining one fixed list of initializations, the *manifest*, on all GPUs of one Slurm node, with the `sharpa`
hand. For grasp types that grow over several epochs, use [family production](FAMILY_PRODUCTION.md).

## Run it

Submit from the repository root with the environment activated:

```bash
mkdir -p output/slurm_logs
sbatch --job-name=my_run --partition=<partition> --time=<limit> --nodes=1 --ntasks=1 \
  --gres=gpu:4 --cpus-per-task=128 --mem=0 --exclusive --output=output/slurm_logs/%x-%j.out \
  --wrap='tools/manifest/run_multi_gpu_from_scratch.sh my_run 4'
```

The arguments are the name of the run and the number of GPUs of the job. Use a new name for every independent run. The script
initializes, writes the manifest, splits it, refines, evaluates, merges and checks the result. In an interactive allocation, call
it directly.

- If the manifest exists already, the script skips the initialization.
- If you made the initializations and the manifest yourself, call `tools/manifest/run_multi_gpu_production.sh my_run 4`.
- The same command with the same name resumes a run and reuses the finished steps. A part whose refinement was interrupted starts
  again, so split a large job into manifests of 50,000 to 100,000 inputs, each with its own run name.

## Settings

All settings are environment variables. Relative paths start at the repository root.

| Variable | Default | Meaning |
|---|---|---|
| `INIT_N_CFG` | `100` | Scene configurations per epoch and grasp type, or `all` |
| `INIT_WORKERS_PER_GPU` | `4` | Data-loading processes of the initialization |
| `WORKERS_PER_GPU` | `12` | Refinement and evaluation processes per GPU |
| `CPUS_PER_GPU` | physical cores of the job / GPUs | `--cpus-per-task` of each GPU task |
| `MESH_CACHE_SIZE` | `32` | Object meshes each process keeps on the GPU |
| `DEXONOMY_UTILITY_CPUS` | `4` | CPUs of the splitting, checking and merging steps |
| `SOURCE_SAVE_DIR` | `output/production_source` | Where the initialization writes |
| `SOURCE_INIT_ROOT` | `$SOURCE_SAVE_DIR/init_data` | Root of the paths in the manifest |
| `MANIFEST` | `manifests/all.json` | The input list |
| `MANIFEST_SHARD_DIR` | `manifests/<run>` | The parts, `gpu_0.json` and so on |
| `DEXONOMY_SAVE_ROOT` | `output/production_runs` | Where the runs are written |
| `DEXONOMY_PYTHON`, `DEXONOMY_DEXRUN` | `python`, `dexrun` | Programs, if the environment is not activated |
| `DEXONOMY_REPO_ROOT` | the scripts' own repository | The repository |

`INIT_N_CFG=100` gives at most 330,000 initializations (33 grasp types, ten epochs, ten results for each configuration). `all`
gives tens of millions; use it only on purpose.

`SOURCE_INIT_ROOT` and `DEXONOMY_SAVE_ROOT` must be on the same file system, because the files are hard-linked.

## Your own manifest

```bash
tools/manifest/run_multi_gpu_initialization.sh output/production_source 4 100      # folder, GPUs, INIT_N_CFG
python tools/manifest/build_init_manifest.py --source-root output/production_source/init_data --output manifests/all.json
```

Run both on a compute node; the second one reads all files. An existing manifest is never overwritten. It lists every
initialization, relative to `SOURCE_INIT_ROOT`, with its checksum:

```json
{"schema_version": 1, "entries": [{"path": "1_Large_Diameter/<object>/floating/<scene>/0_0_grasp.npy", "sha256": "..."}]}
```

It is not `assets/object/DGN_5k/valid_split/all.json`, which lists objects.

The refinement settings are fixed in `tools/manifest/run_multi_gpu_production_shard.sh`.

## Results

`output/production_runs/<run>/merged/` holds `init_data`, `grasp_data` and `succ_grasp` of all GPUs, and `shards/gpu_<n>/` the
output of each one. The script stops at a missing input, a duplicate, an empty file or a wrong checksum. Not every input gives a
valid grasp, so the last two folders hold fewer files:

```bash
for d in init_data grasp_data succ_grasp; do
  echo "$d $(find output/production_runs/<run>/merged/$d -name '*.npy' | wc -l)"
done
```

Images of successful grasps, one for each of `--count` grasp types, rendered on a GPU node without a display:

```bash
python tools/viz/render_sharpa_grasp_gallery.py --input-root output/production_runs/<run>/merged/succ_grasp \
  --count 30 --output-dir output/visualization/gallery
```
