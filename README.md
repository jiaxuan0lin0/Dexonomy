# Dexonomy GPU

This project extends the upstream [Dexonomy](https://github.com/JYChen18/Dexonomy) pipeline for large-scale dexterous grasp generation. Starting from a small set of human-authored templates, it generates contact-rich, penetration-free, and physically plausible grasps while preserving the original GraspADMM formulation, QP definition, filtering rules, and MuJoCo simulation.

This repository adds the Sharpa hand with 33 grasp templates, GPU object-mesh queries through Warp, deterministic manifest sharding, single-node multi-GPU execution, and an exact cache for static QP data. The recommended configuration sustains 23.641 inputs/s on 4×H200. See [GPU acceleration design](ACCELERATION.md) for the implementation and correctness boundaries.

## What it can do

The algorithm maps grasp templates to objects, refines hand poses with GraspADMM, and evaluates the results in MuJoCo. The additions in this repository make that workflow practical for Sharpa and large production datasets.

- Convert hand annotations into initialization templates.
- Generate hand-object initializations from scene configurations.
- Optimize contact points, palm poses, and joint positions with GraspADMM.
- Evaluate grasps and retain successful samples.
- Export hands, objects, and contact geometry as OBJ files.
- Split large initialization manifests across GPUs and verify merged outputs.

## Relationship to upstream Dexonomy

The [Dexonomy project page](https://pku-epic.github.io/Dexonomy/) links to the original paper, demonstrations, and related work. The upstream authors also publish the [paper](https://arxiv.org/abs/2504.18829) and [dataset](https://huggingface.co/datasets/JiayiChenPKU/Dexonomy/tree/main).

This repository is not an official upstream release. It changes execution backends and scheduling, not the grasp optimization problem. For an introduction to GraspADMM, see [getting_started/3_ADMM.md](getting_started/3_ADMM.md).

## Repository layout

| Path | Contents |
|---|---|
| `dexonomy/` | The library: init, GraspADMM, evaluation, MuJoCo environments, and `optimize_grasps.py` for refining given hand poses in-process. |
| `dexonomy/realistic/` | Refinement of given Sharpa grasps with the contact physics of the RL training (see [below](#refining-grasps-with-the-training-physics)). |
| `assets/hand/` | Hand models and grasp templates: `sharpa`, `sharpa_rl` (the RL project's joint limits and drive gains; used for all new data), `sharpa_hifi` (the official high-fidelity hand with 56 convex collision hulls and the training's contact settings), `wuji`, `wuji_left`, and the upstream hands. |
| `tools/production/` | Template-family production: `run_family.py` with its epoch runner and template catalog, the node-local runtime, and campaign lanes, watchdog, and status. |
| `tools/manifest/` | The manifest-sharded multi-GPU workflow described below. |
| `tools/dataset/` | Export, check, and pack the RL training dataset. |
| `tools/hands/` | Build the `sharpa_rl` and Wuji hand models, annotations, and templates. |
| `tools/viz/` | Grasp galleries and pregrasp animations. |
| `slurm/` | Batch scripts for one family (`dexonomy_family`) and for campaign lanes and their watchdog. |
| `tests/` | Unit tests, for example `python -m unittest tests.test_run_family`; run them on a compute node. |

The per-node v2–v9 production supervisors, the acceleration A/B gates (`tools/accel_lab`), and their tests were removed after the DGN campaign finished. They remain available at the git tag `archive/sharpa-dgn-production`.

## Installation

The recommended environment is defined in [environment.yml](environment.yml). It uses Python 3.10, installs the CUDA 12.8 PyTorch build, and installs Dexonomy in editable mode.

```bash
git submodule update --init --recursive --progress
PYTHONNOUSERSITE=1 conda env create -f environment.yml
conda activate dexonomy-gpu
```

Alternatively, create a minimal Conda environment and install the same Python
dependencies through [requirement.txt](requirement.txt):

```bash
conda create -n dexonomy-gpu -c conda-forge python=3.10 pip cmake ninja
conda activate dexonomy-gpu
python -m pip install -r requirement.txt
```

[uv.lock](uv.lock) provides an optional Python 3.12 dependency lock:

```bash
uv sync --python 3.12
```

Check the NVIDIA driver, PyTorch CUDA runtime, and Warp installation:

```bash
nvidia-smi
python -c "import torch, warp as wp; wp.init(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), wp.__version__)"
```

The PyTorch wheel includes its CUDA runtime, but the host still needs a compatible NVIDIA driver. Standard grasp generation does not require a system `nvcc`; a complete CUDA toolkit is only needed when compiling optional CUDA extensions such as BODex. Package versions are defined in [pyproject.toml](pyproject.toml).

## Preparing assets

Large object assets and generated data are not distributed with the repository. Use the following layout:

```text
assets/
├── hand/sharpa/        # MJCF, body groups, keypoints, annotations, 33 templates
├── object/DGN_5k/      # processed_data, scene_cfg, valid_split
└── raw/                # optional raw downloads or custom data
manifests/              # production manifests and their shards
```

Download the preprocessed objects from the [upstream dataset](https://huggingface.co/datasets/JiayiChenPKU/Dexonomy/tree/main) and place them under `assets/object/`. By default, initialization reads `assets/object/DGN_5k/scene_cfg/**/floating/*.npy`. Each scene configuration is a NumPy dictionary whose mesh `file_path`, `scale`, `pose`, and task object must be valid.

In a production manifest, `path` is relative to the source `init_data` root. Including `sha256` is strongly recommended:

```json
{
  "schema_version": 1,
  "entries": [
    {"path": "1_Large_Diameter/object/0.npy", "sha256": "..."}
  ]
}
```

### Preparing production initializations

`SOURCE_INIT_ROOT` is not an asset download. It is the output of Dexonomy's
`init` operation. Generate it on an allocated compute node before starting the
production grasp runner. The helper below distributes the 33 Sharpa templates
across the allocated GPUs:

```bash
export GPU_COUNT="${GPU_COUNT:-4}"
export SOURCE_SAVE_DIR=output/production_source
export SOURCE_INIT_ROOT="${SOURCE_SAVE_DIR}/init_data"
export INIT_N_CFG=100

tools/manifest/run_multi_gpu_initialization.sh \
  "$SOURCE_SAVE_DIR" \
  "$GPU_COUNT" \
  "$INIT_N_CFG"
```

`INIT_N_CFG=100` processes 100 scene configurations for every template and is
appropriate for the first production run. Set `INIT_N_CFG=all` only when you
intend to process every scene configuration matched by
`assets/object/DGN_5k/scene_cfg/**/floating/*.npy`; this can create tens of
millions of initialization files with the default five epochs.

`MANIFEST` is a deterministic index of the generated initialization files. It
is not `assets/object/DGN_5k/valid_split/all.json`, which contains object split
metadata rather than initialization paths. Build the production manifest on
the allocated compute node:

```bash
mkdir -p manifests
python tools/manifest/build_init_manifest.py \
  --source-root "$SOURCE_INIT_ROOT" \
  --output manifests/all.json

export MANIFEST=manifests/all.json
```

The builder stores each path relative to `SOURCE_INIT_ROOT` together with its
SHA-256 checksum and writes the manifest atomically. It refuses to overwrite an
existing manifest. For interruption-resistant large runs, prepare separate
initialization roots and manifests for 50,000–100,000-input production chunks.

## Quick start

The repository already contains all 33 Sharpa templates. If you edit the source annotations, regenerate them with:

```bash
dexrun op=tmpl hand=sharpa
```

The following example uses one `exp_name` from initialization through visualization. First, generate a small initialization set for one template:

```bash
dexrun op=init hand=sharpa exp_name=sharpa_demo \
  tmpl_name=1_Large_Diameter 'init_gpu=[0]' \
  n_worker=4 op.object.n_cfg=20
```

Refine those initializations on one GPU:

```bash
dexrun op=grasp_admm hand=sharpa exp_name=sharpa_demo \
  op.grasp.device=cuda 'op.grasp.gpus=[0]' \
  op.grasp.process_per_gpu=4 \
  op.grasp.mesh_query_backend=warp_raw \
  op.grasp.qp_backend=clarabel_cpu \
  op.grasp.runtime_backend=exact_cache \
  op.grasp.step=100
```

Evaluate the grasps, export the final GraspADMM poses, and browse the resulting OBJ files:

```bash
dexrun op=eval hand=sharpa exp_name=sharpa_demo n_worker=4
dexrun op=v3d hand=sharpa exp_name=sharpa_demo op.data=grasp n_worker=4
python dexonomy/visualize_obj.py output/sharpa_demo_sharpa/vis_3d/grasp
```

`output/sharpa_demo_sharpa/init_data` contains initializations, while `grasp_data` contains optimized grasps. They are not interchangeable: `op.data=init` exports the initial pose, and `op.data=grasp` exports the final GraspADMM result.

`dexrun` executes one operation at a time. `dexsyn_admm` is the full pipeline entry point that continuously connects initialization, GraspADMM, and evaluation; it is useful for a small number of templates. Large production runs use the manifest workflow below and do not rely on processes waiting on one another's logs.

## Refining grasps with the training physics

`dexonomy/realistic` takes existing Sharpa grasps and refines each of them with the contact physics that the reinforcement
learning in [Dexecute](https://github.com/jiaxuan0lin0/dexecute) uses. The reference grasps of that project were made with it.

What differs from the standard grasp stage:

- **Hand:** the official high-fidelity hand (`assets/hand/sharpa_hifi`), mounted on the FR3 with its adapter. The adapter and the
  last arm link must stay at least 3 mm away from the object.
- **Contacts:** friction per surface (finger pad, skin, metal), torsion on the pads only, and the pad stiffness of the training.
- **Goal:** the grasp must hold the object against its own weight in six directions, with every joint torque inside the
  actuator's limit, for every pair of object mass and friction listed in `cells.json`.
- **Output:** the grasp, an open pregrasp, and the feed-forward joint torques that hold the object.

The inputs come from Dexecute: the source grasps (`shard_000.npz`), the object collision pieces (`objects/`) and the mass and
friction pairs (`cells.json`).

```bash
# One start file per source grasp
python -m dexonomy.realistic.refine init --shard SOURCE/shard_000.npz --objects INPUT/objects --source orig --output OUT/init
# Search around every source grasp and keep the best candidate
python -m dexonomy.realistic.refine run --init OUT/init --mode evolve --cells INPUT/cells.json \
  --spring-steps 60 --workers "$(nproc)" --output OUT/refined
# Write the result in the format of the source grasps
python -m dexonomy.realistic.write_package --source SOURCE --refined OUT/refined/refined.npz --cells INPUT/cells.json \
  --training-physics assets/hand/sharpa_hifi/training_physics --output OUT/package
```

| `--mode` | Candidates per grasp |
|---|---|
| `cells` | Keep the source contacts, slide them a little along the surface |
| `free` | Free palm pose and contacts |
| `union` | Both of the above |
| `evolve` | `union`, then two more rounds around the best candidates |

These steps run on the CPU. Dexecute then tests every result in its own simulator and replaces the ones that slip.

If the training's contact settings change, export `assets/hand/sharpa_hifi/training_physics/` again from Dexecute before refining.

## Template-family production

A production campaign runs every Sharpa template family through the
append-only template catalog: each epoch initializes from the catalog of all
earlier epochs, refines with GraspADMM, evaluates, and publishes the eligible
successes as the next catalog delta. `tools/production/run_family.py` runs or resumes one
family on one node with whatever GPUs and CPUs the job was given.

### One-time node cache

Stages read Python, assets, and code from node-local copies. Build the archives
on the storage node (where `/data` is a local disk), and rebuild them whenever
the conda environment or `assets/` change:

```bash
python3 tools/production/build_node_cache.py   # writes output/node_cache/{env,assets}-*.tar.zst
```

### Run or resume a family

```bash
sbatch --nodelist=crane7 --gres=gpu:4 --cpus-per-task=128 --mem=0 --exclusive \
  slurm/dexonomy_family.sbatch \
  --run-root output/production/sharpa_dgn_full_e10_catalog_v3_onegpu/families/32_33_Inferior_Pincer \
  --family 32 --epoch-limit 5
```

Family IDs are zero-based numeric prefixes (`0` is `1_Large_Diameter`, `32` is
`33_Inferior_Pincer`). A new run root additionally needs `--n-cfg` (`0` = all
scene configurations). Useful options:

| Option | Default | Meaning |
|---|---|---|
| `--gpus` | `all` | Indices into the visible GPUs, for example `0,2`. The count may change between resumes. |
| `--grasp-procs-per-gpu` | `(CPUs − 8) / GPUs`, at most 32 | GraspADMM workers per GPU (CUDA MPS clients). |
| `--eval-workers` | `CPUs / 3` | Eval `n_worker`; the evaluator runs three processes per worker. |
| `--init-procs-per-gpu` | `2` | Batch-interleaved init shards per GPU. |
| `--plan-only` | off | Validate the run and print the plan without starting anything. |

`tools/production/campaign_status.py <campaign> --target 5` lists completed epochs of all
families by reading only their checkpoint files.

### What the runner guarantees

- **Same science, any GPU set.** `.epoch-pipeline.json` is checked strictly
  (templates, `n_cfg`, ADMM profile, seed, catalog chain); only the recorded
  execution plan may differ. Init is split into batch-interleaved shards
  (`op.object.batch_shard_index/count`); every batch keeps its scene members,
  sample key, and seeds, so the records are byte-identical to one unsharded
  process (verified on 800 records with the epoch-1 catalog).
- **Full node use.** Init runs on every selected GPU; all GPU stages share one
  CUDA MPS daemon; grasp and eval process counts follow the CPU allocation.
- **Few files on NFS.** `tools/production/run_node_local.sh` unpacks the conda environment
  and the read-only assets on local NVMe (cached per node by content hash),
  snapshots `dexonomy/` and `tools/` for the job, and bind-mounts them back at
  their original paths with `bwrap`, so recorded paths and path-derived seeds
  do not change. Warp/CUDA/matplotlib caches also stay local. Init records,
  grasp outputs, eval links, and path logs live on node-local scratch; shared
  storage receives only packed bundles and small JSON commits.
- **Resumable stages.** Scratch is keyed by run root, not job ID, and
  `grasp_admm`/`eval` publish their path logs every five minutes
  (`path_log_checkpoint_seconds`) and on SIGTERM. A restarted job on the same
  node continues the interrupted stage instead of recomputing it.

## Multi-GPU production

Resource allocation is separate from Dexonomy execution, but manifest sharding and generation form one continuous compute-node workflow. `tools/manifest/run_multi_gpu_production.sh` performs the following steps inside an existing Slurm allocation:

```text
create shards → verify shards → grasp → eval → verify outputs → merge → verify merged output
```

When neither `SOURCE_INIT_ROOT` nor `MANIFEST` exists yet,
`tools/manifest/run_multi_gpu_from_scratch.sh` prepends initialization and manifest
construction to that workflow:

```text
initialize on all GPUs → build manifest → shard → grasp → eval → merge and verify
```

This keeps all large `.npy`, scene-config, and mesh-locality scans off the login node. Use the from-scratch wrapper to create the two inputs automatically, or prepare them separately with the commands above. The following settings configure all four H200 GPUs on `crane7`; manifest and runtime paths have defaults that can be overridden when needed:

```bash
export NODE=crane7
export GPU_COUNT=4
export SLURM_CPUS=128
export SLURM_MEMORY=0
export RUN_NAME=sharpa_crane7_4gpu_001
export SOURCE_SAVE_DIR="${SOURCE_SAVE_DIR:-output/production_source}"
export INIT_N_CFG="${INIT_N_CFG:-100}"
export MANIFEST="${MANIFEST:-manifests/all.json}"
export MANIFEST_SHARD_DIR="${MANIFEST_SHARD_DIR:-manifests/${RUN_NAME}}"
export SOURCE_INIT_ROOT="${SOURCE_INIT_ROOT:-${SOURCE_SAVE_DIR}/init_data}"
export WORKERS_PER_GPU="${WORKERS_PER_GPU:-12}"
export MESH_CACHE_SIZE="${MESH_CACHE_SIZE:-32}"
export DEXONOMY_UTILITY_CPUS="${DEXONOMY_UTILITY_CPUS:-4}"
export DEXONOMY_REPO_ROOT="${DEXONOMY_REPO_ROOT:-.}"
export DEXONOMY_PYTHON="${DEXONOMY_PYTHON:-${CONDA_PREFIX}/bin/python}"
export DEXONOMY_DEXRUN="${DEXONOMY_DEXRUN:-${CONDA_PREFIX}/bin/dexrun}"
```

| Parameter | Example/default | Purpose |
|---|---|---|
| `NODE` | `crane7` | Slurm node selected by `--nodelist`; change it when running elsewhere. |
| `GPU_COUNT` | `4` | Number of GPUs, manifest shards, and one-GPU Slurm tasks. |
| `SLURM_CPUS` | `128` | All logical CPUs configured on `crane7`; the validated runner actively assigns 16 to each GPU task. |
| `SLURM_MEMORY` | `0` | Slurm notation for all memory available on the allocated node. |
| `RUN_NAME` | `sharpa_crane7_4gpu_001` | Unique output namespace for this production run. |
| `SOURCE_SAVE_DIR` | `output/production_source` | `save_dir` used by the initialization operation. |
| `INIT_N_CFG` | `100` | Scene configurations processed per template; use `all` only for an intentional full initialization run. |
| `MANIFEST` | `manifests/all.json` | Master list of initialization inputs. |
| `MANIFEST_SHARD_DIR` | `manifests/${RUN_NAME}` | Destination for `gpu_0.json` through `gpu_3.json`. |
| `SOURCE_INIT_ROOT` | `output/production_source/init_data` | Root used to resolve relative paths in the manifest. |
| `WORKERS_PER_GPU` | `12` | Worker processes started inside each one-GPU task. |
| `MESH_CACHE_SIZE` | `32` | Maximum number of Warp mesh entries cached by each worker. |
| `DEXONOMY_UTILITY_CPUS` | `4` | CPUs assigned to sharding, verification, and merge `srun` steps. |
| `DEXONOMY_REPO_ROOT` | `.` | Absolute repository path used by every Slurm step. |

### Interactive allocation

Request resources first:

```bash
salloc \
  --partition=debug \
  --nodes=1 \
  --nodelist="$NODE" \
  --gres="gpu:${GPU_COUNT}" \
  --ntasks=1 \
  --cpus-per-task="$SLURM_CPUS" \
  --mem="$SLURM_MEMORY" \
  --exclusive \
  --time=07-00:00:00
```

Then start the complete workflow from the allocation shell:

```bash
tools/manifest/run_multi_gpu_from_scratch.sh "$RUN_NAME" "$GPU_COUNT"
```

### Non-interactive submission

The same runner can be submitted as a batch job. `--export=ALL` forwards the variables defined above, while `--wrap` starts the continuous workflow only after Slurm grants the allocation:

```bash
mkdir -p "$DEXONOMY_REPO_ROOT/output/slurm_logs"

sbatch \
  --job-name="dexonomy-${RUN_NAME}" \
  --partition=debug \
  --nodes=1 \
  --nodelist="$NODE" \
  --gres="gpu:${GPU_COUNT}" \
  --ntasks=1 \
  --cpus-per-task="$SLURM_CPUS" \
  --mem="$SLURM_MEMORY" \
  --exclusive \
  --time=07-00:00:00 \
  --chdir="$DEXONOMY_REPO_ROOT" \
  --output="output/slurm_logs/%x-%j.out" \
  --error="output/slurm_logs/%x-%j.err" \
  --export=ALL \
  --wrap='tools/manifest/run_multi_gpu_from_scratch.sh "$RUN_NAME" "$GPU_COUNT"'
```

The from-scratch wrapper creates initialization data and the manifest only when
`MANIFEST` does not exist. On a later submission with the same paths, it reuses
the atomic manifest and enters the production runner directly. If you prepared
both inputs separately, call `tools/manifest/run_multi_gpu_production.sh` instead.

The runner sends sharding, verification, and merge work to the allocated compute node as CPU-only `srun` steps, even when an interactive `salloc` shell remains on the login host. It then creates one independent one-GPU task per device with 12 workers per task. Each GPU task sees its assigned device as logical `cuda:0`; there is no NCCL traffic or cross-GPU tensor sharing. Existing shards are reused only after their exact union has been verified. Use a new `RUN_NAME` for every independent production run to avoid mixing outputs.

```text
mesh_query_backend=warp_raw
mesh_cache_size=32
qp_backend=clarabel_cpu
runtime_backend=exact_cache
gpu_count=<allocated GPU count>
process_per_gpu=12
schedule=unordered
```

`clarabel_cpu` is the stable production/profile name and now executes a fresh
direct Clarabel solve.  The former qpsolvers adapter is retained internally
only as a zero-error validation oracle, so existing run markers remain
resumable without carrying an experimental backend switch.

Sharpa hand projection always uses the bitwise-validated vectorized path with
an exact cached mesh query. It has no runtime backend switch.

## Outputs and resume behavior

A local run writes to `output/<EXP_NAME>_sharpa/` by default:

- `init_data/` contains initialization samples.
- `grasp_data/` contains optimized grasps.
- `succ_grasp/` contains the subset accepted by evaluation.
- `vis_3d/` contains exported OBJ files.
- `debug/` contains MuJoCo diagnostics.
- `log/` contains operation logs and processed-path records.

Production shards are written to `output/production_runs/<RUN_NAME>/shards/gpu_<RANK>/`; merged output goes to `output/production_runs/<RUN_NAME>/merged/`.

With `skip_done=true`, `init` skips a batch when matching initialization output already exists. `grasp_admm` and `eval` resume from inputs recorded in their respective `path_log.txt`; they do not infer success merely from the presence of an output file. Production staging verifies manifest checksums. The continuous runner automatically verifies shard outputs, performs a checksum-safe resumable merge, and verifies the merged tree. Any missing input, duplicate, empty file, or checksum conflict stops the workflow.

The verifier requires `init_data` to match the manifest exactly and checks for duplicate or empty files. It does not require every input to produce a valid grasp. Count each output category with:

```bash
find output/production_runs/<RUN_NAME>/shards -path '*/init_data/*.npy' -type f | wc -l
find output/production_runs/<RUN_NAME>/shards -path '*/grasp_data/*.npy' -type f | wc -l
find output/production_runs/<RUN_NAME>/shards -path '*/succ_grasp/*.npy' -type f | wc -l
```

## Visualization

`dexrun op=v3d ... op.data=grasp` exports paired `_hand.obj` and `_obj.obj` files for each NumPy result. Use `op.data=init` instead when you explicitly want to inspect initializations.

The viewer accepts either one OBJ file or a directory, which it scans recursively:

```bash
python dexonomy/visualize_obj.py path/to/sample_hand.obj
python dexonomy/visualize_obj.py output/sharpa_demo_sharpa/vis_3d/grasp
```

In directory mode, press Enter or Space for the next grasp, P or Backspace for the previous grasp, and Q or Escape to quit. On a headless machine, add `--list` to print the discovered OBJ groups without opening a window.

## Performance

On the same 10k manifest, the upstream-style single-GPU Trimesh path took 2984 s. The recommended 4×H200 configuration took 423 s and sustained 23.641 inputs/s. These figures exclude queueing and shared-storage saturation; see [GPU acceleration design](ACCELERATION.md) for the full breakdown.

## Citation and license

This repository retains the attribution of the original Dexonomy authors. The project and dataset are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Downloaded object assets and submodules may have additional licenses that must be checked separately.

```bibtex
@article{chen2025dexonomy,
  title={Dexonomy: Synthesizing All Dexterous Grasp Types in a Grasp Taxonomy},
  author={Chen, Jiayi and Ke, Yubin and Peng, Lin and Wang, He},
  journal={Robotics: Science and Systems},
  year={2025}
}
```
