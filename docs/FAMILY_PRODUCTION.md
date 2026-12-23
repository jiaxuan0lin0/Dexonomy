# Family production

This guide is for large grasp datasets on a Slurm cluster. A *family* is one grasp type: it grows over several epochs, because
the successes of each epoch become templates of the next. Hands with exactly 33 templates are supported (`sharpa`, `sharpa_rl`).
For one fixed list of inputs, use [manifest production](MANIFEST_PRODUCTION.md).

## Run or resume one family

Work in the repository root with the environment activated:

```bash
# Once, and again after a change of the environment or of assets/
python tools/production/build_node_cache.py

mkdir -p output/slurm_logs      # the job fails without this folder
sbatch --partition=<partition> --time=<limit> --gres=gpu:4 --cpus-per-task=128 --mem=0 --exclusive \
  slurm/dexonomy_family.sbatch \
  --run-root output/production/<campaign>/families/32_33_Inferior_Pincer --family 32 --n-cfg 0 --epoch-limit 5
```

`--family` counts from zero: `0` is `1_Large_Diameter`, `32` is `33_Inferior_Pincer`. The job takes any number of GPUs and CPUs.

The same command resumes the run, also on other GPUs. The results do not depend on how the work is split.

### What a node needs

- `bwrap`, `zstd`, CUDA MPS, and a local disk (ext, xfs, btrfs or zfs) with at least 64 GB free. The job copies the environment,
  the assets and the code there.
- `assets/object/DGN_5k` and `assets/object/objaverse_5k` for `build_node_cache.py`.

`DEXONOMY_NODE_LOCAL=0` works without `bwrap`, the archives and the local copies, directly from shared storage, which is slower.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--n-cfg` | required for a new run | Scene configurations per epoch; `0` = all |
| `--epoch-limit` | `5` | Stop after this many epochs, at most 10 |
| `--hand` | `sharpa` | Hand configuration |
| `--object-set` | `DGN_5k` | Folder below `assets/object/` |
| `--grasp-override` | none | Extra `op.grasp.KEY=VALUE` setting |
| `--gpus` | `all` | Indices into the visible GPUs, for example `0,2` |
| `--init-procs-per-gpu` | `2` | Initialization processes per GPU |
| `--grasp-procs-per-gpu` | `(CPUs − 8) / GPUs`, at most 32 | Refinement processes per GPU |
| `--eval-workers` | `CPUs / 3` | Evaluation `n_worker`; three processes each |
| `--plan-only` | off | Check the run and print the plan, start nothing |

`--n-cfg`, `--hand`, `--object-set` and `--grasp-override` belong to the run, like the paths of the repository and the environment:
a resume with other values is refused. The other options may change with every job.

| Variable | Default | Meaning |
|---|---|---|
| `DEXONOMY_REPO_ROOT` | the folder you submit from | The repository |
| `DEXONOMY_ENV` | the activated environment | The Python environment |
| `DEXONOMY_ATTEMPTS` | `3` | How often a job tries again after a failure |
| `SBATCH_PARTITION`, `SBATCH_TIMELIMIT` | the cluster's | Slurm's own variables; they replace the two options |

An interrupted refinement or evaluation loses at most five minutes if the next job runs on the same node. On another node the
unfinished stage starts again.

## Run many families

A campaign folder holds `campaign.json`:

```json
{
  "job_prefix": "demo",
  "hand": "sharpa_rl",
  "object_set": "DGN_5k",
  "n_cfg": 0,
  "epoch_limit": 5,
  "grasp_overrides": [],
  "families": [
    {"ordinal": 0, "dir": "00_1_Large_Diameter"},
    {"ordinal": 32, "dir": "32_33_Inferior_Pincer", "lanes": ["a"]}
  ],
  "lanes": [
    {"name": "a", "sbatch": ["--partition=<partition>", "--time=<limit>", "--gres=gpu:4", "--cpus-per-task=128", "--mem=0"]},
    {"name": "b", "sbatch": ["--partition=<partition>", "--time=<limit>", "--gres=gpu:8", "--cpus-per-task=96", "--mem=220G"],
     "run_family_args": ["--init-procs-per-gpu", "1"]}
  ]
}
```

A *lane* is one Slurm job that takes families from the list until none is left. `sbatch` holds its resources, `run_family_args`
its extra options. `lanes` in a family restricts it to the named lanes. `attempts` (default 3) is the number of tries per family.

The watchdog, a small job of its own, submits the lanes, replaces the ones that vanish or hang, and retries failed families. The
lanes use its repository and environment:

```bash
mkdir -p output/slurm_logs
sbatch --job-name=demo_watchdog --partition=<partition> --time=<limit> \
  slurm/dexonomy_campaign_watchdog.sbatch output/production/<campaign>
```

List the finished epochs of all families:

```bash
python tools/production/campaign_status.py output/production/<campaign> --target 5
```

| In the campaign folder | Contents |
|---|---|
| `watchdog/status.json` | State of every family and lane |
| `watchdog/events.log` | One line per event |
| `queue/disabled/<lane>.json` | The lane stopped itself after two quick failures; delete the file to use it again |
| `families/<dir>/` | The families' run folders |

## Results

A run folder holds packed bundles, not one file per grasp:

| In the run folder | Contents |
|---|---|
| `epochs/epoch_XX/checkpoint.json` | Counts and times of a finished epoch |
| `epochs/epoch_XX/` | Packed initializations, grasps and evaluation results |
| `template_catalog/` | The templates of every epoch |
| `.epoch-pipeline.json` | The settings that identify the run |

`tools/dataset/export_training_grasps.py` writes the successful grasps of every family's last finished epoch as `.npz` files.
`tools/dataset/run_training_export.sh` also exports the objects, checks everything and packs it; the head of the script lists its
variables.

A video of the pregrasp, the grasp and the squeeze of several families, rendered on a GPU node without a display, needs ffmpeg:

```bash
python tools/viz/render_pregrasp_animation.py --campaign output/production/<campaign> --out output/visualization/pregrasp
```
