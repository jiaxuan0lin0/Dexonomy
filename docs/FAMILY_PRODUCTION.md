# Family production

A *family* is one grasp type, that is, one Sharpa template and everything grown from it. Its run goes through epochs. Each
epoch

1. initializes the object pose from the template and from all successes of earlier epochs,
2. refines the grasps with GraspADMM,
3. evaluates them in MuJoCo,
4. adds the successes that qualify as templates to the family's append-only catalog.

`tools/production/run_family.py` runs or resumes one family on one node. A *campaign* runs many families on several nodes.
Both need a hand with exactly 33 templates (`sharpa` or `sharpa_rl`).

## Before the first run

A node needs `bwrap`, `zstd`, CUDA MPS, and a local disk (ext, xfs, btrfs or zfs) with at least 64 GB free.

The stages do not read Python, meshes or code from shared storage. They read copies on the node's local disk. Build the
archives for these copies once, and again whenever the conda environment or `assets/` change:

```bash
conda activate dexonomy-gpu
python tools/production/build_node_cache.py      # writes output/node_cache/
```

- It archives the activated environment. Submit the jobs with the same environment activated. `--env` names another one.
- It is fastest on the machine that has the shared storage as a local disk.
- All folders in `ASSET_TREES` of the script must exist, including `assets/object/DGN_5k` and `assets/object/objaverse_5k`.
- `DEXONOMY_NODE_LOCAL=0` runs a job without the copies, directly from shared storage.

## Run or resume a family

Submit from the repository root, with the environment activated:

```bash
mkdir -p output/slurm_logs      # Slurm does not create it, and the job fails without it
sbatch --partition=<partition> --time=<limit> --gres=gpu:4 --cpus-per-task=128 --mem=0 --exclusive \
  slurm/dexonomy_family.sbatch \
  --run-root output/production/<campaign>/families/32_33_Inferior_Pincer --family 32 --n-cfg 0 --epoch-limit 5
```

The same command resumes the run; `--n-cfg` may then be left out. `--family` counts from zero: `0` is `1_Large_Diameter`,
`32` is `33_Inferior_Pincer`. The job takes any number of GPUs and CPUs.

| Variable | Default | Meaning |
|---|---|---|
| `DEXONOMY_REPO_ROOT` | the folder you submit from | The repository |
| `DEXONOMY_ENV` | the activated environment | The Python environment |
| `DEXONOMY_ATTEMPTS` | `3` | How often a job tries again after a failure |
| `SBATCH_PARTITION`, `SBATCH_TIMELIMIT` | the cluster's | Slurm's own variables; they replace the two options |

| Option of `run_family.py` | Default | Meaning |
|---|---|---|
| `--n-cfg` | required for a new run | Scene configurations per epoch; `0` = all |
| `--epoch-limit` | `5` | Stop after this many epochs, at most 10 |
| `--hand` | `sharpa` | Hand configuration |
| `--object-set` | `DGN_5k` | Folder below `assets/object/` |
| `--grasp-override` | none | Extra `op.grasp.KEY=VALUE` setting |
| `--gpus` | `all` | Indices into the visible GPUs, for example `0,2` |
| `--init-procs-per-gpu` | `2` | Initialization processes per GPU |
| `--grasp-procs-per-gpu` | `(CPUs − 8) / GPUs`, at most 32 | Refinement processes per GPU, sharing it through CUDA MPS |
| `--eval-workers` | `CPUs / 3` | Evaluation `n_worker`; three processes each |
| `--plan-only` | off | Check the run and print the plan, start nothing |

`--n-cfg`, `--hand`, `--object-set` and `--grasp-override` belong to the run: a resume with other values is refused. The others
may change with every job.

## What the runner guarantees

- **Same result on any GPU set.** `.epoch-pipeline.json` in the run folder stores the templates, `n_cfg`, the refinement
  settings, the seed, and the absolute paths of the repository and of `dexrun`. A resume must match all of them. How the work
  is split may differ: initialization batches keep their members and seeds, so the records are byte-identical to those of one
  process (checked on 800 records).
- **Few files on shared storage.** `tools/production/run_node_local.sh` unpacks the archives on the local disk, takes a
  snapshot of `dexonomy/` and `tools/`, and mounts all of it at the original paths with `bwrap`. Recorded paths, and seeds
  derived from paths, therefore do not change. Initializations, grasps and logs stay on the local disk while a stage runs.
  Shared storage receives packed bundles and small JSON files.
- **Interrupted stages continue.** Refinement and evaluation save their progress every five minutes and when the job is
  stopped. A new job on the same node continues the stage. On another node it repeats the unfinished stage.

## Campaigns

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

A *lane* is one Slurm job that takes families from the list, first to last, until none is left. `sbatch` holds the lane's
resources. `run_family_args` adds options for this lane only. `lanes` in a family restricts it to the named lanes. `attempts`
(default 3) is the number of tries per family.

The watchdog submits the lanes and keeps them running. It is a small job of its own:

```bash
mkdir -p output/slurm_logs
sbatch --job-name=demo_watchdog --partition=<partition> --time=<limit> \
  slurm/dexonomy_campaign_watchdog.sbatch output/production/<campaign>
```

Every five minutes it submits missing lanes, gives the families of vanished jobs back to the queue, retries failed families,
and requeues a lane that made no progress for an hour. The lanes use the repository and the environment of the watchdog. A
lane without `--partition` or `--time` uses `SBATCH_PARTITION` and `SBATCH_TIMELIMIT`, or the cluster's defaults.

| In the campaign folder | Contents |
|---|---|
| `watchdog/status.json` | State of every family and lane |
| `watchdog/events.log` | One line per event |
| `queue/disabled/<lane>.json` | The lane stopped itself after two quick failures; delete the file to use it again |
| `families/<dir>/epochs/epoch_XX/checkpoint.json` | Counts and times of a finished epoch |

List the finished epochs of all families:

```bash
python tools/production/campaign_status.py output/production/<campaign> --target 5
```
