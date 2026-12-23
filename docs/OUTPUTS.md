# Outputs and resume

## One experiment

`dexrun` writes to `output/<exp_name>_<hand>/`. `save_dir=<folder>` changes that.

| Folder | Contents |
|---|---|
| `init_data/` | Initializations, from `op=init` |
| `grasp_data/` | Refined grasps, from `op=grasp` or `op=grasp_admm` |
| `succ_grasp/` | Grasps that passed `op=eval` |
| `new_tmpl/` | Successes that later initializations use as templates |
| `vis_3d/`, `vis_usd/` | Exported geometry |
| `debug/` | GIFs, from `debug_render=True` |
| `log/<op>_<log_id>/` | `main.log`, and `path_log.txt` with the inputs that are done |

A second run with the same `exp_name` continues the first one (`skip_done=true`, the default):

- `op=init` skips a batch if every scene in it has output for this epoch.
- `op=grasp`, `op=grasp_admm` and `op=eval` skip the inputs listed in `path_log.txt`. An input without a valid grasp is listed
  too, so it is not repeated.

`op=eval` updates `path_log.txt` every five minutes (`path_log_checkpoint_seconds`) and when it receives SIGTERM, so an
interrupted evaluation continues. The refinement writes it only at the end, and an interrupted one starts again. The exception
is the scheduler of family production (`op.grasp.mesh_task_schedule=scene_local`), which saves its progress like `op=eval`.

## Manifest production

| Folder below `output/production_runs/<run>/` | Contents |
|---|---|
| `shards/gpu_<n>/` | Output of one GPU, with the folders above |
| `merged/` | `init_data`, `grasp_data` and `succ_grasp` of all GPUs |

The workflow stops at a missing input, a duplicate, an empty file or a wrong checksum. `init_data` must match the manifest
exactly. Not every input gives a valid grasp, so the other two folders hold fewer files:

```bash
for d in init_data grasp_data succ_grasp; do
  echo "$d $(find output/production_runs/<run>/merged/$d -name '*.npy' | wc -l)"
done
```

Start the script again with the same run name to resume. It reuses the manifest, the parts and the finished steps. A part whose
refinement was interrupted is refined again from its first input.

## Family production

A family's run folder holds packed bundles, not one file per grasp.

| Path below the run folder | Contents |
|---|---|
| `.epoch-pipeline.json` | The settings that identify the run |
| `epochs/epoch_XX/checkpoint.json` | Counts, times and the catalog of a finished epoch |
| `epochs/epoch_XX/` | Packed initializations, grasps and evaluation results |
| `template_catalog/` | The templates of every epoch |

`tools/dataset/export_training_grasps.py` reads the last finished epoch of every family and writes the successful grasps as
`.npz` files. `tools/dataset/run_training_export.sh` also exports the objects, checks everything and packs it; the head of the
script lists its variables. See [family production](FAMILY_PRODUCTION.md) for resuming.
