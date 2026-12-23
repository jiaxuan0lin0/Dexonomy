# Running tutorial

This tutorial is for everyone who wants more than the [quick start](../README.md#quick-start): other hands and objects, single
steps, the GPU refinement, and what lies in the output folders. It needs the installation and the objects of the README.

Every step is one `dexrun` command, and all steps with the same `hand` and `exp_name` work on the same folder:

```bash
dexrun op=init hand=sharpa exp_name=first_try tmpl_name=1_Large_Diameter 'init_gpu=[0]' op.object.n_cfg=20
dexrun op=grasp_admm hand=sharpa exp_name=first_try
dexrun op=eval hand=sharpa exp_name=first_try
```

`n_worker` sets the number of CPU processes (32). The evaluation starts three times as many.

## Hands

| Hand | `hand=` | Grasp types |
|---|---|---|
| Sharpa Wave | `sharpa`, `sharpa_rl` | 33, ready to use |
| Wuji Hand 2 | `wuji` (right), `wuji_left` | 4, ready to use |
| Shadow, Allegro, LEAP, MANO, Unitree G1 | `shadow`, `real_shadow`, `allegro`, `leap`, `mano`, `unitree_g1` | Run `op=tmpl` first |

`sharpa_rl` is the Sharpa hand with the joint limits and drive gains of the reinforcement-learning project; use it for new data.
The names for `tmpl_name` are the files in `assets/hand/<hand>/init_tmpl/`.

`op=tmpl` turns the annotated grasps in `assets/hand/<hand>/raw_anno/` into templates:

```bash
dexrun op=tmpl hand=allegro
```

To add a hand or a grasp type, see the [annotation tutorial](1_annotation_tutorial.md).

## Objects

The initialization reads `assets/object/DGN_5k/scene_cfg/**/floating/*.npy`. Each of these files names an object mesh with its
scale and pose. `op.object.cfg_path` selects other files. Process your own objects with
[MeshProcess](https://github.com/JYChen18/MeshProcess).

## The steps

### `init`: object poses

This step samples and optimizes object poses around a fixed hand, on one GPU, for one grasp type. `op.object.n_cfg` is the number
of object configurations (100), and `op.epoch` (10) sets how often the step goes through them. For all grasp types:

```bash
for tmpl_file in assets/hand/sharpa/init_tmpl/*.npy; do
  dexrun op=init hand=sharpa exp_name=first_try tmpl_name="$(basename "$tmpl_file" .npy)" 'init_gpu=[0]' op.object.n_cfg=20
done
```

### `grasp_admm`: hand poses

This step moves the palm and the joints in simulation while the object stays fixed. `op=grasp` runs the original refinement
instead of [GraspADMM](3_ADMM.md). Both use the CPU by default.

#### Refine on the GPU

```bash
dexrun op=grasp_admm hand=sharpa exp_name=first_try strict_worker_errors=true \
  op.grasp.device=cuda 'op.grasp.gpus=[0]' op.grasp.process_per_gpu=4 op.grasp.worker_pool_mode=isolated_per_gpu \
  op.grasp.mesh_query_backend=warp_raw op.grasp.runtime_backend=exact_cache
```

The code refuses a GPU run without `strict_worker_errors=true` and `isolated_per_gpu`. `process_per_gpu` can grow until the CPU or
the GPU memory is full, about 1 GB for each process.

### `eval`: test

This step checks in MuJoCo, on the CPU, whether each grasp holds its object. Successful grasps go to `succ_grasp/`, and those
that qualify as new templates to `new_tmpl/`.

### All steps with one command

```bash
dexsyn_admm hand=sharpa exp_name=second_try 'tmpl_name=[1_Large_Diameter,2_Small_Diameter]' 'init_gpu=[0,1]' +init.object.n_cfg=20
```

This initializes one grasp type on each GPU and refines and evaluates new results as they appear. `+init.`, `+grasp_admm.` and
`+eval.` give an option to one step only, for example `'+grasp_admm.grasp.filter.qp.miu_coef=[0.5, 0.02]'`. `dexsyn` does the same
with the original refinement; its prefix is `+grasp.`.

The refinement and the evaluation stop when they have found nothing new ten times in a row, about a minute. If the step before
them was slower, results are left over. Then run `op=grasp_admm` and `op=eval` once more by themselves; the same `dexsyn_admm`
command would not continue.

### `stat`: numbers

`dexrun op=stat hand=sharpa exp_name=first_try` prints the counts and success rates of a run at any time.

## Refine given hand poses

`dexonomy/optimize_grasps.py` starts from hand poses that you already have, for example recorded or retargeted from a video,
instead of a template. The head of the file describes the request:

```bash
python -m dexonomy.optimize_grasps --request request.json --out result.json --hand wuji
```

## Visualization

```bash
dexrun op=v3d hand=sharpa exp_name=first_try op.data=grasp
python dexonomy/visualize_obj.py output/first_try_sharpa/vis_3d/grasp
```

`op=v3d` writes one OBJ file for the hand and one for the object of each result. The viewer opens a file or a folder with all its
subfolders. It needs a display and `pip install "pyglet<2"`; `--list` only prints the files and needs neither.

| Key | Action |
|---|---|
| Enter, Space | Next grasp |
| P, Backspace | Previous grasp |
| Q, Escape | Quit |

`op=vusd` writes all grasps into one USD file, for example for
[usdview](https://docs.omniverse.nvidia.com/usd/latest/usdview/index.html). Options of both:

| Option | Meaning |
|---|---|
| `op.data` | `init` (before the refinement), `grasp` (after it), `succ_grasp` (default), `succ_traj`, `new_tmpl`; `v3d` also `init_tmpl`, the templates of the hand |
| `op.n_max` | At most this many results, chosen at random (100) |
| `op.succ` | `True` or `False`: only results that succeeded or failed in the next step |
| `op.object.contact`, `op.hand.contact`, `op.hand.skeleton` | `v3d` only: also show the contacts and the collision skeleton |

## Output folders

`dexrun` writes to `output/<exp_name>_<hand>/`; `save_dir=<folder>` changes that.

| Folder | Contents |
|---|---|
| `init_data/` | Initializations |
| `grasp_data/` | Refined grasps |
| `succ_grasp/` | Grasps that passed the evaluation |
| `new_tmpl/` | Successes that later initializations use as templates |
| `vis_3d/`, `vis_usd/` | Exported geometry |
| `debug/` | GIFs, from `debug_render=True` |
| `log/<op>_<log_id>/` | `main.log`, and `path_log.txt` with the inputs that are done |

A second run with the same `exp_name` continues the first one: finished inputs are skipped, also those without a valid grasp.
`skip_done=False` repeats them. An interrupted evaluation continues from its last five-minute save. An interrupted refinement
starts again.

## Debugging

```bash
dexrun op=grasp_admm hand=sharpa exp_name=first_try skip_done=False debug_name=core_bottle_523cddb320608c09a37f3fc191551700 \
  debug_render=True hydra.verbose=true
```

| Option | Meaning |
|---|---|
| `debug_name` | Only inputs whose path contains this text |
| `debug_render=True` | Save GIFs of the simulation to `debug/`. If OpenGL fails, set `MUJOCO_GL=egl` |
| `debug_view=True` | Open the MuJoCo viewer; needs a display |
| `hydra.verbose=true` | Print details, such as why a grasp failed |

The refinement and the evaluation take all of them. [base.yaml](../dexonomy/config/base.yaml) lists the general options.
