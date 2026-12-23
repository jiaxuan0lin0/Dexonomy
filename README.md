# Dexonomy GPU

Dexonomy synthesizes contact-rich, penetration-free and physically plausible grasps for dexterous hands. It starts from
one human-annotated template per hand and grasp type. This repository extends the
[original Dexonomy](https://github.com/JYChen18/Dexonomy) with GPU execution, large-scale production on Slurm clusters, and
more hands. It is not an official upstream release.

![Grasps by grasp type, object and hand](img/teaser.png)

*Figure from the original Dexonomy.*

## Features

- **Pipeline:** templates → object pose initialization → hand pose refinement with GraspADMM → evaluation in MuJoCo.
- **GPU execution:** object-mesh queries on the GPU with Warp, many worker processes on every GPU of a node. One node with four
  H200 GPUs refines more than 170 initializations per second ([measurements](docs/ACCELERATION.md)).
- **Production:** resumable multi-epoch runs per grasp type, and checksummed manifests split across GPUs.
- **Refining given hand poses:** `dexonomy/optimize_grasps.py` turns recorded or retargeted hand poses into grasps, and
  `dexonomy/realistic/` refines Sharpa grasps with the contact physics of a reinforcement-learning simulator.
- **Visualization:** OBJ and USD export, a viewer, image galleries and animations.

| Hand | `hand=` | Grasp templates |
|---|---|---|
| Sharpa Wave | `sharpa`, `sharpa_rl` | 33, included |
| Wuji Hand 2 | `wuji` (right), `wuji_left` | 4, included |
| Shadow, Allegro, LEAP, MANO, Unitree G1 | `shadow`, `real_shadow`, `allegro`, `leap`, `mano`, `unitree_g1` | annotations included; first run `dexrun op=tmpl hand=<hand>` |

`sharpa_rl` is the Sharpa hand with the joint limits and drive gains of the learning project; use it for new data.

**Relation to upstream.** The optimization problem, the QP, the filters and the MuJoCo simulation are those of the original
Dexonomy and of [GraspADMM](getting_started/3_ADMM.md). What changes is how they are executed. The authors publish the
[paper](https://arxiv.org/abs/2504.18829), the [project page](https://pku-epic.github.io/Dexonomy/) and the
[dataset](https://huggingface.co/datasets/JiayiChenPKU/Dexonomy/tree/main).

## Installation

You need Linux, conda and an NVIDIA GPU with a driver for CUDA 12.8. The PyTorch wheel brings its own CUDA runtime.

```bash
git clone https://github.com/jiaxuan0lin0/Dexonomy.git
cd Dexonomy
git submodule update --init third_party/mujoco_menagerie   # hand meshes, needed for the Sharpa hand
PYTHONNOUSERSITE=1 conda env create -f environment.yml
conda activate dexonomy-gpu
python -c "import torch, warp as wp; wp.init(); print(torch.__version__, torch.cuda.get_device_name(0), wp.__version__)"   # check
```

`requirement.txt` installs the same packages with pip in an environment of your own, and `uv.lock` pins them for Python 3.12
with uv.

BODex is optional. Only trajectory synthesis for a robot arm (`op=traj`) uses it; it needs a full CUDA toolkit to build. Get
it with `git submodule update --init third_party/BODex` and install it as described in the
[upstream README](https://github.com/JYChen18/Dexonomy#installation).

## Quick start

**1. Objects.** Download `DGN_5k_processed.zip` from the
[upstream dataset](https://huggingface.co/datasets/JiayiChenPKU/Dexonomy/tree/main) and unpack it to:

```text
assets/object/DGN_5k/
├── processed_data/
├── scene_cfg/
└── valid_split/
```

The initialization reads `scene_cfg/**/floating/*.npy`. Each of these files names an object mesh with its scale and pose. The
[upstream README](https://github.com/JYChen18/Dexonomy) explains how to process your own objects.

**2. Synthesize.** Generate initializations for one grasp type, refine them on one GPU, and evaluate them:

```bash
dexrun op=init hand=sharpa exp_name=demo tmpl_name=1_Large_Diameter 'init_gpu=[0]' n_worker=4 op.object.n_cfg=20

dexrun op=grasp_admm hand=sharpa exp_name=demo strict_worker_errors=true \
  op.grasp.device=cuda 'op.grasp.gpus=[0]' op.grasp.process_per_gpu=4 op.grasp.worker_pool_mode=isolated_per_gpu \
  op.grasp.mesh_query_backend=warp_raw op.grasp.runtime_backend=exact_cache

dexrun op=eval hand=sharpa exp_name=demo n_worker=4
```

The results are in `output/demo_sharpa/`: `init_data` (initializations), `grasp_data` (refined grasps) and `succ_grasp`
(grasps that passed the evaluation).

**3. Look at them.** The viewer opens a window and needs one more package:

```bash
dexrun op=v3d hand=sharpa exp_name=demo op.data=succ_grasp n_worker=4
pip install "pyglet<2"
python dexonomy/visualize_obj.py output/demo_sharpa/vis_3d/succ_grasp
```

`dexrun` runs one step. `dexsyn_admm` runs all three steps together for a few templates, with one GPU per template.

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

## Documentation

| Document | Contents |
|---|---|
| [Annotation tutorial](getting_started/1_annotation_tutorial.md) | Add a hand: model, body groups, grasp templates, skeleton |
| [Running tutorial](getting_started/2_running_tutorial.md) | Every operation, its options and its results |
| [GraspADMM](getting_started/3_ADMM.md) | The refinement method and its parameters |
| [Family production](docs/FAMILY_PRODUCTION.md) | Resumable multi-epoch runs per grasp type, campaigns of many families |
| [Manifest production](docs/MANIFEST_PRODUCTION.md) | One checksummed input list, split across the GPUs of a node |
| [Outputs and resume](docs/OUTPUTS.md) | Folders, file meaning, what a second run skips |
| [Visualization](docs/VISUALIZATION.md) | OBJ export and viewer, galleries, animations |
| [GPU acceleration](docs/ACCELERATION.md) | Design, correctness, measured speed |

## Repository layout

| Path | Contents |
|---|---|
| `dexonomy/` | The library: operations, configuration, MuJoCo environments, QP solvers |
| `assets/hand/` | Hand models, annotations and templates; `sharpa_hifi` is used only by `dexonomy/realistic` |
| `tools/production/`, `slurm/` | Family production, campaigns and their batch scripts |
| `tools/manifest/` | Manifest production |
| `tools/dataset/` | Export, check and pack grasps as a training dataset |
| `tools/hands/`, `tools/viz/` | Build the `sharpa_rl` and Wuji hands; render galleries and animations |
| `tests/` | Unit tests, for example `python -m unittest tests.test_run_family` |

## License

The original Dexonomy, its code and its dataset, is the work of its authors. They license it under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); this repository is distributed under the same licence, see
[LICENSE](LICENSE). Non-commercial use only.

The Sharpa hand models (`assets/hand/sharpa*`) are derived from files of
[Sharpa](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml), copyright 2025 Sharpa Group, under the
[Apache License 2.0](assets/hand/sharpa_hifi/LICENSE.txt). Other hand models, downloaded objects and the submodules keep the
licences of their sources.

## Citation

```bibtex
@article{chen2025dexonomy,
  title={Dexonomy: Synthesizing All Dexterous Grasp Types in a Grasp Taxonomy},
  author={Chen, Jiayi and Ke, Yubin and Peng, Lin and Wang, He},
  journal={Robotics: Science and Systems},
  year={2025}
}
```

If you use `op=grasp_admm`, please also cite [GraspADMM](getting_started/3_ADMM.md#citation).
