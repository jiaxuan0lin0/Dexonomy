# Dexonomy GPU

Physically plausible grasps for dexterous hands, made on GPUs from one template per hand and grasp type.

[Paper](https://arxiv.org/abs/2504.18829) | [Project page](https://pku-epic.github.io/Dexonomy/) | [Dataset](https://huggingface.co/datasets/JiayiChenPKU/Dexonomy/tree/main) | [Original repository](https://github.com/JYChen18/Dexonomy)

This is an extended version of Dexonomy, not the official one.

![Grasps by grasp type, object and hand](img/teaser.png)

*Figure from the original Dexonomy.*

- **Fast:** one node with four H200 GPUs refines more than 170 candidate grasps per second ([measurements](docs/ACCELERATION.md)).
- **Large runs:** resumable production on Slurm clusters.
- **Your own hand poses:** turns recorded or retargeted poses into grasps.
- **For reinforcement learning:** refines Sharpa grasps with the contact physics of [Dexecute](https://github.com/jiaxuan0lin0/dexecute) ([guide](docs/REFINEMENT.md)).
- **Hands:** Sharpa Wave, Wuji Hand 2, Shadow, Allegro, LEAP, MANO, Unitree G1, or [your own](getting_started/1_annotation_tutorial.md).

## Installation

You need Linux, conda, an NVIDIA GPU with a driver for CUDA 12.8, and [Rust](https://rustup.rs). If `cargo --version`
fails, install Rust for your user (no root) and open a new shell:
`curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal`

```bash
git clone https://github.com/jiaxuan0lin0/Dexonomy.git
cd Dexonomy
git submodule update --init third_party/mujoco_menagerie
PYTHONNOUSERSITE=1 conda env create -f environment.yml
conda activate dexonomy-gpu
```

## Quick start

**1. Get the objects.** Download `DGN_5k_processed.zip` from the
[dataset](https://huggingface.co/datasets/JiayiChenPKU/Dexonomy/tree/main) and unpack it, so that `assets/object/DGN_5k/`
contains `processed_data/`, `scene_cfg/` and `valid_split/`.

**2. Make grasps** of one type for 20 object configurations:

```bash
dexrun op=init hand=sharpa exp_name=demo tmpl_name=1_Large_Diameter 'init_gpu=[0]' op.epoch=1 op.object.n_cfg=20
dexrun op=grasp_admm hand=sharpa exp_name=demo
dexrun op=eval hand=sharpa exp_name=demo
```

The first command finds object poses on GPU 0. The second refines the hand poses, on the CPU or
[on a GPU](getting_started/2_running_tutorial.md#refine-on-the-gpu). The third tests the grasps in MuJoCo.

**3. Look at them.** The grasps that passed are in `output/demo_sharpa/succ_grasp/`. The viewer needs a display:

```bash
pip install "pyglet<2"
dexrun op=v3d hand=sharpa exp_name=demo
python dexonomy/visualize_obj.py output/demo_sharpa/vis_3d/succ_grasp
```

## Documentation

- [Running tutorial](getting_started/2_running_tutorial.md): every step, GPU refinement, hands, objects, results
- [Annotation tutorial](getting_started/1_annotation_tutorial.md): add a hand or a grasp type
- [GraspADMM](getting_started/3_ADMM.md): the refinement method and its parameters
- [Family production](docs/FAMILY_PRODUCTION.md): many grasp types over several epochs, on Slurm
- [Manifest production](docs/MANIFEST_PRODUCTION.md): one fixed input list, on one node
- [Refinement with the training physics](docs/REFINEMENT.md): grasps for Dexecute
- [GPU acceleration](docs/ACCELERATION.md): design and measurements
- [Installation options](docs/INSTALLATION.md): pip, uv, robot-arm trajectories

## License

[CC BY-NC 4.0](LICENSE), non-commercial use only. The original Dexonomy, its code and its dataset, is the work of its authors
under the same licence. Hand models and submodules have [their own licences](docs/THIRD_PARTY.md).

## Citation

```bibtex
@article{chen2025dexonomy,
  title={Dexonomy: Synthesizing All Dexterous Grasp Types in a Grasp Taxonomy},
  author={Chen, Jiayi and Ke, Yubin and Peng, Lin and Wang, He},
  journal={Robotics: Science and Systems},
  year={2025}
}
```

Please also cite [GraspADMM](getting_started/3_ADMM.md#citation), which refines the grasps here.
