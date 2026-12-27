# Installation options

The [README](../README.md#installation) installs everything that grasp synthesis needs. This page is for a pip or uv environment
and for robot-arm trajectories.

Check an installation with:

```bash
python -c "import torch, warp as wp; wp.init(); print(torch.__version__, torch.cuda.get_device_name(0), wp.__version__)"
```

## pip or uv

Run one of these in the repository, after the Rust, clone and submodule steps of the README:

```bash
pip install -r requirement.txt     # the packages of environment.yml, in your own Python environment
uv sync --frozen                   # the versions pinned in uv.lock, Python 3.12 or later
```

Both build the Rust package `native/` (`dexonomy-native`), which the [refinement](REFINEMENT.md) uses. After a change in it,
`uv sync` builds it again; with pip, run `pip install ./native`.

Packages in `~/.local` can hide the ones of the environment. `PYTHONNOUSERSITE=1` prevents that; the conda environment sets it.
The PyTorch wheel brings its own CUDA runtime, so no CUDA toolkit is needed.

## Hand meshes

The Sharpa, Shadow and Allegro hands use meshes of the submodule `third_party/mujoco_menagerie`. The other hands do not need it.

## Run the tests

```bash
pip install pytest
python -m pytest tests
```

They take about a minute and need no GPU. `test_hostile_body_error_cannot_be_replaced_by_flush_diagnostics` is known to fail.

## Build the hands

`tools/hands/` holds the scripts that made the `sharpa_rl` and Wuji hands; each explains its use in its first lines.

## Robot-arm trajectories

Only `op=traj`, for a UR10e arm with the Shadow hand, uses BODex. It needs a full CUDA toolkit and git-lfs:

```bash
git submodule update --init third_party/BODex
cd third_party/BODex
git lfs pull
pip install -e . --no-build-isolation
ln -s ../../../../../../assets/object src/curobo/content/assets/object
```

These are the steps of the [original repository](https://github.com/JYChen18/Dexonomy#installation).
