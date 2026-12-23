# Visualization

## OBJ export and viewer

```bash
dexrun op=v3d hand=sharpa exp_name=demo op.data=grasp n_worker=4
python dexonomy/visualize_obj.py output/demo_sharpa/vis_3d/grasp
```

`op=v3d` writes a `_hand.obj` and an `_obj.obj` file for each result, at most `op.n_max` (100) of them, chosen at random.
`op.data` selects the results: `init`, `grasp`, `succ_grasp` (default), `succ_traj`, `new_tmpl`, or `init_tmpl` for the
templates of the hand. `init` shows the pose before the refinement, `grasp` the one after it.

The viewer takes one OBJ file or a folder, which it searches with all subfolders. It needs a desktop session and
`pip install "pyglet<2"`.

| Key | Action |
|---|---|
| Enter, Space | Next grasp |
| P, Backspace | Previous grasp |
| Q, Escape | Quit |

`--list` prints the files that it found and opens no window. It works without a display and without pyglet.

## One USD file

`dexrun op=vusd` writes many grasps into one USD file. See the
[running tutorial](../getting_started/2_running_tutorial.md#visualization).

## Images and videos of production runs

These tools render without a display. Run them on a GPU node.

```bash
# A gallery of successful Sharpa grasps: --count grasp types, evenly chosen, one grasp each
python tools/viz/render_sharpa_grasp_gallery.py --input-root output/production_runs/<run>/merged/succ_grasp \
  --count 30 --output-dir output/visualization/gallery

# Pregrasp, grasp and squeeze for one grasp of several families, as one MP4; needs ffmpeg
python tools/viz/render_pregrasp_animation.py --campaign output/production/<campaign> --out output/visualization/pregrasp
```
