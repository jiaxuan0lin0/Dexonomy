# Refinement with the training physics

This guide is for users of [Dexecute](https://github.com/jiaxuan0lin0/dexecute), the reinforcement-learning project for the
Sharpa hand. It turns existing Sharpa grasps into reference grasps that hold under the contact physics of that training.

```bash
# 1. One start file per source grasp
python -m dexonomy.realistic.refine init --shard SOURCE/shard_000.npz --objects INPUT/objects --source orig --output OUT/init
# 2. Search around every source grasp and keep the best candidate
python -m dexonomy.realistic.refine run --init OUT/init --mode evolve --cells INPUT/cells.json \
  --spring-steps 60 --workers "$(nproc)" --output OUT/refined
# 3. Write the result in the format of the source grasps
python -m dexonomy.realistic.write_package --source SOURCE --refined OUT/refined/refined.npz --cells INPUT/cells.json \
  --training-physics assets/hand/sharpa_hifi/training_physics --output OUT/package
```

All steps run on the CPU.

## Input

Everything comes from Dexecute:

| Path | Contents |
|---|---|
| `SOURCE/` | The folder of the source grasps, with `shard_000.npz` |
| `INPUT/objects/` | The collision pieces of the objects |
| `INPUT/cells.json` | The pairs of object mass and friction that a grasp must withstand |

`assets/hand/sharpa_hifi/training_physics/` holds the contact settings of the training. Export it again from Dexecute if they
change there.

## Result

`OUT/package` has the rows and the order of the source. For each grasp it holds the grasp, a pregrasp with slightly opened
fingers, and the feed-forward joint torques that hold the object. A grasp without a valid candidate keeps its source values,
with `dexo_success` false. Dexecute then tests every grasp in its own simulator and replaces the ones that slip.

## What a refined grasp fulfils

- The hand holds the object against its own weight in six directions, with every joint torque inside the actuator's limit. The
  search maximizes for how many pairs of `cells.json` this is true, weighted by how often the training draws them.
- Friction differs by surface (finger pad, skin, metal), only the pads resist twisting, and the pads are as stiff as in the
  training.
- The hand is the official high-fidelity model on the FR3 arm. Its adapter and the last arm link stay at least 3 mm away from the
  object.

## Search modes

| `--mode` | Candidates per grasp |
|---|---|
| `cells` | Keep the source contacts, slide them a little along the surface |
| `free` | Free palm pose and contacts |
| `union` | Both of the above |
| `evolve` | `union`, then two more rounds around the best candidates |
