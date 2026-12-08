#!/usr/bin/env python3
"""Report hand-hand contacts of a Dexonomy hand model over joint configurations.

The hand is compiled exactly as Dexonomy's grasp optimisation compiles it
(``MuJoCo_OptEnv``: free root, 1 mm hand margin), then posed at

* the zero pose,
* every joint alone at both ends of its control range,
* random configurations drawn uniformly from the control ranges.

A pair that touches at rest or with a single joint moved usually means two
convex hulls overlap next to a joint and should be excluded; pairs that only
touch in random multi-joint poses are genuine finger-finger collisions.
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import mujoco
import numpy as np

from dexonomy.sim import HandCfg, MuJoCo_OptEnv


def hand_pairs(env: MuJoCo_OptEnv, qpos: np.ndarray, thre: float) -> dict:
    env.reset_qpos(np.concatenate([[0, 0, 0, 1, 0, 0, 0], qpos]), set_ctrl=False)
    mujoco.mj_forward(env._model, env._data)
    _, hh = env.get_contacts()
    out = {}
    for d, b1, b2 in zip(hh["dist"], hh["bn1"], hh["bn2"]):
        if d < thre:
            key = tuple(sorted((b1.removeprefix("hand-"), b2.removeprefix("hand-"))))
            out[key] = min(out.get(key, np.inf), float(d))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("xml")
    parser.add_argument("--samples", type=int, default=3000)
    parser.add_argument("--thre", type=float, default=0.0, help="report contacts with dist below this [m]")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env = MuJoCo_OptEnv(hand_cfg=HandCfg(xml_path=args.xml, freejoint=True))
    m = env._model
    lo, hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
    names = [m.joint(int(m.actuator_trnid[a, 0])).name.removeprefix("hand-") for a in range(m.nu)]
    qadr = [int(m.jnt_qposadr[m.actuator_trnid[a, 0]]) - 7 for a in range(m.nu)]
    assert qadr == list(range(m.nu)), "actuators must follow joint order"
    print(f"nq={m.nq} nv={m.nv} nu={m.nu} ngeom={m.ngeom} nbody={m.nbody}")
    print("actuator gain/bias (compiled):", m.actuator_gainprm[0, :1], m.actuator_biasprm[0, :3],
          "forcerange", m.actuator_forcerange[0])

    print("\n[zero pose]", hand_pairs(env, np.zeros(m.nu), args.thre))
    single = defaultdict(list)
    for j in range(m.nu):
        for val in (lo[j], hi[j]):
            q = np.zeros(m.nu)
            q[j] = val
            for pair, d in hand_pairs(env, q, args.thre).items():
                single[pair].append((names[j], round(float(val), 3), round(d * 1000, 2)))
    print("\n[single joint at a control limit] pair: (joint, value, dist mm)")
    for pair, hits in sorted(single.items()):
        print(" ", pair, hits[:6], "..." if len(hits) > 6 else "")

    rng = np.random.default_rng(args.seed)
    count = defaultdict(int)
    worst = {}
    for _ in range(args.samples):
        q = rng.uniform(lo, hi)
        for pair, d in hand_pairs(env, q, args.thre).items():
            count[pair] += 1
            worst[pair] = min(worst.get(pair, np.inf), d)
    print(f"\n[{args.samples} random poses] pair: fraction, worst dist mm")
    for pair in sorted(count, key=lambda k: -count[k]):
        print(f"  {pair}: {count[pair] / args.samples:.3f}, {worst[pair] * 1000:.2f}")


if __name__ == "__main__":
    main()
