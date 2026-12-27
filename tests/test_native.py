"""The Rust part of the refinement: the cone solver against Clarabel on the same programs, the collision filter against
MuJoCo without a filter."""

import tempfile
import unittest
from pathlib import Path

import clarabel
import mujoco
import numpy as np
import scipy.sparse as sp

from dexonomy.realistic import physics as phy
from dexonomy.realistic import scene as sc
from dexonomy.realistic.robust_qp import ALPHA_CAP, ContactSet, RobustGraspModel, largest_loads, solve

EPS = 1e-6  # weight of |f0|^2 in both programs


def grasp(rng: np.random.Generator, n: int) -> ContactSet:
    """n contacts on a 3 cm sphere, each on one of the five fingers, with random joint axes."""
    out = rng.normal(size=(n, 3))
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    point = 0.03 * out
    finger = np.arange(n) % 5
    pad = rng.random(n) < 0.6
    jac_p, jac_r = np.zeros((n, 3, 22)), np.zeros((n, 3, 22))
    for i in range(n):
        for j in range(4 * finger[i], 4 * finger[i] + 4):
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            jac_r[i, :, j] = axis
            jac_p[i, :, j] = np.cross(axis, rng.uniform(-0.05, 0.05, 3))
    return ContactSet(point=point, normal=-out, mu=rng.uniform(0.4, 0.9, n), torsion_finger=np.where(pad, finger, -1),
                      pad_hull=pad, jac_p=jac_p, jac_r=jac_r, k_lin=np.where(pad, phy.PAD_KE, phy.RIGID_KE))


def clarabel_program(cs: ContactSet, com: np.ndarray, kind: str, mass: float, friction: float, levers: np.ndarray):
    """The program of robust_qp's module doc, written out for Clarabel: x = (f0, alpha), alpha = 1 for "ff"."""
    n, m = len(cs), 4 * len(cs)  # four rows per contact: normal, two tangents, torsion (0 without a pad)
    t1 = np.cross(cs.normal, np.eye(3)[np.argmin(np.abs(cs.normal), 1)])
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    axes = np.stack([cs.normal, t1, np.cross(cs.normal, t1)], 1)
    torsion = cs.torsion_finger >= 0
    lever = np.where(torsion, phy.TORSION_MIN, 0.0)
    J = np.concatenate([axes @ cs.jac_p, (axes[:, :1] @ cs.jac_r) * torsion[:, None, None]], 1).reshape(m, 22)
    G = np.zeros((n, 4, 6))
    G[:, :3, :3], G[:, :3, 3:] = axes, np.cross((cs.point - com)[:, None], axes)
    G[:, 3, 3:] = cs.normal * torsion[:, None]
    G = G.reshape(m, 6).T
    stiffness = np.stack([cs.k_lin, cs.k_lin, cs.k_lin, cs.k_lin * np.maximum(lever, 1e-9)**2], 1)
    K = np.linalg.inv(J @ np.diag(1 / phy.KP_NM_PER_RAD) @ J.T + np.diag(1 / stiffness.ravel()))
    weight = mass * phy.GRAVITY * np.concatenate([phy.DIRECTIONS, np.zeros((6, 3))], 1)
    loads = np.vstack([np.zeros(m), -(K @ G.T @ np.linalg.pinv(G @ K @ G.T, rcond=1e-12) @ weight.T).T])
    A, b, cones = [np.hstack([G, np.zeros((6, 1))])], [np.zeros(6)], [clarabel.ZeroConeT(6)]
    if kind == "ff":
        A, b, cones = A + [np.eye(m + 1)[-1:]], b + [np.ones(1)], cones + [clarabel.ZeroConeT(1)]
    E = phy.EFFORT_BOUND_NM
    for d in loads:
        for sign in (1.0, -1.0):
            A.append(sign * np.hstack([J.T, (J.T @ d)[:, None]]))
            b.append(E)
    A.append(np.outer([-1, 1], np.eye(m + 1)[-1]))
    b.append(np.array([0.0, ALPHA_CAP]))
    cones.append(clarabel.NonnegativeConeT(14 * 22 + 2))
    for d, r in zip(loads, levers):
        for i in range(n):
            mu = cs.mu[i] * friction
            S = np.diag([1, 1 / mu, 1 / mu, 1 / (mu * r[i]) if torsion[i] else 0.0])
            row = np.zeros((4, m + 1))
            row[:, 4 * i:4 * i + 4], row[:, -1] = -S, -S @ d[4 * i:4 * i + 4]
            A.append(row)
            b.append(np.zeros(4))
            cones.append(clarabel.SecondOrderConeT(4))
    P, q = np.zeros((m + 1, m + 1)), np.zeros(m + 1)
    P[:m, :m] = 2 * EPS * np.eye(m) + (2 * J @ np.diag(1 / E**2) @ J.T if kind == "ff" else 0.0)
    q[-1] = -1.0 if kind == "load" else 0.0
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    sol = clarabel.DefaultSolver(sp.triu(sp.csc_matrix(P), format="csc"), q, sp.csc_matrix(np.vstack(A)),
                                 np.concatenate(b), cones, settings).solve()
    x = np.asarray(sol.x)
    return sol.status == clarabel.SolverStatus.Solved, 0.5 * x @ P @ x, x[-1]


def box_object(folder: Path) -> Path:
    """An object of two boxes in the hand's reach."""
    corners = np.stack(np.meshgrid([-1, 1], [-1, 1], [-1, 1], indexing="ij"), -1).reshape(-1, 3).astype(float)
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6],
                      [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    np.savez(folder / "object.npz", piece_count=2, piece0_vertices=corners * [0.02, 0.03, 0.05], piece0_faces=faces,
             piece1_vertices=corners * [0.05, 0.01, 0.01] + [0, 0, 0.06], piece1_faces=faces)
    return sc.write_object_mjcf(folder / "object.npz", folder / "xml")


class NativeTest(unittest.TestCase):

    def test_solver_agrees_with_clarabel(self):
        rng = np.random.default_rng(0)
        feasible = 0
        for trial in range(60):
            cs = grasp(rng, int(rng.integers(5, 26)))
            com = rng.uniform(-0.01, 0.01, 3)
            mass, friction = float(rng.uniform(0.02, 0.6)), float(rng.uniform(0.6, 1.2))
            model = RobustGraspModel(cs, com)
            levers = np.where(cs.torsion_finger >= 0, rng.uniform(phy.TORSION_MIN, phy.TORSION_MAX, (7, len(cs))), 0.0)
            load = model.max_load(mass, friction, levers, EPS)
            ok, _, alpha = clarabel_program(cs, com, "load", mass, friction, levers)
            self.assertTrue(ok and load.feasible)
            self.assertAlmostEqual(load.alpha, alpha, delta=1e-6)
            for share in (0.5, 1.5):  # a mass within the largest load, and one beyond it
                ff = model.solve_ff(share * alpha * mass, friction, levers, EPS)
                ok, cost, _ = clarabel_program(cs, com, "ff", share * alpha * mass, friction, levers)
                self.assertEqual(ff.feasible, ok)
                if ok:
                    mine = np.sum((ff.tau_ff / phy.EFFORT_BOUND_NM)**2) + EPS * ff.f0 @ ff.f0
                    self.assertAlmostEqual(mine, cost, delta=1e-6 * max(cost, 1.0))
                    feasible += 1
        self.assertGreater(feasible, 30)

    def test_largest_loads_is_solve_for_every_cell(self):
        cs = grasp(np.random.default_rng(1), 12)
        cells = [(0.05, 1.0), (0.2, 0.6), (0.4, 1.2)]
        np.testing.assert_array_equal(largest_loads(cs, np.zeros(3), cells),
                                      [solve(cs, np.zeros(3), "load", m, g)[0].alpha for m, g in cells])

    def test_no_contacts(self):
        empty = grasp(np.random.default_rng(0), 0)
        self.assertFalse(solve(empty, np.zeros(3), "ff", 0.1)[0].feasible)
        np.testing.assert_array_equal(largest_loads(empty, np.zeros(3), [(0.1, 1.0)]), [0.0])

    def test_filter_keeps_every_contact(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as folder:
            env = sc.opt_env(str(box_object(Path(folder))), 0.001, 0.001)
        m, d = env._model, env._data
        info = sc.HandInfo(m)
        met = 0

        def contacts():
            c = d.contact
            return [np.array(a) for a in (c.geom1, c.geom2, c.dist, c.pos, c.frame)]

        for margin in (0.001, 0.02):
            env.set_obj_margin(margin, temporal=True)
            for _ in range(150):
                quat = rng.normal(size=4)
                low, high = info.joint_range.T
                d.qpos[:3], d.qpos[3:7] = rng.uniform(-0.12, 0.12, 3), quat / np.linalg.norm(quat)
                d.qpos[info.qpos_adr] = rng.uniform(low, high)
                env.collide()
                filtered = contacts()
                mujoco.mj_kinematics(m, d)
                mujoco.mj_collision(m, d)
                plain = contacts()
                for a, b in zip(filtered, plain):
                    np.testing.assert_array_equal(a, b)
                to_object = info.geom_is_obj[plain[0]] | info.geom_is_obj[plain[1]]
                met += to_object.any()
                for f in range(5):
                    mine = to_object & ((info.geom_finger[plain[0]] == f) | (info.geom_finger[plain[1]] == f))
                    gap, _ = env.collide_finger(f, margin)
                    self.assertAlmostEqual(gap, plain[2][mine].min(initial=margin), delta=sc.GAP_TOL)
        self.assertGreater(met, 100)


if __name__ == "__main__":
    unittest.main()
