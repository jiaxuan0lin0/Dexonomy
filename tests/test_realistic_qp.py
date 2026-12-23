"""The realistic contact-force program on a two-finger pinch with a known answer; the training's collider classes
and coverage maps applied in MuJoCo's body frames."""

import unittest

import mujoco
import numpy as np

from dexonomy.realistic import physics as phy
from dexonomy.realistic.robust_qp import ContactSet, RobustGraspModel, solve
from dexonomy.realistic.scene import HIFI_HAND_XML


def pinch(mu=0.65, torsion=True, half_width=0.03, link_len=0.05, offset=np.zeros(3)):
    """Contacts at +-x pushing inwards; each driven by its own three joints (point Jacobian = link_len x I)."""
    point = np.array([[half_width, 0, 0], [-half_width, 0, 0]]) + offset
    normal = np.array([[-1.0, 0, 0], [1.0, 0, 0]])
    jac_p = np.zeros((2, 3, 22))
    jac_r = np.zeros((2, 3, 22))
    for i, cols in enumerate(([5, 6, 7], [9, 10, 11])):
        jac_p[i][:, cols] = link_len * np.eye(3)
        jac_r[i][:, cols] = np.eye(3)
    return ContactSet(point=point, normal=normal, mu=np.full(2, mu), torsion_finger=np.array([0, 1]) if torsion else
                      np.array([-1, -1]), pad_hull=np.full(2, torsion), jac_p=jac_p, jac_r=jac_r,
                      k_lin=np.full(2, phy.PAD_KE))


def test_pinch_squeeze_is_what_friction_needs():
    m, mu = 0.1, 0.65
    model = RobustGraspModel(pinch(mu=mu), com=np.zeros(3), effort=np.full(22, 10.0))
    res = model.solve_ff(m, 1.0)
    assert res.feasible
    # tangential loads are shared equally: each pad needs fn >= m g / (2 mu); loads along x need fn >= m g / 2
    need = m * phy.GRAVITY / (2 * mu)
    np.testing.assert_allclose(res.normal_n, need, rtol=2e-3)
    half = model.solve_ff(m, 0.5)
    np.testing.assert_allclose(half.normal_n, 2 * need, rtol=2e-3)


def test_pinch_off_com_needs_the_moment():
    """Contacts 4 cm beside the COM: loads along z put a moment about y on the pinch axis; with torsion only from
    the pads the squeeze must grow, and without torsion the moment cannot be held."""
    m = 0.1
    on = RobustGraspModel(pinch(), com=np.zeros(3), effort=np.full(22, 10.0)).solve_ff(m)
    off = RobustGraspModel(pinch(offset=np.array([0, 0.04, 0])), com=np.zeros(3), effort=np.full(22, 10.0))
    res = off.solve_ff(m)
    assert res.feasible and res.normal_n.sum() > 3 * on.normal_n.sum()
    no_torsion = RobustGraspModel(pinch(torsion=False, offset=np.array([0, 0.04, 0])), com=np.zeros(3),
                                  effort=np.full(22, 10.0))
    assert not no_torsion.ok_directions.all() or not no_torsion.solve_ff(m).feasible


def test_torque_bound_limits_the_load():
    model = RobustGraspModel(pinch(), com=np.zeros(3), effort=np.full(22, 0.02))
    m = 0.1
    need_tau = 0.05 * m * phy.GRAVITY / (2 * 0.65)  # link_len x fn on the pressing joint
    assert need_tau > 0.02
    assert not model.solve_ff(m).feasible
    best = model.max_load(m)
    assert best.feasible and 0.1 < best.alpha < 1.0
    assert np.all(np.abs(best.tau_ff) <= 0.02 + 1e-6)


def test_force_dependent_torsion_is_conservative_and_helps():
    """Off-COM pinch: the iterated levers grow with the squeeze, every returned solution's levers are within those of
    its own forces, and the squeeze is no larger than with r_min alone."""
    cs, m = pinch(offset=np.array([0, 0.02, 0])), 0.1
    first = RobustGraspModel(cs, com=np.zeros(3)).solve_ff(m)
    res, rec = solve(cs, np.zeros(3), "ff", m)
    assert res.feasible and rec["valid"][0] and rec["iterations"] > 1
    model = RobustGraspModel(cs, com=np.zeros(3), levers=res.levers[0])
    own = model.case_levers(model.case_normals(res, m))
    assert np.all(res.levers <= own + 1e-7) and res.levers.max() > phy.TORSION_MIN
    assert np.sum((res.tau_ff / model.effort) ** 2) <= np.sum((first.tau_ff / model.effort) ** 2) + 1e-9
    load, _ = solve(cs, np.zeros(3), "load", m)
    assert load.alpha >= RobustGraspModel(cs, com=np.zeros(3)).max_load(m).alpha - 1e-6


def test_training_classes_in_mujoco_body_frames():
    """Every MuJoCo hand geom has the training collider of the same hull, with the same vertices in the same body
    frame (the coverage maps are applied in the MuJoCo DP body frame); five pads, five covered DP shells."""
    model = mujoco.MjModel.from_xml_path(str(HIFI_HAND_XML))
    classes = []
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        name = model.geom(g).name
        if name.startswith("tool_"):  # the FR3 flange-to-palm tool is not a hand collider
            continue
        shape = phy.shape_of_geom(name)
        assert shape["body"] == model.body(model.geom_bodyid[g]).name
        mesh = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[g])
        v_body = v @ rot.reshape(3, 3).T + model.geom_pos[g]
        ref = phy.shape_vertices(name)
        gap = np.linalg.norm(v_body[:, None] - ref[None], axis=-1).min(1).max()
        assert gap < 5e-5, (name, gap)
        classes.append((shape["class"], shape["cover_finger"] >= 0))
    assert len(classes) == 56
    assert classes.count((phy.PAD, False)) == 5 and sum(c[1] for c in classes) == 5


def load_tests(loader, tests, pattern):
    """Run the plain test functions with ``python -m unittest``, like the other tests."""
    return unittest.TestSuite(unittest.FunctionTestCase(f) for n, f in sorted(globals().items()) if n.startswith("test_"))


if __name__ == "__main__":
    unittest.main()
