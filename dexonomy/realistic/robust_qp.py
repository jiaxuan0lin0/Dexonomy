"""Realistic contact-force program of Dexonomy's grasp filter and squeeze (the "realistic mode").

Dexonomy's original QP (``dexonomy.qp.qp_single.ContactQP``) asks for an internal force with every contact's
normal "pressure" <= 1 and their sum >= 1 (pyramid cones, sliding 0.6, torsion 0.02 = a 20 mm lever), no load, no
actuator limit; the squeeze is J^T(10 f). Here the same contacts answer a physical question instead:

* Contacts: MuJoCo's elliptic cone. Pad contacts (pad hull, or DP shell under the pad) are soft-finger contacts
  (condim 4) with sqrt(ft1^2 + ft2^2) / mu and |tn| / gamma inside fn, gamma = mu x r_t; skin and metal contacts carry
  no torsion (condim 3). mu is the training's pair friction of the hand surface class (``physics.PAIR_MU``) times a
  friction factor. The pad torsion lever depends on the force, r_t = clamp(g_f (F_f / ke)^e, r_min, r_max) with F_f
  the finger's pad patch normal force (``physics.torsion_radius``), per load case: :func:`solve` iterates the program
  on the levers of the last solution's forces and keeps only solutions whose levers do not exceed those of their own
  forces (the first iterate, at r_min, always qualifies), so every returned solution is conservative.
* Loads: the object's weight m g along +-x / +-y / +-z of the object frame applied at its COM (the load test's set).
  Equilibrium is the full 6D wrench about the COM: forces and moments (the gravity moment about the contacts).
* Load sharing: the hand is a set of joint springs (the MIT kp) behind compliant contacts (pad / rigid stiffness); a
  load w adds the stiffness response df = -K_c G^T (G K_c G^T)^+ w to the squeeze force f0 (the classical
  stiffness-based force distribution). Tangential and torsional parts stick (the cone check decides).
* The feed-forward is the squeeze's joint torque tau_ff = J_c^T f0, f0 an internal force (G f0 = 0).
* Constraints for the squeeze alone and for every load: every contact inside its cone and the total joint torque
  J_c^T (f0 + df) inside the actuators' clamp E_j.

``solve_ff`` returns the smallest feed-forward (sum of (tau_j / E_j)^2) that holds a mass in all six directions;
``max_load`` the largest load factor alpha such that alpha m g is held in all six directions (with the squeeze free).

The model, the iteration and the cone solver are in Rust (``native/src``: model.rs, solver.rs); this module is their
Python side.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import dexonomy_native
import numpy as np

from dexonomy.realistic import physics as phy

ALPHA_CAP = 10.0
ITERATIONS, LEVER_TOL = 6, 2e-5  # solve: at most this many programs, until the levers change by less than this [m]


@dataclass
class ContactSet:
    """Hand-object contacts of one grasp in the object frame."""

    point: np.ndarray  # (n, 3) contact point on the object surface [m]
    normal: np.ndarray  # (n, 3) unit direction of the hand's normal force on the object (into the object)
    mu: np.ndarray  # (n,) pair sliding friction at friction factor 1
    torsion_finger: np.ndarray  # (n,) finger of a pad contact's torsion (pad patch), -1: no torsion row
    pad_hull: np.ndarray  # (n,) the contact is on the pad hull (its normal force compresses the finger's pad patch)
    jac_p: np.ndarray  # (n, 3, 22) translational Jacobian of the hand point w.r.t. the finger joints
    jac_r: np.ndarray  # (n, 3, 22) rotational Jacobian of the hand body w.r.t. the finger joints
    k_lin: np.ndarray  # (n,) contact stiffness [N/m]
    link: list = field(default_factory=list)  # (n,) hand link names
    surface: np.ndarray | None = None  # (n,) surface class
    dist: np.ndarray | None = None  # (n,) signed distance at the pose [m]

    def __len__(self) -> int:
        return len(self.point)


@dataclass
class Result:
    status: str
    feasible: bool
    f0: np.ndarray | None = None  # (rows,) squeeze force rows (fn, ft1, ft2[, tn] per contact)
    tau_ff: np.ndarray | None = None  # (22,) [N m]
    alpha: float = 0.0  # load factor (max_load); 1 for a feasible solve_ff
    normal_n: np.ndarray | None = None  # (n,) squeeze normal force per contact [N]
    levers: np.ndarray | None = None  # (7, n) torsion levers the solution was solved with [m]


def _physics(effort: np.ndarray) -> dexonomy_native.Physics:
    return dexonomy_native.Physics(
        kp=phy.KP_NM_PER_RAD, effort=np.asarray(effort, np.float64), torsion_gain=phy.TORSION_GAIN,
        torsion_exponent=phy.TORSION_EXPONENT, torsion_min=phy.TORSION_MIN, torsion_max=phy.TORSION_MAX,
        pad_ke=phy.PAD_KE, gravity=phy.GRAVITY, alpha_cap=ALPHA_CAP)


PHYSICS = _physics(phy.EFFORT_BOUND_NM)


class RobustGraspModel:
    """Linear load-sharing model of one grasp (see the module doc)."""

    def __init__(self, contacts: ContactSet, com: np.ndarray, levers: np.ndarray | None = None,
                 effort: np.ndarray | None = None):
        """``levers`` (n,): torsion levers for the torsional compliance (default r_min on pad contacts); ``effort``
        (22,): the actuators' clamp (default: the hand's)."""
        c = contacts
        self.n = len(c)
        self.torsion = c.torsion_finger >= 0
        self.start = np.concatenate([[0], np.cumsum(np.where(self.torsion, 4, 3))[:-1]])  # each contact's row fn in f0
        self.effort = phy.EFFORT_BOUND_NM if effort is None else np.asarray(effort, np.float64)
        if levers is None:
            levers = np.where(self.torsion, phy.TORSION_MIN, 0.0)
        self.native = dexonomy_native.GraspModel(
            PHYSICS if effort is None else _physics(effort), np.asarray(com, np.float64), c.point, c.normal, c.mu,
            c.torsion_finger, c.pad_hull, c.jac_p, c.jac_r, c.k_lin, np.array(levers, np.float64))
        self.ok_directions = np.array(self.native.ok_directions) & (self.n > 0)

    def _result(self, answer) -> Result:
        status, solved, f0, tau, alpha, _ = answer
        return Result(status, True, f0, tau, alpha, f0[self.start]) if solved else Result(status, False)

    def _solve(self, kind: str, mass: float, friction_factor: float, levers: np.ndarray | None, eps: float) -> Result:
        if not self.ok_directions.all():
            return Result("unbalanced", False)
        if levers is None:
            levers = np.tile(np.where(self.torsion, phy.TORSION_MIN, 0.0), (7, 1))
        return self._result(self.native.solve(kind, mass, friction_factor, np.array(levers, np.float64), eps))

    def solve_ff(self, mass: float, friction_factor: float = 1.0, levers: np.ndarray | None = None,
                 eps: float = 1e-6) -> Result:
        """Smallest feed-forward that holds ``mass`` along the six directions (torsion levers (7, n) fixed)."""
        return self._solve("ff", mass, friction_factor, levers, eps)

    def max_load(self, mass: float, friction_factor: float = 1.0, levers: np.ndarray | None = None,
                 eps: float = 1e-6) -> Result:
        """Largest alpha (<= ALPHA_CAP) with alpha x mass held along the six directions, and its squeeze."""
        return self._solve("load", mass, friction_factor, levers, eps)

    def case_levers(self, res: Result, mass: float) -> np.ndarray:
        """(7, n) torsion levers at the normal forces of a solution: per case, each pad contact's finger patch force is
        the sum of its finger's pad-hull normals (``physics.torsion_radius``); 0 where no torsion."""
        return self.native.case_levers(res.f0, res.alpha, mass)


def largest_loads(contacts: ContactSet, com: np.ndarray, loads: list[tuple[float, float]]) -> np.ndarray:
    """The load factor of :func:`solve` (kind "load") for every (mass, friction factor), 0 where there is none."""
    model = RobustGraspModel(contacts, com)
    if not model.ok_directions.all():
        return np.zeros(len(loads))
    return model.native.largest_loads(loads, ITERATIONS, LEVER_TOL)


def solve(contacts: ContactSet, com: np.ndarray, kind: str, mass: float, friction_factor: float = 1.0,
          iterations: int = ITERATIONS, tol: float = LEVER_TOL) -> tuple[Result, dict]:
    """``solve_ff`` (kind "ff") or ``max_load`` (kind "load") with the force-dependent pad torsion levers.

    Iterate: levers_0 = r_min; solve; levers_{k+1} = the levers of solution k's per-case normal forces. A solution is
    valid when the levers it was solved with do not exceed those of its own forces (its torsion cones are then inside
    the true ones); the first is valid by construction. Returns the best valid solution (least feed-forward /
    largest load) and the iteration record."""
    model = RobustGraspModel(contacts, com)
    if not model.ok_directions.all():
        return Result("unbalanced", False), {"iterations": 0, "valid": [], "lever_change": []}
    best, steps, valid, change = model.native.iterate(kind, mass, friction_factor, iterations, tol)
    res = Result("infeasible", False)
    if best is not None:
        res = model._result(best[0])
        res.levers = best[1]
    return res, {"iterations": steps, "valid": valid, "lever_change": change}
