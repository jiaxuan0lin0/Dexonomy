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
"""

from __future__ import annotations

from dataclasses import dataclass, field

import clarabel
import numpy as np
import scipy.sparse as sp

from dexonomy.realistic import physics as phy

SOLVED = {clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved}
ALPHA_CAP = 10.0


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


def contact_frames(normal: np.ndarray) -> np.ndarray:
    """(n, 3, 3) orthonormal frames, column 0 the normal."""
    n = normal / np.linalg.norm(normal, axis=-1, keepdims=True)
    guess = np.where(np.abs(n[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    t1 = np.cross(n, guess)
    t1 /= np.linalg.norm(t1, axis=-1, keepdims=True)
    t2 = np.cross(n, t1)
    return np.stack([n, t1, t2], -1)


@dataclass
class Result:
    status: str
    feasible: bool
    f0: np.ndarray | None = None  # (rows,) squeeze force rows (fn, ft1, ft2[, tn] per contact)
    tau_ff: np.ndarray | None = None  # (22,) [N m]
    alpha: float = 0.0  # load factor (max_load); 1 for a feasible solve_ff
    normal_n: np.ndarray | None = None  # (n,) squeeze normal force per contact [N]
    levers: np.ndarray | None = None  # (7, n) torsion levers the solution was solved with [m]


class RobustGraspModel:
    """Linear load-sharing model of one grasp (see the module doc)."""

    def __init__(self, contacts: ContactSet, com: np.ndarray, levers: np.ndarray | None = None,
                 kp: np.ndarray = phy.KP_NM_PER_RAD, effort: np.ndarray = phy.EFFORT_BOUND_NM, balance_tol: float = 1e-6):
        """``levers`` (n,): torsion levers for the torsional compliance (default r_min on pad contacts)."""
        self.c = contacts
        self.n = len(contacts)
        self.effort = np.asarray(effort, np.float64)
        n = self.n
        if n == 0:
            self.ok_directions = np.zeros(6, bool)
            return
        R = contact_frames(contacts.normal)  # (n, 3, 3)
        torsion = contacts.torsion_finger >= 0
        self.torsion = torsion
        if levers is None:
            levers = np.where(torsion, phy.TORSION_MIN, 0.0)
        dims = np.where(torsion, 4, 3)
        self.dims = dims
        self.start = np.concatenate([[0], np.cumsum(dims)[:-1]])
        self.rows = int(dims.sum())
        contact_of_row = np.repeat(np.arange(n), dims)
        kind_of_row = np.arange(self.rows) - self.start[contact_of_row]  # 0 normal, 1 t1, 2 t2, 3 torsion
        self.contact_of_row, self.kind_of_row = contact_of_row, kind_of_row
        axis = np.where(kind_of_row[:, None] == 3, R[contact_of_row, :, 0], R[contact_of_row, :, np.minimum(kind_of_row, 2)])
        lin = kind_of_row < 3
        # J_c (rows, 22): directional derivative of the hand point (forces) or body rotation (torsion)
        self.Jc = np.where(lin[:, None], np.einsum("rk,rkj->rj", axis, contacts.jac_p[contact_of_row]),
                           np.einsum("rk,rkj->rj", axis, contacts.jac_r[contact_of_row]))
        r = contacts.point[contact_of_row] - com[None]
        self.G = np.concatenate([np.where(lin[:, None], axis, 0.0), np.where(lin[:, None], np.cross(r, axis), axis)],
                                1).T  # (6, rows)
        k = contacts.k_lin[contact_of_row]
        c_contact = np.where(lin, 1.0 / k, 1.0 / (k * np.maximum(levers[contact_of_row], 1e-9) ** 2))
        C = self.Jc @ np.diag(1.0 / np.asarray(kp, np.float64)) @ self.Jc.T + np.diag(c_contact)
        Kc = np.linalg.inv(C)
        M = self.G @ Kc @ self.G.T
        self.response = -Kc @ self.G.T @ np.linalg.pinv(M, rcond=1e-12)  # (rows, 6) per unit object wrench
        unit = np.concatenate([phy.DIRECTIONS, np.zeros((6, 3))], 1)  # unit forces at the COM
        resid = np.linalg.norm(self.G @ (self.response @ unit.T) + unit.T, axis=0)
        self.ok_directions = resid < 1e-6 + balance_tol

    # ------------------------------------------------------------------------------------------------ program

    def _loads(self, mass: float) -> np.ndarray:
        """(6, rows) contact-force responses to m g along the six directions (at the COM)."""
        w = np.concatenate([mass * phy.GRAVITY * phy.DIRECTIONS, np.zeros((6, 3))], 1)
        return (self.response @ w.T).T

    def _program(self, deltas: np.ndarray, friction_factor: float, with_alpha: bool, levers: np.ndarray):
        """Constraint matrices for f0 (and alpha): G f0 = 0; per load case (``deltas`` row 0 = the squeeze alone):
        the cones (torsion levers ``levers[case]``) and torque bounds of f0 + delta (or f0 + alpha delta)."""
        nr = self.rows
        nx = nr + int(with_alpha)
        mu = self.c.mu * friction_factor
        cr, kr = self.contact_of_row, self.kind_of_row
        A_rows = [np.hstack([self.G, np.zeros((6, nx - nr))])]
        b_rows = [np.zeros(6)]
        cones = [clarabel.ZeroConeT(6)]
        JT = self.Jc.T  # (22, rows)
        tq_A, tq_b = [], []
        for d in deltas:  # 7 load cases (fixed set)
            tau_d = JT @ d
            for sign in (1.0, -1.0):
                if with_alpha:
                    tq_A.append(np.hstack([sign * JT, (sign * tau_d)[:, None]]))
                    tq_b.append(self.effort.copy())
                else:
                    tq_A.append(sign * JT)
                    tq_b.append(self.effort - sign * tau_d)
        if with_alpha:  # 0 <= alpha <= cap
            tq_A += [np.concatenate([np.zeros(nr), [-1.0]])[None], np.concatenate([np.zeros(nr), [1.0]])[None]]
            tq_b += [np.zeros(1), np.full(1, ALPHA_CAP)]
        A_rows.append(np.vstack(tq_A))
        b_rows.append(np.concatenate(tq_b))
        cones.append(clarabel.NonnegativeConeT(len(b_rows[-1])))
        for case, d in enumerate(deltas):  # S_i (f0_i + delta_i) in SOC(dim_i)
            gamma = mu * levers[case]
            S = np.where(kr == 0, 1.0, np.where(kr == 3, 1.0 / np.maximum(gamma[cr], 1e-12), 1.0 / mu[cr]))
            for i in range(self.n):  # contacts of the grasp
                sl = slice(self.start[i], self.start[i] + self.dims[i])
                A = np.zeros((self.dims[i], nx))
                A[:, sl] = -np.diag(S[sl])
                if with_alpha:
                    A[:, -1] = -S[sl] * d[sl]
                    b = np.zeros(self.dims[i])
                else:
                    b = S[sl] * d[sl]
                A_rows.append(A)
                b_rows.append(b)
                cones.append(clarabel.SecondOrderConeT(int(self.dims[i])))
        return sp.csc_matrix(np.vstack(A_rows)), np.concatenate(b_rows), cones

    @staticmethod
    def _settings():
        s = clarabel.DefaultSettings()
        s.verbose = False
        s.max_iter = 200
        return s

    def _result(self, sol, x_f0: np.ndarray, alpha: float) -> Result:
        return Result(str(sol.status), True, x_f0, self.Jc.T @ x_f0, alpha, x_f0[self.start])

    def case_normals(self, res: Result, mass: float) -> np.ndarray:
        """(7, n) normal forces of the squeeze and the six loads of a solution."""
        deltas = np.vstack([np.zeros(self.rows), res.alpha * self._loads(mass)])
        return (res.f0[None] + deltas)[:, self.start]

    def case_levers(self, normals: np.ndarray) -> np.ndarray:
        """(7, n) torsion levers at the given normal forces: per case, each pad contact's finger patch force is the
        sum of its finger's pad-hull normals (``physics.torsion_radius``); 0 where no torsion."""
        F = len(phy.FINGERS)
        hull_finger = np.where(self.c.pad_hull & self.torsion, self.c.torsion_finger, F)
        patch = np.stack([np.bincount(hull_finger, weights=np.maximum(f, 0.0), minlength=F + 1)[:F] for f in normals])
        finger = np.maximum(self.c.torsion_finger, 0)
        return np.where(self.torsion[None], phy.torsion_radius(finger[None], patch[:, finger]), 0.0)

    def solve_ff(self, mass: float, friction_factor: float = 1.0, levers: np.ndarray | None = None,
                 eps: float = 1e-6) -> Result:
        """Smallest feed-forward that holds ``mass`` along the six directions (torsion levers (7, n) fixed)."""
        if self.n == 0 or not self.ok_directions.all():
            return Result("unbalanced", False)
        deltas = np.vstack([np.zeros(self.rows), self._loads(mass)])
        A, b, cones = self._program(deltas, friction_factor, False, self._levers(levers))
        W = self.Jc @ np.diag(1.0 / self.effort**2) @ self.Jc.T
        P = sp.triu(sp.csc_matrix(2.0 * (W + eps * np.eye(self.rows))), format="csc")
        sol = clarabel.DefaultSolver(P, np.zeros(self.rows), A, b, cones, self._settings()).solve()
        if sol.status not in SOLVED:
            return Result(str(sol.status), False)
        return self._result(sol, np.asarray(sol.x), 1.0)

    def _levers(self, levers: np.ndarray | None) -> np.ndarray:
        return np.broadcast_to(np.where(self.torsion, phy.TORSION_MIN, 0.0), (7, self.n)) if levers is None else levers

    def max_load(self, mass: float, friction_factor: float = 1.0, levers: np.ndarray | None = None,
                 eps: float = 1e-6) -> Result:
        """Largest alpha (<= ALPHA_CAP) with alpha x mass held along the six directions, and its squeeze."""
        if self.n == 0 or not self.ok_directions.all():
            return Result("unbalanced", False)
        deltas = np.vstack([np.zeros(self.rows), self._loads(mass)])
        A, b, cones = self._program(deltas, friction_factor, True, self._levers(levers))
        P = sp.triu(sp.csc_matrix(np.diag(np.concatenate([np.full(self.rows, 2 * eps), [0.0]]))), format="csc")
        q = np.zeros(self.rows + 1)
        q[-1] = -1.0
        sol = clarabel.DefaultSolver(P, q, A, b, cones, self._settings()).solve()
        if sol.status not in SOLVED:
            return Result(str(sol.status), False)
        x = np.asarray(sol.x)
        return self._result(sol, x[:-1], float(x[-1]))


def solve(contacts: ContactSet, com: np.ndarray, kind: str, mass: float, friction_factor: float = 1.0,
          iterations: int = 6, tol: float = 2e-5) -> tuple[Result, dict]:
    """``solve_ff`` (kind "ff") or ``max_load`` (kind "load") with the force-dependent pad torsion levers.

    Iterate: levers_0 = r_min; solve; levers_{k+1} = the levers of solution k's per-case normal forces. A solution is
    valid when the levers it was solved with do not exceed those of its own forces (its torsion cones are then inside
    the true ones); the first is valid by construction. Returns the best valid solution (least feed-forward /
    largest load) and the iteration record."""
    model = RobustGraspModel(contacts, com)
    if model.n == 0 or not model.ok_directions.all():
        return Result("unbalanced", False), {"iterations": 0, "valid": [], "lever_change": []}
    levers = np.broadcast_to(np.where(model.torsion, phy.TORSION_MIN, 0.0), (7, model.n)).copy()
    best, best_score, record = None, None, {"iterations": 0, "valid": [], "lever_change": []}
    for it in range(iterations):  # fixed-point iterations on the levers (small fixed count)
        model = RobustGraspModel(contacts, com, levers=levers[0])
        res = model.solve_ff(mass, friction_factor, levers) if kind == "ff" else model.max_load(mass, friction_factor, levers)
        record["iterations"] = it + 1
        if not res.feasible:
            record["valid"].append(False)
            break
        new = model.case_levers(model.case_normals(res, mass))
        valid = bool((levers <= new + 1e-7).all())
        record["valid"].append(valid)
        if valid:
            score = -float(np.sum((res.tau_ff / model.effort) ** 2)) if kind == "ff" else res.alpha
            if best is None or score > best_score:
                best, best_score = res, score
                best.levers = levers.copy()
        change = float(np.abs(new - levers).max())
        record["lever_change"].append(change)
        if change < tol:
            break
        levers = new
    return (best if best is not None else Result("infeasible", False)), record
