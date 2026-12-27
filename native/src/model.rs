//! Load-sharing model of one grasp: contact frames, joint and wrench maps, the response of the contact forces to a load
//! on the object, the pad torsion levers, and the fixed-point iteration on them. `robust_qp.py` describes the physics.

use crate::linalg::{Dense, V4, dot4, eigen6};
use crate::solver::{Cone, JOINTS, Program, Settings, Status, solve};

/// The load cases: 0 the squeeze alone, then the weight along +x, -x, +y, -y, +z, -z of the object frame.
pub const CASES: usize = 7;
/// Length that makes moments comparable to forces in the balance equations [m].
const LEVER_ARM: f64 = 0.05;

#[derive(Clone)]
pub struct Physics {
    pub kp: [f64; JOINTS],
    pub effort: [f64; JOINTS],
    pub torsion_gain: Vec<f64>,
    pub torsion_exponent: f64,
    pub torsion_min: f64,
    pub torsion_max: f64,
    pub pad_ke: f64,
    pub gravity: f64,
    pub alpha_cap: f64,
}

pub struct Contact {
    pub point: [f64; 3],
    pub normal: [f64; 3],
    pub mu: f64,
    /// finger of the pad torsion, None: no torsion
    pub finger: Option<usize>,
    pub pad_hull: bool,
    pub jac_p: [[f64; JOINTS]; 3],
    pub jac_r: [[f64; JOINTS]; 3],
    pub stiffness: f64,
}

/// A contact with its rows: normal, tangent 1, tangent 2, torsion.
struct Rows {
    mu: f64,
    finger: Option<usize>,
    pad_hull: bool,
    stiffness: f64,
    jac: [[f64; JOINTS]; 4],
    wrench: [[f64; 6]; 4],
    joints: Vec<usize>,
}

pub struct Model {
    pub physics: Physics,
    contacts: Vec<Rows>,
}

/// Contact forces per unit force on the object along x, y, z, and the load directions the contacts can balance.
pub struct Response {
    rows: Vec<[[f64; 3]; 4]>,
    pub balanced: [bool; 6],
}

pub type Levers = [Vec<f64>; CASES];

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    LeastSqueeze,
    LargestLoad,
}

#[derive(Clone)]
pub struct Squeeze {
    pub status: Status,
    /// forces and torsion moments per contact [N], [N m]
    pub f0: Vec<V4>,
    pub alpha: f64,
    pub iterations: usize,
}

pub struct Iterated {
    /// the best valid solution and the levers it was solved with
    pub best: Option<(Squeeze, Levers)>,
    pub iterations: usize,
    pub valid: Vec<bool>,
    pub change: Vec<f64>,
}

fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    [a[0] / n, a[1] / n, a[2] / n]
}

impl Model {
    pub fn new(contacts: &[Contact], com: &[f64; 3], physics: Physics) -> Self {
        let rows = contacts
            .iter()
            .map(|c| {
                let n = unit(c.normal);
                let t1 = unit(cross(&n, &if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] }));
                let axes = [n, t1, cross(&n, &t1)];
                let arm = [c.point[0] - com[0], c.point[1] - com[1], c.point[2] - com[2]];
                let mut jac = [[0.0; JOINTS]; 4];
                let mut wrench = [[0.0; 6]; 4];
                for (k, a) in axes.iter().enumerate() {
                    for j in 0..JOINTS {
                        jac[k][j] = a[0] * c.jac_p[0][j] + a[1] * c.jac_p[1][j] + a[2] * c.jac_p[2][j];
                    }
                    wrench[k][..3].copy_from_slice(a);
                    wrench[k][3..].copy_from_slice(&cross(&arm, a));
                }
                if c.finger.is_some() {
                    for j in 0..JOINTS {
                        jac[3][j] = n[0] * c.jac_r[0][j] + n[1] * c.jac_r[1][j] + n[2] * c.jac_r[2][j];
                    }
                    wrench[3][3..].copy_from_slice(&n);
                }
                let joints = (0..JOINTS).filter(|&j| jac.iter().any(|r| r[j] != 0.0)).collect();
                let (mu, finger, pad_hull) = (c.mu, c.finger, c.pad_hull);
                Rows { mu, finger, pad_hull, stiffness: c.stiffness, jac, wrench, joints }
            })
            .collect();
        Self { physics, contacts: rows }
    }

    pub fn len(&self) -> usize {
        self.contacts.len()
    }

    pub fn has_torsion(&self, i: usize) -> bool {
        self.contacts[i].finger.is_some()
    }

    pub fn smallest_levers(&self) -> Vec<f64> {
        self.contacts.iter().map(|c| if c.finger.is_some() { self.physics.torsion_min } else { 0.0 }).collect()
    }

    /// df / dw = -K G' (G K G')^+ with K = (J kp^-1 J' + diag(contact compliance))^-1, the torsional compliance at
    /// `levers`. K G' comes from the joint-size system (the matrix inversion lemma), not from the contact-size one.
    pub fn response(&self, levers: &[f64]) -> Response {
        let n = self.len();
        let stiffness = |i: usize, k: usize| {
            let c = &self.contacts[i];
            match (k, c.finger) {
                (0..3, _) => c.stiffness,
                (_, Some(_)) => c.stiffness * levers[i].max(1e-9).powi(2),
                _ => 0.0,
            }
        };
        let mut core = Dense::<JOINTS>::new(JOINTS);
        let mut jkg = [[0.0; JOINTS]; 6]; // J' k G'
        for j in 0..JOINTS {
            core.a[j][j] = self.physics.kp[j];
        }
        for (i, c) in self.contacts.iter().enumerate() {
            for k in 0..4 {
                let s = stiffness(i, k);
                for (a, &ja) in c.joints.iter().enumerate() {
                    let v = s * c.jac[k][ja];
                    for &jb in &c.joints[..=a] {
                        core.a[ja][jb] += v * c.jac[k][jb];
                    }
                    for w in 0..6 {
                        jkg[w][ja] += v * c.wrench[k][w];
                    }
                }
            }
        }
        core.factor();
        for w in jkg.iter_mut() {
            core.solve(w);
        }
        // K G' (rows x 6) and M = G K G'
        let mut kg = vec![[[0.0; 6]; 4]; n];
        let mut m = [[0.0; 6]; 6];
        for (i, c) in self.contacts.iter().enumerate() {
            for k in 0..4 {
                let s = stiffness(i, k);
                for w in 0..6 {
                    let mut v = c.wrench[k][w];
                    for &j in &c.joints {
                        v -= c.jac[k][j] * jkg[w][j];
                    }
                    kg[i][k][w] = s * v;
                    for w2 in 0..6 {
                        m[w2][w] += c.wrench[k][w2] * kg[i][k][w];
                    }
                }
            }
        }
        for a in 0..6 {
            for b in 0..a {
                let v = 0.5 * (m[a][b] + m[b][a]);
                m[a][b] = v;
                m[b][a] = v;
            }
        }
        // the first three columns of the pseudo-inverse of M
        let (w, v) = eigen6(&m);
        let cut = 1e-12 * w.iter().fold(0.0f64, |a, b| a.max(b.abs()));
        let mut inv = [[0.0; 3]; 6];
        for e in 0..6 {
            if w[e].abs() > cut {
                for a in 0..6 {
                    for b in 0..3 {
                        inv[a][b] += v[a][e] * v[b][e] / w[e];
                    }
                }
            }
        }
        let mut rows = vec![[[0.0; 3]; 4]; n];
        let mut total = [[0.0; 3]; 6];
        for (i, c) in self.contacts.iter().enumerate() {
            for k in 0..4 {
                for b in 0..3 {
                    let r: f64 = -(0..6).map(|a| kg[i][k][a] * inv[a][b]).sum::<f64>();
                    rows[i][k][b] = r;
                    for a in 0..6 {
                        total[a][b] += c.wrench[k][a] * r;
                    }
                }
            }
        }
        let mut balanced = [false; 6];
        for b in 0..3 {
            let r: f64 = (0..6).map(|a| (total[a][b] + if a == b { 1.0 } else { 0.0 }).powi(2)).sum();
            balanced[2 * b] = r.sqrt() < 2e-6;
            balanced[2 * b + 1] = balanced[2 * b];
        }
        Response { rows, balanced }
    }

    /// The least squeeze that holds `mass` in all load cases, or the largest load factor and its squeeze.
    pub fn program(
        &self,
        response: &Response,
        kind: Kind,
        mass: f64,
        friction: f64,
        levers: &Levers,
        eps: f64,
        set: &Settings,
    ) -> Squeeze {
        let n = self.len();
        let load = kind == Kind::LargestLoad;
        let r_min = self.physics.torsion_min;
        let weight = mass * self.physics.gravity;
        // the unknowns in cone units: force = unit x value
        let unit = |mu: f64| [1.0, mu, mu, mu * r_min];
        let units: Vec<V4> = self.contacts.iter().map(|c| unit(c.mu * friction)).collect();
        let mut torque = [[0.0; JOINTS]; 3];
        let mut loaded = [false; JOINTS];
        for (c, r) in self.contacts.iter().zip(&response.rows) {
            for &j in &c.joints {
                loaded[j] = true;
                for a in 0..3 {
                    for k in 0..4 {
                        torque[a][j] += c.jac[k][j] * r[k][a] * weight;
                    }
                }
            }
        }
        let mut index = [usize::MAX; JOINTS];
        let mut t = Vec::with_capacity(JOINTS);
        for j in (0..JOINTS).filter(|&j| loaded[j]) {
            index[j] = t.len();
            t.push((0..3).fold(0.0f64, |v, a| v.max(torque[a][j].abs())) / self.physics.effort[j]);
        }
        let mut p = Program {
            cone_start: Vec::with_capacity(n + 1),
            cones: Vec::with_capacity(CASES * n),
            col_start: Vec::with_capacity(n + 1),
            cols: Vec::with_capacity(8 * n),
            eq: vec![[[0.0; 4]; 6]; n],
            n_eq: 0,
            quad: Vec::with_capacity(n),
            joint_quad: if load { 0.0 } else { 2.0 },
            t,
            load,
            cap: self.physics.alpha_cap,
        };
        for (i, c) in self.contacts.iter().enumerate() {
            let u = &units[i];
            p.cone_start.push(p.cones.len());
            p.col_start.push(p.cols.len());
            let torsion = c.finger.is_some();
            for case in 1..CASES {
                let sign = if case % 2 == 1 { weight } else { -weight };
                let r = &response.rows[i];
                let axis = (case - 1) / 2;
                let scale = if torsion { r_min / levers[case][i] } else { 0.0 };
                let last = if torsion { scale * sign * r[3][axis] / u[3] } else { 0.0 };
                let d = [sign * r[0][axis], sign * r[1][axis] / u[1], sign * r[2][axis] / u[2], last];
                p.cones.push(Cone { torsion: scale, d });
            }
            // The squeeze is the mean of the forces under two opposite loads: it is inside its cone whenever its lever
            // is not smaller than the larger lever of one such pair.
            if torsion && !(0..3).any(|a| levers[2 * a + 1][i].max(levers[2 * a + 2][i]) <= levers[0][i]) {
                p.cones.push(Cone { torsion: r_min / levers[0][i], d: [0.0; 4] });
            }
            for &j in &c.joints {
                let e = 1.0 / self.physics.effort[j];
                p.cols.push((index[j], std::array::from_fn(|k| c.jac[k][j] * u[k] * e)));
            }
            let last = if torsion { 2.0 * eps * u[3] * u[3] } else { 1.0 }; // no torsion: the unknown stays 0
            p.quad.push([2.0 * eps, 2.0 * eps * u[1] * u[1], 2.0 * eps * u[2] * u[2], last]);
        }
        p.cone_start.push(p.cones.len());
        p.col_start.push(p.cols.len());
        self.balance_rows(&units, &mut p);
        let sol = solve(&p, set);
        let f0 = sol.x.iter().zip(&units).map(|(x, u)| std::array::from_fn(|k| x[k] * u[k])).collect();
        // a hand that can hold nothing: the solver returns a load factor of the size of its tolerance, of either sign
        let alpha = if load && sol.alpha < 1e-6 { 0.0 } else { sol.alpha };
        Squeeze { status: sol.status, f0, alpha, iterations: sol.iterations }
    }

    /// The balance equations G f = 0 with orthonormal rows; a wrench direction that no contact can load has no row.
    fn balance_rows(&self, units: &[V4], p: &mut Program) {
        let n = self.len();
        let mut g = vec![[[0.0; 4]; 6]; n];
        let mut gram = [[0.0; 6]; 6];
        for (i, c) in self.contacts.iter().enumerate() {
            for w in 0..6 {
                let s = if w < 3 { 1.0 } else { 1.0 / LEVER_ARM };
                g[i][w] = std::array::from_fn(|k| s * c.wrench[k][w] * units[i][k]);
            }
            for a in 0..6 {
                for b in 0..6 {
                    gram[a][b] += dot4(&g[i][a], &g[i][b]);
                }
            }
        }
        let (w, v) = eigen6(&gram);
        let cut = 1e-13 * w.iter().fold(0.0f64, |a, &b| a.max(b));
        for e in (0..6).filter(|&e| w[e] > cut) {
            let s = 1.0 / w[e].sqrt();
            for i in 0..n {
                for a in 0..6 {
                    crate::linalg::axpy4(&mut p.eq[i][p.n_eq], s * v[a][e], &g[i][a]);
                }
            }
            p.n_eq += 1;
        }
    }

    /// Torsion levers of every load case at the normal forces of a solution: a finger's pad patch carries the sum of
    /// the normal forces on its pad hull.
    pub fn case_levers(&self, response: &Response, s: &Squeeze, mass: f64) -> Levers {
        let ph = &self.physics;
        let weight = s.alpha * mass * ph.gravity;
        std::array::from_fn(|case| {
            let mut patch = vec![0.0; ph.torsion_gain.len()];
            for (i, c) in self.contacts.iter().enumerate() {
                if let (Some(f), true) = (c.finger, c.pad_hull) {
                    let sign = if case % 2 == 1 { weight } else { -weight };
                    let df = if case == 0 { 0.0 } else { sign * response.rows[i][0][(case - 1) / 2] };
                    patch[f] += (s.f0[i][0] + df).max(0.0);
                }
            }
            let lever = |f: usize| {
                let lever = ph.torsion_gain[f] * (patch[f] / ph.pad_ke).powf(ph.torsion_exponent);
                lever.clamp(ph.torsion_min, ph.torsion_max)
            };
            self.contacts.iter().map(|c| c.finger.map_or(0.0, lever)).collect()
        })
    }

    pub fn joint_torque(&self, f0: &[V4]) -> [f64; JOINTS] {
        let mut tau = [0.0; JOINTS];
        for (c, f) in self.contacts.iter().zip(f0) {
            for &j in &c.joints {
                tau[j] += (0..4).map(|k| c.jac[k][j] * f[k]).sum::<f64>();
            }
        }
        tau
    }

    /// Solve, set the levers to those of the solution's forces, repeat. A solution counts when the levers it was solved
    /// with do not exceed those of its own forces; the best one is kept.
    pub fn iterate(
        &self,
        kind: Kind,
        mass: f64,
        friction: f64,
        iterations: usize,
        tol: f64,
        set: &Settings,
    ) -> Iterated {
        let smallest = self.smallest_levers();
        let mut levers: Levers = std::array::from_fn(|_| smallest.clone());
        let mut out = Iterated { best: None, iterations: 0, valid: Vec::new(), change: Vec::new() };
        let mut best_score = f64::NEG_INFINITY;
        for it in 0..iterations {
            let response = self.response(&levers[0]);
            out.iterations = it + 1;
            let ok = response.balanced.iter().all(|b| *b);
            let s = ok.then(|| self.program(&response, kind, mass, friction, &levers, 1e-6, set));
            let Some(s) = s.filter(|s| s.status.solved()) else {
                out.valid.push(false);
                break;
            };
            let new = self.case_levers(&response, &s, mass);
            let pairs = || levers.iter().flatten().zip(new.iter().flatten());
            let valid = pairs().all(|(old, new)| *old <= new + 1e-7);
            let change = pairs().fold(0.0f64, |v, (a, b)| v.max((a - b).abs()));
            out.valid.push(valid);
            if valid {
                let score = match kind {
                    Kind::LargestLoad => s.alpha,
                    Kind::LeastSqueeze => {
                        let tau = self.joint_torque(&s.f0);
                        -(0..JOINTS).map(|j| (tau[j] / self.physics.effort[j]).powi(2)).sum::<f64>()
                    }
                };
                if out.best.is_none() || score > best_score {
                    best_score = score;
                    out.best = Some((s, levers.clone()));
                }
            }
            out.change.push(change);
            if change < tol {
                break;
            }
            levers = new;
        }
        out
    }
}
