//! Interior-point solver for the contact-force programs of one grasp.
//!
//! Unknowns: a squeeze x (four rows per contact, scaled so that every friction cone is |x[1..4]| <= x[0]) and, for the
//! largest-load program, the load factor alpha.
//!
//! ```text
//! minimise    1/2 x'Px + 1/2 joint_quad |Jx|^2  [- alpha]
//! subject to  Gx = 0                                            the squeeze is an internal force
//!             S_k x_i + d_k theta  in the second-order cone     contact i under load case k
//!             |J_j x| + t_j theta <= 1                          joint torques over their bounds, all load cases
//!             [alpha <= cap]
//! ```
//!
//! theta is alpha, or 1 in the least-squeeze program. The method is the one of Clarabel (homogeneous embedding,
//! Nesterov-Todd scaling, predictor and corrector; Goulart and Chen 2024) with the same stopping rules. The difference
//! is the linear system: a load case touches one contact at a time, so each step eliminates the 4 x 4 blocks of the
//! contacts first and factors one dense matrix whose size is the number of loaded joints plus six.

use crate::linalg::{Dense, M4, V4, axpy4, backward4, chol4, dot4, forward4};

pub const JOINTS: usize = 22;
const CORE: usize = JOINTS + 6;

/// One friction cone: S x_i + d theta, S = diag(1, 1, 1, torsion).
#[derive(Clone, Copy)]
pub struct Cone {
    pub torsion: f64,
    pub d: V4,
}

pub struct Program {
    /// (cone range, joint column range) of every contact
    pub cone_start: Vec<usize>,
    pub cones: Vec<Cone>,
    pub col_start: Vec<usize>,
    /// loaded joint (index into `t`) and its four entries of J
    pub cols: Vec<(usize, V4)>,
    pub eq: Vec<[V4; 6]>,
    pub n_eq: usize,
    pub quad: Vec<V4>,
    pub joint_quad: f64,
    /// largest load torque of each loaded joint over its bound
    pub t: Vec<f64>,
    /// true: maximise alpha; false: theta = 1
    pub load: bool,
    pub cap: f64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Status {
    Solved,
    AlmostSolved,
    PrimalInfeasible,
    MaxIterations,
    NumericalError,
}

impl Status {
    pub fn solved(self) -> bool {
        matches!(self, Status::Solved | Status::AlmostSolved)
    }

    pub fn name(self) -> &'static str {
        match self {
            Status::Solved => "Solved",
            Status::AlmostSolved => "AlmostSolved",
            Status::PrimalInfeasible => "PrimalInfeasible",
            Status::MaxIterations => "MaxIterations",
            Status::NumericalError => "NumericalError",
        }
    }
}

pub struct Settings {
    /// where to stop
    pub tol_gap: f64,
    pub tol_feas: f64,
    /// gap and residual of a solution: it counts if the steps break down afterwards
    pub tol_solved: f64,
    pub tol_infeas: f64,
    pub max_iter: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self { tol_gap: 1e-10, tol_feas: 1e-9, tol_solved: 1e-8, tol_infeas: 1e-8, max_iter: 100 }
    }
}

pub struct Solution {
    pub status: Status,
    pub x: Vec<V4>,
    pub alpha: f64,
    pub iterations: usize,
}

/// A vector of the KKT system: unknowns (x, alpha, g) and one entry per inequality.
#[derive(Clone, Default)]
struct Vars {
    x: Vec<V4>,
    alpha: f64,
    g: [f64; 6],
    cone: Vec<V4>,
    plus: Vec<f64>,
    minus: Vec<f64>,
    cap: f64,
}

impl Vars {
    fn zeros(p: &Program) -> Self {
        Self {
            x: vec![[0.0; 4]; p.quad.len()],
            alpha: 0.0,
            g: [0.0; 6],
            cone: vec![[0.0; 4]; p.cones.len()],
            plus: vec![0.0; p.t.len()],
            minus: vec![0.0; p.t.len()],
            cap: 0.0,
        }
    }

    /// self += c other
    fn axpy(&mut self, c: f64, o: &Vars) {
        for (a, b) in self.x.iter_mut().zip(&o.x) {
            axpy4(a, c, b);
        }
        self.alpha += c * o.alpha;
        for k in 0..6 {
            self.g[k] += c * o.g[k];
        }
        self.axpy_ineq(c, o);
    }

    fn axpy_ineq(&mut self, c: f64, o: &Vars) {
        for (a, b) in self.cone.iter_mut().zip(&o.cone) {
            axpy4(a, c, b);
        }
        for (a, b) in self.plus.iter_mut().zip(&o.plus) {
            *a += c * b;
        }
        for (a, b) in self.minus.iter_mut().zip(&o.minus) {
            *a += c * b;
        }
        self.cap += c * o.cap;
    }

    fn dot_ineq(&self, o: &Vars) -> f64 {
        let mut v = self.cap * o.cap;
        for (a, b) in self.cone.iter().zip(&o.cone) {
            v += dot4(a, b);
        }
        for (a, b) in self.plus.iter().zip(&o.plus) {
            v += a * b;
        }
        for (a, b) in self.minus.iter().zip(&o.minus) {
            v += a * b;
        }
        v
    }

    fn max_ineq(&self) -> f64 {
        let mut v = self.cap.abs();
        for a in &self.cone {
            for e in a {
                v = v.max(e.abs());
            }
        }
        for a in self.plus.iter().chain(&self.minus) {
            v = v.max(a.abs());
        }
        v
    }

    fn max_free(&self) -> f64 {
        let mut v = self.alpha.abs();
        for a in &self.x {
            for e in a {
                v = v.max(e.abs());
            }
        }
        v
    }

    fn max_eq(&self) -> f64 {
        self.g.iter().fold(0.0, |v, e| v.max(e.abs()))
    }
}

impl Program {
    fn contacts(&self) -> usize {
        self.quad.len()
    }

    /// J x
    fn joint_load(&self, x: &[V4], u: &mut [f64]) {
        u.fill(0.0);
        for (i, xi) in x.iter().enumerate() {
            for (j, v) in &self.cols[self.col_start[i]..self.col_start[i + 1]] {
                u[*j] += dot4(v, xi);
            }
        }
    }

    /// out.ineq = A (x, alpha); returns J x in `u`
    fn mul_a(&self, v: &Vars, u: &mut [f64], out: &mut Vars) {
        self.joint_load(&v.x, u);
        let alpha = if self.load { v.alpha } else { 0.0 };
        for i in 0..self.contacts() {
            let x = &v.x[i];
            for k in self.cone_start[i]..self.cone_start[i + 1] {
                let c = &self.cones[k];
                out.cone[k] = [
                    -x[0] - c.d[0] * alpha,
                    -x[1] - c.d[1] * alpha,
                    -x[2] - c.d[2] * alpha,
                    -c.torsion * x[3] - c.d[3] * alpha,
                ];
            }
        }
        for j in 0..self.t.len() {
            out.plus[j] = u[j] + self.t[j] * alpha;
            out.minus[j] = -u[j] + self.t[j] * alpha;
        }
        out.cap = alpha;
    }

    /// out.free = P x + A' z + G' g and out.g = G x; `u` = J x
    fn mul_free(&self, v: &Vars, z: &Vars, u: &[f64], out: &mut Vars) {
        out.g = [0.0; 6];
        let mut alpha = 0.0;
        for i in 0..self.contacts() {
            let x = &v.x[i];
            let mut r = [0.0; 4];
            for k in 0..4 {
                r[k] = self.quad[i][k] * x[k];
            }
            for k in self.cone_start[i]..self.cone_start[i + 1] {
                let (c, zk) = (&self.cones[k], &z.cone[k]);
                r[0] -= zk[0];
                r[1] -= zk[1];
                r[2] -= zk[2];
                r[3] -= c.torsion * zk[3];
                alpha -= dot4(&c.d, zk);
            }
            for (j, e) in &self.cols[self.col_start[i]..self.col_start[i + 1]] {
                axpy4(&mut r, z.plus[*j] - z.minus[*j] + self.joint_quad * u[*j], e);
            }
            for m in 0..self.n_eq {
                axpy4(&mut r, v.g[m], &self.eq[i][m]);
                out.g[m] += dot4(&self.eq[i][m], x);
            }
            out.x[i] = r;
        }
        out.alpha = 0.0;
        if self.load {
            for j in 0..self.t.len() {
                alpha += self.t[j] * (z.plus[j] + z.minus[j]);
            }
            out.alpha = alpha + z.cap;
        }
    }

    /// b' z
    fn dot_b(&self, z: &Vars) -> f64 {
        let mut v = 0.0;
        for j in 0..self.t.len() {
            v += (z.plus[j] + z.minus[j]) * if self.load { 1.0 } else { 1.0 - self.t[j] };
        }
        if self.load {
            return v + self.cap * z.cap;
        }
        for (c, zk) in self.cones.iter().zip(&z.cone) {
            v += dot4(&c.d, zk);
        }
        v
    }

    /// out.ineq += c b
    fn add_b(&self, c: f64, out: &mut Vars) {
        for j in 0..self.t.len() {
            let b = if self.load { c } else { c * (1.0 - self.t[j]) };
            out.plus[j] += b;
            out.minus[j] += b;
        }
        if self.load {
            out.cap += c * self.cap;
        } else {
            for (o, k) in out.cone.iter_mut().zip(&self.cones) {
                axpy4(o, c, &k.d);
            }
        }
    }

    /// x' P y
    fn quad_form(&self, x: &[V4], ux: &[f64], y: &[V4], uy: &[f64]) -> f64 {
        let mut v = 0.0;
        for i in 0..self.contacts() {
            for k in 0..4 {
                v += self.quad[i][k] * x[i][k] * y[i][k];
            }
        }
        for j in 0..self.t.len() {
            v += self.joint_quad * ux[j] * uy[j];
        }
        v
    }
}

/// Nesterov-Todd scaling of one cone: W = eta [w0 w'; w I + w w' / (1 + w0)].
#[derive(Clone, Copy, Default)]
struct Scaling {
    w: V4,
    eta: f64,
    lambda: V4,
}

#[inline(always)]
fn soc_det(s: &V4) -> f64 {
    let n = (s[1] * s[1] + s[2] * s[2] + s[3] * s[3]).sqrt();
    (s[0] - n) * (s[0] + n)
}

impl Scaling {
    #[inline(always)]
    fn new(s: &V4, z: &V4) -> Self {
        let (ds, dz) = (soc_det(s).max(1e-300).sqrt(), soc_det(z).max(1e-300).sqrt());
        let (a, b) = (1.0 / ds, 1.0 / dz);
        let gamma = (0.5 * (1.0 + a * b * dot4(s, z))).sqrt();
        let h = 0.5 / gamma;
        let mut w = [0.0, h * (a * s[1] - b * z[1]), h * (a * s[2] - b * z[2]), h * (a * s[3] - b * z[3])];
        w[0] = (1.0 + w[1] * w[1] + w[2] * w[2] + w[3] * w[3]).sqrt();
        let mut out = Self { w, eta: (ds / dz).sqrt(), lambda: [0.0; 4] };
        out.lambda = out.mul(z);
        out
    }

    /// W v
    #[inline(always)]
    fn mul(&self, v: &V4) -> V4 {
        let w = &self.w;
        let t = w[1] * v[1] + w[2] * v[2] + w[3] * v[3];
        let c = v[0] + t / (1.0 + w[0]);
        [
            self.eta * (w[0] * v[0] + t),
            self.eta * (v[1] + c * w[1]),
            self.eta * (v[2] + c * w[2]),
            self.eta * (v[3] + c * w[3]),
        ]
    }

    /// W^-1 v
    #[inline(always)]
    fn div(&self, v: &V4) -> V4 {
        let (w, e) = (&self.w, 1.0 / self.eta);
        let t = w[1] * v[1] + w[2] * v[2] + w[3] * v[3];
        let c = t / (1.0 + w[0]) - v[0];
        [e * (w[0] * v[0] - t), e * (v[1] + c * w[1]), e * (v[2] + c * w[2]), e * (v[3] + c * w[3])]
    }

    /// W^2 v
    #[inline(always)]
    fn mul2(&self, v: &V4) -> V4 {
        let e = self.eta * self.eta;
        let t = 2.0 * dot4(&self.w, v);
        [
            e * (t * self.w[0] - v[0]),
            e * (t * self.w[1] + v[1]),
            e * (t * self.w[2] + v[2]),
            e * (t * self.w[3] + v[3]),
        ]
    }

    /// W^-2 v
    #[inline(always)]
    fn div2(&self, v: &V4) -> V4 {
        let w = &self.w;
        let e = 1.0 / (self.eta * self.eta);
        let t = 2.0 * (w[0] * v[0] - w[1] * v[1] - w[2] * v[2] - w[3] * v[3]);
        [e * (t * w[0] - v[0]), e * (v[1] - t * w[1]), e * (v[2] - t * w[2]), e * (v[3] - t * w[3])]
    }

    /// W (lambda \ d): `d` in the scaled space
    #[inline(always)]
    fn mul_lambda_inverse(&self, d: &V4) -> V4 {
        let l = &self.lambda;
        let rho = soc_det(l).max(1e-300);
        let u0 = (l[0] * d[0] - l[1] * d[1] - l[2] * d[2] - l[3] * d[3]) / rho;
        let i = 1.0 / l[0];
        self.mul(&[u0, (d[1] - u0 * l[1]) * i, (d[2] - u0 * l[2]) * i, (d[3] - u0 * l[3]) * i])
    }
}

/// Largest step a <= `limit` with s + a d in the cone.
#[inline(always)]
fn soc_step(s: &V4, d: &V4, limit: f64) -> f64 {
    let a = d[0] * d[0] - d[1] * d[1] - d[2] * d[2] - d[3] * d[3];
    let b = s[0] * d[0] - s[1] * d[1] - s[2] * d[2] - s[3] * d[3];
    let c = soc_det(s).max(0.0);
    let disc = b * b - a * c;
    if (a > 0.0 && b > 0.0) || disc < 0.0 {
        return limit;
    }
    if a == 0.0 && b >= 0.0 {
        return limit;
    }
    let t = if b >= 0.0 { -b - disc.sqrt() } else { -b + disc.sqrt() };
    let mut best = limit;
    for r in [c / t, if a != 0.0 { t / a } else { f64::INFINITY }] {
        if r >= 0.0 && r < best {
            best = r;
        }
    }
    best
}

#[inline(always)]
fn ratio_step(s: f64, d: f64, limit: f64) -> f64 {
    if d < 0.0 { limit.min(-s / d) } else { limit }
}

fn max_step(s: &Vars, ds: &Vars, load: bool, mut a: f64) -> f64 {
    for (v, d) in s.cone.iter().zip(&ds.cone) {
        a = soc_step(v, d, a);
    }
    for j in 0..s.plus.len() {
        a = ratio_step(s.plus[j], ds.plus[j], a);
        a = ratio_step(s.minus[j], ds.minus[j], a);
    }
    if load { ratio_step(s.cap, ds.cap, a) } else { a }
}

/// The factored KKT matrix of one iteration (see `factor` for the elimination order).
struct Kkt {
    scale: Vec<Scaling>,
    wp: Vec<f64>,
    wm: Vec<f64>,
    wcap: f64,
    block: Vec<M4>,
    a: Vec<V4>,
    ya: Vec<V4>,
    ycol: Vec<V4>,
    yeq: Vec<[V4; 6]>,
    core: Dense<CORE>,
    h: [f64; CORE],
    nh: [f64; CORE],
    pivot: f64,
    rx: Vec<V4>,
    e: Vec<f64>,
    u: Vec<f64>,
}

impl Kkt {
    fn new(p: &Program) -> Self {
        let (n, m) = (p.contacts(), p.t.len());
        Self {
            scale: vec![Scaling::default(); p.cones.len()],
            wp: vec![0.0; m],
            wm: vec![0.0; m],
            wcap: 0.0,
            block: vec![[[0.0; 4]; 4]; n],
            a: vec![[0.0; 4]; n],
            ya: vec![[0.0; 4]; n],
            ycol: vec![[0.0; 4]; p.cols.len()],
            yeq: vec![[[0.0; 4]; 6]; n],
            core: Dense::new(m + p.n_eq),
            h: [0.0; CORE],
            nh: [0.0; CORE],
            pivot: 0.0,
            rx: vec![[0.0; 4]; n],
            e: vec![0.0; m],
            u: vec![0.0; m],
        }
    }

    /// With y = the multiplier of J x (bounds and quadratic term together) and g the one of G x, the system is
    ///   D x + a alpha + J'y + G'g = ..,  J x + (c / d) alpha - y / d = ..,  G x = ..,
    ///   a'x + (c / d)'y + eta alpha = ..
    /// D is block diagonal. Eliminate x, then (y, g) through the dense core, then alpha.
    fn factor(&mut self, p: &Program, s: &Vars, z: &Vars) -> bool {
        let m = p.t.len();
        self.core.clear();
        self.h = [0.0; CORE];
        let mut eta = 0.0;
        for j in 0..m {
            let (wp, wm) = (z.plus[j] / s.plus[j], z.minus[j] / s.minus[j]);
            self.wp[j] = wp;
            self.wm[j] = wm;
            let d = wp + wm + p.joint_quad;
            self.core.a[j][j] = 1.0 / d;
            if p.load {
                self.h[j] = -(wp - wm) * p.t[j] / d;
                eta += 4.0 * p.t[j] * p.t[j] * wp * wm / d;
            }
        }
        if p.load {
            self.wcap = z.cap / s.cap;
            eta += self.wcap;
        }
        for i in 0..p.contacts() {
            let mut b = [[0.0; 4]; 4];
            let mut a = [0.0; 4];
            for k in p.cone_start[i]..p.cone_start[i + 1] {
                let w = Scaling::new(&s.cone[k], &z.cone[k]);
                self.scale[k] = w;
                let c = &p.cones[k];
                // S W^-2 S = (2 v v' - diag(1, -1, -1, -1)) / eta^2, v = S (w0, -w)
                let e = 1.0 / (w.eta * w.eta);
                let v = [w.w[0], -w.w[1], -w.w[2], -c.torsion * w.w[3]];
                for r in 0..4 {
                    axpy4(&mut b[r], 2.0 * e * v[r], &v);
                }
                b[0][0] -= e;
                b[1][1] += e;
                b[2][2] += e;
                b[3][3] += e * c.torsion * c.torsion;
                if p.load {
                    let q = w.div2(&c.d);
                    a[0] += q[0];
                    a[1] += q[1];
                    a[2] += q[2];
                    a[3] += c.torsion * q[3];
                    eta += dot4(&q, &c.d);
                }
            }
            for k in 0..4 {
                b[k][k] += p.quad[i][k];
            }
            let l = chol4(&b);
            self.block[i] = l;
            self.a[i] = a;
            let ya = forward4(&l, &a);
            self.ya[i] = ya;
            eta -= dot4(&ya, &ya);
            let (c0, c1) = (p.col_start[i], p.col_start[i + 1]);
            for c in c0..c1 {
                self.ycol[c] = forward4(&l, &p.cols[c].1);
            }
            for q in 0..p.n_eq {
                self.yeq[i][q] = forward4(&l, &p.eq[i][q]);
            }
            for c in c0..c1 {
                let (j, y) = (p.cols[c].0, self.ycol[c]);
                for c2 in c0..=c {
                    self.core.a[j][p.cols[c2].0] += dot4(&y, &self.ycol[c2]); // columns are sorted by joint
                }
                self.h[j] += dot4(&y, &ya);
            }
            for q in 0..p.n_eq {
                let y = self.yeq[i][q];
                let row = &mut self.core.a[m + q];
                for c in c0..c1 {
                    row[p.cols[c].0] += dot4(&y, &self.ycol[c]);
                }
                for q2 in 0..=q {
                    row[m + q2] += dot4(&y, &self.yeq[i][q2]);
                }
                self.h[m + q] += dot4(&y, &ya);
            }
        }
        if !self.core.factor() {
            return false;
        }
        if p.load {
            self.nh = self.h;
            self.core.solve(&mut self.nh);
            self.pivot = eta;
            for k in 0..self.core.n {
                self.pivot += self.h[k] * self.nh[k];
            }
            return self.pivot > 0.0;
        }
        true
    }

    /// Solve [P A' G'; A -W^2 0; G 0 0] out = r.
    fn solve(&mut self, p: &Program, r: &Vars, out: &mut Vars) {
        let m = p.t.len();
        let mut f = [0.0; CORE];
        for j in 0..m {
            let d = self.wp[j] + self.wm[j] + p.joint_quad;
            self.e[j] = (self.wp[j] * r.plus[j] - self.wm[j] * r.minus[j]) / d;
            f[j] = -self.e[j];
        }
        for q in 0..p.n_eq {
            f[m + q] = -r.g[q];
        }
        let mut ra = 0.0;
        if p.load {
            ra = r.alpha + self.wcap * r.cap;
            for j in 0..m {
                let d = self.wp[j] + self.wm[j] + p.joint_quad;
                ra += 2.0 * p.t[j] * self.wp[j] * self.wm[j] * (r.plus[j] + r.minus[j]) / d;
            }
        }
        for i in 0..p.contacts() {
            let mut b = r.x[i];
            for k in p.cone_start[i]..p.cone_start[i + 1] {
                let c = &p.cones[k];
                let v = self.scale[k].div2(&r.cone[k]);
                b[0] -= v[0];
                b[1] -= v[1];
                b[2] -= v[2];
                b[3] -= c.torsion * v[3];
                ra -= dot4(&c.d, &v);
            }
            let y = forward4(&self.block[i], &b);
            self.rx[i] = y;
            ra -= dot4(&self.ya[i], &y);
            for c in p.col_start[i]..p.col_start[i + 1] {
                f[p.cols[c].0] += dot4(&self.ycol[c], &y);
            }
            for q in 0..p.n_eq {
                f[m + q] += dot4(&self.yeq[i][q], &y);
            }
        }
        self.core.solve(&mut f);
        let mut alpha = 0.0;
        if p.load {
            for k in 0..self.core.n {
                ra += self.h[k] * f[k];
            }
            alpha = ra / self.pivot;
            for k in 0..self.core.n {
                f[k] -= self.nh[k] * alpha;
            }
        }
        out.alpha = alpha;
        out.g = [0.0; 6];
        out.g[..p.n_eq].copy_from_slice(&f[m..m + p.n_eq]);
        for i in 0..p.contacts() {
            let mut y = self.rx[i];
            axpy4(&mut y, -alpha, &self.ya[i]);
            for c in p.col_start[i]..p.col_start[i + 1] {
                axpy4(&mut y, -f[p.cols[c].0], &self.ycol[c]);
            }
            for q in 0..p.n_eq {
                axpy4(&mut y, -f[m + q], &self.yeq[i][q]);
            }
            out.x[i] = backward4(&self.block[i], &y);
        }
        // the multipliers from the inequality rows
        p.joint_load(&out.x, &mut self.u);
        for i in 0..p.contacts() {
            let x = out.x[i];
            for k in p.cone_start[i]..p.cone_start[i + 1] {
                let (c, rk) = (&p.cones[k], &r.cone[k]);
                let v = [
                    -x[0] - c.d[0] * alpha - rk[0],
                    -x[1] - c.d[1] * alpha - rk[1],
                    -x[2] - c.d[2] * alpha - rk[2],
                    -c.torsion * x[3] - c.d[3] * alpha - rk[3],
                ];
                out.cone[k] = self.scale[k].div2(&v);
            }
        }
        for j in 0..m {
            let ta = p.t[j] * alpha;
            out.plus[j] = self.wp[j] * (self.u[j] + ta - r.plus[j]);
            out.minus[j] = self.wm[j] * (-self.u[j] + ta - r.minus[j]);
        }
        out.cap = if p.load { self.wcap * (alpha - r.cap) } else { 0.0 };
    }

    /// `solve` with one step of iterative refinement on the whole system.
    fn solve_refined(&mut self, p: &Program, r: &Vars, out: &mut Vars, res: &mut Vars, fix: &mut Vars) {
        self.solve(p, r, out);
        let mut u = std::mem::take(&mut self.u);
        p.mul_a(out, &mut u, res);
        p.mul_free(out, out, &u, fix);
        self.u = u;
        for i in 0..p.contacts() {
            for k in 0..4 {
                res.x[i][k] = r.x[i][k] - fix.x[i][k];
            }
        }
        res.alpha = r.alpha - fix.alpha;
        for q in 0..6 {
            res.g[q] = r.g[q] - fix.g[q];
        }
        for (k, w) in self.scale.iter().enumerate() {
            let v = w.mul2(&out.cone[k]);
            for q in 0..4 {
                res.cone[k][q] = r.cone[k][q] - res.cone[k][q] + v[q];
            }
        }
        for j in 0..p.t.len() {
            res.plus[j] = r.plus[j] - res.plus[j] + out.plus[j] / self.wp[j];
            res.minus[j] = r.minus[j] - res.minus[j] + out.minus[j] / self.wm[j];
        }
        res.cap = if p.load { r.cap - res.cap + out.cap / self.wcap } else { 0.0 };
        self.solve(p, res, fix);
        out.axpy(1.0, fix);
    }
}

pub fn solve(p: &Program, set: &Settings) -> Solution {
    let (n, m) = (p.contacts(), p.t.len());
    let q_alpha = if p.load { -1.0 } else { 0.0 };
    let mut v = Vars::zeros(p); // x, alpha, g and the multipliers z
    let mut s = Vars::zeros(p);
    for k in 0..p.cones.len() {
        s.cone[k][0] = 1.0;
        v.cone[k][0] = 1.0;
    }
    s.plus.fill(1.0);
    s.minus.fill(1.0);
    v.plus.fill(1.0);
    v.minus.fill(1.0);
    if p.load {
        s.cap = 1.0;
        v.cap = 1.0;
    }
    let (mut tau, mut kappa) = (1.0, 1.0);
    let degree = (p.cones.len() + 2 * m + p.load as usize + 1) as f64;
    let mut kkt = Kkt::new(p);
    let zero = Vars::zeros(p);
    let [mut res, mut rhs, mut d1, mut d2, mut dv, mut ds, mut t1, mut t2] = std::array::from_fn(|_| zero.clone());
    let mut cst = zero.clone(); // (-q, b)
    cst.alpha = -q_alpha;
    p.add_b(1.0, &mut cst);
    let norm_b = cst.max_ineq();
    let (mut u, mut u1, mut u2) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
    let mut status = Status::MaxIterations;
    let mut iterations = 0;
    let mut usable = None; // the last (x, alpha) within the tolerance of a solution, else of an almost solved program
    for it in 0..=set.max_iter {
        iterations = it;
        // residuals: res.free = Px + A'z + G'g + q tau, res.g = Gx, res.ineq = Ax + s - b tau
        p.mul_a(&v, &mut u, &mut res);
        let mut dual_ray = std::mem::take(&mut t1);
        p.mul_free(&v, &v, &u, &mut res);
        let xpx = p.quad_form(&v.x, &u, &v.x, &u);
        res.axpy_ineq(1.0, &s);
        p.add_b(-tau, &mut res);
        res.alpha += q_alpha * tau;
        let bz = p.dot_b(&v);
        let qx = q_alpha * v.alpha;
        let r_tau = kappa + qx + bz + xpx / tau;
        // stopping rules, in the units of the program
        let primal = (0.5 * xpx / tau + qx) / tau;
        let dual = (-0.5 * xpx / tau - bz) / tau;
        let gap = (primal - dual).abs();
        let gap_rel = gap / primal.abs().min(dual.abs()).max(1.0);
        let (nx, ns, nz) = (v.max_free() / tau, s.max_ineq() / tau, v.max_ineq().max(v.max_eq()) / tau);
        let feas_p = res.max_ineq().max(res.max_eq()) / tau / (norm_b + nx + ns).max(1.0);
        let feas_d = res.max_free() / tau / (q_alpha.abs() + nx + nz).max(1.0);
        let met = |g: f64, f: f64| (gap < g || gap_rel < g) && feas_p < f && feas_d < f;
        if met(set.tol_solved, set.tol_solved) {
            usable = Some((Status::Solved, over(&v.x, tau), v.alpha / tau));
        } else if met(5e-5, 1e-4) && !matches!(usable, Some((Status::Solved, ..))) {
            usable = Some((Status::AlmostSolved, over(&v.x, tau), v.alpha / tau));
        }
        if met(set.tol_gap, set.tol_feas) {
            status = Status::Solved;
        } else if bz < 0.0 {
            // A dual ray, A'z + G'g = 0 with b'z < 0, excludes every x. With a residual r it excludes the x with
            // |x|_1 < |b'z| / |r|: this is the test, whatever the size of z.
            zero_free(&mut dual_ray, &zero);
            let mut only_g = std::mem::take(&mut t2);
            only_g.x.iter_mut().for_each(|x| *x = [0.0; 4]);
            only_g.g = v.g;
            u1.fill(0.0);
            p.mul_free(&only_g, &v, &u1, &mut dual_ray);
            t2 = only_g;
            if dual_ray.max_free() < set.tol_infeas * bz.abs() {
                status = Status::PrimalInfeasible;
            }
        }
        t1 = dual_ray;
        if status != Status::MaxIterations || it == set.max_iter {
            break;
        }
        if !kkt.factor(p, &s, &v) {
            status = Status::NumericalError;
            break;
        }
        kkt.solve_refined(p, &cst, &mut d2, &mut t1, &mut t2);
        p.joint_load(&d2.x, &mut u2);
        // (q + 2 P xi)' d + b' dz, xi = x / tau
        let slope = |d: &Vars, ud: &[f64]| q_alpha * d.alpha + 2.0 / tau * p.quad_form(&v.x, &u, &d.x, ud) + p.dot_b(d);
        let denom = kappa / tau + xpx / (tau * tau) - slope(&d2, &u2);
        let mut sigma = 0.0;
        let mu = (s.dot_ineq(&v) + tau * kappa) / degree;
        let (mut dtau, mut dkappa) = (0.0, 0.0);
        let mut step = 0.0;
        for pass in 0..2 {
            // predictor (sigma = 0), corrector
            let keep = 1.0 - sigma;
            for i in 0..n {
                for k in 0..4 {
                    rhs.x[i][k] = -keep * res.x[i][k];
                }
            }
            rhs.alpha = -keep * res.alpha;
            for q in 0..6 {
                rhs.g[q] = -keep * res.g[q];
            }
            let d_kappa;
            if pass == 0 {
                for k in 0..s.cone.len() {
                    for q in 0..4 {
                        rhs.cone[k][q] = s.cone[k][q] - res.cone[k][q];
                    }
                }
                for j in 0..m {
                    rhs.plus[j] = s.plus[j] - res.plus[j];
                    rhs.minus[j] = s.minus[j] - res.minus[j];
                }
                rhs.cap = s.cap - res.cap;
                d_kappa = kappa * tau;
            } else {
                let sm = sigma * mu;
                for k in 0..s.cone.len() {
                    let w = &kkt.scale[k];
                    let (a, b, l) = (w.div(&ds.cone[k]), w.mul(&dv.cone[k]), &w.lambda);
                    let e = [
                        dot4(l, l) + dot4(&a, &b) - sm,
                        2.0 * l[0] * l[1] + a[0] * b[1] + b[0] * a[1],
                        2.0 * l[0] * l[2] + a[0] * b[2] + b[0] * a[2],
                        2.0 * l[0] * l[3] + a[0] * b[3] + b[0] * a[3],
                    ];
                    let c = w.mul_lambda_inverse(&e);
                    for q in 0..4 {
                        rhs.cone[k][q] = c[q] - keep * res.cone[k][q];
                    }
                }
                let one = |s: f64, z: f64, ds: f64, dz: f64| s + (ds * dz - sm) / z;
                for j in 0..m {
                    rhs.plus[j] = one(s.plus[j], v.plus[j], ds.plus[j], dv.plus[j]) - keep * res.plus[j];
                    rhs.minus[j] = one(s.minus[j], v.minus[j], ds.minus[j], dv.minus[j]) - keep * res.minus[j];
                }
                if p.load {
                    rhs.cap = one(s.cap, v.cap, ds.cap, dv.cap) - keep * res.cap;
                }
                d_kappa = kappa * tau + dkappa * dtau - sm;
            }
            if pass == 0 {
                kkt.solve_refined(p, &rhs, &mut d1, &mut t1, &mut t2);
            } else {
                kkt.solve_refined(p, &rhs, &mut d1, &mut t1, &mut t2);
            }
            p.joint_load(&d1.x, &mut u1);
            dtau = (keep * r_tau - d_kappa / tau + slope(&d1, &u1)) / denom;
            dkappa = -(d_kappa + kappa * dtau) / tau;
            dv.clone_from(&d1);
            dv.axpy(dtau, &d2);
            // ds = b dtau - A dx - (1 - sigma) res
            p.mul_a(&dv, &mut u1, &mut ds);
            negate_ineq(&mut ds);
            p.add_b(dtau, &mut ds);
            ds.axpy_ineq(-keep, &res);
            let mut a = ratio_step(kappa, dkappa, ratio_step(tau, dtau, 1.0 / 0.99));
            a = max_step(&s, &ds, p.load, a);
            a = max_step(&v, &dv, p.load, a);
            if pass == 0 {
                let a = a.min(1.0);
                sigma = (1.0 - a).powi(3);
            } else {
                step = 0.99 * a;
            }
        }
        if !(step > 1e-6) || !dtau.is_finite() {
            status = Status::NumericalError;
            break;
        }
        v.axpy(step, &dv);
        s.axpy_ineq(step, &ds);
        tau += step * dtau;
        kappa += step * dkappa;
    }
    let (status, x, alpha) = match usable {
        Some(last) if matches!(status, Status::MaxIterations | Status::NumericalError) => last,
        _ => (status, over(&v.x, tau), v.alpha / tau),
    };
    Solution { status, x, alpha: if p.load { alpha } else { 1.0 }, iterations }
}

fn over(x: &[V4], tau: f64) -> Vec<V4> {
    x.iter().map(|x| x.map(|e| e / tau)).collect()
}

fn negate_ineq(v: &mut Vars) {
    v.cone.iter_mut().for_each(|c| *c = [-c[0], -c[1], -c[2], -c[3]]);
    v.plus.iter_mut().for_each(|e| *e = -*e);
    v.minus.iter_mut().for_each(|e| *e = -*e);
    v.cap = -v.cap;
}

fn zero_free(v: &mut Vars, zero: &Vars) {
    v.x.clone_from(&zero.x);
    v.alpha = 0.0;
    v.g = [0.0; 6];
}
