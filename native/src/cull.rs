//! Collision filter for MuJoCo: skips the geom pairs that cannot produce a contact.
//!
//! Some 100 pairs of hulls pass MuJoCo's bounding boxes in a pass here and a few of them touch, so the box tests and
//! the narrow phase of the other pairs take most of the time. The filter works at two levels. Before a pass, the hand
//! bodies that are clear of the object lose the collision bit they share with it (`PairFilter.begin`). In the pass,
//! MuJoCo asks `mjcb_contactfilter` about every remaining pair. A pair is dropped only when a separating axis shows
//! that its hulls are farther apart than the contact margin, so the contacts are those of a pass that tests every pair,
//! to the last bit. (MuJoCo's own bounding-box trees, which the scene switches off, now and then miss a pair within the
//! margin.)

use crate::hull::{Gap, Hull, Posed, V3, axis_gap, dot, gap, sub};
use numpy::{PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::cell::{Cell, RefCell};
use std::ffi::{c_int, c_void};

/// A pair is dropped only beyond margin + SLACK: room for MuJoCo's own tolerance (ccd_tolerance, 1e-6 m).
const SLACK: f64 = 2e-5;
/// Collision bits of the bodies during a pass: hand against object, hand against hand.
const TO_OBJECT: i32 = 1 << 30;
const IN_HAND: i32 = 1 << 29;

/// One scene. The pointers belong to the MjModel and MjData that the Python side keeps alive.
struct Scene {
    contype: *const i32,
    conaffinity: *const i32,
    margin: *const f64,
    xpos: *const f64,
    xmat: *const f64,
    body_contype: *mut i32,
    body_conaffinity: *mut i32,
    body_bits: Vec<(i32, i32)>,
    geom_body: Vec<usize>,
    hulls: Vec<Hull>,
    radius: Vec<f64>,
    is_object: Vec<bool>,
    finger: Vec<i64>,
    objects: Vec<usize>,
    /// geoms that can touch the object
    movers: Vec<Mover>,
    state: RefCell<State>,
    /// only the pairs of this finger (-1: all pairs)
    only_finger: Cell<i64>,
    /// upper bound of the distance of interest for hand-object pairs
    reach: Cell<f64>,
}

struct Mover {
    geom: usize,
    body: usize,
    /// collides with this object geom (index into `objects`)
    against: Vec<bool>,
}

struct State {
    /// last separating axis of every pair, from the lower to the higher geom
    axes: Vec<[f32; 3]>,
    /// per mover: its last pose, and a lower bound of its distance to the object there
    pose: Vec<([f64; 9], V3)>,
    clear: Vec<f64>,
}

thread_local! {
    static CURRENT: Cell<*const Scene> = const { Cell::new(std::ptr::null()) };
}

fn direction(c: &V3) -> V3 {
    let n = dot(c, c).sqrt();
    if n > 1e-9 { [c[0] / n, c[1] / n, c[2] / n] } else { [1.0, 0.0, 0.0] }
}

impl Scene {
    fn posed(&self, g: usize) -> Posed<'_> {
        // SAFETY: geom_xpos and geom_xmat have ngeom rows and live as long as the MjData
        let rot = unsafe { &*(self.xmat.add(9 * g) as *const [f64; 9]) };
        let pos = unsafe { &*(self.xpos.add(3 * g) as *const V3) };
        Posed { hull: &self.hulls[g], rot, pos }
    }

    fn margin(&self, g: usize) -> f64 {
        // SAFETY: ngeom entries
        unsafe { *self.margin.add(g) }
    }

    fn may_collide(&self, a: usize, b: usize) -> bool {
        // SAFETY: ngeom entries
        let (ta, tb, fa, fb) = unsafe {
            (*self.contype.add(a), *self.contype.add(b), *self.conaffinity.add(a), *self.conaffinity.add(b))
        };
        (ta & fb) != 0 || (tb & fa) != 0
    }

    /// Distance of two hulls as far as needed to compare it with `limit`: a lower bound above the limit, or the
    /// distance (with `exact`) or an upper bound of it.
    fn bound(&self, axes: &mut [[f32; 3]], a: usize, b: usize, limit: f64, exact: bool) -> f64 {
        let (a, b) = (a.min(b), a.max(b));
        let (pa, pb) = (self.posed(a), self.posed(b));
        let centers = sub(pb.pos, pa.pos);
        let r = self.radius[a] + self.radius[b];
        let far = dot(&centers, &centers);
        if far > (r + limit) * (r + limit) {
            return far.sqrt() - r;
        }
        let slot = &mut axes[a * self.hulls.len() + b];
        let mut n = slot.map(|v| v as f64);
        if n == [0.0; 3] {
            n = direction(&centers);
        } else {
            let g = axis_gap(&pa, &pb, &n);
            if g > limit {
                return g;
            }
        }
        let (found, axis) = match gap(&pa, &pb, &n, limit, exact) {
            Gap::Beyond(low, axis) => (low, axis),
            Gap::Within(d, axis) => (d, axis),
        };
        *slot = axis.map(|v| v as f32);
        found
    }

    /// Mark the bodies with a geom that may touch the object at the current poses.
    fn near_bodies(&self, near: &mut [bool]) {
        let mut st = self.state.borrow_mut();
        let State { axes, pose, clear } = &mut *st;
        let object_margin = self.objects.iter().fold(0.0f64, |v, o| v.max(self.margin(*o)));
        for (i, m) in self.movers.iter().enumerate() {
            let now = self.posed(m.geom);
            let (rot, pos) = &pose[i];
            let shift = sub(now.pos, pos);
            let turn: f64 = (0..9).map(|k| (now.rot[k] - rot[k]).powi(2)).sum();
            clear[i] -= dot(&shift, &shift).sqrt() + turn.sqrt() * self.radius[m.geom];
            pose[i] = (*now.rot, *now.pos);
            let limit = object_margin.max(self.margin(m.geom)) + SLACK;
            if clear[i] > limit {
                continue;
            }
            let mut low = f64::INFINITY;
            for (o, on) in self.objects.iter().zip(&m.against) {
                if *on {
                    low = low.min(self.bound(axes, m.geom, *o, limit, false));
                    if low <= limit {
                        near[m.body] = true;
                        low = 0.0;
                        break;
                    }
                }
            }
            clear[i] = low;
        }
    }

    /// Smallest distance of the finger's hulls to the object, `limit` if none is closer.
    fn finger_distance(&self, finger: i64, limit: f64) -> f64 {
        let mut st = self.state.borrow_mut();
        let mut best = limit;
        for m in self.movers.iter().filter(|m| self.finger[m.geom] == finger) {
            for (o, on) in self.objects.iter().zip(&m.against) {
                if *on {
                    best = best.min(self.bound(&mut st.axes, m.geom, *o, best, true));
                    if best <= 0.0 {
                        return 0.0;
                    }
                }
            }
        }
        best
    }

    fn drops(&self, a: usize, b: usize) -> bool {
        if !self.may_collide(a, b) {
            return true;
        }
        let f = self.only_finger.get();
        if f >= 0 && self.finger[a] != f && self.finger[b] != f {
            return true;
        }
        let mut limit = self.margin(a).max(self.margin(b));
        if self.is_object[a] || self.is_object[b] {
            limit = limit.min(self.reach.get());
        }
        limit += SLACK;
        self.bound(&mut self.state.borrow_mut().axes, a, b, limit, false) > limit
    }

    fn set_bits(&self, bits: impl Fn(usize) -> (i32, i32)) {
        for b in 0..self.body_bits.len() {
            let (t, a) = bits(b);
            // SAFETY: nbody entries, writable
            unsafe {
                *self.body_contype.add(b) = t;
                *self.body_conaffinity.add(b) = a;
            }
        }
    }
}

/// MuJoCo's callback: 1 discards the pair.
extern "C" fn contact_filter(_model: *const c_void, _data: *mut c_void, g1: c_int, g2: c_int) -> c_int {
    // SAFETY: set by `begin`, cleared by `end` and by the drop of the filter
    match unsafe { CURRENT.get().as_ref() } {
        Some(s) => s.drops(g1 as usize, g2 as usize) as c_int,
        None => 0,
    }
}

/// Address of the callback, for `mujoco.set_mjcb_contactfilter` through ctypes.
#[pyfunction]
pub fn contact_filter_address() -> usize {
    contact_filter as extern "C" fn(*const c_void, *mut c_void, c_int, c_int) -> c_int as usize
}

/// The filter of one MjModel and MjData whose geoms are all meshes. Its arrays are the ones of the model and the data
/// themselves (views, not copies): it reads the current poses, margins and collision bits from them. Keep both alive
/// while the filter is in use.
#[pyclass(unsendable)]
pub struct PairFilter {
    scene: Box<Scene>,
}

#[pymethods]
impl PairFilter {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        contype: PyReadonlyArray1<i32>,
        conaffinity: PyReadonlyArray1<i32>,
        margin: PyReadonlyArray1<f64>,
        xpos: PyReadonlyArray2<f64>,
        xmat: PyReadonlyArray2<f64>,
        radius: PyReadonlyArray1<f64>,
        mut body_contype: PyReadwriteArray1<i32>,
        mut body_conaffinity: PyReadwriteArray1<i32>,
        geom_body: PyReadonlyArray1<i32>,
        is_object: PyReadonlyArray1<bool>,
        finger: PyReadonlyArray1<i64>,
        hulls: Vec<PyReadonlyArray2<f32>>,
    ) -> PyResult<Self> {
        let n = hulls.len();
        let nb = body_contype.len();
        let lengths = [contype.len(), conaffinity.len(), margin.len(), radius.len(), geom_body.len(), is_object.len()];
        let ok = lengths.iter().all(|l| *l == n)
            && finger.len() == n
            && xpos.shape() == [n, 3]
            && xmat.shape() == [n, 9]
            && body_conaffinity.len() == nb
            && geom_body.as_array().iter().all(|b| (0..nb as i32).contains(b))
            && hulls.iter().all(|h| h.shape()[0] > 0 && h.shape()[1] == 3)
            && (contype.is_c_contiguous() && conaffinity.is_c_contiguous() && margin.is_c_contiguous())
            && (xpos.is_c_contiguous() && xmat.is_c_contiguous())
            && (body_contype.is_c_contiguous() && body_conaffinity.is_c_contiguous());
        if !ok {
            return Err(PyValueError::new_err("PairFilter: the arrays do not have one row per geom or body"));
        }
        let hulls = hulls
            .iter()
            .map(|h| Hull::new(&h.as_array().rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect::<Vec<_>>()))
            .collect();
        let is_object = is_object.as_array().to_vec();
        let (t, a) = (body_contype.as_array_mut().as_mut_ptr(), body_conaffinity.as_array_mut().as_mut_ptr());
        let mut scene = Box::new(Scene {
            contype: contype.data(),
            conaffinity: conaffinity.data(),
            margin: margin.data(),
            xpos: xpos.data(),
            xmat: xmat.data(),
            body_contype: t,
            body_conaffinity: a,
            body_bits: std::iter::zip(body_contype.as_array(), body_conaffinity.as_array()).map(|(t, a)| (*t, *a)).collect(),
            geom_body: geom_body.as_array().iter().map(|b| *b as usize).collect(),
            hulls,
            radius: radius.as_array().to_vec(),
            objects: (0..n).filter(|g| is_object[*g]).collect(),
            is_object,
            finger: finger.as_array().to_vec(),
            movers: Vec::new(),
            state: RefCell::new(State { axes: vec![[0.0; 3]; n * n], pose: Vec::new(), clear: Vec::new() }),
            only_finger: Cell::new(-1),
            reach: Cell::new(f64::INFINITY),
        });
        for geom in (0..n).filter(|g| !scene.is_object[*g]) {
            // MuJoCo tests the collision bits of the bodies, then those of the geoms
            let (t, a) = scene.body_bits[scene.geom_body[geom]];
            let bodies = |o: usize| {
                let (to, ao) = scene.body_bits[scene.geom_body[o]];
                (t & ao) != 0 || (to & a) != 0
            };
            let against: Vec<bool> = scene.objects.iter().map(|&o| bodies(o) && scene.may_collide(geom, o)).collect();
            if against.contains(&true) {
                scene.movers.push(Mover { geom, body: scene.geom_body[geom], against });
            }
        }
        let count = scene.movers.len();
        scene.state.get_mut().pose = vec![([0.0; 9], [0.0; 3]); count];
        scene.state.get_mut().clear = vec![0.0; count];
        Ok(Self { scene })
    }

    /// Before a collision pass at the current geom poses (`mj_kinematics`).
    fn begin(&self) {
        let s = &self.scene;
        let mut near = vec![false; s.body_bits.len()];
        s.near_bodies(&mut near);
        s.only_finger.set(-1);
        s.reach.set(f64::INFINITY);
        self.start(|b| (IN_HAND, IN_HAND, near[b]));
    }

    /// As `begin`, for the pairs of one finger. Of its pairs with the object only those pass that can be the closest
    /// one: within `tolerance` of the smallest distance. Returns that distance, `limit` if it is larger.
    fn begin_finger(&self, finger: i64, limit: f64, tolerance: f64) -> f64 {
        let s = &self.scene;
        let d = s.finger_distance(finger, limit);
        s.only_finger.set(finger);
        s.reach.set(d + tolerance);
        let mut own = vec![false; s.body_bits.len()];
        for (g, f) in s.finger.iter().enumerate() {
            own[s.geom_body[g]] |= *f == finger;
        }
        self.start(|b| (if own[b] { IN_HAND } else { 0 }, IN_HAND, own[b] && d < limit));
        d
    }

    /// As `begin`, without the object: only the pairs within the hand.
    fn begin_hand(&self) {
        self.scene.only_finger.set(-1);
        self.start(|_| (IN_HAND, IN_HAND, false));
    }

    /// Smallest distance of `geoms` to the object (`limit` if it is larger, 0 if they overlap), and the pairs (geom,
    /// object geom) within `tolerance` of it.
    fn closest_pairs(&self, geoms: Vec<usize>, limit: f64, tolerance: f64) -> (f64, Vec<(usize, usize)>) {
        let s = &self.scene;
        let mut st = s.state.borrow_mut();
        let mut best = limit;
        let mut found = Vec::new();
        for g in geoms.into_iter().filter(|g| *g < s.hulls.len()) {
            for &o in &s.objects {
                let d = s.bound(&mut st.axes, g, o, best + tolerance, true);
                if d <= best + tolerance {
                    found.push((d, g, o));
                    best = best.min(d);
                }
            }
        }
        found.retain(|(d, ..)| *d <= best + tolerance);
        (best, found.into_iter().map(|(_, g, o)| (g, o)).collect())
    }

    /// After the pass: MuJoCo's own collision bits.
    fn end(&self) {
        CURRENT.set(std::ptr::null());
        self.scene.set_bits(|b| self.scene.body_bits[b]);
    }
}

impl PairFilter {
    /// `bits(body)`: contype, conaffinity among the hand's bodies, and whether the body meets the object.
    fn start(&self, bits: impl Fn(usize) -> (i32, i32, bool)) {
        let s = &self.scene;
        let mut object = vec![false; s.body_bits.len()];
        s.objects.iter().for_each(|o| object[s.geom_body[*o]] = true);
        s.set_bits(|b| match (s.body_bits[b], object[b]) {
            ((0, 0), _) => (0, 0),
            (_, true) => (0, TO_OBJECT),
            _ => {
                let (t, a, near) = bits(b);
                (if near { t | TO_OBJECT } else { t }, a)
            }
        });
        CURRENT.set(&*self.scene);
    }
}

impl Drop for PairFilter {
    fn drop(&mut self) {
        if std::ptr::eq(CURRENT.get(), &*self.scene) {
            CURRENT.set(std::ptr::null());
        }
    }
}
