//! Distances between posed convex hulls (GJK on f64 points, the support search in f32).

const LANES: usize = 8;
const NONE: f32 = f32::NEG_INFINITY;

pub type V3 = [f64; 3];

#[inline(always)]
pub fn dot(a: &V3, b: &V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
pub fn sub(a: &V3, b: &V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
fn cross(a: &V3, b: &V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Vertices of a convex hull in its own frame, padded with copies of the last one.
pub struct Hull {
    x: Vec<[f32; LANES]>,
    y: Vec<[f32; LANES]>,
    z: Vec<[f32; LANES]>,
}

/// A hull at a pose: rotation (row major) and origin.
#[derive(Clone, Copy)]
pub struct Posed<'a> {
    pub hull: &'a Hull,
    pub rot: &'a [f64; 9],
    pub pos: &'a V3,
}

impl Hull {
    pub fn new(vertices: &[[f32; 3]]) -> Self {
        let pack = |k: usize| {
            let n = vertices.len();
            (0..n.div_ceil(LANES)).map(|c| std::array::from_fn(|l| vertices[(c * LANES + l).min(n - 1)][k])).collect()
        };
        Self { x: pack(0), y: pack(1), z: pack(2) }
    }

    #[inline(always)]
    fn lanes(&self, c: usize, d: &[f32; 3]) -> [f32; LANES] {
        let (x, y, z) = (&self.x[c], &self.y[c], &self.z[c]);
        std::array::from_fn(|l| x[l] * d[0] + y[l] * d[1] + z[l] * d[2])
    }

    /// Largest projection of the vertices on `d`.
    #[inline(always)]
    fn extent(&self, d: &[f32; 3]) -> f32 {
        let mut best = [NONE; LANES];
        for c in 0..self.x.len() {
            let v = self.lanes(c, d);
            for l in 0..LANES {
                best[l] = if v[l] > best[l] { v[l] } else { best[l] };
            }
        }
        best.iter().fold(NONE, |a, b| if *b > a { *b } else { a })
    }

    /// Vertex with the largest projection on `d`.
    #[inline(always)]
    fn support(&self, d: &[f32; 3]) -> V3 {
        let top = self.extent(d);
        for c in 0..self.x.len() {
            let v = self.lanes(c, d);
            for l in 0..LANES {
                if v[l] >= top {
                    return [self.x[c][l] as f64, self.y[c][l] as f64, self.z[c][l] as f64];
                }
            }
        }
        [self.x[0][0] as f64, self.y[0][0] as f64, self.z[0][0] as f64]
    }
}

impl Posed<'_> {
    /// World direction in the hull's frame.
    #[inline(always)]
    fn local(&self, d: &V3, sign: f64) -> [f32; 3] {
        let r = self.rot;
        std::array::from_fn(|k| (sign * (r[k] * d[0] + r[3 + k] * d[1] + r[6 + k] * d[2])) as f32)
    }

    #[inline(always)]
    fn support(&self, d: &V3, sign: f64) -> V3 {
        let (v, r, p) = (self.hull.support(&self.local(d, sign)), self.rot, self.pos);
        std::array::from_fn(|k| r[3 * k] * v[0] + r[3 * k + 1] * v[1] + r[3 * k + 2] * v[2] + p[k])
    }
}

/// Gap between the hulls along the unit axis `n` (from a to b): a lower bound of their distance.
#[inline(always)]
pub fn axis_gap(a: &Posed, b: &Posed, n: &V3) -> f64 {
    let centers = dot(n, &sub(b.pos, a.pos));
    centers - a.hull.extent(&a.local(n, 1.0)) as f64 - b.hull.extent(&b.local(n, -1.0)) as f64
}

pub enum Gap {
    /// the hulls are farther apart than the limit: a lower bound of the distance and the unit axis that shows it
    Beyond(f64, V3),
    /// distance (0: they overlap), not above the limit, and the axis of the closest points
    Within(f64, V3),
}

/// Distance of two hulls, as far as needed to compare it with `limit`. With `exact` a distance within the limit is
/// computed to the end (relative accuracy 1e-6), otherwise only bounded: `Within` holds an upper bound of it, or the
/// limit when the search stalls before it is clear of the limit.
pub fn gap(a: &Posed, b: &Posed, start: &V3, limit: f64, exact: bool) -> Gap {
    let support = |d: &V3| sub(&b.support(d, -1.0), &a.support(d, 1.0)); // the point of b - a lowest along d
    let mut simplex = [[0.0; 3]; 4];
    let mut size = 1;
    let mut v = support(start);
    simplex[0] = v;
    let mut axis = *start;
    let mut best = f64::INFINITY;
    for _ in 0..48 {
        let vv = dot(&v, &v);
        let norm = vv.sqrt();
        if norm < 1e-9 {
            return Gap::Within(0.0, axis);
        }
        axis = [v[0] / norm, v[1] / norm, v[2] / norm];
        if !exact && norm <= limit {
            return Gap::Within(norm, axis);
        }
        let w = support(&v);
        let low = dot(&v, &w) / norm;
        if low > limit {
            return Gap::Beyond(low, axis);
        }
        if norm - low <= 1e-6 * norm || norm >= best * (1.0 - 1e-12) {
            break; // no more progress: v is the closest point
        }
        best = norm;
        simplex[size] = w;
        size += 1;
        match closest(&mut simplex, &mut size) {
            Some(p) => v = p,
            None => return Gap::Within(0.0, axis),
        }
    }
    let norm = dot(&v, &v).sqrt();
    Gap::Within(if exact { norm } else { norm.min(limit) }, axis)
}

/// Point of the simplex closest to the origin; keeps only the vertices it needs. None: the origin is inside.
fn closest(s: &mut [V3; 4], size: &mut usize) -> Option<V3> {
    match *size {
        1 => Some(s[0]),
        2 => Some(on_segment(s, size)),
        3 => Some(on_triangle(s, size)),
        _ => on_tetrahedron(s, size),
    }
}

fn on_segment(s: &mut [V3; 4], size: &mut usize) -> V3 {
    let (a, b) = (s[0], s[1]);
    let ab = sub(&b, &a);
    let t = -dot(&a, &ab);
    let len = dot(&ab, &ab);
    if t <= 0.0 || len <= 0.0 {
        *size = 1;
        return a;
    }
    if t >= len {
        s[0] = b;
        *size = 1;
        return b;
    }
    let t = t / len;
    [a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]]
}

fn on_triangle(s: &mut [V3; 4], size: &mut usize) -> V3 {
    // Ericson, Real-Time Collision Detection, 5.1.5, for the origin
    let (a, b, c) = (s[0], s[1], s[2]);
    let (ab, ac) = (sub(&b, &a), sub(&c, &a));
    let (d1, d2) = (-dot(&ab, &a), -dot(&ac, &a));
    if d1 <= 0.0 && d2 <= 0.0 {
        *size = 1;
        return a;
    }
    let (d3, d4) = (-dot(&ab, &b), -dot(&ac, &b));
    if d3 >= 0.0 && d4 <= d3 {
        s[0] = b;
        *size = 1;
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        *size = 2;
        return on_segment(s, size);
    }
    let (d5, d6) = (-dot(&ab, &c), -dot(&ac, &c));
    if d6 >= 0.0 && d5 <= d6 {
        s[0] = c;
        *size = 1;
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        s[1] = c;
        *size = 2;
        return on_segment(s, size);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        s[0] = b;
        s[1] = c;
        *size = 2;
        return on_segment(s, size);
    }
    let n = cross(&ab, &ac);
    let nn = dot(&n, &n);
    if nn <= 0.0 {
        *size = 2;
        return on_segment(s, size);
    }
    let t = dot(&a, &n) / nn;
    [t * n[0], t * n[1], t * n[2]]
}

fn on_tetrahedron(s: &mut [V3; 4], size: &mut usize) -> Option<V3> {
    let p = *s;
    let mut best: Option<(f64, V3, [V3; 4], usize)> = None;
    let mut inside = true;
    for (i, j, k, o) in [(0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 3, 1), (1, 2, 3, 0)] {
        let n = cross(&sub(&p[j], &p[i]), &sub(&p[k], &p[i]));
        let (origin, other) = (-dot(&n, &p[i]), dot(&n, &sub(&p[o], &p[i])));
        if origin * other > 0.0 {
            continue; // the origin and the fourth vertex are on the same side of this face
        }
        inside = false;
        let mut t = [p[i], p[j], p[k], [0.0; 3]];
        let mut m = 3;
        let v = on_triangle(&mut t, &mut m);
        let d = dot(&v, &v);
        if best.as_ref().is_none_or(|b| d < b.0) {
            best = Some((d, v, t, m));
        }
    }
    if inside {
        return None;
    }
    let (_, v, t, m) = best?;
    *s = t;
    *size = m;
    Some(v)
}
