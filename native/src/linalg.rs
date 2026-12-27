//! Small dense linear algebra on fixed-size arrays.

/// Four rows of one contact: normal, two tangents, torsion.
pub type V4 = [f64; 4];
/// Symmetric or triangular 4 x 4 block, row major.
pub type M4 = [[f64; 4]; 4];

#[inline(always)]
pub fn dot4(a: &V4, b: &V4) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// y += c x
#[inline(always)]
pub fn axpy4(y: &mut V4, c: f64, x: &V4) {
    for k in 0..4 {
        y[k] += c * x[k];
    }
}

/// Cholesky factor (lower, the diagonal inverted) of a symmetric positive 4 x 4 block.
#[inline(always)]
pub fn chol4(a: &M4) -> M4 {
    let mut l = [[0.0; 4]; 4];
    for j in 0..4 {
        let mut d = a[j][j];
        for k in 0..j {
            d -= l[j][k] * l[j][k];
        }
        let inv = 1.0 / d.max(1e-300).sqrt();
        l[j][j] = inv;
        for i in j + 1..4 {
            let mut v = a[i][j];
            for k in 0..j {
                v -= l[i][k] * l[j][k];
            }
            l[i][j] = v * inv;
        }
    }
    l
}

/// L y = b
#[inline(always)]
pub fn forward4(l: &M4, b: &V4) -> V4 {
    let y0 = b[0] * l[0][0];
    let y1 = (b[1] - l[1][0] * y0) * l[1][1];
    let y2 = (b[2] - l[2][0] * y0 - l[2][1] * y1) * l[2][2];
    let y3 = (b[3] - l[3][0] * y0 - l[3][1] * y1 - l[3][2] * y2) * l[3][3];
    [y0, y1, y2, y3]
}

/// L' x = y
#[inline(always)]
pub fn backward4(l: &M4, y: &V4) -> V4 {
    let x3 = y[3] * l[3][3];
    let x2 = (y[2] - l[3][2] * x3) * l[2][2];
    let x1 = (y[1] - l[2][1] * x2 - l[3][1] * x3) * l[1][1];
    let x0 = (y[0] - l[1][0] * x1 - l[2][0] * x2 - l[3][0] * x3) * l[0][0];
    [x0, x1, x2, x3]
}

/// Dense symmetric positive matrix up to N x N; only the lower triangle is used. Factored in place.
pub struct Dense<const N: usize> {
    pub n: usize,
    pub a: Box<[[f64; N]; N]>,
}

impl<const N: usize> Dense<N> {
    pub fn new(n: usize) -> Self {
        assert!(n <= N);
        Self { n, a: Box::new([[0.0; N]; N]) }
    }

    pub fn clear(&mut self) {
        for row in self.a[..self.n].iter_mut() {
            *row = [0.0; N];
        }
    }

    /// Lower Cholesky factor, the diagonal inverted. False if the matrix is not positive.
    pub fn factor(&mut self) -> bool {
        let n = self.n;
        for i in 0..n {
            let (done, rest) = self.a.split_at_mut(i);
            let row = &mut rest[0];
            for j in 0..i {
                let lj = &done[j];
                let mut v = row[j];
                for k in 0..j {
                    v -= row[k] * lj[k];
                }
                row[j] = v * lj[j];
            }
            let mut d = row[i];
            for k in 0..i {
                d -= row[k] * row[k];
            }
            if !(d > 0.0) {
                return false;
            }
            row[i] = 1.0 / d.sqrt();
        }
        true
    }

    pub fn solve(&self, b: &mut [f64; N]) {
        let n = self.n;
        for i in 0..n {
            let mut v = b[i];
            for k in 0..i {
                v -= self.a[i][k] * b[k];
            }
            b[i] = v * self.a[i][i];
        }
        for i in (0..n).rev() {
            let v = b[i] * self.a[i][i];
            b[i] = v;
            for k in 0..i {
                b[k] -= self.a[i][k] * v;
            }
        }
    }
}

/// Eigenvalues and eigenvectors (columns) of a symmetric 6 x 6 matrix, by cyclic Jacobi rotations.
pub fn eigen6(m: &[[f64; 6]; 6]) -> ([f64; 6], [[f64; 6]; 6]) {
    let mut a = *m;
    let mut v = [[0.0; 6]; 6];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..60 {
        let mut off = 0.0;
        let mut diag = 0.0;
        for i in 0..6 {
            diag += a[i][i] * a[i][i];
            for j in 0..i {
                off += a[i][j] * a[i][j];
            }
        }
        if off <= 1e-34 * diag {
            break;
        }
        for p in 0..5 {
            for q in p + 1..6 {
                if a[p][q] == 0.0 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..6 {
                    let (x, y) = (a[k][p], a[k][q]);
                    a[k][p] = c * x - s * y;
                    a[k][q] = s * x + c * y;
                }
                for k in 0..6 {
                    let (x, y) = (a[p][k], a[q][k]);
                    a[p][k] = c * x - s * y;
                    a[q][k] = s * x + c * y;
                }
                for row in v.iter_mut() {
                    let (x, y) = (row[p], row[q]);
                    row[p] = c * x - s * y;
                    row[q] = s * x + c * y;
                }
            }
        }
    }
    let mut w = [0.0; 6];
    for i in 0..6 {
        w[i] = a[i][i];
    }
    (w, v)
}
