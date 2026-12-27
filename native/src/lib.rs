//! Python module `dexonomy_native`: the CPU-heavy parts of the grasp refinement (`dexonomy.realistic`).

mod cull;
mod hull;
mod linalg;
mod model;
mod solver;

use model::{CASES, Contact, Kind, Levers, Model, Physics, Response, Squeeze};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use solver::{JOINTS, Settings};

fn fixed<const N: usize>(a: &PyReadonlyArray1<f64>, name: &str) -> PyResult<[f64; N]> {
    let v = a.as_array().to_vec();
    v.try_into().map_err(|v: Vec<f64>| PyValueError::new_err(format!("{name}: {} values, not {N}", v.len())))
}

fn kind_of(name: &str) -> PyResult<Kind> {
    match name {
        "ff" => Ok(Kind::LeastSqueeze),
        "load" => Ok(Kind::LargestLoad),
        _ => Err(PyValueError::new_err(format!("kind {name:?}: ff or load"))),
    }
}

/// Training constants of the hand and its contacts.
#[pyclass(name = "Physics", frozen)]
struct PyPhysics(Physics);

#[pymethods]
impl PyPhysics {
    #[new]
    #[pyo3(signature = (
        *, kp, effort, torsion_gain, torsion_exponent, torsion_min, torsion_max, pad_ke, gravity, alpha_cap
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        kp: PyReadonlyArray1<f64>,
        effort: PyReadonlyArray1<f64>,
        torsion_gain: PyReadonlyArray1<f64>,
        torsion_exponent: f64,
        torsion_min: f64,
        torsion_max: f64,
        pad_ke: f64,
        gravity: f64,
        alpha_cap: f64,
    ) -> PyResult<Self> {
        Ok(Self(Physics {
            kp: fixed(&kp, "kp")?,
            effort: fixed(&effort, "effort")?,
            torsion_gain: torsion_gain.as_array().to_vec(),
            torsion_exponent,
            torsion_min,
            torsion_max,
            pad_ke,
            gravity,
            alpha_cap,
        }))
    }
}

/// (status, solved, squeeze rows, joint torque, alpha, interior-point steps)
type Answer<'py> = (&'static str, bool, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, f64, usize);

/// Load-sharing model of one grasp (`robust_qp.RobustGraspModel`).
#[pyclass(name = "GraspModel", frozen)]
struct PyGraspModel {
    model: Model,
    response: Response,
}

impl PyGraspModel {
    fn levers(&self, a: &PyReadonlyArray2<f64>) -> PyResult<Levers> {
        if a.shape() != [CASES, self.model.len()] {
            return Err(PyValueError::new_err(format!("levers: shape {:?}, not (7, {})", a.shape(), self.model.len())));
        }
        let a = a.as_array();
        Ok(std::array::from_fn(|c| a.row(c).to_vec()))
    }

    fn answer<'py>(&self, py: Python<'py>, s: &Squeeze) -> Answer<'py> {
        let mut rows = Vec::with_capacity(4 * s.f0.len());
        for (i, f) in s.f0.iter().enumerate() {
            rows.extend_from_slice(if self.model.has_torsion(i) { &f[..] } else { &f[..3] });
        }
        let tau = PyArray1::from_slice(py, &self.model.joint_torque(&s.f0));
        (s.status.name(), s.status.solved(), PyArray1::from_vec(py, rows), tau, s.alpha, s.iterations)
    }
}

#[pymethods]
impl PyGraspModel {
    /// Contacts as in `robust_qp.ContactSet`; `levers` (n,): the torsion levers of the torsional compliance.
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        physics: &PyPhysics,
        com: PyReadonlyArray1<f64>,
        point: PyReadonlyArray2<f64>,
        normal: PyReadonlyArray2<f64>,
        mu: PyReadonlyArray1<f64>,
        torsion_finger: PyReadonlyArray1<i64>,
        pad_hull: PyReadonlyArray1<bool>,
        jac_p: PyReadonlyArray3<f64>,
        jac_r: PyReadonlyArray3<f64>,
        stiffness: PyReadonlyArray1<f64>,
        levers: PyReadonlyArray1<f64>,
    ) -> PyResult<Self> {
        let n = mu.len();
        let shapes_ok = point.shape() == [n, 3]
            && normal.shape() == [n, 3]
            && torsion_finger.len() == n
            && pad_hull.len() == n
            && jac_p.shape() == [n, 3, JOINTS]
            && jac_r.shape() == [n, 3, JOINTS]
            && stiffness.len() == n
            && levers.len() == n;
        if !shapes_ok {
            return Err(PyValueError::new_err("contact arrays: shapes differ from (n,), (n, 3), (n, 3, 22)"));
        }
        let fingers = physics.0.torsion_gain.len() as i64;
        if torsion_finger.as_array().iter().any(|f| *f >= fingers) {
            return Err(PyValueError::new_err("torsion_finger: no such finger"));
        }
        let (point, normal, mu) = (point.as_array(), normal.as_array(), mu.as_array());
        let (finger, hull, k) = (torsion_finger.as_array(), pad_hull.as_array(), stiffness.as_array());
        let (jp, jr) = (jac_p.as_array(), jac_r.as_array());
        let contacts: Vec<Contact> = (0..n)
            .map(|i| Contact {
                point: std::array::from_fn(|a| point[[i, a]]),
                normal: std::array::from_fn(|a| normal[[i, a]]),
                mu: mu[i],
                finger: usize::try_from(finger[i]).ok(),
                pad_hull: hull[i],
                jac_p: std::array::from_fn(|a| std::array::from_fn(|j| jp[[i, a, j]])),
                jac_r: std::array::from_fn(|a| std::array::from_fn(|j| jr[[i, a, j]])),
                stiffness: k[i],
            })
            .collect();
        let model = Model::new(&contacts, &fixed(&com, "com")?, physics.0.clone());
        let response = model.response(&levers.as_array().to_vec());
        Ok(Self { model, response })
    }

    /// The load directions the contacts can balance (+x, -x, +y, -y, +z, -z).
    #[getter]
    fn ok_directions(&self) -> [bool; 6] {
        self.response.balanced
    }

    /// One program with fixed torsion levers (7, n).
    fn solve<'py>(
        &self,
        py: Python<'py>,
        kind: &str,
        mass: f64,
        friction: f64,
        levers: PyReadonlyArray2<f64>,
        eps: f64,
    ) -> PyResult<Answer<'py>> {
        let (kind, levers) = (kind_of(kind)?, self.levers(&levers)?);
        let set = Settings::default();
        let s = py.detach(|| self.model.program(&self.response, kind, mass, friction, &levers, eps, &set));
        Ok(self.answer(py, &s))
    }

    /// The levers (7, n) of a solution's forces: the squeeze rows and its load factor.
    fn case_levers<'py>(
        &self,
        py: Python<'py>,
        f0: PyReadonlyArray1<f64>,
        alpha: f64,
        mass: f64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let rows = f0.as_array();
        let mut it = rows.iter();
        let mut take = || it.next().copied().ok_or_else(|| PyValueError::new_err("f0: too few rows"));
        let mut f = Vec::with_capacity(self.model.len());
        for i in 0..self.model.len() {
            let last = self.model.has_torsion(i);
            f.push([take()?, take()?, take()?, if last { take()? } else { 0.0 }]);
        }
        let s = Squeeze { status: solver::Status::Solved, f0: f, alpha, iterations: 0 };
        let levers = self.model.case_levers(&self.response, &s, mass);
        Ok(PyArray2::from_vec2(py, &levers)?)
    }

    /// The best solution over the lever iteration or None, the levers it was solved with, and the record (iterations,
    /// valid, lever_change).
    #[allow(clippy::type_complexity)]
    fn iterate<'py>(
        &self,
        py: Python<'py>,
        kind: &str,
        mass: f64,
        friction: f64,
        iterations: usize,
        tol: f64,
    ) -> PyResult<(Option<(Answer<'py>, Bound<'py, PyArray2<f64>>)>, usize, Vec<bool>, Vec<f64>)> {
        let kind = kind_of(kind)?;
        let o = py.detach(|| self.model.iterate(kind, mass, friction, iterations, tol, &Settings::default()));
        let best = match &o.best {
            Some((s, levers)) => Some((self.answer(py, s), PyArray2::from_vec2(py, levers)?)),
            None => None,
        };
        Ok((best, o.iterations, o.valid, o.change))
    }

    /// The largest load factor over the lever iteration for every (mass, friction factor), 0 if there is none.
    fn largest_loads<'py>(
        &self,
        py: Python<'py>,
        loads: Vec<(f64, f64)>,
        iterations: usize,
        tol: f64,
    ) -> Bound<'py, PyArray1<f64>> {
        let set = Settings::default();
        let one = |(mass, friction): &(f64, f64)| {
            let found = self.model.iterate(Kind::LargestLoad, *mass, *friction, iterations, tol, &set);
            found.best.map_or(0.0, |(s, _)| s.alpha)
        };
        let alpha = py.detach(|| loads.iter().map(one).collect());
        PyArray1::from_vec(py, alpha)
    }
}

#[pymodule]
fn dexonomy_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPhysics>()?;
    m.add_class::<PyGraspModel>()?;
    m.add_class::<cull::PairFilter>()?;
    m.add_function(wrap_pyfunction!(cull::contact_filter_address, m)?)?;
    Ok(())
}
