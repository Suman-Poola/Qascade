//! Rust statevector engine for Qascade: Python bindings.
//!
//! The Python package `qascade` analyses the circuit and fuses its fixed gates, then passes the
//! result to [`Program`] as flat arrays. All simulation (forward pass, observables, adjoint
//! gradients) happens here, with the GIL released and rows spread over a Rayon thread pool.

mod engine;

use std::sync::Arc;

use num_complex::Complex64;
use numpy::{
    Element, PyArray1, PyArrayDyn, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use rayon::ThreadPool;

use engine::{Core, Csr, Request, Right, Rotation, Step, Tensor};

/// Version of the array layout shared with the Python side; `qascade` checks it on import.
const INTERFACE_VERSION: u32 = 1;

type Out<'py> = Bound<'py, PyArrayDyn<f64>>;

fn value_error(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

fn complex_vec(array: &PyReadonlyArray1<'_, Complex64>) -> Vec<Complex64> {
    array.as_array().iter().copied().collect()
}

fn index_vec(array: &PyReadonlyArray1<'_, i64>, what: &str) -> PyResult<Vec<usize>> {
    array
        .as_array()
        .iter()
        .map(|&i| {
            usize::try_from(i).map_err(|_| value_error(format!("{what} has a negative index")))
        })
        .collect()
}

fn optional_index_vec(item: &Bound<'_, PyAny>, what: &str) -> PyResult<Option<Vec<usize>>> {
    if item.is_none() {
        return Ok(None);
    }
    let array: PyReadonlyArray1<'_, i64> = item.extract()?;
    index_vec(&array, what).map(Some)
}

/// `("matrix", array2d)` or `("gather", perm_or_None, phase)`.
fn parse_right(item: &Bound<'_, PyAny>) -> PyResult<Right> {
    let kind: String = item.get_item(0)?.extract()?;
    match kind.as_str() {
        "matrix" => {
            let matrix: PyReadonlyArray2<'_, Complex64> = item.get_item(1)?.extract()?;
            Ok(Right::Matrix(matrix.as_array().iter().copied().collect()))
        }
        "gather" => {
            let source = optional_index_vec(&item.get_item(1)?, "gather source")?;
            let phase: PyReadonlyArray1<'_, Complex64> = item.get_item(2)?.extract()?;
            Ok(Right::Gather {
                source,
                phase: complex_vec(&phase),
            })
        }
        other => Err(value_error(format!(
            "unknown right-multiply kind '{other}'"
        ))),
    }
}

/// `("rotation", ...)`, `("tensor", ...)` or `("fixed", forward, backward)`; see [`Program`].
fn parse_step(item: &Bound<'_, PyAny>) -> PyResult<Step> {
    let kind: String = item.get_item(0)?.extract()?;
    match kind.as_str() {
        "rotation" => {
            let factor: PyReadonlyArray1<'_, Complex64> = item.get_item(4)?.extract()?;
            let factor = complex_vec(&factor);
            let minus_i_factor = factor.iter().map(|f| Complex64::new(f.im, -f.re)).collect();
            Ok(Step::Rotation(Rotation {
                column: item.get_item(1)?.extract()?,
                slope: item.get_item(2)?.extract()?,
                offset: item.get_item(3)?.extract()?,
                factor,
                minus_i_factor,
                perm: optional_index_vec(&item.get_item(5)?, "rotation permutation")?,
            }))
        }
        "tensor" => {
            let qubits: PyReadonlyArray1<'_, i64> = item.get_item(1)?.extract()?;
            let forward: PyReadonlyArray2<'_, Complex64> = item.get_item(2)?.extract()?;
            let backward: PyReadonlyArray2<'_, Complex64> = item.get_item(3)?.extract()?;
            Tensor::new(
                &index_vec(&qubits, "qubits")?,
                forward.as_array().iter().copied().collect(),
                backward.as_array().iter().copied().collect(),
            )
            .map(Step::Tensor)
            .map_err(value_error)
        }
        "fixed" => Ok(Step::Fixed {
            forward: parse_right(&item.get_item(1)?)?,
            backward: parse_right(&item.get_item(2)?)?,
        }),
        other => Err(value_error(format!("unknown step kind '{other}'"))),
    }
}

fn to_vec2(values: &PyReadonlyArray2<'_, f64>) -> (Vec<f64>, usize, usize) {
    let shape = values.shape();
    (
        values.as_array().iter().copied().collect(),
        shape[0],
        shape[1],
    )
}

/// Gradient positions: `position[column]` is the gradient index of a parameter column or -1.
fn parse_position(
    position: &PyReadonlyArray1<'_, i64>,
    columns: usize,
) -> PyResult<(Vec<i64>, usize)> {
    let position: Vec<i64> = position.as_array().iter().copied().collect();
    if position.len() != columns {
        return Err(value_error(format!(
            "position has {} entries but values has {columns} columns",
            position.len()
        )));
    }
    let g = position.iter().map(|&i| i + 1).max().unwrap_or(0).max(0);
    let g = usize::try_from(g).map_err(|_| value_error("position out of range"))?;
    Ok((position, g))
}

fn reshape<T: Element>(
    py: Python<'_>,
    data: Vec<T>,
    shape: Vec<usize>,
) -> PyResult<Bound<'_, PyArrayDyn<T>>> {
    PyArray1::from_vec(py, data).reshape(shape)
}

/// A circuit compiled for the Rust engine.
///
/// Parameters
/// ----------
/// num_qubits : int
/// initial : complex128 array of shape (2**num_qubits,)
///     The state after the fixed gates before the first rotation.
/// steps : list of tuples
///     ``("rotation", column, slope, offset, factor, perm_or_None)``,
///     ``("tensor", qubits, matrix, adjoint)`` (a fixed gate on a few qubits, little-endian,
///     with its ``2**k x 2**k`` matrix and conjugate transpose) or
///     ``("fixed", forward, backward)`` where each of forward and backward is
///     ``("matrix", complex128 array (dim, dim))`` (``state @ matrix``) or
///     ``("gather", perm_or_None, phase)`` (``out[j] = phase[j] * state[perm[j]]``).
/// observables : list of (indptr, indices, data)
///     CSR matrices (int64, int64, complex128).
/// num_threads : int or None
///     Size of the Rayon thread pool; ``None`` uses Rayon's default (all cores).
#[pyclass(frozen, module = "qascade_rust")]
struct Program {
    core: Core,
    pool: Option<Arc<ThreadPool>>,
    num_threads: Option<usize>,
}

impl Program {
    fn pool(&self) -> Option<&ThreadPool> {
        self.pool.as_deref()
    }

    fn check_values(&self, columns: usize) -> PyResult<()> {
        let needed = self
            .core
            .steps
            .iter()
            .filter_map(|s| match s {
                Step::Rotation(r) => Some(r.column + 1),
                Step::Fixed { .. } | Step::Tensor(_) => None,
            })
            .max()
            .unwrap_or(0);
        if columns < needed {
            return Err(value_error(format!(
                "values has {columns} columns but the circuit uses column {}",
                needed - 1
            )));
        }
        Ok(())
    }
}

type Observable<'py> = (
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, Complex64>,
);

#[pymethods]
impl Program {
    #[new]
    #[pyo3(signature = (num_qubits, initial, steps, observables, num_threads=None))]
    fn new(
        num_qubits: usize,
        initial: PyReadonlyArray1<'_, Complex64>,
        steps: &Bound<'_, PyList>,
        observables: Vec<Observable<'_>>,
        num_threads: Option<usize>,
    ) -> PyResult<Self> {
        if num_threads == Some(0) {
            return Err(value_error(
                "num_threads must be a positive integer or None",
            ));
        }
        if !(1..=30).contains(&num_qubits) {
            return Err(value_error("num_qubits must be between 1 and 30"));
        }
        let mut parsed_steps = Vec::with_capacity(steps.len());
        for item in steps.iter() {
            parsed_steps.push(parse_step(&item)?);
        }
        let mut csr = Vec::with_capacity(observables.len());
        for (indptr, indices, data) in &observables {
            csr.push(Csr {
                indptr: index_vec(indptr, "indptr")?,
                indices: index_vec(indices, "indices")?,
                data: complex_vec(data),
            });
        }
        let core = Core {
            num_qubits,
            dim: 1usize << num_qubits,
            initial: complex_vec(&initial),
            steps: parsed_steps,
            observables: csr,
        };
        core.validate().map_err(value_error)?;
        let pool = num_threads
            .map(engine::thread_pool)
            .transpose()
            .map_err(value_error)?;
        Ok(Program {
            core,
            pool,
            num_threads,
        })
    }

    /// Number of qubits.
    #[getter]
    fn num_qubits(&self) -> usize {
        self.core.num_qubits
    }

    /// Number of observables.
    #[getter]
    fn num_observables(&self) -> usize {
        self.core.observables.len()
    }

    /// Number of steps after the initial state.
    #[getter]
    fn num_steps(&self) -> usize {
        self.core.steps.len()
    }

    /// The requested thread count (None: Rayon's default).
    #[getter]
    fn num_threads(&self) -> Option<usize> {
        self.num_threads
    }

    /// Expectation values of every observable, shape (n, K).
    fn expectation<'py>(
        &self,
        py: Python<'py>,
        values: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Out<'py>> {
        let (values, n, p) = to_vec2(&values);
        self.check_values(p)?;
        let k = self.core.observables.len();
        let out = py.detach(|| {
            let mut out = vec![0.0; n * k];
            self.core.expectation(self.pool(), &values, p, &mut out);
            out
        });
        reshape(py, out, vec![n, k])
    }

    /// Values (n, K) and per-row gradients (n, K, G) by the adjoint method.
    ///
    /// ``position[c]`` is the gradient index of parameter column ``c``, or -1.
    fn value_and_gradient<'py>(
        &self,
        py: Python<'py>,
        values: PyReadonlyArray2<'py, f64>,
        position: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<(Out<'py>, Out<'py>)> {
        let (values, n, p) = to_vec2(&values);
        self.check_values(p)?;
        let (position, g) = parse_position(&position, p)?;
        let k = self.core.observables.len();
        let (value, grad) = py.detach(|| {
            let mut rows = vec![0.0; n * k * (1 + g)];
            let req = Request {
                values: &values,
                p,
                position: &position,
                g,
            };
            self.core.value_and_gradient(self.pool(), &req, &mut rows);
            let mut value = Vec::with_capacity(n * k);
            let mut grad = Vec::with_capacity(n * k * g);
            for row in rows.chunks_exact(k * (1 + g)) {
                value.extend_from_slice(&row[..k]);
                grad.extend_from_slice(&row[k..]);
            }
            (value, grad)
        });
        Ok((
            reshape(py, value, vec![n, k])?,
            reshape(py, grad, vec![n, k, g])?,
        ))
    }

    /// Values (n, K) and the gradient (G,) of ``sum_i sum_k weights[i, k] <O_k>_i``.
    ///
    /// One adjoint pass per row with the combined observable; the sum over rows is taken in row
    /// order, so the result does not depend on the number of threads.
    fn value_and_weighted_gradient<'py>(
        &self,
        py: Python<'py>,
        values: PyReadonlyArray2<'py, f64>,
        position: PyReadonlyArray1<'py, i64>,
        weights: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(Out<'py>, Out<'py>)> {
        let (values, n, p) = to_vec2(&values);
        self.check_values(p)?;
        let (position, g) = parse_position(&position, p)?;
        let k = self.core.observables.len();
        let (weights, wn, wk) = to_vec2(&weights);
        if (wn, wk) != (n, k) {
            return Err(value_error(format!(
                "weights must have shape ({n}, {k}); got ({wn}, {wk})"
            )));
        }
        let (value, grad) = py.detach(|| {
            let mut value = vec![0.0; n * k];
            let mut grad = vec![0.0; g];
            let req = Request {
                values: &values,
                p,
                position: &position,
                g,
            };
            self.core.value_and_weighted_gradient(
                self.pool(),
                &req,
                &weights,
                &mut value,
                &mut grad,
            );
            (value, grad)
        });
        Ok((reshape(py, value, vec![n, k])?, reshape(py, grad, vec![g])?))
    }

    /// States (n, 2**num_qubits) after the first ``stop`` steps, one row of ``values`` each.
    fn states<'py>(
        &self,
        py: Python<'py>,
        values: PyReadonlyArray2<'py, f64>,
        stop: usize,
    ) -> PyResult<Bound<'py, PyArrayDyn<Complex64>>> {
        let (values, n, p) = to_vec2(&values);
        self.check_values(p)?;
        if stop > self.core.steps.len() {
            return Err(value_error("stop is beyond the last step"));
        }
        let dim = self.core.dim;
        let out = py.detach(|| {
            let mut flat = vec![0.0; n * 2 * dim];
            self.core.states(self.pool(), &values, p, stop, &mut flat);
            (0..n * dim)
                .map(|i| Complex64::new(flat[2 * i], flat[2 * i + 1]))
                .collect::<Vec<_>>()
        });
        reshape(py, out, vec![n, dim])
    }

    /// Gradients (m, G) of one observable from ``m`` states taken just before step ``start``.
    ///
    /// ``values`` is a single row used by all steps from ``start`` on; the states are
    /// propagated to the end of the circuit and the adjoint pass runs from there.
    fn adjoint_from_states<'py>(
        &self,
        py: Python<'py>,
        values: PyReadonlyArray2<'py, f64>,
        states: PyReadonlyArray2<'py, Complex64>,
        start: usize,
        observable_index: usize,
        position: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<Out<'py>> {
        let (values, rows, p) = to_vec2(&values);
        if rows != 1 {
            return Err(value_error("values must be a single row (shape (1, P))"));
        }
        self.check_values(p)?;
        let (position, g) = parse_position(&position, p)?;
        let dim = self.core.dim;
        let shape = states.shape();
        if shape[1] != dim {
            return Err(value_error(format!("states must have {dim} columns")));
        }
        if start > self.core.steps.len() {
            return Err(value_error("start is beyond the last step"));
        }
        if observable_index >= self.core.observables.len() {
            return Err(value_error("observable_index is out of range"));
        }
        let m = shape[0];
        let states: Vec<Complex64> = states.as_array().iter().copied().collect();
        let out = py.detach(|| {
            let mut out = vec![0.0; m * g];
            let req = Request {
                values: &values,
                p,
                position: &position,
                g,
            };
            self.core.adjoint_from_states(
                self.pool(),
                &req,
                &states,
                start,
                observable_index,
                &mut out,
            );
            out
        });
        reshape(py, out, vec![m, g])
    }

    fn __repr__(&self) -> String {
        format!(
            "Program(num_qubits={}, steps={}, observables={}, num_threads={:?})",
            self.core.num_qubits,
            self.core.steps.len(),
            self.core.observables.len(),
            self.num_threads
        )
    }
}

/// Number of threads Rayon uses by default.
#[pyfunction]
fn default_num_threads() -> usize {
    rayon::current_num_threads()
}

#[pymodule]
fn qascade_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Program>()?;
    m.add_function(wrap_pyfunction!(default_num_threads, m)?)?;
    m.add("INTERFACE_VERSION", INTERFACE_VERSION)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
